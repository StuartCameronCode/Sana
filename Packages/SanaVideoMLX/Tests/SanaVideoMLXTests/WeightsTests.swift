import Foundation
import MLX
import MLXNN
import Testing
@testable import SanaVideoMLX

func tempDir(_ name: String = UUID().uuidString) -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("video25-tests").appendingPathComponent(name)
    try? FileManager.default.removeItem(at: url)
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

func runTiny(_ model: SanaVideo25Model) throws -> (MLXArray, MLXArray) {
    let i = TinyModels.inputs
    let fs = model.fewstep
    return try model(
        video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
        text: i["text"]!, textMask: i["text_mask"]!, fps: i["fps"]!,
        targetVideoSigma: fs ? i["target_video_sigma"] : nil, targetAudioSigma: fs ? i["target_audio_sigma"] : nil)
}

@Suite(.serialized) struct WeightsTests {
    @Test func remapKey() {
        #expect(DiTWeights.remapKey("video.pos_embed", MLXArray.zeros([1])) == nil)
        #expect(DiTWeights.remapKey("video.y_embedder.y_embedding", MLXArray.zeros([1])) == nil)
        let (k, v) = DiTWeights.remapKey("video.x_embedder.proj.weight", MLXArray.zeros([16, 8, 1, 1, 1]))!
        #expect(k == "video.x_embedder.proj.weight" && v.shape == [16, 8])
        #expect(DiTWeights.remapKey("audio.x_embedder.weight", MLXArray.zeros([2, 3]))!.1.shape == [2, 3])
    }

    @Test func checkKeysReportsProblems() throws {
        let model = try SanaVideo25Model(.tiny())
        var state = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        state.removeValue(forKey: "audio.proj_out.bias")
        state["video.extra"] = MLXArray.zeros([1])
        state["video.final_layer.linear.weight"] = MLXArray.zeros([1, 1])
        do {
            try DiTWeights.checkKeys(model, state)
            Issue.record("expected an error")
        } catch let error as SanaError {
            #expect(error.message.contains("1 missing: audio.proj_out.bias"))
            #expect(error.message.contains("1 unexpected: video.extra"))
            #expect(error.message.contains("1 wrong shape: video.final_layer.linear.weight"))
        }
    }

    @Test func quantizePredicateOnlyBlockLinears() throws {
        let model = try DiTWeights.buildModel(.tiny(), bits: 8, groupSize: 32)
        let leaves = model.leafModules().flattened()
        let quantized = Set(leaves.filter { $0.1 is QuantizedLinear }.map(\.0))
        #expect(quantized.contains("video.blocks.0.attn.qkv"))
        #expect(quantized.contains("audio.blocks.3.mlp.fc1"))
        #expect(!quantized.contains("video.blocks.0.attn.beta_proj"))  // 2 outputs < 8
        #expect(!quantized.contains("audio.blocks.0.attn.head_gate"))
        #expect(!quantized.contains("video.final_layer.linear"))
        #expect(!quantized.contains("video.t_block.1"))
        #expect(quantized.allSatisfy { DiTWeights.isQuantizablePath($0) })
        #expect(!DiTWeights.isQuantizablePath("video.blocksX.0.a"))
        #expect(!DiTWeights.isQuantizablePath("video.blocks.x.a"))
    }

    @Test(arguments: [16, 8]) func saveLoadRoundTrip(bits: Int) throws {
        let source = TinyModels.models["fewstep"]!
        let model: SanaVideo25Model
        if bits < 16 {
            model = try SanaVideo25Model(.tiny(fewstep: true))
            try DiTWeights.load(model, Dictionary(uniqueKeysWithValues: source.parameters().flattened()))
            DiTWeights.quantizeModel(model, bits: bits, groupSize: 32)
        } else {
            model = source
        }
        let dir = tempDir()
        try DiTWeights.save(model, to: dir, bits: bits, groupSize: 32)
        let loaded = try DiTWeights.loadMLX(dir)
        #expect(loaded.fewstep)
        let a = try runTiny(model), b = try runTiny(loaded)
        expectClose(b.0, a.0, 1e-6)
        expectClose(b.1, a.1, 1e-6)
    }

    @Test func quantizationErrorOfSwiGLU() throws {
        let io = Fixtures.prefixed(Fixtures.tiny, "base.module.video.blocks.0.mlp.")
        let reference = TinyModels.models["base"]!.video.blocks[0].mlp(io["arg0"]!)
        var errors: [Int: Float] = [:]
        for bits in [8, 4] {
            let model = try SanaVideo25Model(.tiny())
            try DiTWeights.load(model, Dictionary(uniqueKeysWithValues: TinyModels.models["base"]!.parameters().flattened()))
            DiTWeights.quantizeModel(model, bits: bits, groupSize: 32)
            errors[bits] = relativeError(model.video.blocks[0].mlp(io["arg0"]!), reference)
        }
        #expect(errors[8]! < 0.01)
        #expect(errors[8]! < errors[4]! && errors[4]! < 0.2)
    }

    @Test func pythonQuantizedDirectoryLoads() throws {
        let (t, meta) = Fixtures.extra
        let dir = tempDir()
        try SafetensorsIO.save(Fixtures.prefixed(t, "pyq8.weight."), metadata: ["format": "mlx"], to: dir.appendingPathComponent("model.safetensors"))
        try meta["pyq8_config"]!.data(using: .utf8)!.write(to: dir.appendingPathComponent("config.json"))
        let model = try DiTWeights.loadMLX(dir)
        let (v, a) = try runTiny(model)
        expectClose(v, t["pyq8.output.video"]!, 1e-5)
        expectClose(a, t["pyq8.output.audio"]!, 1e-5)
    }

    /// A PyTorch-layout checkpoint (5-D patch weight, stale pos_embed) converts into several shards.
    @Test(arguments: [16, 4]) func converterOnTorchLayoutFile(bits: Int) throws {
        var state = Fixtures.prefixed(Fixtures.tiny, "base.weight.")
        state.merge(Fixtures.prefixed(Fixtures.tiny, "fewstep.weight.")) { _, n in n }
        let w = state["video.x_embedder.proj.weight"]!
        state["video.x_embedder.proj.weight"] = w.reshaped(w.dim(0), w.dim(1), 1, 1, 1)
        state["video.pos_embed"] = MLXArray.zeros([1, 4, 8])
        let dir = tempDir()
        let checkpoint = dir.appendingPathComponent("ckpt.safetensors")
        try SafetensorsIO.save(state, to: checkpoint)
        let out = dir.appendingPathComponent("converted")
        let result = try DiTConverter.convert(
            checkpoint: checkpoint, outDir: out, bits: bits, groupSize: 32, dtype: .float32, shardBytes: 200_000,
            config: .tiny(), log: { _ in })
        #expect(result.fewstep && result.files.count > 1)
        #expect(result.files.last == String(format: "model-%05d-of-%05d.safetensors", result.files.count, result.files.count))
        let meta = try DiTWeights.readMeta(out)
        #expect(meta.config.fewstep && meta.files == result.files && meta.dtype == "mlx.core.float32")
        let loaded = try DiTWeights.loadMLX(out)
        let ref = try runTiny(TinyModels.models["fewstep"]!)
        let got = try runTiny(loaded)
        if bits == 16 {
            expectClose(got.0, ref.0, 1e-5)
            expectClose(got.1, ref.1, 1e-5)
        } else {
            #expect(maxAbsDiff(got.1, ref.1) < 1.0)
        }
        // bf16 loading of the PyTorch-layout file (the `--bits 16` path).
        if bits == 16 {
            let bf16 = try DiTWeights.loadTorchCheckpoint(checkpoint, config: .tiny(), dtype: .float32)
            #expect(bf16.fewstep)
            expectClose(try runTiny(bf16).0, ref.0, 1e-6)
        }
    }
}
