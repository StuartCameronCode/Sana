import Foundation
import MLX
import Testing
@testable import SanaVideoMLX

/// Module and full-forward parity with the PyTorch reference (tests/mlx_port/test_parity_sana_video25.py).
@Suite(.serialized) struct ParityTests {
    func io(_ variant: String, _ name: String) -> [String: MLXArray] {
        Fixtures.prefixed(Fixtures.tiny, "\(variant).module.\(name).")
    }

    @Test(arguments: ["base", "fewstep"]) func gatedLinearAttention(variant: String) throws {
        let model = TinyModels.models[variant]!
        #expect(model.video.blockAttentionTypes[0] == "linear")
        let rope = try model.video.ropeTables(TinyModels.thw)["linear"]
        let io = io(variant, "video.blocks.0.attn")
        expectClose(model.video.blocks[0].attn(io["arg0"]!, rope: rope), io["out0"]!, 1e-5)
    }

    @Test(arguments: ["base", "fewstep"]) func gatedSoftmaxAttention(variant: String) throws {
        let model = TinyModels.models[variant]!
        #expect(model.video.blockAttentionTypes[3] == "softmax")
        let rope = try model.video.ropeTables(TinyModels.thw)["softmax"]
        let io = io(variant, "video.blocks.3.attn")
        expectClose(model.video.blocks[3].attn(io["arg0"]!, rope: rope), io["out0"]!, 1e-5)
    }

    @Test func textCrossAttention() {
        let model = TinyModels.models["base"]!
        let io = io("base", "video.blocks.0.cross_attn")
        expectClose(model.video.blocks[0].crossAttn(io["arg0"]!, cond: io["arg1"]!, mask: io["kw.mask"]!), io["out0"]!, 1e-5)
    }

    @Test func swigluAndAudioMlp() {
        let model = TinyModels.models["base"]!
        var io = io("base", "video.blocks.0.mlp")
        expectClose(model.video.blocks[0].mlp(io["arg0"]!), io["out0"]!, 1e-5)
        io = self.io("base", "audio.blocks.0.mlp")
        expectClose(model.audio.blocks[0].mlp(io["arg0"]!), io["out0"]!, 1e-5)
    }

    @Test func audioSelfAndTextAttention() {
        let model = TinyModels.models["base"]!
        var io = io("base", "audio.blocks.0.attn")
        let out = model.audio.blocks[0].attn(io["arg0"]!, io["arg1"]!, querySeconds: io["arg3"]!, keySeconds: io["arg4"]!)
        expectClose(out, io["out0"]!, 1e-5)
        io = self.io("base", "audio.blocks.0.cross_attn")
        expectClose(
            model.audio.blocks[0].crossAttn(io["arg0"]!, io["arg1"]!, keyMask: io["arg2"]!.asType(.bool)), io["out0"]!, 1e-5)
    }

    @Test(arguments: ["base", "fewstep"]) func avCrossAttention(variant: String) {
        let model = TinyModels.models[variant]!
        let io = io(variant, "audio.blocks.0.av_cross_attn")
        let (a, v) = model.audio.blocks[0].avCrossAttn(
            audio: io["arg0"]!, video: io["arg1"]!, audioMod: io["arg2"]!, videoMod: io["arg3"]!,
            audioSeconds: io["arg4"]!, videoSeconds: io["arg5"]!)
        expectClose(a, io["out0"]!, 1e-5)
        expectClose(v, io["out1"]!, 1e-5)
    }

    @Test(arguments: ["base", "fewstep"]) func fullForward(variant: String) throws {
        let model = TinyModels.models[variant]!
        let i = TinyModels.inputs
        let fs = variant == "fewstep"
        let (video, audio) = try model(
            video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
            text: i["text"]!, textMask: i["text_mask"]!, fps: i["fps"]!,
            targetVideoSigma: fs ? i["target_video_sigma"] : nil, targetAudioSigma: fs ? i["target_audio_sigma"] : nil)
        expectClose(video, Fixtures.tiny["\(variant).output.video"]!, 1e-3)
        expectClose(audio, Fixtures.tiny["\(variant).output.audio"]!, 1e-3)
    }

    @Test func encodedTextAndLayerwiseEvalMatch() throws {
        let model = TinyModels.models["base"]!
        let i = TinyModels.inputs
        let ref = try model(
            video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
            text: i["text"]!, textMask: i["text_mask"]!, fps: i["fps"]!)
        let enc = model.encodeText(i["text"]!, mask: i["text_mask"]!)
        let out = try model(
            video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
            fps: i["fps"]!, encodedText: enc, evalEachLayer: true)
        expectClose(out.0, ref.0, 1e-6)
        expectClose(out.1, ref.1, 1e-6)
    }

    @Test func chunkedSDPAModeMatchesFusedInModel() throws {
        let model = TinyModels.models["base"]!
        let i = TinyModels.inputs
        func run() throws -> (MLXArray, MLXArray) {
            try model(
                video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
                text: i["text"]!, textMask: i["text_mask"]!, fps: i["fps"]!)
        }
        model.setSDPAMode(.fused)
        let fused = try run()
        model.setSDPAMode(.chunked(chunk: 16))
        let chunked = try run()
        model.setSDPAMode(.default)
        expectClose(chunked.0, fused.0, 1e-5)
        expectClose(chunked.1, fused.1, 1e-5)
    }

    @Test func fewstepRequiresTargetSigmas() {
        let i = TinyModels.inputs
        #expect(throws: SanaError.self) {
            _ = try TinyModels.models["fewstep"]!(
                video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
                text: i["text"]!, textMask: i["text_mask"]!, fps: i["fps"]!)
        }
        #expect(throws: SanaError.self) {
            _ = try TinyModels.models["base"]!(
                video: i["video"]!, audio: i["audio"]!, videoSigma: i["video_sigma"]!, audioSigma: i["audio_sigma"]!,
                text: i["text"]!, textMask: i["text_mask"]!, fps: i["fps"]!, targetVideoSigma: i["video_sigma"]!,
                targetAudioSigma: i["audio_sigma"]!)
        }
    }
}

@Suite(.serialized) struct PythonMLXParityTests {
    /// Same ops as the Python MLX port: the forward should agree to float32 rounding.
    @Test(arguments: ["base", "fewstep"]) func forwardMatchesPythonMLX(variant: String) throws {
        let (v, a) = try runTiny(TinyModels.models[variant]!)
        let e = relativeError(v, Fixtures.extra.0["forward.\(variant).video"]!)
        let ea = relativeError(a, Fixtures.extra.0["forward.\(variant).audio"]!)
        print("forward \(variant) vs Python MLX: video \(e), audio \(ea)")
        #expect(e < 1e-5 && ea < 1e-5)
    }
}
