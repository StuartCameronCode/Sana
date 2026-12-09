import Foundation
import MLX
import Testing
@testable import SanaVideoMLX

enum TinyVAEs {
    nonisolated(unsafe) static let audio: AudioDecoder = {
        let json = Fixtures.phase2Meta("audio") as! [String: Any]
        let config = try! AudioVAEConfig(json: json)
        let model = AudioDecoder(config)
        let state = Fixtures.prefixed(Fixtures.phase2.0, "audio.weight.")
        let weights = AudioVAEConverter.convertState(state, decoderRates: config.decoderRates.count)
        try! model.update(parameters: .unflattened(weights), verify: .all)
        return model
    }()

    nonisolated(unsafe) static let video: VideoDecoder = {
        let json = Fixtures.phase2Meta("video") as! [String: Any]
        let model = try! VideoDecoder(try! VideoVAEConfig(json: json))
        let weights = VideoVAEConverter.convertState(Fixtures.prefixed(Fixtures.phase2.0, "video.weight."))
        try! model.update(parameters: .unflattened(weights), verify: .all)
        return model
    }()

    /// Fixture latents are raw VAE latents; SANA latents are normalised with the VAE's statistics.
    static func normalized(_ name: String) -> MLXArray {
        let z = Fixtures.phase2.0["video.latents_\(name)"]!
        let m = video.latentsMean.reshaped(1, -1, 1, 1, 1), s = video.latentsStd.reshaped(1, -1, 1, 1, 1)
        return (z - m) * video.scalingFactor / s
    }

    static func reference(_ name: String) -> MLXArray {
        Fixtures.phase2.0["video.decoded_\(name)"]!.transposed(0, 2, 3, 4, 1)
    }
}

@Suite(.serialized) struct AudioVAETests {
    @Test func kaiserFilterMatchesCheckpointBuffer() {
        let state = Fixtures.prefixed(Fixtures.phase2.0, "audio.weight.")
        let buffers = state.filter { $0.key.hasSuffix("upsample.filter") }.map(\.value)
        #expect(!buffers.isEmpty)
        let ours = MLXArray(kaiserSincFilter1d(cutoff: 0.25, halfWidth: 0.3, kernelSize: 12))
        #expect(maxAbsDiff(ours, buffers[0].reshaped(-1)) <= 1e-7)
        let down = state.filter { $0.key.hasSuffix("lowpass.filter") }.map(\.value)
        #expect(maxAbsDiff(ours, down[0].reshaped(-1)) <= 1e-7)
    }

    @Test func foldWeightNorm() {
        let v = MLXRandom.normal([3, 4, 5], key: MLXRandom.key(0))
        let g = MLXArray([Float(1), 2, 3], [3, 1, 1])
        let w = AudioVAEConverter.foldWeightNorm(g: g, v: v)
        let norms = sqrt((w * w).reshaped(3, -1).sum(axis: 1))
        #expect(maxAbsDiff(norms, MLXArray([Float(1), 2, 3])) <= 3e-6)
    }

    @Test func decoderMatchesPyTorch() throws {
        let model = TinyVAEs.audio
        let latents = Fixtures.phase2.0["audio.latents"]!.transposed(0, 2, 1)
        let out = try model.decoder(model.decInProj(latents))[.ellipsis, 0]
        expectClose(out, Fixtures.phase2.0["audio.waveform"]![0..., 0], 1e-4)
    }

    @Test func stereoPackingMatchesPythonAndPyTorch() throws {
        let model = TinyVAEs.audio
        let mono = Fixtures.phase2.0["audio.latents"]!.transposed(0, 2, 1)
        let normalized = (mono - model.latentsMean) / model.latentsStd
        let stereo = concatenated([normalized[0 ..< 1], normalized[1 ..< 2]], axis: -1)
        let waveform = try model.decode(stereo, numSamples: 50)
        #expect(waveform.shape == [1, 2, 50])
        expectClose(waveform[0], Fixtures.phase2.0["audio.waveform"]![0..., 0, 0 ..< 50], 1e-4)
        let (t, _) = Fixtures.extra
        expectClose(try model.decode(t["audio.stereo_latents"]!, numSamples: 130), t["audio.stereo_waveform"]!, 1e-5)
    }
}

@Suite(.serialized) struct VideoVAETests {
    @Test(arguments: ["short", "long"]) func untiledMatchesDiffusers(name: String) {
        let out = TinyVAEs.video.decode(TinyVAEs.normalized(name), dtype: .float32)
        expectClose(out, TinyVAEs.reference(name), 1e-4)
    }

    @Test func slicedConvolutionsAreExact() {
        let model = TinyVAEs.video
        let full = model.decode(TinyVAEs.normalized("long"), dtype: .float32)
        model.options.convBudgetBytes = 1  // one output frame per slice
        defer { model.options.convBudgetBytes = 750_000_000 }
        let sliced = model.decode(TinyVAEs.normalized("long"), dtype: .float32)
        expectClose(sliced, full, 1e-6)
    }

    @Test(arguments: [[1, 1, 0], [2, 1, 4], [2, 2, 8], [3, 1, 8], [5, 0, 0]])
    func chunkedDecodeFrameCount(setting: [Int]) throws {
        let (frames, _) = try TinyVAEs.video.decodeChunked(
            TinyVAEs.normalized("long"), chunking: .init(chunk: setting[0], context: setting[1], blend: setting[2]), dtype: .float32)
        #expect(frames.shape == Array(TinyVAEs.reference("long").shape.dropFirst()))
        #expect(isNaN(frames).any().item(Bool.self) == false)
    }

    @Test(arguments: [[1, 0], [1, 8], [2, 4], [3, 8]])
    func chunkBookkeepingIsExactWithFullContext(setting: [Int]) throws {
        let latents = TinyVAEs.normalized("long")
        let full = TinyVAEs.video.decode(latents, dtype: .float32)[0]
        let (frames, _) = try TinyVAEs.video.decodeChunked(
            latents, chunking: .init(chunk: setting[0], context: latents.dim(2), blend: setting[1]), dtype: .float32)
        #expect(maxAbsDiff(frames, full) <= 1e-5)
    }

    @Test(arguments: [[1, 1, 0], [2, 1, 4], [2, 2, 8], [3, 1, 8]])
    func chunkedDecodeMatchesPython(setting: [Int]) throws {
        let (t, meta) = Fixtures.extra
        let key = "\(setting[0])_\(setting[1])_\(setting[2])"
        let (frames, blocks) = try TinyVAEs.video.decodeChunked(
            t["vae.latents_long_normalized"]!, chunking: .init(chunk: setting[0], context: setting[1], blend: setting[2]), dtype: .float32)
        let expectedBlocks = try JSONSerialization.jsonObject(with: meta["vae_blocks_\(key)"]!.data(using: .utf8)!) as! [Int]
        #expect(blocks == expectedBlocks)
        expectClose(frames[0..., 24 ..< 40, 24 ..< 40], t["vae.chunked.\(key)"]!, 1e-5)
    }

    @Test func spatialTileStarts() {
        let t = SpatialTiling(tile: 16, overlap: 4)
        #expect(t.starts(size: 12) == [0])
        #expect(t.starts(size: 16) == [0])
        #expect(t.starts(size: 24) == [0, 8])
        #expect(t.starts(size: 42) == [0, 12, 24, 26])
        #expect(SpatialTiling(tile: 2, overlap: 1).starts(size: 5) == [0, 1, 2, 3])
    }

    @Test func oneTileEqualsUntiled() throws {
        let latents = TinyVAEs.normalized("long")
        let full = TinyVAEs.video.decode(latents, dtype: .float32)[0]
        let (tiled, _) = try TinyVAEs.video.decodeChunked(
            latents, chunking: .init(chunk: 5, context: 0, blend: 0), tiling: .init(tile: 2, overlap: 1), dtype: .float32)
        #expect(maxAbsDiff(tiled, full) <= 1e-6)
    }

    /// Tile placement, weights and normalisation are exact when tiles agree on shared pixels.
    @Test(arguments: [[16, 4, 42, 24], [3, 2, 7, 5], [4, 1, 4, 9], [5, 0, 11, 6]])
    func tileBlendingIsExactForConsistentTiles(setting: [Int]) throws {
        let (tile, overlap, h, w) = (setting[0], setting[1], setting[2], setting[3])
        let scale = 4
        let image = MLXRandom.normal([2, h * scale, w * scale, 3], key: MLXRandom.key(9))
        var calls = 0
        let out = try SpatialTiling(tile: tile, overlap: overlap).blend(height: h, width: w, scale: scale) { ys, xs in
            calls += 1
            return image[0..., (ys.lowerBound * scale) ..< (ys.upperBound * scale), (xs.lowerBound * scale) ..< (xs.upperBound * scale)]
        }
        #expect(calls == SpatialTiling(tile: tile, overlap: overlap).starts(size: h).count * SpatialTiling(tile: tile, overlap: overlap).starts(size: w).count)
        #expect(maxAbsDiff(out, image) <= 1e-6)
    }

    @Test func tiledDecodeRunsOnTinyLatents() throws {
        let latents = concatenated([TinyVAEs.normalized("long"), TinyVAEs.normalized("long")], axis: 3)
        let full = TinyVAEs.video.decode(latents, dtype: .float32)[0]
        let (tiled, _) = try TinyVAEs.video.decodeChunked(
            latents, chunking: .init(chunk: 2, context: 1, blend: 4), tiling: .init(tile: 3, overlap: 2), dtype: .float32)
        #expect(tiled.shape == full.shape)
        #expect(isNaN(tiled).any().item(Bool.self) == false)
    }

    @Test func configChecks() {
        var json = Fixtures.phase2Meta("video") as! [String: Any]
        json["decoder_spatial_padding_mode"] = "reflect"
        #expect(throws: SanaError.self) { _ = try VideoVAEConfig(json: json) }
        json = Fixtures.phase2Meta("video") as! [String: Any]
        json["timestep_conditioning"] = true
        #expect(throws: SanaError.self) { _ = try VideoVAEConfig(json: json) }
    }
}
