import AVFoundation
import Foundation
import MLX
import MLXNN
import SanaPipeline
import Testing

/// Random-initialised tiny models with matching shapes (latent channels 8, stereo audio 2×4).
enum Tiny {
    static func dit(fewstep: Bool) throws -> SanaVideo25Model {
        var cfg = SanaVideo25Config.tiny(fewstep: fewstep)
        cfg.audio.latentChannels = 8
        let model = try SanaVideo25Model(cfg)
        // Keyed (not global-seed) weights: identical models even when suites run in parallel.
        let params = model.parameters().flattened().sorted { $0.0 < $1.0 }
        var updated: [String: MLXArray] = [:]
        for (i, (key, value)) in params.enumerated() {
            updated[key] = MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(i))) * 0.05
        }
        try model.update(parameters: .unflattened(updated), verify: .all)
        eval(model.parameters())
        return model
    }

    static func audioVAE() throws -> AudioDecoder {
        let json: [String: Any] = [
            "latent_channels": 4, "decoder_dim": 16, "decoder_rates": [5, 2, 2], "decoder_kernel_sizes": [9, 4, 4],
            "resblock_kernel_sizes": [3, 7], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
            "latents_mean": [0.1, -0.2, 0.3, 0.0], "latents_std": [1.0, 0.5, 2.0, 1.5], "latent_dim": 16,
        ]
        return AudioDecoder(try AudioVAEConfig(json: json))
    }

    static func videoVAE() throws -> VideoDecoder {
        let json: [String: Any] = [
            "in_channels": 3, "out_channels": 3, "latent_channels": 8, "block_out_channels": [8, 8, 16, 16],
            "decoder_block_out_channels": [8, 16, 16, 32], "layers_per_block": [1, 1, 1, 1, 1],
            "decoder_layers_per_block": [1, 1, 2, 1, 1], "decoder_spatio_temporal_scaling": [true, true, true, true],
            "decoder_inject_noise": [false, false, false, false, false],
            "upsample_type": ["spatiotemporal", "spatiotemporal", "temporal", "spatial"],
            "upsample_residual": [false, true, false, false], "upsample_factor": [2, 2, 1, 2], "patch_size": 4,
            "decoder_causal": false, "decoder_spatial_padding_mode": "zeros",
        ]
        return try VideoDecoder(try VideoVAEConfig(json: json))
    }
}

final class StubText: TextEncoding {
    var calls: [String] = []
    let maxLength: Int
    init(maxLength: Int) { self.maxLength = maxLength }
    func encode(_ prompt: String) throws -> (MLXArray, MLXArray) {
        calls.append(prompt)
        let n = max(1, min(maxLength, prompt.count % maxLength))
        let features = MLXRandom.normal([1, maxLength, 64], key: MLXRandom.key(UInt64(prompt.count)))
        let mask = MLXArray(0 ..< maxLength).expandedDimensions(axis: 0) .< n
        return (features, mask)
    }
    func numTokens(_ prompt: String) throws -> Int { prompt.count }
}

final class StubRewriter: PromptRewriting {
    func rewrite(_ prompt: String, duration: Double) async throws -> String {
        AVPrompt.format(fields: [AVPrompt.fields[0]: "Rewritten: \(prompt)", AVPrompt.fields[1]: "wind", AVPrompt.fields[2]: "none"])
    }
}

final class Counter: @unchecked Sendable {
    var text = 0, transformer = 0, audio = 0, video = 0, rewriter = 0
    var stub: StubText?
}

func tinyComponents(_ counter: Counter = Counter(), beforeTransformer: (() throws -> Void)? = nil) -> Components {
    Components(
        textEncoderID: "tiny",
        rewriter: { _ in counter.rewriter += 1; return StubRewriter() },
        textEncoder: { r in
            counter.text += 1
            let stub = StubText(maxLength: r.textMaxLength)
            counter.stub = stub
            return stub
        },
        transformer: { r, _ in
            counter.transformer += 1
            try beforeTransformer?()
            return try Tiny.dit(fewstep: r.variant == .fewstep)
        },
        audioVAE: { _ in counter.audio += 1; return try Tiny.audioVAE() },
        videoVAE: { _ in counter.video += 1; return try Tiny.videoVAE() })
}

func tinyRequest(_ dir: URL, variant: ModelVariant = .fewstep, prompts: [String] = ["a red fox"]) -> GenerationRequest {
    var r = GenerationRequest(prompts: prompts, outputDirectory: dir)
    r.variant = variant
    r.steps = variant == .fewstep ? 4 : 3
    r.promptMode = .fast
    r.width = 128
    r.height = 64
    r.duration = 1
    r.fps = 8
    r.textMaxLength = 16
    r.codec = .h264
    r.tier = .gb48
    return r
}

func tempDir(_ name: String = #function) -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("SanaPipelineTests-\(UUID().uuidString.prefix(8))")
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

/// Tracks of an MP4: (video frames, video size, audio channels, audio sample rate, duration seconds).
func inspect(_ url: URL) async throws -> (frames: Int, size: CGSize, audioChannels: Int?, sampleRate: Double?, seconds: Double) {
    let asset = AVURLAsset(url: url)
    let video = try await asset.loadTracks(withMediaType: .video)
    let audio = try await asset.loadTracks(withMediaType: .audio)
    let size = try await video[0].load(.naturalSize)
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: video[0], outputSettings: nil)
    reader.add(output)
    reader.startReading()
    var frames = 0
    while let sample = output.copyNextSampleBuffer() { frames += CMSampleBufferGetNumSamples(sample) }
    var channels: Int?, rate: Double?
    if let a = audio.first {
        let formats = try await a.load(.formatDescriptions)
        if let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(formats[0])?.pointee {
            channels = Int(asbd.mChannelsPerFrame)
            rate = asbd.mSampleRate
        }
    }
    let duration = try await asset.load(.duration)
    return (frames, size, channels, rate, duration.seconds)
}
