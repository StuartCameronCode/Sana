// SPDX-License-Identifier: Apache-2.0
// Port of sana_mlx/pipeline.Video25Pipeline: rewrite -> text -> denoise -> audio -> video + MP4, one model in
// memory at a time. Each stage records its time and peak memory and unloads its model when it ends.

import Foundation
import MLX
import SanaVideoMLX

/// Text features for prompts (the Qwen3 text encoder, or a stub in tests).
public protocol TextEncoding: AnyObject {
    func encode(_ prompt: String) throws -> (MLXArray, MLXArray)
    func numTokens(_ prompt: String) throws -> Int
}

extension TextFeatureExtractor: TextEncoding {
    public func encode(_ prompt: String) throws -> (MLXArray, MLXArray) { try self(prompt) }
}

public protocol PromptRewriting: AnyObject {
    func rewrite(_ prompt: String, duration: Double) async throws -> String
}

extension PromptRewriter: PromptRewriting {
    public func rewrite(_ prompt: String, duration: Double) async throws -> String {
        try await rewrite(prompt, duration: duration, maxTokens: 1024)
    }
}

/// How each stage gets its model. `Components.store(...)` loads the real models; tests substitute tiny ones.
public struct Components: @unchecked Sendable {
    public var textEncoderID: String
    public var rewriter: (GenerationRequest) async throws -> PromptRewriting
    public var textEncoder: (GenerationRequest) async throws -> TextEncoding
    public var transformer: (GenerationRequest, _ log: @escaping (String) -> Void) throws -> SanaVideo25Model
    public var audioVAE: (GenerationRequest) throws -> AudioDecoder
    public var videoVAE: (GenerationRequest) throws -> VideoDecoder

    public init(
        textEncoderID: String, rewriter: @escaping (GenerationRequest) async throws -> PromptRewriting,
        textEncoder: @escaping (GenerationRequest) async throws -> TextEncoding,
        transformer: @escaping (GenerationRequest, @escaping (String) -> Void) throws -> SanaVideo25Model,
        audioVAE: @escaping (GenerationRequest) throws -> AudioDecoder,
        videoVAE: @escaping (GenerationRequest) throws -> VideoDecoder
    ) {
        self.textEncoderID = textEncoderID
        self.rewriter = rewriter
        self.textEncoder = textEncoder
        self.transformer = transformer
        self.audioVAE = audioVAE
        self.videoVAE = videoVAE
    }

    /// The real models from the model store (licence acceptance is checked here).
    public static func store(_ store: ModelStore) -> Components {
        Components(
            textEncoderID: store.textEncoderID(),
            rewriter: { r in
                guard let folder = store.rewriterFolder(r.rewriter) else {
                    throw SanaError("Rewriter \(r.rewriter) not found; run: video25-cli models download rewriter (or use --prompt-mode fast).")
                }
                return try await PromptRewriter.load(folder: folder)
            },
            textEncoder: { r in
                guard let folder = store.textEncoderFolder else {
                    throw SanaError("Text encoder not found; run: video25-cli models download text-encoder")
                }
                let tokenizer = try await HFTextTokenizer.load(folder: folder)
                return try TextFeatureExtractor(model: try Qwen3TextModel.load(folder: folder), tokenizer: tokenizer, maxLength: r.textMaxLength)
            },
            transformer: { r, log in
                let component: ModelComponent = r.variant == .fewstep ? .ditFewstep : .ditBase
                try store.requireLicence(component)
                if r.bits == 16 {
                    guard let checkpoint = store.checkpoint(r.variant) else {
                        throw SanaError("\(component.rawValue) checkpoint not found; run: video25-cli models download \(component.rawValue)")
                    }
                    return try DiTWeights.loadTorchCheckpoint(checkpoint, dtype: .bfloat16)
                }
                let dir = store.ditDirectory(r.variant, bits: r.bits)
                if !FileManager.default.fileExists(atPath: dir.appendingPathComponent("config.json").path) {
                    log("\(dir.lastPathComponent) not found: converting the checkpoint (one-off)")
                    try store.convert(component, bits: r.bits, log: log)
                }
                return try DiTWeights.loadMLX(dir)
            },
            audioVAE: { _ in
                try store.requireLicence(.audioVAE)
                if !FileManager.default.fileExists(atPath: store.audioVAEDirectory.appendingPathComponent("model.safetensors").path) {
                    try store.convert(.audioVAE)
                }
                return try AudioDecoder.fromPretrained(store.audioVAEDirectory)
            },
            videoVAE: { r in
                try store.requireLicence(.videoVAE)
                if !FileManager.default.fileExists(atPath: store.videoVAEDirectory.appendingPathComponent("model.safetensors").path) {
                    try store.convert(.videoVAE)
                }
                let options = VAEConvOptions()
                options.convBudgetBytes = Int(r.vae.convBudgetGB * 1e9)
                return try VideoDecoder.fromPretrained(store.videoVAEDirectory, options: options)
            })
    }
}

/// Sidecar `<clip>.json`, like the Python one.
public struct Sidecar: Codable, Sendable {
    public var prompt: String
    public var modelPrompt: String
    public var textTokens: Int
    public var request: GenerationRequest
    public var model: String
    public var h3Free: Bool
    public var stages: [StageRecord]
    public var totalSeconds: Double
    public var versions: [String: String]
    public var device: HardwareInfo
    public var note = "Seeds do not reproduce CUDA outputs (MLX random numbers). Outputs are AI-generated."

    public init(
        prompt: String, modelPrompt: String, textTokens: Int, request: GenerationRequest, model: String, h3Free: Bool,
        stages: [StageRecord], totalSeconds: Double, versions: [String: String], device: HardwareInfo
    ) {
        self.prompt = prompt
        self.modelPrompt = modelPrompt
        self.textTokens = textTokens
        self.request = request
        self.model = model
        self.h3Free = h3Free
        self.stages = stages
        self.totalSeconds = totalSeconds
        self.versions = versions
        self.device = device
    }

    enum CodingKeys: String, CodingKey {
        case prompt, modelPrompt = "model_prompt", textTokens = "text_tokens", request, model, h3Free = "h3_free", stages
        case totalSeconds = "total_seconds", versions, device, note
    }
}

final class Clip {
    let index: Int
    let prompt: String
    var modelPrompt: String
    var numTokens = 0
    var text: MLXArray?
    var mask: MLXArray?
    var video: MLXArray?
    var audio: MLXArray?
    var waveform: MLXArray?
    init(index: Int, prompt: String) {
        self.index = index
        self.prompt = prompt
        self.modelPrompt = prompt
    }
}

/// Runs a request and streams its events. One generation at a time per process (MLX memory is global).
public final class Generator: @unchecked Sendable {
    public let components: Components
    public let hardware: HardwareInfo
    public let textCache: TextFeatureCache?
    /// Latent-to-RGB map for `.preview` events (PCA when nil).
    public var previewProjection: PreviewProjection?
    /// When set, a projection is fitted from the first clip's latents and decoded frames and passed here.
    public var onPreviewProjectionFitted: ((PreviewProjection) -> Void)?

    public init(components: Components, hardware: HardwareInfo = .current, textCache: TextFeatureCache? = TextFeatureCache()) {
        self.components = components
        self.hardware = hardware
        self.textCache = textCache
    }

    /// Events of one request. Cancelling the consuming task (or the stream) stops the run between model calls,
    /// chunks and frames; partial files are deleted.
    public func generate(_ request: GenerationRequest, control: GenerationControl? = nil) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let clips = try await self.run(request, control: control) { continuation.yield($0) }
                    continuation.yield(.finished(clips))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Runs the request to completion, calling `emit` with each event.
    public func run(_ request: GenerationRequest, emit: @escaping @Sendable (GenerationEvent) -> Void) async throws -> [ClipResult] {
        try await run(request, control: nil, emit: emit)
    }

    /// Runs the request; `control` can ask for a pause after a denoising step (throws `GenerationPaused` after
    /// writing a checkpoint to `request.checkpointDirectory`).
    public func run(
        _ request: GenerationRequest, control: GenerationControl?, emit: @escaping @Sendable (GenerationEvent) -> Void
    ) async throws -> [ClipResult] {
        try request.validate()
        if control != nil && request.checkpointDirectory == nil {
            throw SanaError("Pausing needs a checkpoint directory.")
        }
        let guard_ = MemoryGuard(hardware: hardware, tier: request.tier)
        let r = guard_.applyingTierDefaults(request)
        let estimate = Estimator.estimate(r)
        emit(.estimate(estimate))
        for warning in try guard_.check(r, estimate: estimate) { emit(.warning(warning)) }
        let previousLimit = Memory.memoryLimit
        Memory.memoryLimit = Int(guard_.limitGB(r) * 1e9)
        defer { Memory.memoryLimit = previousLimit }

        var records: [StageRecord] = []
        let clips = r.prompts.enumerated().map { Clip(index: $0.offset, prompt: $0.element) }

        // Resume: model prompts and latents come from the checkpoint.
        var resume: (manifest: CheckpointManifest, video: MLXArray, audio: MLXArray)?
        if let dir = r.resumeFrom {
            let manifest = try Checkpoint.validated(dir, for: r)
            let (video, audio) = try Checkpoint.loadLatents(from: dir)
            resume = (manifest, video, audio)
            for (clip, prompt) in zip(clips, manifest.modelPrompts) { clip.modelPrompt = prompt }
            emit(.resumed(step: manifest.step))
        }

        func stage<T>(_ s: Stage, _ body: () async throws -> T) async throws -> T {
            try Task.checkCancellation()
            emit(.stageStarted(s))
            Memory.clearCache()
            Memory.peakMemory = 0
            let start = Date()
            let value = try await body()
            Memory.clearCache()
            let record = StageRecord(
                name: s.rawValue, seconds: (Date().timeIntervalSince(start) * 10).rounded() / 10,
                peakGB: (Double(Memory.peakMemory) / 1e7).rounded() / 100)
            records.append(record)
            emit(.stageFinished(s, record))
            return value
        }

        // 1. Prompts
        if resume != nil {
            // already set from the checkpoint
        } else if r.promptMode == .fast {
            for clip in clips { clip.modelPrompt = AVPrompt.format(clip.prompt) }
        } else {
            try await stage(.rewrite) {
                let rewriter = try await components.rewriter(r)
                for clip in clips {
                    clip.modelPrompt = try await rewriter.rewrite(clip.prompt, duration: Double(r.duration))
                    emit(.progress(.rewrite, done: clip.index + 1, total: clips.count))
                }
            }
        }

        var null: (MLXArray, MLXArray)? = nil
        let denoised = resume.map { $0.manifest.phase == .denoised || $0.manifest.step >= $0.manifest.total } ?? false

        // 2. Text features (the empty prompt is the base model's unconditional input)
        if !denoised {
        let prompts = clips.map(\.modelPrompt) + (r.variant == .base ? [""] : [])
        var found: [String: (MLXArray, MLXArray)] = [:]
        let cache = r.textCache ? textCache : nil
        for p in prompts {
            if let hit = cache?.get(encoderID: components.textEncoderID, maxLength: r.textMaxLength, prompt: p) { found[p] = hit }
        }
        var tokenCounts: [String: Int] = [:]
        if prompts.allSatisfy({ found[$0] != nil }) { emit(.cacheHit(.textEncoder)) }
        try await stage(.textEncoder) {
            var encoder: TextEncoding?
            for p in prompts where found[p] == nil {
                if encoder == nil { encoder = try await components.textEncoder(r) }
                let (features, mask) = try encoder!.encode(p)
                found[p] = (features, mask)
                tokenCounts[p] = try encoder!.numTokens(p)
                if tokenCounts[p]! > r.textMaxLength {
                    emit(.warning("Prompt is truncated to \(r.textMaxLength) tokens: \(p.prefix(80))"))
                }
                try cache?.put(encoderID: components.textEncoderID, maxLength: r.textMaxLength, prompt: p, features: features, mask: mask)
            }
        }
        for clip in clips {
            (clip.text, clip.mask) = found[clip.modelPrompt]!
            clip.numTokens = tokenCounts[clip.modelPrompt] ?? clip.mask!.asType(.int32).sum().item(Int.self)
        }
        null = found[""]
        }

        // 3. Denoising
        if let resume, denoised {
            clips[0].video = resume.video
            clips[0].audio = resume.audio
        } else {
        try await stage(.transformer) {
            let model = try components.transformer(r) { emit(.warning($0)) }
            if model.fewstep != (r.variant == .fewstep) {
                throw SanaError("The loaded transformer is the \(model.fewstep ? "few-step" : "base") model; check --variant and --model-dir.")
            }
            model.setSDPAMode(r.sdpa)
            eval(model.parameters())
            for clip in clips {
                let c = model.config
                let videoShape = [1, c.vision.inChannels, r.latentFrames, r.height / 32, r.width / 32]
                let audioShape = [1, Int(Double(r.duration) * c.audio.tokensPerSecond), c.audio.latentChannels]
                var (video, audio) = initialNoise(videoShape: videoShape, audioShape: audioShape, seed: r.seed)
                var startStep = 0
                if let resume {
                    (video, audio, startStep) = (resume.video, resume.audio, resume.manifest.step)
                    emit(.progress(.transformer, done: startStep, total: r.numSteps))
                }
                let progress: SamplerProgress = { done, total in emit(.progress(.transformer, done: done, total: total)) }
                let hook = stepHook(r, clips: clips, control: control, emit: emit)
                if r.variant == .fewstep {
                    (clip.video, clip.audio) = try sampleAVFewStep(
                        model: model, video: video, audio: audio, text: clip.text!, textMask: clip.mask!, fps: r.fps,
                        cfg: FewStepSamplerConfig(steps: r.numSteps), seed: r.seed, options: .init(evalEachLayer: true),
                        progress: progress, startStep: startStep, onStep: hook)
                } else {
                    (clip.video, clip.audio) = try sampleAV(
                        model: model, video: video, audio: audio, text: clip.text!, textMask: clip.mask!, nullText: null!.0,
                        nullMask: null!.1, fps: r.fps, cfg: AVSamplerConfig(steps: r.numSteps), seed: r.seed,
                        options: .init(evalEachLayer: true), progress: progress, startStep: startStep, onStep: hook)
                }
                eval(clip.video!, clip.audio!)
            }
        }
        }

        // 4. Audio
        if !r.noAudio {
            try await stage(.audioVAE) {
                let decoder = try components.audioVAE(r)
                for clip in clips {
                    try Task.checkCancellation()
                    clip.waveform = try decoder.decode(clip.audio!, numSamples: r.duration * decoder.sampleRate)[0]
                    eval(clip.waveform!)
                }
            }
        }

        // 5 + 6. Video and MP4
        try FileManager.default.createDirectory(at: r.outputDirectory, withIntermediateDirectories: true)
        var results: [ClipResult] = []
        try await stage(.videoVAE) {
            let decoder = try components.videoVAE(r)
            for clip in clips {
                let stem = r.fileStem.map { clips.count > 1 ? "\($0)_\(clip.index)" : $0 }
                    ?? String(format: "%04d_seed%llu", clip.index, r.seed)
                let base = r.outputDirectory.appendingPathComponent(stem)
                let collector = (clip.index == 0 && onPreviewProjectionFitted != nil)
                    ? PreviewFitCollector(latentFrames: clip.video!.dim(2)) : nil
                let mp4 = base.appendingPathExtension("mp4")
                let total = r.duration * r.fps  // the decoder returns duration·fps + 1 frames; drop the last one
                let writer = try MP4Writer(
                    url: mp4, width: r.width, height: r.height, fps: r.fps, codec: r.codec, waveform: clip.waveform)
                do {
                    try decoder.decodeChunks(
                        clip.video!, chunking: r.vae.chunking, tiling: r.vae.tiling,
                        progress: { done, n in emit(.progress(.videoVAE, done: done, total: n)) }
                    ) { block in
                        let keep = min(block.dim(0), total - writer.framesWritten)
                        if keep > 0 { try writer.append(frames: block[0 ..< keep]) }
                        collector?.add(block)
                    }
                    try await writer.finish()
                    if let collector, let targets = collector.targets, let fitted = onPreviewProjectionFitted {
                        fitted(LatentPreviewProjector.fit(latents: clip.video!, targets: targets))
                    }
                } catch {
                    writer.cancel()
                    throw error
                }
                let txt = base.appendingPathExtension("txt")
                try (clip.modelPrompt + "\n").write(to: txt, atomically: true, encoding: .utf8)
                var latents: URL? = nil
                if r.saveLatents {
                    latents = URL(fileURLWithPath: base.path + ".latents.safetensors")
                    var arrays = ["video": clip.video!, "audio": clip.audio!]
                    if let w = clip.waveform { arrays["waveform"] = w }
                    try SafetensorsIO.save(arrays, to: latents!)
                }
                results.append(ClipResult(
                    index: clip.index, video: mp4, promptFile: txt, sidecar: base.appendingPathExtension("json"),
                    latents: latents, prompt: clip.prompt, modelPrompt: clip.modelPrompt, numTokens: clip.numTokens))
            }
        }
        for (result, clip) in zip(results, clips) {
            let sidecar = Sidecar(
                prompt: clip.prompt, modelPrompt: clip.modelPrompt, textTokens: clip.numTokens, request: r,
                model: "SANA-Video 2.5 \(r.variant.rawValue), \(r.bits)-bit", h3Free: r.noAudio, stages: records,
                totalSeconds: (records.reduce(0) { $0 + $1.seconds } * 10).rounded() / 10,
                versions: ["SanaVideoMLX": SanaVideoMLX.version, "os": ProcessInfo.processInfo.operatingSystemVersionString],
                device: hardware)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            try encoder.encode(sidecar).write(to: result.sidecar)
            emit(.clipSaved(result))
        }
        return results
    }

    /// Checkpoint, pause and preview after each denoising step (nil when none is requested).
    func stepHook(
        _ r: GenerationRequest, clips: [Clip], control: GenerationControl?, emit: @escaping @Sendable (GenerationEvent) -> Void
    ) -> SamplerStepHook? {
        let checkpoints = r.checkpointDirectory
        let preview = r.latentPreview ?? false
        guard checkpoints != nil || preview || control != nil else { return nil }
        let fingerprint = Checkpoint.fingerprint(r)
        let projection = previewProjection
        return { step, total, x0, video, audio in
            if preview {
                emit(.preview(LatentPreviewProjector.preview(x0, step: step, total: total, projection: projection)))
            }
            guard let dir = checkpoints else { return }
            let manifest = CheckpointManifest(
                step: step, total: total, phase: step >= total ? .denoised : .denoising, prompts: r.prompts,
                modelPrompts: clips.map(\.modelPrompt), seed: r.seed, fingerprint: fingerprint)
            try Checkpoint.save(video: video, audio: audio, manifest: manifest, to: dir)
            let info = Checkpoint.info(manifest, directory: dir)
            emit(.checkpoint(info))
            if step < total, control?.pauseRequested == true {
                emit(.paused(info))
                throw GenerationPaused(checkpoint: info)
            }
        }
    }
}
