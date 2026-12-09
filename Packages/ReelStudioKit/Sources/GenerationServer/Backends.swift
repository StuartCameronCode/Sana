// SPDX-License-Identifier: Apache-2.0
// What the helper runs: the real SANA-Video 2.5 pipeline, or a fast synthetic one with the same events.

import Foundation
import GenerationXPC
import MLX
import SanaPipeline

public protocol GenerationBackend: AnyObject, Sendable {
    func generate(
        _ request: GenerationRequest, store: ModelStore, control: GenerationControl,
        emit: @escaping @Sendable (GenerationEvent) -> Void
    ) async throws -> [ClipResult]
    func convert(
        _ component: ModelComponent, bits: Int, store: ModelStore, progress: @escaping @Sendable (String, Double?) -> Void
    ) async throws
    func rewrite(_ request: RewriteRequest) async throws -> RewriteResult
    /// Frees models kept between calls (the rewriter).
    func unload() async
    var rewriterLoaded: Bool { get async }
    /// GPU memory now (real allocator figures, or simulated ones).
    func memory() -> MemorySnapshot
}

// MARK: Real

/// Keeps the prompt rewriter (≈ 3 GB) loaded between previews for a few minutes.
final class RewriterCache: @unchecked Sendable {
    private let lock = NSLock()
    private var rewriter: PromptRewriter?
    private var folder: URL?
    private var lastUse = Date()
    private var timer: Task<Void, Never>?
    let idleSeconds: Double

    init(idleSeconds: Double) { self.idleSeconds = idleSeconds }

    func rewrite(folder: URL, prompt: String, duration: Double) async throws -> String {
        var r = lock.withLock { () -> PromptRewriter? in
            lastUse = Date()
            return self.folder == folder ? rewriter : nil
        }
        if r == nil {
            unload()
            let loaded = try await PromptRewriter.load(folder: folder)
            lock.withLock {
                rewriter = loaded
                self.folder = folder
                lastUse = Date()
            }
            startTimer()
            r = loaded
        }
        let text = try await r!.rewrite(prompt, duration: duration)
        lock.withLock { lastUse = Date() }
        return text
    }

    func startTimer() {
        let interval = max(1, idleSeconds / 4)
        let t = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(interval))
                guard let self else { return }
                if self.expired() { self.unload(); return }
            }
        }
        lock.withLock {
            timer?.cancel()
            timer = t
        }
    }

    func expired() -> Bool { lock.withLock { Date().timeIntervalSince(lastUse) > idleSeconds } }

    func unload() {
        lock.withLock {
            timer?.cancel()
            timer = nil
            rewriter = nil
            folder = nil
        }
        Memory.clearCache()
    }

    var loaded: Bool { lock.withLock { rewriter != nil } }
}

public final class RealBackend: GenerationBackend, @unchecked Sendable {
    let rewriters: RewriterCache

    public init(rewriterIdleSeconds: Double = 300) {
        rewriters = RewriterCache(idleSeconds: rewriterIdleSeconds)
    }

    public func generate(
        _ request: GenerationRequest, store: ModelStore, control: GenerationControl,
        emit: @escaping @Sendable (GenerationEvent) -> Void
    ) async throws -> [ClipResult] {
        rewriters.unload()
        let generator = Generator(components: .store(store), hardware: .current)
        generator.previewProjection = store.previewProjection()
        if generator.previewProjection == nil {
            generator.onPreviewProjectionFitted = { projection in try? store.savePreviewProjection(projection) }
        }
        defer { Memory.clearCache() }
        return try await generator.run(request, control: control, emit: emit)
    }

    public func convert(
        _ component: ModelComponent, bits: Int, store: ModelStore, progress: @escaping @Sendable (String, Double?) -> Void
    ) async throws {
        rewriters.unload()
        progress("Converting \(component.rawValue)…", nil)
        try store.convert(component, bits: bits) { line in progress(line, nil) }
        Memory.clearCache()
        progress("Done", 1)
    }

    public func rewrite(_ request: RewriteRequest) async throws -> RewriteResult {
        let store = ModelStore(root: request.storeRoot)
        guard let folder = store.rewriterFolder(request.rewriter) else {
            throw ServiceError("The prompt rewriter is not downloaded (Settings › Models).")
        }
        let start = Date()
        let text = try await rewriters.rewrite(folder: folder, prompt: request.prompt, duration: request.duration)
        return RewriteResult(modelPrompt: text, seconds: Date().timeIntervalSince(start))
    }

    public func unload() async { rewriters.unload() }
    public var rewriterLoaded: Bool { get async { rewriters.loaded } }
    public func memory() -> MemorySnapshot { .current }
}

// MARK: Demo

/// Same events as the real pipeline, in seconds, without weights: synthetic previews and a synthetic MP4
/// (moving gradient, stereo tones). Honours pause, resume and cancel.
public final class DemoBackend: GenerationBackend, @unchecked Sendable {
    /// Multiplies every simulated delay (tests use small values).
    public let timeScale: Double
    let lock = NSLock()
    var stage: Stage?

    public init(timeScale: Double = 1) { self.timeScale = timeScale }

    func sleep(_ seconds: Double) async throws {
        try await Task.sleep(for: .milliseconds(Int(seconds * timeScale * 1000)))
    }

    public func memory() -> MemorySnapshot {
        let s = lock.withLock { stage }
        let active: Double = switch s {
        case .transformer: 24.6
        case .textEncoder: 8.2
        case .videoVAE: 6.9
        case .audioVAE: 3.4
        case .rewrite: 3.0
        case nil: 0.2
        }
        return MemorySnapshot(activeGB: active, cacheGB: 0.4, peakGB: active + 0.3, limitGB: 36)
    }

    func set(_ s: Stage?) { lock.withLock { stage = s } }

    public func generate(
        _ request: GenerationRequest, store: ModelStore, control: GenerationControl,
        emit: @escaping @Sendable (GenerationEvent) -> Void
    ) async throws -> [ClipResult] {
        try request.validate()
        let r = request
        emit(.estimate(Estimator.estimate(r)))
        var records: [StageRecord] = []
        func stage(_ s: Stage, seconds: Double, items: Int = 1, _ body: ((Int) async throws -> Void)? = nil) async throws {
            try Task.checkCancellation()
            set(s)
            emit(.stageStarted(s))
            let start = Date()
            for i in 0 ..< items {
                try await sleep(seconds / Double(items))
                try await body?(i)
                emit(.progress(s, done: i + 1, total: items))
            }
            let record = StageRecord(name: s.rawValue, seconds: (Date().timeIntervalSince(start) * 10).rounded() / 10, peakGB: memory().peakGB)
            records.append(record)
            emit(.stageFinished(s, record))
        }
        defer { set(nil) }

        var startStep = 0
        var modelPrompt = r.prompts[0]
        if let dir = r.resumeFrom {
            let manifest = try Checkpoint.validated(dir, for: r)
            startStep = manifest.step
            modelPrompt = manifest.modelPrompts.first ?? modelPrompt
            emit(.resumed(step: startStep))
        } else if r.promptMode == .rewrite {
            try await stage(.rewrite, seconds: 1.0)
            modelPrompt = DemoBackend.demoRewrite(r.prompts[0])
        } else {
            modelPrompt = AVPrompt.format(r.prompts[0])
        }
        if startStep < r.numSteps {
            try await stage(.textEncoder, seconds: 0.5)
            set(.transformer)
            emit(.stageStarted(.transformer))
            let start = Date()
            emit(.progress(.transformer, done: startStep, total: r.numSteps))
            let fingerprint = Checkpoint.fingerprint(r)
            for step in (startStep + 1) ... r.numSteps {
                try Task.checkCancellation()
                try await sleep(0.6)
                if r.latentPreview ?? false {
                    emit(.preview(DemoBackend.preview(r, step: step)))
                }
                if let dir = r.checkpointDirectory {
                    let manifest = CheckpointManifest(
                        step: step, total: r.numSteps, phase: step >= r.numSteps ? .denoised : .denoising, prompts: r.prompts,
                        modelPrompts: [modelPrompt], seed: r.seed, fingerprint: fingerprint)
                    try Checkpoint.save(video: MLXArray([Float(step)]), audio: MLXArray([Float(0)]), manifest: manifest, to: dir)
                    let info = Checkpoint.info(manifest, directory: dir)
                    emit(.checkpoint(info))
                    if step < r.numSteps && control.pauseRequested {
                        emit(.paused(info))
                        throw GenerationPaused(checkpoint: info)
                    }
                }
                emit(.progress(.transformer, done: step, total: r.numSteps))
            }
            let record = StageRecord(name: Stage.transformer.rawValue, seconds: (Date().timeIntervalSince(start) * 10).rounded() / 10, peakGB: 24.9)
            records.append(record)
            emit(.stageFinished(.transformer, record))
        }
        if !r.noAudio { try await stage(.audioVAE, seconds: 0.3) }

        try FileManager.default.createDirectory(at: r.outputDirectory, withIntermediateDirectories: true)
        let stem = r.fileStem ?? String(format: "%04d_seed%llu", 0, r.seed)
        let base = r.outputDirectory.appendingPathComponent(stem)
        let mp4 = base.appendingPathExtension("mp4")
        let frames = r.duration * r.fps
        let chunks = 4
        let waveform = r.noAudio ? nil : DemoBackend.tones(seconds: r.duration, seed: r.seed)
        let writer = try MP4Writer(url: mp4, width: r.width, height: r.height, fps: r.fps, codec: r.codec, waveform: waveform)
        do {
            try await stage(.videoVAE, seconds: 1.2, items: chunks) { chunk in
                let lo = chunk * frames / chunks, hi = (chunk + 1) * frames / chunks
                if hi > lo { try writer.append(frames: DemoBackend.frames(r, range: lo ..< hi)) }
            }
            try await writer.finish()
        } catch {
            writer.cancel()
            throw error
        }
        let txt = base.appendingPathExtension("txt")
        try (modelPrompt + "\n").write(to: txt, atomically: true, encoding: .utf8)
        let result = ClipResult(
            index: 0, video: mp4, promptFile: txt, sidecar: base.appendingPathExtension("json"), latents: nil,
            prompt: r.prompts[0], modelPrompt: modelPrompt, numTokens: modelPrompt.count / 4)
        let sidecar = Sidecar(
            prompt: r.prompts[0], modelPrompt: modelPrompt, textTokens: result.numTokens, request: r,
            model: "SANA-Video 2.5 \(r.variant.rawValue), \(r.bits)-bit (demo backend: synthetic output)", h3Free: r.noAudio,
            stages: records, totalSeconds: (records.reduce(0) { $0 + $1.seconds } * 10).rounded() / 10,
            versions: ["SanaVideoMLX": SanaVideoMLX.version, "backend": "demo"], device: .current)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(sidecar).write(to: result.sidecar)
        emit(.clipSaved(result))
        emit(.finished([result]))
        return [result]
    }

    public func convert(
        _ component: ModelComponent, bits: Int, store: ModelStore, progress: @escaping @Sendable (String, Double?) -> Void
    ) async throws {
        for i in 1 ... 5 {
            try await sleep(0.3)
            progress("Converting \(component.rawValue) (demo) \(i)/5", Double(i) / 5)
        }
    }

    public func rewrite(_ request: RewriteRequest) async throws -> RewriteResult {
        try await sleep(0.8)
        return RewriteResult(modelPrompt: DemoBackend.demoRewrite(request.prompt), seconds: 0.8 * timeScale)
    }

    public func unload() async {}
    public var rewriterLoaded: Bool { get async { false } }

    static func demoRewrite(_ prompt: String) -> String {
        if AVPrompt.parse(prompt) != nil { return AVPrompt.format(prompt) }
        return AVPrompt.format(fields: [
            AVPrompt.fields[0]: "[Shot 1] Live-action, cinematic, a medium shot. \(prompt.trimmingCharacters(in: .whitespacesAndNewlines)) The camera slowly pushes in.",
            AVPrompt.fields[1]: "Soft room tone with distant traffic and light wind.",
            AVPrompt.fields[2]: "N/A",
        ])
    }

    /// A moving colour field at latent resolution.
    static func preview(_ r: GenerationRequest, step: Int) -> LatentPreview {
        let w = r.width / 32, h = r.height / 32, t = r.latentFrames
        var bytes = [UInt8](repeating: 0, count: w * h * t * 3)
        let clarity = Double(step) / Double(max(1, r.numSteps))
        for f in 0 ..< t {
            for y in 0 ..< h {
                for x in 0 ..< w {
                    let i = ((f * h + y) * w + x) * 3
                    let u = Double(x) / Double(max(1, w - 1)), v = Double(y) / Double(max(1, h - 1))
                    let noise = Double((x * 73 + y * 151 + f * 31 + step * 17) % 97) / 97
                    let mix = { (a: Double) in UInt8(max(0, min(255, (a * clarity + noise * (1 - clarity)) * 255))) }
                    bytes[i] = mix(0.3 + 0.6 * u)
                    bytes[i + 1] = mix(0.2 + 0.5 * v + 0.2 * sin(Double(f) / 3))
                    bytes[i + 2] = mix(0.6 - 0.4 * u * v)
                }
            }
        }
        return LatentPreview(step: step, total: r.numSteps, width: w, height: h, frames: t, rgb: Data(bytes), method: "demo")
    }

    /// Frames `range` (F, H, W, 3) in [-1, 1]: a gradient with a moving bright disc.
    static func frames(_ r: GenerationRequest, range: Range<Int>) -> MLXArray {
        let h = r.height, w = r.width
        let ys = MLXArray(0 ..< h).asType(.float32).reshaped(1, h, 1) / Float(h)
        let xs = MLXArray(0 ..< w).asType(.float32).reshaped(1, 1, w) / Float(w)
        let t = MLXArray(range.map { Float($0) / Float(max(1, r.duration * r.fps)) }).reshaped(-1, 1, 1)
        let cx = 0.2 + 0.6 * t, cy = 0.5 + 0.2 * sin(t * 6.28)
        let d = sqrt((xs - cx) * (xs - cx) * Float(w * w) / Float(h * h) + (ys - cy) * (ys - cy))
        let disc = clip(1 - d * 6, min: 0, max: 1)
        let red = 0.2 + 0.5 * xs + disc + 0 * t
        let green = 0.15 + 0.4 * ys + 0.8 * disc + 0 * t
        let blue = 0.45 - 0.2 * xs + 0.3 * disc + 0 * t
        let rgb = stacked([red, green, blue], axis: -1)
        let out = clip(rgb, min: 0, max: 1) * 2 - 1
        eval(out)
        return out
    }

    /// Stereo tones (2, S) at 32 kHz.
    static func tones(seconds: Int, seed: UInt64) -> MLXArray {
        let n = seconds * 32000
        let t = MLXArray(0 ..< n).asType(.float32) / 32000
        let base = Float(220 + Int(seed % 5) * 55)
        let left = 0.2 * sin(2 * Float.pi * base * t) * (0.6 + 0.4 * sin(2 * Float.pi * 0.5 * t))
        let right = 0.2 * sin(2 * Float.pi * base * 1.5 * t) * (0.6 + 0.4 * cos(2 * Float.pi * 0.5 * t))
        return stacked([left, right], axis: 0)
    }
}
