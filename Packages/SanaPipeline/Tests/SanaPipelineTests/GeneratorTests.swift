import Foundation
import MLX
import SanaPipeline
import Testing

@Suite(.serialized) struct GeneratorTinyTests {
    func collect(_ g: Generator, _ r: GenerationRequest) async throws -> [GenerationEvent] {
        var events: [GenerationEvent] = []
        for try await e in g.generate(r) { events.append(e) }
        return events
    }

    @Test func fewstepEndToEnd() async throws {
        let dir = tempDir()
        let counter = Counter()
        let g = Generator(components: tinyComponents(counter), textCache: nil)
        var r = tinyRequest(dir)
        r.saveLatents = true
        let events = try await collect(g, r)
        guard case .finished(let clips) = events.last else { Issue.record("no finished event"); return }
        #expect(clips.count == 1)
        let started = events.compactMap { if case .stageStarted(let s) = $0 { return s } else { return nil } }
        #expect(started == [.textEncoder, .transformer, .audioVAE, .videoVAE])
        let steps: [[Int]] = events.compactMap { if case .progress(.transformer, let d, let t) = $0 { return [d, t] } else { return nil } }
        #expect(steps.last == [4, 4] as [Int])
        #expect([counter.text, counter.transformer, counter.audio, counter.video] == [1, 1, 1, 1] as [Int])

        let clip = clips[0]
        #expect(clip.video.lastPathComponent == "0000_seed42.mp4")
        let info = try await inspect(clip.video)
        #expect(info.frames == 8)  // duration·fps; the decoder's extra frame is dropped
        #expect(info.size == CGSize(width: 128, height: 64))
        #expect(info.audioChannels == 2)
        #expect(info.sampleRate == 32000)
        #expect(try String(contentsOf: clip.promptFile, encoding: .utf8) == clip.modelPrompt + "\n")
        #expect(clip.modelPrompt.hasPrefix(AVPrompt.fields[0]))

        let sidecar = try JSONSerialization.jsonObject(with: Data(contentsOf: clip.sidecar)) as! [String: Any]
        #expect(sidecar["prompt"] as? String == "a red fox")
        #expect(sidecar["h3_free"] as? Bool == false)
        #expect((sidecar["stages"] as? [[String: Any]])?.map { $0["name"] as! String } == ["text_encoder", "transformer", "audio_vae", "video_vae"])
        #expect((sidecar["note"] as? String)?.contains("AI-generated") == true)

        let latents = try SafetensorsIO.load(clip.latents!)
        #expect(latents["video"]!.shape == [1, 8, 2, 2, 4] as [Int])
        #expect(latents["audio"]!.shape == [1, 40, 8] as [Int])
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func fewstepMatchesSamplerDirectly() async throws {
        // The pipeline's latents equal a direct sampler call with the same inputs and seed.
        let dir = tempDir()
        let g = Generator(components: tinyComponents(), textCache: nil)
        var r = tinyRequest(dir)
        r.saveLatents = true
        let clips = try await g.run(r) { _ in }
        let saved = try SafetensorsIO.load(clips[0].latents!)
        let model = try Tiny.dit(fewstep: true)
        let (text, mask) = try StubText(maxLength: 16).encode(clips[0].modelPrompt)
        let (v0, a0) = initialNoise(videoShape: [1, 8, 2, 2, 4], audioShape: [1, 40, 8], seed: 42)
        let (v, a) = try sampleAVFewStep(
            model: model, video: v0, audio: a0, text: text, textMask: mask, fps: 8, cfg: FewStepSamplerConfig(steps: 4), seed: 42,
            options: .init(evalEachLayer: true))
        #expect(maxAbs(saved["video"]! - v) == 0)
        #expect(maxAbs(saved["audio"]! - a) == 0)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func baseNoAudioIsVideoOnlyAndEncodesNullPrompt() async throws {
        let dir = tempDir()
        let counter = Counter()
        let g = Generator(components: tinyComponents(counter), textCache: nil)
        var r = tinyRequest(dir, variant: .base)
        r.noAudio = true
        let clips = try await g.run(r) { _ in }
        #expect(counter.audio == 0)  // the MiniMax audio VAE is never loaded
        #expect(counter.stub?.calls.last == "")
        let info = try await inspect(clips[0].video)
        #expect(info.audioChannels == nil)
        #expect(info.frames == 8)
        let sidecar = try JSONSerialization.jsonObject(with: Data(contentsOf: clips[0].sidecar)) as! [String: Any]
        #expect(sidecar["h3_free"] as? Bool == true)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func rewriteStageAndMultiplePrompts() async throws {
        let dir = tempDir()
        let counter = Counter()
        let g = Generator(components: tinyComponents(counter), textCache: nil)
        var r = tinyRequest(dir, prompts: ["a", "b"])
        r.promptMode = .rewrite
        let clips = try await g.run(r) { _ in }
        #expect(counter.rewriter == 1)
        #expect(counter.transformer == 1)  // one load for both clips
        #expect(clips.map(\.video.lastPathComponent) == ["0000_seed42.mp4", "0001_seed42.mp4"])
        #expect(clips[1].modelPrompt.contains("Rewritten: b"))
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func invalidRequestsThrowBeforeLoading() async throws {
        let counter = Counter()
        let g = Generator(components: tinyComponents(counter), textCache: nil)
        var r = tinyRequest(tempDir())
        r.noAudio = true  // H3-free needs the base model
        await #expect(throws: SanaError.self) { _ = try await g.run(r) { _ in } }
        r = tinyRequest(tempDir())
        r.steps = 5
        await #expect(throws: SanaError.self) { _ = try await g.run(r) { _ in } }
        #expect(counter.text == 0 && counter.transformer == 0)
    }
}

func maxAbs(_ x: MLXArray) -> Float { abs(x).max().item(Float.self) }

@Suite(.serialized) struct CancellationTests {
    @Test func cancellingStopsAndRemovesPartialFiles() async throws {
        let dir = tempDir()
        let g = Generator(components: tinyComponents(), textCache: nil)
        let r = tinyRequest(dir)
        let task = Task {
            var seen: [GenerationEvent] = []
            for try await e in g.generate(r) {
                seen.append(e)
                if case .stageStarted(.videoVAE) = e { withUnsafeCurrentTask { $0?.cancel() } }
            }
            return seen
        }
        let result = await task.result
        switch result {
        case .success(let events):
            // Cancelling the consumer ends the stream; nothing after video_vae started may be finished.
            #expect(!events.contains { if case .finished = $0 { return true } else { return false } })
        case .failure(let error):
            #expect(error is CancellationError)
        }
        try await Task.sleep(for: .milliseconds(500))
        let mp4s = (try FileManager.default.contentsOfDirectory(atPath: dir.path)).filter { $0.hasSuffix(".mp4") }
        #expect(mp4s.isEmpty)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func cancelDuringDenoisingThrowsCancellation() async throws {
        let dir = tempDir()
        let g = Generator(components: tinyComponents(), textCache: nil)
        let r = tinyRequest(dir)
        let task = Task { try await g.run(r) { e in if case .progress(.transformer, 1, _) = e { withUnsafeCurrentTask { $0?.cancel() } } } }
        let result = await task.result
        guard case .failure(let error) = result else { Issue.record("expected cancellation"); return }
        #expect(error is CancellationError)
        #expect((try FileManager.default.contentsOfDirectory(atPath: dir.path)).isEmpty)
        try? FileManager.default.removeItem(at: dir)
    }
}

@Suite(.serialized) struct TextFeatureCacheTests {
    @Test func roundTripAndKeying() throws {
        let cache = TextFeatureCache(root: tempDir())
        let f = MLXRandom.normal([1, 4, 6]).asType(.bfloat16)
        let m = MLXArray([true, true, false, false]).reshaped(1, 4)
        #expect(cache.get(encoderID: "e", maxLength: 4, prompt: "p") == nil)
        try cache.put(encoderID: "e", maxLength: 4, prompt: "p", features: f, mask: m)
        let (f2, m2) = try #require(cache.get(encoderID: "e", maxLength: 4, prompt: "p"))
        #expect(f2.dtype == .bfloat16 && maxAbs(f2.asType(.float32) - f.asType(.float32)) == 0)
        #expect(m2.dtype == .bool && m2.asArray(Bool.self) == [true, true, false, false])
        #expect(cache.get(encoderID: "e", maxLength: 8, prompt: "p") == nil)
        #expect(cache.get(encoderID: "f", maxLength: 4, prompt: "p") == nil)
        #expect(cache.url(encoderID: "e", maxLength: 4, prompt: "p").lastPathComponent.count == 32 + 12)
        try? FileManager.default.removeItem(at: cache.root)
    }

    @Test func generatorUsesCacheOnSecondRun() async throws {
        let cache = TextFeatureCache(root: tempDir())
        let counter = Counter()
        let g = Generator(components: tinyComponents(counter), textCache: cache)
        let r = tinyRequest(tempDir())
        let first = EventBox()
        _ = try await g.run(r) { first.add($0) }
        let second = EventBox()
        _ = try await g.run(r) { second.add($0) }
        #expect(counter.text == 1)  // the second run never loads the text encoder
        #expect(!first.events.contains(.cacheHit(.textEncoder)))
        #expect(second.events.contains(.cacheHit(.textEncoder)))
        try? FileManager.default.removeItem(at: cache.root)
    }
}

final class EventBox: @unchecked Sendable {
    let lock = NSLock()
    private var list: [GenerationEvent] = []
    func add(_ e: GenerationEvent) { lock.withLock { list.append(e) } }
    var events: [GenerationEvent] { lock.withLock { list } }
}
