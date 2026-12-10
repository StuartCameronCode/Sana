import Foundation
import MLX
import SanaPipeline
import Testing

/// Pause / resume / checkpoints / previews / file names (Phase 4 app support).
@Suite(.serialized) struct Phase4PipelineTests {
    final class Events: @unchecked Sendable {
        let lock = NSLock()
        var list: [GenerationEvent] = []
        func add(_ e: GenerationEvent) { lock.withLock { list.append(e) } }
    }

    func requestWithCheckpoints(_ dir: URL, variant: ModelVariant = .fewstep) -> GenerationRequest {
        var r = tinyRequest(dir, variant: variant)
        r.saveLatents = true
        r.checkpointDirectory = dir.appendingPathComponent("ckpt")
        r.latentPreview = true
        return r
    }

    @Test(arguments: [ModelVariant.fewstep, .base]) func pauseThenResumeMatchesUninterrupted(variant: ModelVariant) async throws {
        let dir = tempDir()
        // Uninterrupted reference.
        var ref = tinyRequest(dir.appendingPathComponent("ref"), variant: variant)
        ref.saveLatents = true
        let refClips = try await Generator(components: tinyComponents(), textCache: nil).run(ref) { _ in }
        let refLatents = try SafetensorsIO.load(refClips[0].latents!)

        // Pause after step 2.
        let r = requestWithCheckpoints(dir, variant: variant)
        let control = GenerationControl()
        let events = Events()
        let g = Generator(components: tinyComponents(), textCache: nil)
        await #expect(throws: GenerationPaused.self) {
            _ = try await g.run(r, control: control) { e in
                events.add(e)
                if case .checkpoint(let info) = e, info.step == 2 { control.requestPause() }
            }
        }
        let paused = events.list.compactMap { if case .paused(let i) = $0 { return i } else { return nil } }
        #expect(paused.map(\.step) == [2])
        #expect(paused.first?.phase == .denoising)
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("0000_seed42.mp4").path))
        let previews = events.list.compactMap { if case .preview(let p) = $0 { return p } else { return nil } }
        #expect(previews.map(\.step) == [1, 2])
        #expect(previews.first.map { $0.rgb.count == $0.frames * $0.width * $0.height * 3 } == true)
        #expect(previews.first?.method == "pca")

        // Resume.
        var resumed = r
        resumed.resumeFrom = r.checkpointDirectory
        let counter = Counter()
        let events2 = Events()
        let clips = try await Generator(components: tinyComponents(counter), textCache: nil).run(resumed) { events2.add($0) }
        #expect(events2.list.contains(.resumed(step: 2)))
        let steps = events2.list.compactMap { if case .progress(.transformer, let d, _) = $0 { return d } else { return nil } }
        #expect(steps.first == 2)
        #expect(steps.last == r.numSteps)
        let latents = try SafetensorsIO.load(clips[0].latents!)
        #expect(arrayEqual(latents["video"]!, refLatents["video"]!).item(Bool.self))
        #expect(arrayEqual(latents["audio"]!, refLatents["audio"]!).item(Bool.self))
        #expect(FileManager.default.fileExists(atPath: clips[0].video.path))
        let manifest = try Checkpoint.loadManifest(from: r.checkpointDirectory!)
        #expect(manifest.phase == .denoised)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func resumeFromDenoisedSkipsTransformerAndText() async throws {
        let dir = tempDir()
        let r = requestWithCheckpoints(dir)
        let first = try await Generator(components: tinyComponents(), textCache: nil).run(r) { _ in }
        let ref = try SafetensorsIO.load(first[0].latents!)
        var resumed = r
        resumed.resumeFrom = r.checkpointDirectory
        resumed.fileStem = "again"
        let counter = Counter()
        let clips = try await Generator(components: tinyComponents(counter), textCache: nil).run(resumed) { _ in }
        #expect(counter.transformer == 0)
        #expect(counter.text == 0)
        #expect(counter.video == 1)
        #expect(clips[0].video.lastPathComponent == "again.mp4")
        #expect(arrayEqual(try SafetensorsIO.load(clips[0].latents!)["video"]!, ref["video"]!).item(Bool.self))
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func resumeRejectsDifferentSettings() async throws {
        let dir = tempDir()
        let r = requestWithCheckpoints(dir)
        _ = try await Generator(components: tinyComponents(), textCache: nil).run(r) { _ in }
        var other = r
        other.resumeFrom = r.checkpointDirectory
        other.seed = 43
        await #expect(throws: SanaError.self) { _ = try await Generator(components: tinyComponents(), textCache: nil).run(other) { _ in } }
        other.seed = r.seed
        other.prompts = ["a blue fox"]
        await #expect(throws: SanaError.self) { _ = try await Generator(components: tinyComponents(), textCache: nil).run(other) { _ in } }
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func fileStemAndValidation() async throws {
        let dir = tempDir()
        var r = tinyRequest(dir, prompts: ["a", "b"])
        r.fileStem = "0007_seed42"
        let clips = try await Generator(components: tinyComponents(), textCache: nil).run(r) { _ in }
        #expect(clips.map(\.video.lastPathComponent) == ["0007_seed42_0.mp4", "0007_seed42_1.mp4"])
        r.checkpointDirectory = dir
        #expect(throws: SanaError.self) { try r.validate() }  // checkpoints need one prompt
        var s = tinyRequest(dir)
        s.fileStem = "a/b"
        #expect(throws: SanaError.self) { try s.validate() }
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func pauseNeedsCheckpointDirectory() async throws {
        let r = tinyRequest(tempDir())
        await #expect(throws: SanaError.self) {
            _ = try await Generator(components: tinyComponents(), textCache: nil).run(r, control: GenerationControl()) { _ in }
        }
    }

    @Test func oldRequestJSONStillDecodes() throws {
        let r = tinyRequest(tempDir())
        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(r)) as! [String: Any]
        for key in ["fileStem", "checkpointDirectory", "resumeFrom", "latentPreview"] { json.removeValue(forKey: key) }
        let decoded = try JSONDecoder().decode(GenerationRequest.self, from: JSONSerialization.data(withJSONObject: json))
        #expect(decoded == r)
    }

    @Test func eventsRoundTripThroughJSON() throws {
        let info = CheckpointInfo(directory: URL(fileURLWithPath: "/tmp/x"), step: 2, total: 4, phase: .denoising)
        let events: [GenerationEvent] = [
            .preview(LatentPreview(step: 1, total: 4, width: 2, height: 1, frames: 1, rgb: Data([1, 2, 3, 4, 5, 6]), method: "pca")),
            .checkpoint(info), .paused(info), .resumed(step: 2),
            .memory(MemorySnapshot(activeGB: 1, cacheGB: 2, peakGB: 3, limitGB: 4)),
        ]
        for e in events {
            #expect(try JSONDecoder().decode(GenerationEvent.self, from: JSONEncoder().encode(e)) == e)
        }
    }

    @Test func projectorFitRecoversLinearMap() {
        let c = 8, t = 3, h = 4, w = 5
        let latents = MLXRandom.normal([1, c, t, h, w], key: MLXRandom.key(1))
        let m = MLXRandom.normal([3, c], key: MLXRandom.key(2)) * 0.1
        let b = MLXArray([0.5, 0.4, 0.6] as [Float]).reshaped(3, 1)
        let x = latents[0].reshaped(c, t * h * w)
        let y = (matmul(m, x) + b).transposed(1, 0).reshaped(t, h, w, 3)
        let p = LatentPreviewProjector.fit(latents: latents, targets: y, ridge: 1e-7)
        let err = maxAbs(MLXArray(p.matrix).reshaped(3, c) - m)
        #expect(err < 1e-3)
        #expect(abs(p.bias[1] - 0.4) < 1e-3)
        let preview = LatentPreviewProjector.preview(latents, step: 1, total: 1, projection: p)
        #expect(preview.method == "fitted")
        #expect(preview.rgb.count == t * h * w * 3)
        let pca = LatentPreviewProjector.preview(latents, step: 1, total: 1)
        #expect(pca.method == "pca")
        #expect(pca.rgb.contains(255) && pca.rgb.contains(0))
    }

    @Test func principalComponentsAreOrthonormal() {
        let x = MLXRandom.normal([6, 200], key: MLXRandom.key(5)) * MLXArray([5, 1, 3, 0.5, 0.2, 2] as [Float]).reshaped(6, 1)
        let pc = LatentPreviewProjector.principalComponents(x, count: 3)
        let gram = matmul(pc, pc.transposed(1, 0))
        #expect(maxAbs(gram - MLXArray.eye(3)) < 1e-3)
        // The first component is the high-variance channel.
        #expect(abs(pc[0, 0].item(Float.self)) > 0.9)
    }

    @Test func projectionIsFittedFromFirstClip() async throws {
        let dir = tempDir()
        let g = Generator(components: tinyComponents(), textCache: nil)
        let box = Events()
        nonisolated(unsafe) var fitted: PreviewProjection?
        g.onPreviewProjectionFitted = { fitted = $0; box.add(.resumed(step: 0)) }
        _ = try await g.run(tinyRequest(dir)) { _ in }
        #expect(fitted?.channels == 8)
        #expect(fitted?.matrix.count == 24)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test func readinessAndLicences() throws {
        let root = tempDir()
        let store = ModelStore(root: root, hfCache: root.appendingPathComponent("hf"))
        var r = tinyRequest(root)
        r.promptMode = .rewrite
        let issues = store.readiness(for: r)
        #expect(issues.contains(.missing(.rewriter)))
        #expect(issues.contains(.missing(.textEncoder)))
        #expect(issues.contains(.missing(.ditFewstep)))
        #expect(issues.contains(.licence(.minimaxH3)))
        #expect(issues.contains(.licence(.ltx2Community)))
        try store.accept(.minimaxH3, user: "t")
        #expect(store.acceptedRecord(.minimaxH3)?.user == "t")
        #expect(!store.readiness(for: r).contains(.licence(.minimaxH3)))
        try store.revoke(.minimaxH3)
        #expect(store.acceptedRecord(.minimaxH3) == nil)
        // A converted directory makes the DiT ready.
        let dit = store.ditDirectory(.fewstep, bits: 8)
        try FileManager.default.createDirectory(at: dit, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: dit.appendingPathComponent("config.json"))
        #expect(store.ditReady(.fewstep, bits: 8))
        #expect(!store.readiness(for: r).contains(.missing(.ditFewstep)))
        try? FileManager.default.removeItem(at: root)
    }

    @Test func licenceTextIsCached() async throws {
        let root = tempDir()
        let store = ModelStore(root: root, hfCache: root.appendingPathComponent("hf"))
        try FileManager.default.createDirectory(at: store.licenceTextDirectory, withIntermediateDirectories: true)
        try "LTX text".write(to: store.licenceTextDirectory.appendingPathComponent("ltx-2-community.txt"), atomically: true, encoding: .utf8)
        #expect(try await store.fetchLicenceText(.ltx2Community) == "LTX text")
        await #expect(throws: SanaError.self) { _ = try await store.fetchLicenceText(.apache2) }
        try? FileManager.default.removeItem(at: root)
    }

    @Test func tokenCounterMatchesExtractorArithmetic() throws {
        struct CharTokenizer: TextTokenizer, Sendable {
            func encode(_ text: String) throws -> [Int] { text.unicodeScalars.map { Int($0.value) } }
        }
        let counter = try PromptTokenCounter(tokenizer: CharTokenizer())
        #expect(try counter.count("hello") == TextFeatureExtractor.applyTemplate("hello").unicodeScalars.count - TextFeatureExtractor.templatePrefix.unicodeScalars.count)
        #expect(try counter.count("") >= 0)
    }
}
