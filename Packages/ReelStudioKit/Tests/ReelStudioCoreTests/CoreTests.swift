import AVFoundation
import Foundation
import GenerationServer
import GenerationXPC
@testable import ReelStudioCore
import SanaPipeline
import Testing

func tempDir(_ name: String = #function) -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("ReelStudioTests-\(UUID().uuidString.prefix(8))")
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

func mac(_ gb: Int) -> HardwareInfo {
    HardwareInfo(chip: "Apple M4 Pro", memoryBytes: UInt64(gb) << 30)
}

@Suite struct SettingsTests {
    @Test func requestFromSettings() {
        var s = GenerationSettings()
        s.mode = .fast4
        s.length = 10
        s.frame = .portrait
        s.seed = 7
        let tier = TierPreset.preset(.gb48)
        var r = s.request(prompt: "p", promptMode: .rewrite, tier: tier, outputDirectory: URL(fileURLWithPath: "/tmp/out"), fileStem: "0001_seed7")
        #expect(r.variant == .fewstep && r.numSteps == 4 && r.bits == 8)
        #expect(r.width == 768 && r.height == 1344 && r.duration == 10 && r.seed == 7)
        #expect(r.fileStem == "0001_seed7" && !r.noAudio)
        s.audio = false
        r = s.request(prompt: "p", promptMode: .fast, tier: tier, outputDirectory: URL(fileURLWithPath: "/tmp"))
        #expect(r.variant == .base && r.numSteps == 30 && r.noAudio)
        var o = AdvancedOverrides()
        o.bits = 4
        o.vaeChunk = 2
        r = GenerationSettings().request(prompt: "p", promptMode: .fast, tier: tier, overrides: o, outputDirectory: URL(fileURLWithPath: "/tmp"))
        #expect(r.bits == 4)
        #expect(r.vae.chunking.chunk == 2)
        #expect(MemoryGuard(hardware: mac(48), tier: nil).applyingTierDefaults(r).vae.chunking.chunk == 2)
    }

    @Test func gateFor48GB() {
        let gate = CapabilityGate(hardware: mac(48))
        let s = GenerationSettings()
        #expect(gate.tier.id == .gb48)
        #expect(gate.mode(.fast8, s).note == "Recommended for this Mac")
        #expect(gate.mode(.quality30, s).enabled)
        #expect(gate.mode(.quality30, s).note?.hasPrefix("Slow on this Mac") == true)
        #expect(gate.length(10, s).enabled)
        #expect(!gate.length(15, s).enabled)
        #expect(gate.length(15, s).reason?.contains("GB of GPU memory") == true)
        var draft = s
        draft.frame = .draft
        #expect(gate.length(15, draft).enabled)
        draft.length = 15
        #expect(!gate.frame(.landscape, draft).enabled)
        #expect(gate.normalized(draft).length == 15)
        var full = draft
        full.frame = .landscape
        #expect(gate.normalized(full).length == 10)
        #expect(gate.audioOff(s).enabled)
        #expect(gate.blockingReason(s) == nil)
    }

    @Test func gateFor32GBAndMissingModels() {
        let gate = CapabilityGate(hardware: mac(32))
        var s = GenerationSettings()
        #expect(gate.tier.experimental)
        #expect(!gate.mode(.quality30, s).enabled)
        #expect(!gate.audioOff(s).enabled)
        #expect(gate.mode(.fast4, s).note == "Recommended for this Mac")
        #expect(!gate.length(10, s).enabled)
        s.mode = .quality30
        s.audio = false
        s.length = 15
        let n = gate.normalized(s)
        #expect(n.mode == .fast4 && n.audio && n.length == 5)

        let missing = CapabilityGate(hardware: mac(64)) { _ in [.missing(.ditBase), .licence(.minimaxH3)] }
        #expect(!missing.mode(.quality30, s).enabled)
        #expect(missing.blockingReason(GenerationSettings())?.contains("Settings › Models") == true)
        // Simulated tier from the advanced overrides.
        var o = AdvancedOverrides()
        o.simulatedTier = .gb32
        #expect(CapabilityGate(hardware: mac(96), overrides: o).tier.id == .gb32)
    }

    @Test func durationLabels() {
        #expect(CapabilityGate.duration(42) == "≈ 42 s")
        #expect(CapabilityGate.duration(600) == "≈ 10 min")
        #expect(CapabilityGate.duration(5400) == "≈ 1 h 30 min")
    }
}

@Suite struct EstimateTests {
    func request() -> GenerationRequest {
        var r = GenerationRequest(prompts: ["p"], outputDirectory: URL(fileURLWithPath: "/tmp"))
        r.variant = .fewstep
        r.steps = 8
        return r
    }

    @Test func calibrationUsesTheMedianRatio() {
        let e = Estimator.estimate(request())
        let t = e.stages.first { $0.stage == .transformer }!.seconds
        let history = [1.5, 2.0, 10.0].map { ratio in
            (estimate: e, records: [StageRecord(name: "transformer", seconds: t * ratio, peakGB: 20)])
        }
        let c = StageCalibration.fit(history: history)
        #expect(abs(c.factor(.transformer) - 2.0) < 1e-9)
        #expect(c.factor(.videoVAE) == 1)
        let clamped = StageCalibration.fit(history: [(e, [StageRecord(name: "transformer", seconds: t * 100, peakGB: 1)])])
        #expect(clamped.factor(.transformer) == 4)
        #expect(abs(c.totalSeconds(e) - (e.totalSeconds + t)) < 1e-6)
    }

    @Test func etaFollowsSteps() {
        let e = Estimator.estimate(request())
        var eta = ETAModel()
        let t0 = Date(timeIntervalSince1970: 1000)
        eta.handle(.estimate(e), at: t0)
        #expect(abs(eta.remaining(at: t0) - e.totalSeconds) < 1e-6)
        eta.handle(.stageStarted(.textEncoder), at: t0)
        eta.handle(.stageFinished(.textEncoder, StageRecord(name: "text_encoder", seconds: 3, peakGB: 8)), at: t0 + 3)
        eta.handle(.stageStarted(.transformer), at: t0 + 3)
        eta.handle(.progress(.transformer, done: 1, total: 8), at: t0 + 20)
        #expect(eta.secondsPerStep == nil)
        eta.handle(.progress(.transformer, done: 3, total: 8), at: t0 + 30)
        #expect(eta.secondsPerStep == 5)
        let rest = e.stages.filter { [.audioVAE, .videoVAE].contains($0.stage) }.reduce(0) { $0 + $1.seconds }
        #expect(abs(eta.remaining(at: t0 + 30) - (25 + rest)) < 1e-6)
        #expect(eta.fraction(at: t0 + 30) > 0 && eta.fraction(at: t0 + 30) < 1)
    }
}

@Suite @MainActor struct QueueTests {
    func generation(_ seed: UInt64 = 1) -> JobWork {
        var r = GenerationRequest(prompts: ["a lighthouse"], outputDirectory: URL(fileURLWithPath: "/tmp/out"))
        r.seed = seed
        return .generate(GenerationJob(request: r, source: .idea("a lighthouse"), settings: GenerationSettings()))
    }

    @Test func persistsAndRecovers() throws {
        let dir = tempDir()
        let url = dir.appendingPathComponent("queue.json")
        let q = JobQueue(url: url, jobsFolder: dir.appendingPathComponent("Jobs"))
        let a = q.enqueue(generation(1), title: "A")
        let b = q.enqueue(generation(2), title: "B")
        let c = q.enqueue(.convert(.ditFewstep, bits: 8), title: "C")
        q.move(c.id, before: a.id)
        #expect(q.jobs.map(\.title) == ["C", "A", "B"])
        q.update(a.id) { $0.state = .running }
        let reloaded = JobQueue(url: url, jobsFolder: q.jobsFolder)
        #expect(reloaded.jobs == q.jobs)
        reloaded.markInterruptedAtLaunch()
        if case .interrupted(let reason, _) = reloaded.job(a.id)!.state { #expect(reason.contains("quit")) } else { Issue.record("not interrupted") }
        // A corrupt file falls back to the backup.
        try Data("{".utf8).write(to: url)
        let fromBackup = JobQueue(url: url, jobsFolder: q.jobsFolder)
        #expect(fromBackup.jobs.count == 3)
        reloaded.remove(b.id)
        #expect(reloaded.jobs.count == 2)
        #expect(c.summary == "Convert few-step model to 8-bit")
    }

    @Test func resumeUsesTheCheckpoint() throws {
        let dir = tempDir()
        let q = JobQueue(url: dir.appendingPathComponent("queue.json"), jobsFolder: dir.appendingPathComponent("Jobs"))
        let a = q.enqueue(generation(), title: "A")
        let b = q.enqueue(generation(), title: "B")
        let cp = a.folder.appendingPathComponent("checkpoint")
        try FileManager.default.createDirectory(at: cp, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: cp.appendingPathComponent(Checkpoint.manifestName))
        try Data().write(to: cp.appendingPathComponent(Checkpoint.latentsName))
        let info = CheckpointInfo(directory: cp, step: 3, total: 8, phase: .denoising)
        q.update(a.id) { $0.state = .paused(info) }
        q.update(b.id) { $0.state = .running }
        q.resume(a.id)
        #expect(q.jobs.map(\.title) == ["B", "A"])
        #expect(q.job(a.id)!.state == .queued)
        #expect(q.job(a.id)!.generation!.request.resumeFrom == cp)
        q.update(a.id) { $0.state = .failed(message: "oom", checkpoint: info) }
        q.retryWithLowerMemory(a.id)
        let vae = q.job(a.id)!.generation!.request.vae
        #expect(vae.tiling != nil && vae.chunking.chunk == 2)
    }

    @Test func namingAndDrafts() throws {
        let dir = tempDir()
        #expect(ClipNaming.nextStem(in: dir, seed: 42) == "0000_seed42")
        for name in ["0000_seed1.mp4", "0007_seed3.json", "notes.txt"] {
            try Data().write(to: dir.appendingPathComponent(name))
        }
        #expect(ClipNaming.nextStem(in: dir, seed: 5) == "0008_seed5")
        var d = Drafts()
        d.idea = "fog"
        d.structured.shots[0].description = "a harbour"
        d.save(dir.appendingPathComponent("drafts.json"))
        #expect(Drafts.load(dir.appendingPathComponent("drafts.json")) == d)
        #expect(Drafts.load(dir.appendingPathComponent("missing.json")).idea == "")
    }
}

/// A helper that runs DemoBackend in process (no XPC) and can be told to "crash".
final class FakeClient: GenerationClientProtocol, @unchecked Sendable {
    let events: AsyncStream<ClientEvent>
    let continuation: AsyncStream<ClientEvent>.Continuation
    let backend = DemoBackend(timeScale: 0.01)
    let lock = NSLock()
    var jobs: [UUID: (Task<Void, Never>, GenerationControl)] = [:]
    var started: [JobSpec] = []
    var crashOnStep: Int?

    init() {
        (events, continuation) = AsyncStream.makeStream(of: ClientEvent.self)
    }

    func hello() async throws -> ServiceInfo {
        ServiceInfo(pid: 1, buildID: "test", versions: [:], hardware: mac(48), mlxOK: true)
    }

    func start(_ job: JobSpec) async throws {
        guard case .generate(let r) = job.kind else { throw ServiceError("only generation") }
        let control = GenerationControl()
        let seq = SeqCounter()
        // Crash once: the runner restarts the next job sooner than a test could clear the setting.
        let crash = lock.withLock { () -> Int? in defer { crashOnStep = nil }; return crashOnStep }
        let continuation = self.continuation
        let backend = self.backend
        let task = Task.detached {
            @Sendable func send(_ p: ServicePayload) { continuation.yield(.service(ServiceEvent(jobID: job.id, seq: seq.next(), payload: p))) }
            do {
                _ = try await backend.generate(r, store: ModelStore(root: job.storeRoot), control: control) { event in
                    if let crash, case .progress(.transformer, let done, _) = event, done == crash {
                        continuation.yield(.helperInterrupted)
                        withUnsafeCurrentTask { $0?.cancel() }
                        return
                    }
                    if Task.isCancelled { return }
                    if case .stageStarted = event { send(.generation(.memory(backend.memory()))) }
                    send(.generation(event))
                }
                if !Task.isCancelled { send(.done) }
            } catch let p as GenerationPaused {
                send(.paused(p.checkpoint))
            } catch is CancellationError {
                if crash == nil { send(.cancelled) }
            } catch {
                send(.failed("\(error)"))
            }
        }
        lock.withLock {
            started.append(job)
            jobs[job.id] = (task, control)
        }
    }

    func pause(_ jobID: UUID) async throws { lock.withLock { jobs[jobID]?.1 }?.requestPause() }
    func cancel(_ jobID: UUID) async throws { lock.withLock { jobs[jobID]?.0 }?.cancel() }
    func rewrite(_ request: RewriteRequest) async throws -> RewriteResult { try await backend.rewrite(request) }
    func status() async throws -> ServiceStatus { ServiceStatus(busyJobID: nil, rewriterLoaded: false) }
    func unloadIdleModels() async {}
    func crashForTesting(_ how: String) {}
    func restart() {}
}

final class SeqCounter: @unchecked Sendable {
    let lock = NSLock()
    var n = 0
    func next() -> Int { lock.withLock { n += 1; return n } }
}

@MainActor
func waitUntil(_ seconds: Double = 20, _ condition: () -> Bool) async -> Bool {
    let end = Date().addingTimeInterval(seconds)
    while Date() < end {
        if condition() { return true }
        try? await Task.sleep(for: .milliseconds(20))
    }
    return condition()
}

@Suite(.serialized) @MainActor struct RunnerTests {
    func setup() -> (JobQueue, QueueRunner, FakeClient, URL) {
        let dir = tempDir()
        let q = JobQueue(url: dir.appendingPathComponent("queue.json"), jobsFolder: dir.appendingPathComponent("Jobs"))
        let client = FakeClient()
        let runner = QueueRunner(queue: q, client: client) { QueueConfig(storeRoot: dir.appendingPathComponent("store"), backend: .demo, buildID: "test") }
        runner.restartDelay = .milliseconds(10)
        return (q, runner, client, dir)
    }

    func work(_ dir: URL, seed: UInt64, stem: String) -> JobWork {
        var s = GenerationSettings()
        s.frame = .draft
        s.mode = .fast8
        s.seed = seed
        let r = s.request(prompt: "harbour at dawn", promptMode: .fast, tier: .preset(.gb48), outputDirectory: dir.appendingPathComponent("clips"), fileStem: stem)
        return .generate(GenerationJob(request: r, source: .idea("harbour at dawn"), settings: s))
    }

    @Test func runsJobsInOrder() async throws {
        let (q, runner, client, dir) = setup()
        var saved: [String] = []
        runner.onClipSaved = { _, clip in saved.append(clip.video.lastPathComponent) }
        let a = q.enqueue(work(dir, seed: 1, stem: "0000_seed1"), title: "A")
        let b = q.enqueue(work(dir, seed: 2, stem: "0001_seed2"), title: "B")
        runner.start()
        #expect(await waitUntil { q.job(b.id)?.state.isFinished == true })
        #expect(saved == ["0000_seed1.mp4", "0001_seed2.mp4"])
        if case .done(let video) = q.job(a.id)!.state { #expect(video?.lastPathComponent == "0000_seed1.mp4") } else { Issue.record("A not done") }
        #expect(client.started.count == 2)
        // Each job got a checkpoint folder and asked for previews; finished jobs' folders are removed.
        if case .generate(let r) = client.started[0].kind {
            #expect(r.checkpointDirectory?.path.contains(a.id.uuidString) == true)
            #expect(r.latentPreview == true)
        }
        #expect(!FileManager.default.fileExists(atPath: q.job(a.id)!.folder.path))
        #expect(runner.running == nil)
    }

    @Test func pauseAndResume() async throws {
        let (q, runner, client, dir) = setup()
        let a = q.enqueue(work(dir, seed: 3, stem: "0000_seed3"), title: "A")
        runner.start()
        #expect(await waitUntil { (runner.running?.progress?.done ?? 0) >= 2 })
        #expect(runner.running?.preview != nil)
        runner.pause(a.id)
        #expect(await waitUntil { if case .paused = q.job(a.id)!.state { true } else { false } })
        guard case .paused(let info) = q.job(a.id)!.state else { return }
        #expect(info.step < 8)
        q.resume(a.id)
        runner.kick()
        #expect(await waitUntil { q.job(a.id)!.state.isFinished })
        if case .generate(let r) = client.started.last!.kind { #expect(r.resumeFrom == info.directory) }
        #expect(q.job(a.id)!.state == .done(video: dir.appendingPathComponent("clips/0000_seed3.mp4")))
    }

    @Test func helperCrashStopsTheJobAndRunsTheNext() async throws {
        let (q, runner, client, dir) = setup()
        client.crashOnStep = 3
        let a = q.enqueue(work(dir, seed: 4, stem: "0000_seed4"), title: "A")
        let b = q.enqueue(work(dir, seed: 5, stem: "0001_seed5"), title: "B")
        var ended: [UUID] = []
        runner.onJobEnded = { ended.append($0.id) }
        runner.start()
        #expect(await waitUntil { if case .interrupted = q.job(a.id)!.state { true } else { false } })
        client.lock.withLock { client.crashOnStep = nil }
        guard case .interrupted(let reason, let checkpoint) = q.job(a.id)!.state else { return }
        #expect(reason.contains("Denoise"))
        #expect(reason.contains("GB"))
        #expect(checkpoint?.step == 3)
        #expect(q.job(a.id)!.interruptions == 1)
        // The resumed run's events (numbered from 1 again by the new helper) must not be dropped as replays.
        #expect(runner.lastSeq[a.id] == nil)
        #expect(await waitUntil { q.job(b.id)!.state.isFinished })
        #expect(ended.first == a.id)
        // Resuming continues from the saved step.
        q.resume(a.id)
        runner.kick()
        #expect(await waitUntil { q.job(a.id)!.state.isFinished })
        if case .generate(let r) = client.started.last!.kind { #expect(r.resumeFrom != nil) }
    }

    @Test func cancelAndDuplicateEvents() async throws {
        let (q, runner, _, dir) = setup()
        let a = q.enqueue(work(dir, seed: 6, stem: "0000_seed6"), title: "A")
        let b = q.enqueue(work(dir, seed: 7, stem: "0001_seed7"), title: "B")
        runner.cancel(b.id)
        #expect(q.job(b.id)!.state == .cancelled)
        runner.start()
        #expect(await waitUntil { (runner.running?.progress?.done ?? 0) >= 1 })
        // Replayed or old events are ignored.
        let seq = runner.lastSeq[a.id] ?? 0
        runner.handle(.service(ServiceEvent(jobID: a.id, seq: seq, payload: .done)))
        #expect(q.job(a.id)!.state == .running)
        runner.cancel(a.id)
        #expect(await waitUntil { q.job(a.id)!.state == .cancelled })
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("clips/0000_seed6.mp4").path))
    }
}

/// Makes a small demo clip with a sidecar (draft frame, 5 s, stereo tones).
func demoClip(in dir: URL, seed: UInt64 = 9, audio: Bool = true, prompt: String = "harbour at dawn") async throws -> ClipResult {
    var s = GenerationSettings()
    s.frame = .draft
    s.seed = seed
    s.audio = audio
    let r = s.request(prompt: prompt, promptMode: .fast, tier: .preset(.gb48), outputDirectory: dir, fileStem: String(format: "%04d_seed%llu", seed, seed))
    return try await DemoBackend(timeScale: 0.001).generate(r, store: ModelStore(root: dir), control: GenerationControl()) { _ in }[0]
}

@Suite(.serialized) struct ExportTests {
    @Test(arguments: [ExportVideoFormat.hevc, .h264, .prores422])
    func exportsEveryFormat(_ format: ExportVideoFormat) async throws {
        let dir = tempDir()
        let clip = try await demoClip(in: dir)
        var options = ExportOptions()
        options.video = format
        options.wav = true
        let cues = [Cue(start: 0, end: 2, speaker: "S1", language: "English", text: "Hello.")]
        let out = dir.appendingPathComponent("export")
        let files = try await Exporter.export(video: clip.video, sidecar: clip.sidecar, cues: cues, options: options, to: out, stem: "clip")
        #expect(Set(files.map(\.lastPathComponent)) == ["clip.\(format.fileExtension)", "clip.wav", "clip.json", "clip.srt"])

        let asset = AVURLAsset(url: out.appendingPathComponent("clip.\(format.fileExtension)"))
        let video = try await asset.loadTracks(withMediaType: .video)[0]
        let codec = try await video.load(.formatDescriptions).first.map { CMFormatDescriptionGetMediaSubType($0) }
        let expected: FourCharCode = switch format {
        case .hevc: kCMVideoCodecType_HEVC
        case .h264: kCMVideoCodecType_H264
        case .prores422: kCMVideoCodecType_AppleProRes422
        }
        #expect(codec == expected)
        #expect(try await video.load(.naturalSize) == CGSize(width: 960, height: 544))
        let audio = try await asset.loadTracks(withMediaType: .audio)[0]
        let asbd = try await audio.load(.formatDescriptions).first.flatMap { CMAudioFormatDescriptionGetStreamBasicDescription($0)?.pointee }
        #expect(asbd?.mSampleRate == 48000)
        #expect(asbd?.mChannelsPerFrame == 2)
        #expect(asbd?.mFormatID == (format == .prores422 ? kAudioFormatLinearPCM : kAudioFormatMPEG4AAC))
        let duration = try await asset.load(.duration).seconds
        #expect(abs(duration - 5) < 0.2)
        var strings: [String] = []
        for item in try await asset.load(.metadata) { if let s = try await item.load(.stringValue) { strings.append(s) } }
        #expect(strings.contains(MediaConstants.disclosure))

        let wav = AVURLAsset(url: out.appendingPathComponent("clip.wav"))
        #expect(abs(try await wav.load(.duration).seconds - 5) < 0.2)
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("clip.json"))) as! [String: Any]
        #expect((json["attribution"] as? [String])?.contains("MiniMax H3") == true)
        #expect((json["licences"] as? [String])?.first?.contains("South Korea") == true)
        #expect(try String(contentsOf: out.appendingPathComponent("clip.srt"), encoding: .utf8).contains("S1: Hello."))

        await #expect(throws: (any Error).self) {
            _ = try await Exporter.export(video: clip.video, sidecar: clip.sidecar, cues: cues, options: options, to: out, stem: "clip")
        }
    }

    @Test func videoOnlyClipHasNoH3Attribution() async throws {
        let dir = tempDir()
        let clip = try await demoClip(in: dir, audio: false)
        var options = ExportOptions()
        options.wav = true
        let files = try await Exporter.export(video: clip.video, sidecar: clip.sidecar, cues: [], options: options, to: dir.appendingPathComponent("e"), stem: "v")
        #expect(Set(files.map(\.lastPathComponent)) == ["v.mp4", "v.json"])
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("e/v.json"))) as! [String: Any]
        #expect((json["attribution"] as? [String])?.contains("MiniMax H3") == false)
        #expect(try await Waveform.extract(from: clip.video) == nil)
    }

    @Test func waveformOfStereoClip() async throws {
        let dir = tempDir()
        let clip = try await demoClip(in: dir)
        let w = try #require(try await Waveform.extract(from: clip.video, buckets: 100))
        #expect(w.channels.count == 2)
        #expect(w.channels[0].count == 100)
        #expect(abs(w.duration - 5) < 0.2)
        #expect(w.channels[0].contains { $0.max > 0.01 })
        #expect(w.channels[1].contains { $0.max > 0.01 })
    }
}

@Suite(.serialized) @MainActor struct LibraryTests {
    @Test func importsSidecarsAndFilters() async throws {
        let dir = tempDir()
        let a = try await demoClip(in: dir, seed: 1, prompt: "a lighthouse keeper at dusk, waves below")
        let dialogue = "integrated_multimodal_description: [Shot 1] A keeper (S1) says: <d>[English] Steady now.</d> overall_soundscape: wind"
        _ = try await demoClip(in: dir, seed: 2, prompt: dialogue)
        let library = LibraryIndex(container: try LibraryIndex.makeContainer(inMemory: true))
        #expect(library.importSidecars(in: dir) == 2)
        #expect(library.importSidecars(in: dir) == 0)
        #expect(library.clips().count == 2)
        #expect(library.clips(.dialogue).count == 1)
        #expect(library.clips(search: "lighthouse").count == 1)
        let clip = try #require(library.clip(video: a.video))
        #expect(clip.title == "A lighthouse keeper at dusk, waves")
        #expect(clip.isDemo)
        #expect(clip.request?.seed == 1)
        #expect(clip.attribution.contains("Sound: MiniMax H3 audio VAE"))
        library.setFavourite(clip, true)
        #expect(library.clips(.favourites).map(\.id) == [clip.id])
        let c = library.addCollection("Harbour")
        library.add(clip, to: c)
        #expect(library.clips(.collection(c.id)).count == 1)
        library.remove(clip, from: c)
        #expect(library.clips(.collection(c.id)).isEmpty)
        // Demo clips don't calibrate estimates.
        #expect(library.calibrationHistory(hardware: .current).isEmpty)
        library.delete(clip, trashFiles: false)
        #expect(library.clips().count == 1)
        library.rebuild(from: dir)
        #expect(library.clips().count == 2)
    }

    @Test func titles() {
        #expect(LibraryIndex.title(for: nil, idea: "a dog surfs a big wave at sunset in Hawaii", modelPrompt: "") == "A dog surfs a big wave")
        var s = StructuredPrompt()
        s.shots[0].description = "wide shot, rain."
        #expect(LibraryIndex.title(for: s, idea: "", modelPrompt: "") == "Wide shot, rain")
        #expect(LibraryIndex.title(for: nil, idea: lighthousePrompt, modelPrompt: lighthousePrompt) == "Live-action, photorealistic, a wide shot frames")
    }
}

@Suite struct LicenceTests {
    @Test func catalogue() {
        let h3 = LicenceCatalogue.entry(.minimaxH3)
        #expect(h3.territoryWarning?.contains("South Korea") == true)
        #expect(h3.attribution == "MiniMax H3")
        #expect(h3.needsAcceptance && h3.acknowledgements.count == 2)
        #expect(h3.covers.contains("Audio decoder"))
        #expect(LicenceCatalogue.entry(.ltx2Community).covers == ["Video decoder"])
        #expect(!LicenceCatalogue.entry(.apache2).needsAcceptance)
        #expect(LicenceCatalogue.notAffiliated.contains("Not affiliated"))
        #expect(Set(ModelCatalogue.required) == [.ditFewstep, .textEncoder, .audioVAE, .videoVAE])
    }

    @Test func preferencesRoundTrip() throws {
        let defaults = try #require(UserDefaults(suiteName: "ReelStudioTests-\(UUID().uuidString)"))
        var p = AppPreferences()
        p.backend = .demo
        p.defaultMode = .fast4
        p.save(defaults)
        #expect(AppPreferences.load(defaults) == p)
    }
}
