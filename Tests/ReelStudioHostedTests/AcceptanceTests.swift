// Real-weight acceptance runs (plan §10.2) through the app's embedded helper, with the models in the default store.
// Opt-in and slow (≈ 45 min on an M4 Pro 48 GB):
//   TEST_RUNNER_REEL_STUDIO_ACCEPTANCE_DIR=/path/to/out scripts/test-app.sh -only-testing:ReelStudioHostedTests/AcceptanceTests
// (or scripts/acceptance.sh, which runs the scenarios one at a time in order: A4, A7 and A10 reuse A2's prompt).
// Each scenario appends a JSON line with its measurements to <dir>/acceptance.jsonl.

import AVFoundation
import Darwin
import Foundation
import GenerationXPC
import ReelStudioCore
import SanaPipeline
import Testing
@testable import Reel_Studio

let acceptanceDir: URL? = ProcessInfo.processInfo.environment["REEL_STUDIO_ACCEPTANCE_DIR"].map { URL(fileURLWithPath: $0) }

/// Helper process memory (physical footprint, GB).
func footprintGB(pid: Int32) -> Double? {
    var info = rusage_info_v4()
    let rc = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
    }
    return rc == 0 ? Double(info.ri_phys_footprint) / 1e9 : nil
}

final class Recorder: @unchecked Sendable {
    let lock = NSLock()
    var events: [(Date, ClientEvent)] = []
    func add(_ e: ClientEvent) { lock.withLock { events.append((Date(), e)) } }
    func job(_ id: UUID) -> [(Date, ServiceEvent)] {
        lock.withLock { events.compactMap { if case .service(let e) = $0.1, e.jobID == id { ($0.0, e) } else { nil } } }
    }
    var all: [ClientEvent] { lock.withLock { events.map(\.1) } }
}

@Suite(.serialized, .enabled(if: acceptanceDir != nil)) struct AcceptanceTests {
    static let client = GenerationClient(buildID: AppModel.buildID)
    static let recorder: Recorder = {
        let r = Recorder()
        let events = client.events
        Task { for await e in events { r.add(e) } }
        return r
    }()
    var client: GenerationClient { Self.client }
    var rec: Recorder { Self.recorder }
    let dir = acceptanceDir ?? URL(fileURLWithPath: "/tmp")
    let store = ModelStore.defaultRoot

    static let ideaA2 = "An old lighthouse keeper lights the great lamp at dusk as a storm rolls in; waves crash on the rocks below and he mutters to himself."

    func record(_ name: String, _ values: [String: Any]) {
        var v = values
        v["scenario"] = name
        v["at"] = ISO8601DateFormatter().string(from: Date())
        guard let data = try? JSONSerialization.data(withJSONObject: v, options: [.sortedKeys]) else { return }
        let url = dir.appendingPathComponent("acceptance.jsonl")
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile()
            h.write(data + Data("\n".utf8))
            try? h.close()
        } else {
            try? (data + Data("\n".utf8)).write(to: url)
        }
        print("ACCEPTANCE \(name): \(String(data: data, encoding: .utf8) ?? "")")
    }

    func request(_ prompt: String, stem: String, seed: UInt64 = 42, frame: FramePreset = .landscape, mode: ModelMode = .fast4,
                 length: Int = 5, tier: TierPreset.ID? = nil, bits: Int? = nil) -> GenerationRequest {
        var s = GenerationSettings()
        s.mode = mode
        s.length = length
        s.frame = frame
        s.seed = seed
        var o = AdvancedOverrides()
        o.simulatedTier = tier
        o.bits = bits
        let gate = CapabilityGate(hardware: .current, overrides: o)
        var r = s.request(prompt: prompt, promptMode: .fast, tier: gate.tier, overrides: o, outputDirectory: dir.appendingPathComponent("clips"), fileStem: stem)
        r.latentPreview = true
        r.checkpointDirectory = dir.appendingPathComponent("checkpoints/\(stem)")
        return r
    }

    func start(_ r: GenerationRequest, id: UUID = UUID()) async throws -> UUID {
        _ = Self.recorder
        try await client.start(JobSpec(id: id, kind: .generate(r), storeRoot: store, backend: .real, buildID: AppModel.buildID))
        return id
    }

    func terminal(_ id: UUID, timeout: Double = 3600) async -> ServicePayload? {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if let t = rec.job(id).last(where: { $0.1.isTerminal }) { return t.1.payload }
            try? await Task.sleep(for: .milliseconds(200))
        }
        return nil
    }

    func waitStep(_ id: UUID, _ k: Int) async {
        let end = Date().addingTimeInterval(3600)
        while Date() < end {
            if rec.job(id).contains(where: { if case .generation(.progress(.transformer, let d, _)) = $0.1.payload { d >= k } else { false } }) { return }
            try? await Task.sleep(for: .milliseconds(200))
        }
    }

    /// Measurements of a finished job from its events.
    func summary(_ id: UUID) -> [String: Any] {
        let events = rec.job(id)
        var eta = ETAModel(calibration: .init())
        var etaAtStep2: (Date, Double)?
        var peak = 0.0
        var previews = 0
        var stages: [String: Double] = [:]
        var cached: [String] = []
        for (t, e) in events {
            guard case .generation(let g) = e.payload else { continue }
            eta.handle(g, at: t)
            switch g {
            case .progress(.transformer, 2, _): etaAtStep2 = (t, eta.remaining(at: t))
            case .memory(let m): peak = max(peak, m.peakGB, m.activeGB)
            case .preview: previews += 1
            case .stageFinished(let s, let r): stages[s.rawValue] = r.seconds
            case .cacheHit(let s): cached.append(s.rawValue)
            default: break
            }
        }
        var out: [String: Any] = ["stages": stages, "peak_gb": (peak * 10).rounded() / 10, "previews": previews, "cached": cached]
        if let first = events.first?.0, let last = events.last?.0 { out["total_s"] = Int(last.timeIntervalSince(first)) }
        if let spp = eta.secondsPerStep { out["s_per_step"] = (spp * 10).rounded() / 10 }
        if let (t, predicted) = etaAtStep2, let last = events.last?.0 {
            let actual = last.timeIntervalSince(t)
            out["eta_at_step2_s"] = Int(predicted)
            out["actual_after_step2_s"] = Int(actual)
            out["eta_error_pct"] = Int(((predicted - actual) / max(1, actual) * 100).rounded())
        }
        if let clip = events.compactMap({ if case .generation(.clipSaved(let c)) = $0.1.payload { c } else { nil } }).first {
            out["video"] = clip.video.path
            out["model_prompt_chars"] = clip.modelPrompt.count
        }
        return out
    }

    func savedClip(_ id: UUID) -> ClipResult? {
        rec.job(id).compactMap { if case .generation(.clipSaved(let c)) = $0.1.payload { c } else { nil } }.first
    }

    @Test func a2_rewriterPreviewAndFast4() async throws {
        let info = try await client.hello()
        #expect(info.mlxOK)
        let t0 = Date()
        let preview = try await client.rewrite(RewriteRequest(prompt: Self.ideaA2, duration: 5, storeRoot: store, backend: .real))
        let rewriteSeconds = Date().timeIntervalSince(t0)
        #expect(preview.modelPrompt.contains("integrated_multimodal_description"))
        try preview.modelPrompt.write(to: dir.appendingPathComponent("a2_model_prompt.txt"), atomically: true, encoding: .utf8)
        await client.unloadIdleModels()
        var r = request(preview.modelPrompt, stem: "a2_fast4_seed42")
        r.saveLatents = true
        let id = try await start(r)
        let end = await terminal(id)
        #expect(end == .done)
        var s = summary(id)
        s["rewrite_s"] = Int(rewriteSeconds)
        record("A2", s)
    }

    @Test func a4_pauseAndResumeIsBitIdentical() async throws {
        let prompt = try String(contentsOf: dir.appendingPathComponent("a2_model_prompt.txt"), encoding: .utf8)
        let info = try await client.hello()
        var r = request(prompt, stem: "a4_paused_seed42")
        r.saveLatents = true
        let id = try await start(r)
        await waitStep(id, 2)
        let before = footprintGB(pid: info.pid)
        try await client.pause(id)
        guard case .paused(let cp)? = await terminal(id) else { Issue.record("not paused"); return }
        try? await Task.sleep(for: .seconds(3))
        let after = footprintGB(pid: info.pid)
        var resumed = r
        resumed.resumeFrom = cp.directory
        let id2 = try await start(resumed)
        #expect(await terminal(id2) == .done)
        let a2 = dir.appendingPathComponent("clips/a2_fast4_seed42.latents.safetensors")
        let a4 = dir.appendingPathComponent("clips/a4_paused_seed42.latents.safetensors")
        let identical = (try? Data(contentsOf: a2)) == (try? Data(contentsOf: a4)) && FileManager.default.fileExists(atPath: a4.path)
        #expect(identical)
        var s = summary(id2)
        s["paused_at_step"] = cp.step
        s["helper_footprint_before_pause_gb"] = before.map { ($0 * 10).rounded() / 10 } ?? -1
        s["helper_footprint_after_pause_gb"] = after.map { ($0 * 10).rounded() / 10 } ?? -1
        s["latents_identical_to_a2"] = identical
        record("A4", s)
    }

    @Test func a5_helperCrashDuringDenoiseThenResume() async throws {
        let before = try await client.hello()
        let r = request("integrated_multimodal_description: [Shot 1] A paper boat drifts down a rain-filled gutter, close-up. overall_soundscape: Rain, trickling water. non_diegetic_music: N/A",
                        stem: "a5_crash_seed7", seed: 7, frame: .draft)
        let id = try await start(r)
        await waitStep(id, 2)
        client.crashForTesting("abort")
        let deadline = Date().addingTimeInterval(60)
        while Date() < deadline && !rec.all.contains(where: { $0 == .helperInterrupted || $0 == .helperInvalidated }) {
            try? await Task.sleep(for: .milliseconds(100))
        }
        #expect(rec.all.contains { $0 == .helperInterrupted || $0 == .helperInvalidated })
        let checkpoint = rec.job(id).compactMap { if case .generation(.checkpoint(let c)) = $0.1.payload { c } else { nil } }.last
        let after = try await client.hello()
        #expect(after.pid != before.pid)
        var resumed = r
        resumed.resumeFrom = checkpoint?.directory
        let id2 = try await start(resumed)
        #expect(await terminal(id2) == .done)
        var s = summary(id2)
        s["crashed_after_checkpoint_step"] = checkpoint?.step ?? -1
        record("A5", s)
    }

    @Test func a3_structuredPromptCaptionsAndA9Export() async throws {
        var doc = StructuredPrompt(style: "Live-action, cinematic", durationSeconds: 5)
        doc.speakers = [Speaker(id: "S1", name: "A young woman", voice: "a warm, calm voice")]
        doc.shots = [
            Shot(startMS: 0, description: "a wide shot of a quiet harbour at dawn, fishing boats rocking gently on the water"),
            Shot(startMS: 3000, description: "a close-up of a young woman on the pier looking out to sea",
                 lines: [DialogueLine(speakerID: "S1", text: "They'll be back before the tide turns.")]),
        ]
        doc.soundscape = "Gulls, lapping water and creaking ropes."
        doc.musicNA = true
        let prompt = doc.serialize()
        #expect(prompt.contains("[Shot 2] At 00:03.000, the camera cuts to"))
        let id = try await start(request(prompt, stem: "a3_structured_seed42"))
        #expect(await terminal(id) == .done)
        guard let clip = savedClip(id) else { Issue.record("no clip"); return }
        let cues = CaptionBuilder.cues(modelPrompt: clip.modelPrompt, duration: 5)
        #expect(cues.count == 1 && cues[0].start == 3)
        #expect(CaptionBuilder.shotStarts(modelPrompt: clip.modelPrompt) == [0, 3])
        let wave = try await Waveform.extract(from: clip.video, buckets: 500)
        #expect(wave?.channels.count == 2)
        record("A3", summary(id).merging(["cue_start_s": cues.first?.start ?? -1, "waveform_channels": wave?.channels.count ?? 0]) { $1 })

        // A9: every export format
        var formats: [String: Any] = [:]
        for format in ExportVideoFormat.allCases {
            var o = ExportOptions()
            o.video = format
            o.wav = format == .hevc
            let out = dir.appendingPathComponent("export")
            let files = try await Exporter.export(video: clip.video, sidecar: clip.sidecar, cues: cues, options: o, to: out,
                                                  stem: "a3_\(format.rawValue)", overwrite: true)
            let asset = AVURLAsset(url: files[0])
            let v = try await asset.loadTracks(withMediaType: .video)[0]
            let a = try await asset.loadTracks(withMediaType: .audio)[0]
            let vc = try await v.load(.formatDescriptions).first.map { CMFormatDescriptionGetMediaSubType($0) } ?? 0
            let asbd = try await a.load(.formatDescriptions).first.flatMap { CMAudioFormatDescriptionGetStreamBasicDescription($0)?.pointee }
            var comments: [String] = []
            for item in try await asset.load(.metadata) { if let s = try await item.load(.stringValue) { comments.append(s) } }
            let fourcc = String(bytes: [24, 16, 8, 0].map { UInt8((vc >> $0) & 0xff) }, encoding: .ascii) ?? "?"
            formats[format.rawValue] = [
                "files": files.map(\.lastPathComponent), "video_codec": fourcc, "audio_rate": asbd?.mSampleRate ?? 0,
                "audio_format": asbd?.mFormatID == kAudioFormatMPEG4AAC ? "aac" : "lpcm",
                "disclosure": comments.contains(MediaConstants.disclosure),
            ]
            #expect(comments.contains(MediaConstants.disclosure))
            #expect(asbd?.mSampleRate == 48000)
        }
        record("A9", formats)
    }

    @Test func a7_simulated32GBTier() async throws {
        let gate = CapabilityGate(hardware: .current, overrides: { var o = AdvancedOverrides(); o.simulatedTier = .gb32; return o }())
        var s = GenerationSettings()
        #expect(gate.tier.defaultBits == 4 && gate.tier.experimental)
        #expect(!gate.mode(.quality30, s).enabled)
        #expect(!gate.length(15, s).enabled)
        s.frame = .draft
        #expect(gate.length(10, s).enabled)
        let prompt = try String(contentsOf: dir.appendingPathComponent("a2_model_prompt.txt"), encoding: .utf8)
        let id = try await start(request(prompt, stem: "a7_tier32_4bit", tier: .gb32))
        #expect(await terminal(id) == .done)
        var out = summary(id)
        out["limit_gb"] = gate.limitGB(GenerationSettings())
        record("A7", out)
    }

    @Test func a8_portraitOneSecond() async throws {
        var r = request("integrated_multimodal_description: [Shot 1] A tall glass of iced coffee on a café table, condensation running down, vertical framing. overall_soundscape: Café murmur, ice clinking. non_diegetic_music: N/A",
                        stem: "a8_portrait_1s", seed: 3, frame: .portrait)
        r.duration = 1
        let id = try await start(r)
        #expect(await terminal(id) == .done)
        guard let clip = savedClip(id) else { return }
        let track = try await AVURLAsset(url: clip.video).loadTracks(withMediaType: .video)[0]
        let size = try await track.load(.naturalSize)
        #expect(size == CGSize(width: 768, height: 1344))
        record("A8", summary(id).merging(["width": size.width, "height": size.height]) { $1 })
    }

    @Test func a10_variationReusesTextFeatures() async throws {
        let prompt = try String(contentsOf: dir.appendingPathComponent("a2_model_prompt.txt"), encoding: .utf8)
        let id = try await start(request(prompt, stem: "a10_variation_seed43", seed: 43))
        #expect(await terminal(id) == .done)
        let s = summary(id)
        #expect((s["cached"] as? [String])?.contains("text_encoder") == true)
        record("A10", s)
    }
}
