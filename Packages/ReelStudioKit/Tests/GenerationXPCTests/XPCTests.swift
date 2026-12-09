import Foundation
import GenerationServer
@testable import GenerationXPC
import SanaPipeline
import Testing

/// A helper in this process behind an anonymous XPC listener (same wire protocol and proxies as the real service).
final class Harness: @unchecked Sendable {
    let listener = NSXPCListener.anonymous()
    let delegate: GenerationListenerDelegate
    let client: GenerationClient
    let lock = NSLock()
    private var received: [ClientEvent] = []
    var reader: Task<Void, Never>?
    let dir: URL

    init(buildID: String = "test", clientBuildID: String? = nil, timeScale: Double = 0.01) {
        delegate = GenerationListenerDelegate(buildID: buildID, memoryInterval: 0.05) { _ in DemoBackend(timeScale: timeScale) }
        listener.delegate = delegate
        listener.resume()
        let endpoint = listener.endpoint
        client = GenerationClient(buildID: clientBuildID ?? buildID) { NSXPCConnection(listenerEndpoint: endpoint) }
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("XPCTests-\(UUID().uuidString.prefix(8))")
        let events = client.events
        reader = Task { [weak self] in
            for await e in events { self?.lock.withLock { self?.received.append(e) } }
        }
    }

    deinit {
        reader?.cancel()
        listener.invalidate()
    }

    var events: [ClientEvent] { lock.withLock { received } }

    func serviceEvents(_ id: UUID) -> [ServiceEvent] {
        events.compactMap { if case .service(let e) = $0, e.jobID == id { e } else { nil } }
    }

    func waitFor(_ seconds: Double = 20, _ condition: () -> Bool) async -> Bool {
        let end = Date().addingTimeInterval(seconds)
        while Date() < end {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    func terminal(_ id: UUID) async -> ServicePayload? {
        _ = await waitFor { serviceEvents(id).contains { $0.isTerminal } }
        return serviceEvents(id).last { $0.isTerminal }?.payload
    }

    func request(seed: UInt64 = 1, stem: String = "clip", checkpoint: Bool = true) -> GenerationRequest {
        var r = GenerationRequest(prompts: ["harbour at dawn"], outputDirectory: dir)
        r.promptMode = .fast
        r.variant = .fewstep
        r.steps = 8
        r.width = 480
        r.height = 256
        r.duration = 1
        r.seed = seed
        r.fileStem = stem
        r.latentPreview = true
        if checkpoint { r.checkpointDirectory = dir.appendingPathComponent("cp-\(stem)") }
        return r
    }

    func spec(_ r: GenerationRequest, id: UUID = UUID()) -> JobSpec {
        JobSpec(id: id, kind: .generate(r), storeRoot: dir, backend: .demo, buildID: "test")
    }
}

@Suite struct WireTests {
    @Test func envelopesRoundTrip() throws {
        let id = UUID()
        let cp = CheckpointInfo(directory: URL(fileURLWithPath: "/tmp/cp"), step: 3, total: 8, phase: .denoising)
        let payloads: [ServicePayload] = [
            .generation(.stageStarted(.transformer)), .generation(.progress(.transformer, done: 2, total: 8)),
            .generation(.memory(MemorySnapshot(activeGB: 20, cacheGB: 1, peakGB: 22, limitGB: 36))),
            .convertProgress(message: "x", fraction: 0.5), .done, .paused(cp), .failed("boom"), .cancelled,
        ]
        for (i, p) in payloads.enumerated() {
            let e = ServiceEvent(jobID: id, seq: i + 1, payload: p)
            #expect(try WireCoding.decode(ServiceEvent.self, from: WireCoding.encode(e)) == e)
        }
        #expect(ServiceEvent(jobID: id, seq: 1, payload: .done).isTerminal)
        #expect(!ServiceEvent(jobID: id, seq: 1, payload: .generation(.stageStarted(.rewrite))).isTerminal)
        let spec = JobSpec(kind: .convert(.ditBase, bits: 4), storeRoot: URL(fileURLWithPath: "/m"), buildID: "b")
        #expect(try WireCoding.decode(JobSpec.self, from: WireCoding.encode(spec)) == spec)
        // A newer envelope version with unknown fields still decodes.
        let json = #"{"v":2,"jobID":"\#(id.uuidString)","seq":1,"payload":{"done":{}},"extra":true}"#
        #expect(try WireCoding.decode(ServiceEvent.self, from: Data(json.utf8)).payload == .done)
    }

    @Test func serviceErrorsCrossAsNSError() {
        let e = ServiceError("out of memory")
        #expect(ServiceError(e.nsError).message == "out of memory")
    }
}

@Suite(.serialized) struct XPCRoundTripTests {
    @Test func helloAndBuildMismatch() async throws {
        let h = Harness()
        let info = try await h.client.hello()
        #expect(info.buildID == "test")
        #expect(info.mlxOK)
        #expect(info.pid == ProcessInfo.processInfo.processIdentifier)
        let other = Harness(buildID: "new", clientBuildID: "old")
        await #expect(throws: ServiceError.self) { _ = try await other.client.hello() }
    }

    @Test func runsAJobWithOrderedEvents() async throws {
        let h = Harness()
        let id = UUID()
        try await h.client.start(h.spec(h.request(), id: id))
        let end = await h.terminal(id)
        #expect(end == .done, "\(String(describing: end)) \(h.events)")
        let events = h.serviceEvents(id)
        #expect(events.map(\.seq) == Array(1 ... events.count))
        let generation = events.compactMap { if case .generation(let g) = $0.payload { g } else { nil } }
        #expect(generation.contains { if case .preview = $0 { true } else { false } })
        #expect(generation.contains { if case .memory = $0 { true } else { false } })
        #expect(generation.contains { if case .checkpoint = $0 { true } else { false } })
        let saved = generation.compactMap { if case .clipSaved(let c) = $0 { c } else { nil } }
        #expect(saved.count == 1)
        #expect(FileManager.default.fileExists(atPath: saved[0].video.path))
        #expect(saved[0].video.lastPathComponent == "clip.mp4")
        let status = try await h.client.status()
        #expect(status.busyJobID == nil)
    }

    @Test func busyRefusesASecondJob() async throws {
        let h = Harness(timeScale: 0.05)
        let a = UUID()
        try await h.client.start(h.spec(h.request(stem: "a"), id: a))
        await #expect(throws: ServiceError.self) { try await h.client.start(h.spec(h.request(stem: "b"))) }
        await #expect(throws: ServiceError.self) {
            _ = try await h.client.rewrite(RewriteRequest(prompt: "x", duration: 5, storeRoot: h.dir, backend: .demo))
        }
        #expect(try await h.client.status().busyJobID == a)
        try await h.client.cancel(a)
        #expect(await h.terminal(a) == .cancelled)
        #expect(!FileManager.default.fileExists(atPath: h.dir.appendingPathComponent("a.mp4").path))
        let rewrite = try await h.client.rewrite(RewriteRequest(prompt: "a fox", duration: 5, storeRoot: h.dir, backend: .demo))
        #expect(rewrite.modelPrompt.hasPrefix("integrated_multimodal_description:"))
    }

    @Test func pauseThenResume() async throws {
        let h = Harness(timeScale: 0.05)
        let id = UUID()
        let r = h.request(stem: "p")
        try await h.client.start(h.spec(r, id: id))
        _ = await h.waitFor {
            h.serviceEvents(id).contains { if case .generation(.progress(.transformer, let d, _)) = $0.payload { d >= 2 } else { false } }
        }
        try await h.client.pause(id)
        guard case .paused(let cp) = await h.terminal(id) else { Issue.record("not paused"); return }
        #expect(cp.step >= 2 && cp.step < 8)
        var resumed = r
        resumed.resumeFrom = cp.directory
        let id2 = UUID()
        try await h.client.start(h.spec(resumed, id: id2))
        #expect(await h.terminal(id2) == .done)
        let first = h.serviceEvents(id2).compactMap { if case .generation(.resumed(let s)) = $0.payload { s } else { nil } }
        #expect(first == [cp.step])
        // Steps before the checkpoint are not run again.
        let steps = h.serviceEvents(id2).compactMap { if case .generation(.progress(.transformer, let d, _)) = $0.payload { d } else { nil } }
        #expect(steps.first == cp.step)
        #expect(steps.last == 8)
    }

    @Test func connectionLossIsReportedAndRecovers() async throws {
        let h = Harness(timeScale: 0.05)
        _ = try await h.client.hello()
        let id = UUID()
        try await h.client.start(h.spec(h.request(stem: "lost"), id: id))
        _ = await h.waitFor { !h.serviceEvents(id).isEmpty }
        // The helper side drops the connection (as when the service process is killed): the job stops,
        // the client reports it and the next call makes a new connection.
        h.delegate.servers.last?.connection?.invalidate()
        #expect(await h.waitFor { h.events.contains { $0 == .helperInvalidated || $0 == .helperInterrupted } })
        let info = try await h.client.hello()
        #expect(info.buildID == "test")
        #expect(h.delegate.servers.count == 2)
        _ = await h.waitFor { h.delegate.servers.first?.busyJobIDForTesting == nil }
        #expect(h.delegate.servers.first?.busyJobIDForTesting == nil)
    }
}
