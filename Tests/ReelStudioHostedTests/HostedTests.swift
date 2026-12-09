// Runs inside Reel Studio.app against the real embedded GenerationService (XPC, demo backend): MLX loads in the
// helper, a job streams its events, pause/resume works, and a helper crash is reported and recovered from.

import Foundation
import GenerationXPC
import SanaPipeline
import Testing
@testable import Reel_Studio

final class EventLog: @unchecked Sendable {
    let lock = NSLock()
    var events: [ClientEvent] = []
    func add(_ e: ClientEvent) { lock.withLock { events.append(e) } }
    var all: [ClientEvent] { lock.withLock { events } }
    func job(_ id: UUID) -> [ServiceEvent] { all.compactMap { if case .service(let e) = $0, e.jobID == id { e } else { nil } } }
}

func waitFor(_ seconds: Double = 60, _ condition: () -> Bool) async -> Bool {
    let end = Date().addingTimeInterval(seconds)
    while Date() < end {
        if condition() { return true }
        try? await Task.sleep(for: .milliseconds(20))
    }
    return condition()
}

@Suite(.serialized) struct HostedServiceTests {
    let client: GenerationClient
    let log = EventLog()
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ReelStudioHosted-\(UUID().uuidString.prefix(8))")

    init() {
        client = GenerationClient(buildID: AppModel.buildID)
        let events = client.events
        let log = self.log
        Task { for await e in events { log.add(e) } }
    }

    func request(_ stem: String) -> GenerationRequest {
        var r = GenerationRequest(prompts: ["a harbour at dawn"], outputDirectory: dir)
        r.promptMode = .fast
        r.width = 480
        r.height = 256
        r.duration = 1
        r.fileStem = stem
        r.latentPreview = true
        r.checkpointDirectory = dir.appendingPathComponent("cp-\(stem)")
        return r
    }

    func spec(_ r: GenerationRequest, id: UUID) -> JobSpec {
        JobSpec(id: id, kind: .generate(r), storeRoot: dir, backend: .demo, buildID: AppModel.buildID)
    }

    func terminal(_ id: UUID) async -> ServicePayload? {
        _ = await waitFor { log.job(id).contains(where: \.isTerminal) }
        return log.job(id).last(where: \.isTerminal)?.payload
    }

    @Test func helperRunsMLXInItsOwnProcess() async throws {
        let info = try await client.hello()
        #expect(info.mlxOK, "MLX could not run in the helper (Metal library not found in the XPC bundle?)")
        #expect(info.pid != ProcessInfo.processInfo.processIdentifier)
        #expect(info.buildID == AppModel.buildID)
    }

    @Test func runsAJobAndPausesAndResumes() async throws {
        let id = UUID()
        try await client.start(spec(request("full"), id: id))
        #expect(await terminal(id) == .done)
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("full.mp4").path))
        #expect(log.job(id).map(\.seq) == Array(1 ... log.job(id).count))

        let p = UUID()
        try await client.start(spec(request("paused"), id: p))
        _ = await waitFor { log.job(p).contains { if case .generation(.progress(.transformer, let d, _)) = $0.payload { d >= 2 } else { false } } }
        try await client.pause(p)
        guard case .paused(let cp) = await terminal(p) else { Issue.record("not paused"); return }
        var resumed = request("paused")
        resumed.resumeFrom = cp.directory
        let r = UUID()
        try await client.start(spec(resumed, id: r))
        #expect(await terminal(r) == .done)
    }

    @Test func helperCrashIsReportedAndANewHelperStarts() async throws {
        let before = try await client.hello()
        let id = UUID()
        try await client.start(spec(request("crash"), id: id))
        _ = await waitFor { !log.job(id).isEmpty }
        client.crashForTesting("abort")
        #expect(await waitFor { log.all.contains { $0 == .helperInterrupted || $0 == .helperInvalidated } })
        let after = try await client.hello()
        #expect(after.pid != before.pid)
        #expect(after.mlxOK)
        let next = UUID()
        try await client.start(spec(request("after-crash"), id: next))
        #expect(await terminal(next) == .done)
    }
}
