// SPDX-License-Identifier: Apache-2.0
// Feeds the queue to the helper one job at a time and turns its events into job state, a time-left estimate,
// the latest latent preview and memory figures. When the helper stops (crash, out-of-memory kill) the job is
// marked stopped with a reason and the next job starts on a fresh helper.

import Foundation
import GenerationXPC
import Observation
import SanaPipeline

/// Live state of the running job, for the Generating screen and the menu-bar extra.
public struct RunningState: Sendable, Equatable {
    public var jobID: UUID
    public var stages: [Stage] = []
    public var stageStatus: [Stage: StageStatus] = [:]
    public var currentStage: Stage?
    public var progress: (done: Int, total: Int)?
    public var preview: LatentPreview?
    public var memory: MemorySnapshot?
    public var eta: ETAModel
    public var startedAt = Date()
    public var pauseRequested = false
    public var savedClip: ClipResult?
    public var warnings: [String] = []
    public var resumedAtStep: Int?
    public var convertMessage: String?
    public var convertFraction: Double?
    /// Stages served from a cache (shown as "cached").
    public var cached: Set<Stage> = []

    public static func == (a: RunningState, b: RunningState) -> Bool {
        a.jobID == b.jobID && a.stageStatus == b.stageStatus && a.currentStage == b.currentStage
            && a.progress?.done == b.progress?.done && a.preview == b.preview && a.memory == b.memory
            && a.pauseRequested == b.pauseRequested && a.savedClip == b.savedClip && a.convertMessage == b.convertMessage
    }
}

public enum StageStatus: Sendable, Equatable {
    case waiting
    case running
    case done(seconds: Double)
    case skipped(String)
}

public struct QueueConfig: Sendable {
    public var storeRoot: URL
    public var backend: Backend
    public var buildID: String
    public var calibration: StageCalibration

    public init(storeRoot: URL, backend: Backend, buildID: String, calibration: StageCalibration = .init()) {
        self.storeRoot = storeRoot
        self.backend = backend
        self.buildID = buildID
        self.calibration = calibration
    }
}

@MainActor @Observable
public final class QueueRunner {
    public let queue: JobQueue
    @ObservationIgnored public let client: GenerationClientProtocol
    @ObservationIgnored public var config: () -> QueueConfig
    /// Called when a generation job saved its clip (add it to the library).
    @ObservationIgnored public var onClipSaved: ((Job, ClipResult) -> Void)?
    /// Called when a job ends (done, paused, stopped, failed, cancelled).
    @ObservationIgnored public var onJobEnded: ((Job) -> Void)?
    /// Delay before starting the next job after the helper stopped (it relaunches on the next call).
    @ObservationIgnored public var restartDelay: Duration = .seconds(1)

    public private(set) var running: RunningState?
    public private(set) var helperInfo: ServiceInfo?
    public private(set) var lastError: String?
    @ObservationIgnored var lastSeq: [UUID: Int] = [:]
    @ObservationIgnored var listener: Task<Void, Never>?
    @ObservationIgnored var starting = false

    public init(queue: JobQueue, client: GenerationClientProtocol, config: @escaping () -> QueueConfig) {
        self.queue = queue
        self.client = client
        self.config = config
    }

    /// Starts listening to the helper and runs queued jobs.
    public func start() {
        guard listener == nil else { return }
        let events = client.events
        listener = Task { [weak self] in
            for await event in events {
                guard let self else { return }
                self.handle(event)
            }
        }
        kick()
    }

    public var isBusy: Bool { running != nil || starting }

    /// Starts the next queued job if the helper is idle.
    public func kick() {
        guard !isBusy, let job = queue.nextQueued else { return }
        starting = true
        let cfg = config()
        var kind: JobKind
        switch job.work {
        case .generate(let g):
            var r = g.request
            r.checkpointDirectory = job.folder.appendingPathComponent("checkpoint")
            r.latentPreview = true
            if let from = r.resumeFrom, !Checkpoint.exists(in: from) { r.resumeFrom = nil }
            kind = .generate(r)
        case .convert(let c, let bits):
            kind = .convert(c, bits: bits)
        }
        let spec = JobSpec(id: job.id, kind: kind, storeRoot: cfg.storeRoot, backend: cfg.backend, buildID: cfg.buildID)
        var state = RunningState(jobID: job.id, eta: ETAModel(calibration: cfg.calibration))
        if case .generate(let r) = kind {
            state.stages = Self.stages(for: r)
            for s in state.stages { state.stageStatus[s] = .waiting }
            if r.promptMode == .fast || r.resumeFrom != nil { state.stageStatus[.rewrite] = .skipped("skipped") }
            if r.noAudio { state.stageStatus[.audioVAE] = .skipped("video only") }
        }
        queue.update(job.id) { $0.state = .running }
        lastSeq[job.id] = nil
        running = state
        Task { [weak self] in
            guard let self else { return }
            do {
                if self.helperInfo == nil { self.helperInfo = try await self.client.hello() }
                try await self.client.start(spec)
                self.starting = false
            } catch {
                self.starting = false
                self.lastError = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                self.end(job.id, state: .failed(message: self.lastError ?? "Could not start", checkpoint: nil))
            }
        }
    }

    /// The stages shown in the stepper (rewrite and audio are listed even when skipped).
    nonisolated public static func stages(for r: GenerationRequest) -> [Stage] {
        [.rewrite, .textEncoder, .transformer, .audioVAE, .videoVAE]
    }

    public func pause(_ id: UUID) {
        guard running?.jobID == id else { return }
        running?.pauseRequested = true
        Task { try? await client.pause(id) }
    }

    /// Cancels a running job (the helper deletes partial files) or removes a waiting one from the queue.
    public func cancel(_ id: UUID) {
        if running?.jobID == id {
            Task { try? await client.cancel(id) }
        } else {
            queue.update(id) { $0.state = .cancelled }
        }
    }

    func end(_ id: UUID, state: JobState) {
        queue.update(id) { $0.state = state }
        if running?.jobID == id { running = nil }
        lastSeq[id] = nil
        if let job = queue.job(id) { onJobEnded?(job) }
        kick()
    }

    func handle(_ event: ClientEvent) {
        switch event {
        case .helperInterrupted, .helperInvalidated:
            helperInfo = nil
            guard let state = running else { starting = false; return }
            let job = queue.job(state.jobID)
            let stageName = job?.lastStage.map(Self.stageTitle) ?? "startup"
            let memory = job?.lastMemoryGB.map { String(format: " at %.1f GB", $0) } ?? ""
            let reason = "The generator stopped during \(stageName)\(memory) — likely out of memory"
            queue.update(state.jobID) {
                $0.interruptions += 1
            }
            starting = false
            running = nil
            // A resumed run of this job starts on a fresh helper whose sequence numbers start again at 1.
            lastSeq[state.jobID] = nil
            queue.update(state.jobID) { $0.state = .interrupted(reason: reason, checkpoint: $0.lastCheckpoint) }
            if let job = queue.job(state.jobID) { onJobEnded?(job) }
            let delay = restartDelay
            Task { [weak self] in
                try? await Task.sleep(for: delay)
                self?.kick()
            }
        case .service(let e):
            if let last = lastSeq[e.jobID], e.seq <= last { return }
            lastSeq[e.jobID] = e.seq
            handle(e)
        }
    }

    func handle(_ e: ServiceEvent) {
        guard var state = running, state.jobID == e.jobID else { return }
        let now = Date()
        switch e.payload {
        case .generation(let g):
            state.eta.handle(g, at: now)
            switch g {
            case .stageStarted(let s):
                state.currentStage = s
                state.progress = nil
                state.stageStatus[s] = .running
                queue.update(e.jobID) { $0.lastStage = s }
            case .progress(_, let done, let total):
                state.progress = (done, total)
            case .stageFinished(let s, let record):
                state.stageStatus[s] = .done(seconds: record.seconds)
                if state.currentStage == s { state.currentStage = nil }
            case .preview(let p):
                state.preview = p
            case .memory(let m):
                state.memory = m
                queue.update(e.jobID) { $0.lastMemoryGB = m.activeGB }
            case .checkpoint(let c):
                queue.update(e.jobID) { $0.lastCheckpoint = c }
            case .resumed(let step):
                state.resumedAtStep = step
                if step > 0 {
                    state.stageStatus[.rewrite] = .skipped("resumed")
                }
            case .warning(let w):
                state.warnings.append(w)
            case .clipSaved(let clip):
                state.savedClip = clip
                if let job = queue.job(e.jobID) { onClipSaved?(job, clip) }
            case .cacheHit(let s):
                state.cached.insert(s)
            case .estimate, .finished, .paused:
                break
            }
            running = state
        case .convertProgress(let message, let fraction):
            state.convertMessage = message
            state.convertFraction = fraction
            running = state
        case .done:
            let video = state.savedClip?.video
            if let job = queue.job(e.jobID) { try? FileManager.default.removeItem(at: job.folder) }
            queue.update(e.jobID) { $0.lastCheckpoint = nil }
            end(e.jobID, state: .done(video: video))
        case .paused(let c):
            end(e.jobID, state: .paused(c))
        case .failed(let message):
            end(e.jobID, state: .failed(message: message, checkpoint: queue.job(e.jobID)?.lastCheckpoint))
        case .cancelled:
            if let job = queue.job(e.jobID) { try? FileManager.default.removeItem(at: job.folder) }
            end(e.jobID, state: .cancelled)
        }
    }

    nonisolated public static func stageTitle(_ s: Stage) -> String {
        switch s {
        case .rewrite: return "Rewrite"
        case .textEncoder: return "Text features"
        case .transformer: return "Denoise"
        case .audioVAE: return "Audio decode"
        case .videoVAE: return "Video decode"
        }
    }
}
