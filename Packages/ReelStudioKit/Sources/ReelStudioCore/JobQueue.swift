// SPDX-License-Identifier: Apache-2.0
// The generation queue: owned by the app (the helper runs one job at a time and keeps no state), persisted to
// queue.json after every change so it survives quitting, and with pause / resume / retry from checkpoints.

import Foundation
import Observation
import SanaPipeline

public enum PromptSource: Codable, Sendable, Equatable {
    /// Plain idea text (rewritten by the job if `promptMode` is .rewrite).
    case idea(String)
    /// The idea plus the rewriter preview the user saw (the job runs the preview text).
    case rewrittenPreview(idea: String, preview: String)
    case structured(StructuredPrompt)

    public var idea: String? {
        switch self {
        case .idea(let s): return s
        case .rewrittenPreview(let idea, _): return idea
        case .structured: return nil
        }
    }

    public var structured: StructuredPrompt? {
        if case .structured(let s) = self { return s }
        return nil
    }
}

public struct GenerationJob: Codable, Sendable, Equatable {
    public var request: GenerationRequest
    public var source: PromptSource
    public var settings: GenerationSettings

    public init(request: GenerationRequest, source: PromptSource, settings: GenerationSettings) {
        self.request = request
        self.source = source
        self.settings = settings
    }
}

public enum JobWork: Codable, Sendable, Equatable {
    case generate(GenerationJob)
    case convert(ModelComponent, bits: Int)
}

public enum JobState: Codable, Sendable, Equatable {
    case queued
    case running
    case paused(CheckpointInfo)
    case interrupted(reason: String, checkpoint: CheckpointInfo?)
    case failed(message: String, checkpoint: CheckpointInfo?)
    case cancelled
    case done(video: URL?)

    public var isFinished: Bool {
        switch self {
        case .cancelled, .done: return true
        default: return false
        }
    }

    public var label: String {
        switch self {
        case .queued: return "Queued"
        case .running: return "Running"
        case .paused(let c): return "Paused after step \(c.step) of \(c.total)"
        case .interrupted(let r, _): return "Stopped: \(r)"
        case .failed(let m, _): return "Failed: \(m)"
        case .cancelled: return "Cancelled"
        case .done: return "Done"
        }
    }

    public var checkpoint: CheckpointInfo? {
        switch self {
        case .paused(let c): return c
        case .interrupted(_, let c), .failed(_, let c): return c
        default: return nil
        }
    }
}

public struct Job: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID
    public var title: String
    public var createdAt: Date
    public var work: JobWork
    public var state: JobState
    /// Folder for checkpoints of this job.
    public var folder: URL
    /// Last stage seen and the memory in use then (for the reason shown when the helper stops).
    public var lastStage: Stage?
    public var lastMemoryGB: Double?
    public var lastCheckpoint: CheckpointInfo?
    /// Times the helper stopped while running this job.
    public var interruptions = 0

    public init(id: UUID = UUID(), title: String, createdAt: Date = Date(), work: JobWork, state: JobState = .queued, folder: URL) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.work = work
        self.state = state
        self.folder = folder
    }

    public var generation: GenerationJob? {
        if case .generate(let g) = work { return g }
        return nil
    }

    /// "Fast · 8 steps · 5 s · 1344×768 · seed 42".
    public var summary: String {
        switch work {
        case .generate(let g):
            let r = g.request
            let mode = r.variant == .base ? "Quality · \(r.numSteps) steps" : "Fast · \(r.numSteps) steps"
            return "\(mode) · \(r.duration) s · \(r.width)×\(r.height) · seed \(r.seed)" + (r.noAudio ? " · video only" : "")
        case .convert(let c, let bits):
            return "Convert \(ModelCatalogue.title(c).lowercased())" + ([.ditFewstep, .ditBase].contains(c) ? " to \(bits)-bit" : "")
        }
    }
}

@MainActor @Observable
public final class JobQueue {
    public private(set) var jobs: [Job] = []
    @ObservationIgnored public let url: URL
    @ObservationIgnored public let jobsFolder: URL

    public init(url: URL, jobsFolder: URL) {
        self.url = url
        self.jobsFolder = jobsFolder
        load()
    }

    var backupURL: URL { url.appendingPathExtension("bak") }

    func load() {
        for candidate in [url, backupURL] {
            if let data = try? Data(contentsOf: candidate), let jobs = try? WireDates.decoder.decode([Job].self, from: data) {
                self.jobs = jobs
                return
            }
        }
    }

    /// Atomic write; the previous good file is kept as `.bak`.
    public func save() {
        let fm = FileManager.default
        try? fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let data = try? WireDates.encoder.encode(jobs) else { return }
        if fm.fileExists(atPath: url.path) {
            try? fm.removeItem(at: backupURL)
            try? fm.copyItem(at: url, to: backupURL)
        }
        try? data.write(to: url, options: .atomic)
    }

    public func job(_ id: UUID) -> Job? { jobs.first { $0.id == id } }

    public func folder(for id: UUID) -> URL { jobsFolder.appendingPathComponent(id.uuidString) }

    @discardableResult
    public func enqueue(_ work: JobWork, title: String, front: Bool = false) -> Job {
        let id = UUID()
        let job = Job(id: id, title: title, work: work, folder: folder(for: id))
        if front, let i = jobs.firstIndex(where: { $0.state == .queued }) { jobs.insert(job, at: i) } else { jobs.append(job) }
        save()
        return job
    }

    public func update(_ id: UUID, _ change: (inout Job) -> Void) {
        guard let i = jobs.firstIndex(where: { $0.id == id }) else { return }
        change(&jobs[i])
        save()
    }

    public func remove(_ id: UUID) {
        guard let job = job(id), job.state != .running else { return }
        jobs.removeAll { $0.id == id }
        try? FileManager.default.removeItem(at: job.folder)
        save()
    }

    /// Reorders the waiting jobs (the running one stays first).
    public func move(_ id: UUID, before other: UUID?) {
        guard let i = jobs.firstIndex(where: { $0.id == id }), jobs[i].state != .running else { return }
        let job = jobs.remove(at: i)
        if let other, let j = jobs.firstIndex(where: { $0.id == other }) { jobs.insert(job, at: j) } else { jobs.append(job) }
        save()
    }

    public var nextQueued: Job? { jobs.first { $0.state == .queued } }
    public var running: Job? { jobs.first { $0.state == .running } }
    public var active: [Job] { jobs.filter { !$0.state.isFinished } }
    public var waitingCount: Int { jobs.filter { $0.state == .queued || $0.state == .running }.count }

    /// After a relaunch: a job left running was stopped with the app.
    public func markInterruptedAtLaunch() {
        for i in jobs.indices where jobs[i].state == .running {
            jobs[i].state = .interrupted(reason: "Reel Studio quit while this job was running", checkpoint: jobs[i].lastCheckpoint)
        }
        save()
    }

    /// Queues a paused, stopped or failed job again, at the front, from its last checkpoint if it has one.
    public func resume(_ id: UUID) {
        guard let i = jobs.firstIndex(where: { $0.id == id }), !jobs[i].state.isFinished, jobs[i].state != .running else { return }
        var job = jobs.remove(at: i)
        if case .generate(var g) = job.work {
            let checkpoint = job.state.checkpoint ?? job.lastCheckpoint
            g.request.resumeFrom = checkpoint.flatMap { Checkpoint.exists(in: $0.directory) ? $0.directory : nil }
            job.work = .generate(g)
        }
        job.state = .queued
        if let j = jobs.firstIndex(where: { $0.state == .queued }) { jobs.insert(job, at: j) } else { jobs.append(job) }
        save()
    }

    /// Resume with spatial tiles and smaller decoder chunks (after an out-of-memory stop in the decoder).
    public func retryWithLowerMemory(_ id: UUID) {
        update(id) { job in
            guard case .generate(var g) = job.work else { return }
            var vae = g.request.vae
            vae.tiling = SpatialTiling()
            vae.chunking.chunk = 2
            vae.convBudgetGB = 0.5
            g.request.vae = vae
            job.work = .generate(g)
        }
        resume(id)
    }

    public func clearFinished() {
        for job in jobs where job.state.isFinished { try? FileManager.default.removeItem(at: job.folder) }
        jobs.removeAll { $0.state.isFinished }
        save()
    }
}

enum WireDates {
    static var encoder: JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys]
        return e
    }

    static var decoder: JSONDecoder {
        JSONDecoder()
    }
}
