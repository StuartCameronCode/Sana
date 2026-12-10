// SPDX-License-Identifier: Apache-2.0
// The app's root state: preferences, this Mac, the model store, the queue and its runner, the library, drafts and
// navigation. The app never runs MLX; generation, conversion and the rewriter run in the GenerationService helper.

import AppKit
import Foundation
import GenerationXPC
import Observation
import ReelStudioCore
import SanaPipeline
import UserNotifications

enum SidebarItem: Hashable {
    case newClip, queue, all, favourites, dialogue
    case collection(UUID)

    var filter: LibraryFilter? {
        switch self {
        case .all: return .all
        case .favourites: return .favourites
        case .dialogue: return .dialogue
        case .collection(let id): return .collection(id)
        default: return nil
        }
    }
}

enum RewriteState: Equatable {
    case idle
    case running(started: Date)
    case failed(String)
}

struct DownloadState: Equatable {
    var message: String
    var fraction: Double?
    var error: String?
}

@MainActor @Observable
final class AppModel {
    static let shared = AppModel()

    nonisolated static let buildID = Bundle.main.object(forInfoDictionaryKey: "ReelStudioBuildID") as? String ?? "dev"
    /// Running inside the hosted unit tests: don't start the queue or touch the user's library.
    nonisolated static let isTesting = ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
        || NSClassFromString("XCTestCase") != nil

    var prefs: AppPreferences {
        didSet {
            guard prefs != oldValue else { return }
            prefs.save()
            if prefs.storeRoot != oldValue.storeRoot { refreshModels() }
            if prefs.outputFolder != oldValue.outputFolder { importClips() }
        }
    }

    let hardware = HardwareInfo.current
    let paths = AppPaths.default
    let queue: JobQueue
    let library: LibraryIndex
    let client: GenerationClient
    let runner: QueueRunner
    let memoryPressure = MemoryPressureMonitor()

    var drafts: Drafts {
        didSet { scheduleDraftSave() }
    }

    var sidebar: SidebarItem? = .newClip {
        didSet { if sidebar != oldValue { openClip = nil } }
    }
    /// The clip shown in Result (over the sidebar's selection).
    var openClip: UUID?
    /// The job shown in Generating (nil: the running one).
    var selectedJob: UUID?

    var componentStatus: [ComponentStatus] = []
    var downloads: [ModelComponent: DownloadState] = [:]
    @ObservationIgnored var downloadTasks: [ModelComponent: Task<Void, Never>] = [:]
    var tokenCounter: PromptTokenCounter?
    var rewrite: RewriteState = .idle
    var calibration = StageCalibration()
    var toast: String?
    var showFirstRun = false
    var exportClip: UUID?
    /// Settings window state (so the tour and buttons elsewhere can open a pane or a licence).
    var settingsTab = "general"
    var settingsLicence: LicenceID?
    /// Shows the menu-bar extra's content in a sheet (screenshot tour only).
    var menuBarPreview = false
    @ObservationIgnored var openSettingsAction: (() -> Void)?
    @ObservationIgnored var openWindowAction: ((String) -> Void)?
    @ObservationIgnored var draftSave: Task<Void, Never>?
    @ObservationIgnored var toastTask: Task<Void, Never>?
    /// Set by the first `start()`; later windows (Cmd-N, menu bar) must not mark the running job interrupted.
    @ObservationIgnored var started = false

    init() {
        var prefs = AppPreferences.load()
        #if !DEBUG
        // The demo backend is a development aid; Release builds use it only when launched with -ReelStudioDemoBackend YES.
        if !UserDefaults.standard.bool(forKey: "ReelStudioDemoBackend") { prefs.backend = .real }
        #endif
        if Self.isTesting { prefs.backend = .demo }
        self.prefs = prefs
        let paths = AppPaths.default
        try? FileManager.default.createDirectory(at: paths.support, withIntermediateDirectories: true)
        queue = JobQueue(url: Self.isTesting ? FileManager.default.temporaryDirectory.appendingPathComponent("rs-test-queue.json") : paths.queue,
                         jobsFolder: paths.jobs)
        let container = (try? LibraryIndex.makeContainer(inMemory: Self.isTesting))
            ?? (try! LibraryIndex.makeContainer(inMemory: true))
        library = LibraryIndex(container: container)
        client = GenerationClient(buildID: Self.buildID)
        drafts = Drafts.load(paths.drafts)
        runner = QueueRunner(queue: queue, client: client) {
            QueueConfig(storeRoot: ModelStore.defaultRoot, backend: .real, buildID: AppModel.buildID)
        }
        runner.config = { [unowned self] in
            QueueConfig(storeRoot: self.prefs.storeRoot, backend: self.prefs.backend, buildID: Self.buildID, calibration: self.calibration)
        }
        runner.onClipSaved = { [unowned self] job, clip in self.clipSaved(job, clip) }
        runner.onJobEnded = { [unowned self] job in self.jobEnded(job) }
    }

    /// Called once when the first window appears.
    func start() {
        guard !Self.isTesting, !started else { return }
        started = true
        queue.markInterruptedAtLaunch()
        refreshModels()
        importClips()
        memoryPressure.start()
        runner.start()
        loadTokenCounter()
        let ready = ModelCatalogue.required.allSatisfy { c in componentStatus.first { $0.component == c }.map(isReady) ?? false }
        showFirstRun = !(ready && prefs.acknowledgedTerritoryNotice)
        if UserDefaults.standard.bool(forKey: "ReelStudioTour"), let sandbox = AppPaths.sandbox {
            showFirstRun = false
            Task { await runTour(dir: sandbox.appendingPathComponent("tour")) }
            return
        }
        if prefs.notifications {
            UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
        }
    }

    var store: ModelStore { ModelStore(root: prefs.storeRoot) }

    var gate: CapabilityGate {
        let store = self.store
        return CapabilityGate(hardware: hardware, overrides: prefs.overrides) { store.readiness(for: $0) }
    }

    // MARK: Models

    func refreshModels() {
        componentStatus = store.status()
    }

    func status(_ c: ModelComponent) -> ComponentStatus? { componentStatus.first { $0.component == c } }

    func isReady(_ s: ComponentStatus) -> Bool {
        switch s.component {
        case .ditFewstep, .ditBase:
            let bits = gate.tier.defaultBits
            return bits == 16 ? s.source != .missing : s.converted["\(s.component == .ditFewstep ? "fewstep" : "base")-\(bits)bit"] == true
        case .audioVAE, .videoVAE: return s.converted.values.contains(true)
        case .textEncoder, .rewriter: return s.source != .missing
        }
    }

    var rewriterAvailable: Bool { store.rewriterFolder("small") != nil }

    func loadTokenCounter() {
        guard let folder = store.textEncoderFolder else { return }
        Task {
            self.tokenCounter = try? await PromptTokenCounter.load(folder: folder)
        }
    }

    func tokens(_ prompt: String) -> Int? {
        guard let counter = tokenCounter, !prompt.isEmpty else { return nil }
        return try? counter.count(prompt)
    }

    func accept(_ licence: LicenceID) {
        do { _ = try store.accept(licence) } catch { show("Could not save the acceptance: \(error.localizedDescription)") }
        refreshModels()
    }

    func revoke(_ licence: LicenceID) {
        try? store.revoke(licence)
        refreshModels()
    }

    func download(_ c: ModelComponent) {
        guard downloadTasks[c] == nil else { return }
        let store = self.store
        downloads[c] = DownloadState(message: "Starting…", fraction: nil)
        downloadTasks[c] = Task { [weak self] in
            do {
                try await store.download(c, log: { line in
                    Task { @MainActor in self?.downloads[c]?.message = line.trimmingCharacters(in: .whitespaces) }
                }, progress: { file, done, total in
                    Task { @MainActor in
                        self?.downloads[c] = DownloadState(
                            message: (file as NSString).lastPathComponent, fraction: total.map { Double(done) / Double(max(1, $0)) })
                    }
                })
                self?.downloads[c] = nil
            } catch is CancellationError {
                self?.downloads[c] = nil
            } catch {
                self?.downloads[c] = DownloadState(message: "Failed", fraction: nil, error: (error as? SanaError)?.message ?? error.localizedDescription)
            }
            self?.downloadTasks[c] = nil
            self?.refreshModels()
            if c == .textEncoder { self?.loadTokenCounter() }
        }
    }

    func cancelDownload(_ c: ModelComponent) {
        downloadTasks[c]?.cancel()
    }

    func convert(_ c: ModelComponent, bits: Int) {
        if queue.active.contains(where: { $0.work == .convert(c, bits: bits) }) { return }
        queue.enqueue(.convert(c, bits: bits), title: "Convert \(ModelCatalogue.title(c).lowercased())")
        runner.kick()
        show("Conversion queued — it runs in the generator helper.")
    }

    // MARK: Library

    func importClips() {
        guard !Self.isTesting else { return }
        library.importSidecars(in: prefs.outputFolder)
        recalibrate()
    }

    func recalibrate() {
        calibration = StageCalibration.fit(history: library.calibrationHistory(hardware: hardware))
    }

    func clipSaved(_ job: Job, _ clip: ClipResult) {
        guard let record = try? library.add(sidecarAt: clip.sidecar, video: clip.video, title: job.title, source: job.generation?.source)
        else { return }
        recalibrate()
        if sidebar == .queue && (selectedJob == nil || selectedJob == job.id) { openClip = record.id }
        notify("Clip ready", record.title)
    }

    func jobEnded(_ job: Job) {
        switch job.state {
        case .interrupted(let reason, _), .failed(let reason, _):
            notify("Generation stopped", "\(job.title): \(reason)")
        case .done where job.generation == nil:
            refreshModels()
            show("\(job.title): done")
        default:
            break
        }
        if case .convert = job.work { refreshModels() }
    }

    func notify(_ title: String, _ body: String) {
        guard prefs.notifications, !Self.isTesting, !NSApp.isActive else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil))
    }

    func show(_ message: String) {
        toast = message
        toastTask?.cancel()
        toastTask = Task {
            try? await Task.sleep(for: .seconds(4))
            if !Task.isCancelled { self.toast = nil }
        }
    }

    // MARK: Drafts and generation

    func scheduleDraftSave() {
        draftSave?.cancel()
        let drafts = self.drafts
        let url = paths.drafts
        guard !Self.isTesting else { return }
        draftSave = Task.detached {
            try? await Task.sleep(for: .milliseconds(600))
            if !Task.isCancelled { drafts.save(url) }
        }
    }

    /// The preview text if it belongs to the current idea.
    var currentPreview: String? {
        guard let p = drafts.rewrittenPreview, drafts.rewrittenFor == drafts.idea else { return nil }
        return p
    }

    /// The prompt that runs, its mode and its source.
    func effectivePrompt() -> (prompt: String, mode: PromptMode, source: PromptSource)? {
        if drafts.structuredMode {
            return (drafts.structured.serialize(), .fast, .structured(drafts.structured))
        }
        let idea = drafts.idea.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !idea.isEmpty else { return nil }
        if let preview = currentPreview { return (preview, .fast, .rewrittenPreview(idea: idea, preview: preview)) }
        if prefs.rewriterEnabled && rewriterAvailable && AVPrompt.parse(idea) == nil { return (idea, .rewrite, .idea(idea)) }
        return (idea, .fast, .idea(idea))
    }

    /// Text shown in the token meter (the rewrite isn't known until it runs).
    var meterPrompt: String {
        if drafts.structuredMode { return drafts.structured.serialize() }
        return currentPreview ?? AVPrompt.format(drafts.idea)
    }

    /// Why Generate is disabled, or nil.
    var generateBlocker: String? {
        if drafts.structuredMode {
            if let first = drafts.structured.validate().first { return first }
        } else if drafts.idea.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return "Describe the clip first."
        }
        if case .running = rewrite { return "Waiting for the rewrite preview…" }
        if let n = tokens(meterPrompt), n > 1024 { return "The prompt is \(n) tokens; the model reads at most 1,024." }
        return gate.blockingReason(gate.normalized(drafts.settings))
    }

    /// Next `NNNN_seedS` stem, counting the clip folder and stems already queued.
    func nextStem(seed: UInt64) -> String {
        var n = Int(ClipNaming.nextStem(in: prefs.outputFolder, seed: seed).prefix(4)) ?? 0
        for job in queue.jobs {
            if let stem = job.generation?.request.fileStem, let k = Int(stem.prefix(4)) { n = max(n, k + 1) }
        }
        return String(format: "%04d_seed%llu", n, seed)
    }

    func generate() {
        guard generateBlocker == nil, let (prompt, mode, source) = effectivePrompt() else { return }
        let settings = gate.normalized(drafts.settings)
        let request = settings.request(
            prompt: prompt, promptMode: mode, tier: gate.tier, overrides: prefs.overrides, outputDirectory: prefs.outputFolder,
            fileStem: nextStem(seed: settings.seed))
        let title = LibraryIndex.title(for: source.structured, idea: source.idea ?? "", modelPrompt: prompt)
        enqueue(request, source: source, settings: settings, title: title)
    }

    func enqueue(_ request: GenerationRequest, source: PromptSource, settings: GenerationSettings, title: String, navigate: Bool = true) {
        let busy = runner.isBusy
        let job = queue.enqueue(.generate(GenerationJob(request: request, source: source, settings: settings)), title: title)
        runner.kick()
        if navigate && !busy {
            sidebar = .queue
            selectedJob = job.id
        } else {
            show("Queued “\(title)” — \(queue.waitingCount) in the queue.")
        }
    }

    func requestRewritePreview() {
        let idea = drafts.idea.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !idea.isEmpty, !runner.isBusy else { return }
        if case .running = rewrite { return }
        rewrite = .running(started: Date())
        let original = drafts.idea
        let request = RewriteRequest(prompt: idea, duration: Double(drafts.settings.length), storeRoot: prefs.storeRoot, backend: prefs.backend)
        Task {
            do {
                let result = try await client.rewrite(request)
                // Attach the preview only to the idea it was made from (the user may have edited it meanwhile).
                if drafts.idea == original {
                    drafts.rewrittenPreview = result.modelPrompt
                    drafts.rewrittenFor = original
                }
                rewrite = .idle
            } catch {
                rewrite = .failed((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
            }
        }
    }

    // MARK: Clip actions

    func settings(from r: GenerationRequest) -> GenerationSettings {
        var s = GenerationSettings()
        s.mode = r.variant == .base ? .quality30 : (r.numSteps <= 4 ? .fast4 : .fast8)
        s.length = GenerationSettings.lengths.contains(r.duration) ? r.duration : 5
        s.frame = FramePreset.allCases.first { $0.size.width == r.width && $0.size.height == r.height } ?? .landscape
        s.seed = r.seed
        s.audio = !r.noAudio
        s.codec = r.codec
        if r.noAudio { s.mode = .fast8 }
        return s
    }

    func variations(of clip: ClipRecord, count: Int = 4) {
        guard var r = clip.request else { return }
        r.prompts = [clip.modelPrompt]
        r.promptMode = .fast
        r.resumeFrom = nil
        r.checkpointDirectory = nil
        r.outputDirectory = prefs.outputFolder
        let base = r.seed
        for i in 1 ... count {
            var v = r
            v.seed = base &+ UInt64(i)
            v.fileStem = nextStem(seed: v.seed)
            enqueue(v, source: .rewrittenPreview(idea: clip.idea, preview: clip.modelPrompt), settings: settings(from: v),
                    title: "\(clip.title) · seed \(v.seed)", navigate: false)
        }
        show("Queued \(count) variations with new seeds.")
    }

    func rerunQuality(_ clip: ClipRecord) {
        guard let old = clip.request else { return }
        var s = settings(from: old)
        s.mode = .quality30
        s.audio = true
        if let reason = gate.mode(.quality30, s).reason { return show(reason) }
        let r = s.request(prompt: clip.modelPrompt, promptMode: .fast, tier: gate.tier, overrides: prefs.overrides,
                          outputDirectory: prefs.outputFolder, fileStem: nextStem(seed: s.seed))
        enqueue(r, source: .rewrittenPreview(idea: clip.idea, preview: clip.modelPrompt), settings: s, title: "\(clip.title) · Quality")
    }

    func editAndRegenerate(_ clip: ClipRecord) {
        if let r = clip.request { drafts.settings = settings(from: r) }
        if let s = clip.structured {
            drafts.structured = s
            drafts.structuredMode = true
        } else if AVPrompt.parse(clip.idea) != nil || clip.idea == clip.modelPrompt {
            drafts.structured = StructuredPrompt.parse(clip.modelPrompt, durationSeconds: drafts.settings.length)
            drafts.structuredMode = true
        } else {
            drafts.idea = clip.idea
            drafts.rewrittenPreview = clip.modelPrompt
            drafts.rewrittenFor = clip.idea
            drafts.structuredMode = false
        }
        sidebar = .newClip
    }

    func reveal(_ url: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    // MARK: Queue actions

    var displayedJob: Job? {
        if let id = selectedJob, let job = queue.job(id) { return job }
        return queue.running ?? queue.active.first
    }

    func pauseCurrent() {
        if let id = runner.running?.jobID { runner.pause(id) }
    }

    func cancelCurrent() {
        if let id = runner.running?.jobID { runner.cancel(id) }
    }

    func resume(_ id: UUID) {
        queue.resume(id)
        runner.kick()
    }

    func retryLowerMemory(_ id: UUID) {
        queue.retryWithLowerMemory(id)
        runner.kick()
    }

    func restartHelper() {
        // Restarting drops the connection without an interruption event, so the runner would wait forever.
        guard !runner.isBusy else { return show("Pause or cancel the running job before restarting the helper.") }
        client.restart()
        show("The generator helper will restart with the next job.")
    }
}
