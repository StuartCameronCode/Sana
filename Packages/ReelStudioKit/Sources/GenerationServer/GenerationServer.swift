// SPDX-License-Identifier: Apache-2.0
// Helper side of the XPC connection: runs one job at a time, streams its events (with sequence numbers and a
// memory sample every second), and turns pause, cancel and errors into terminal events.

import Foundation
import GenerationXPC
import MLX
import SanaPipeline

public final class GenerationServer: NSObject, GenerationServiceXPC, @unchecked Sendable {
    public let buildID: String
    let makeBackend: @Sendable (Backend) -> GenerationBackend
    let memoryInterval: Double
    let lock = NSLock()
    var backends: [Backend: GenerationBackend] = [:]
    var current: (id: UUID, task: Task<Void, Never>, control: GenerationControl)?
    var seq: [UUID: Int] = [:]
    /// Where events go (the connection's client proxy); tests can capture them instead.
    var sendEvent: (@Sendable (Data) -> Void)?

    public init(buildID: String, memoryInterval: Double = 1, makeBackend: @escaping @Sendable (Backend) -> GenerationBackend) {
        self.buildID = buildID
        self.memoryInterval = memoryInterval
        self.makeBackend = makeBackend
    }

    public static func defaultBackends(_ backend: Backend) -> GenerationBackend {
        switch backend {
        case .real: return RealBackend()
        case .demo: return DemoBackend()
        }
    }

    func backend(_ kind: Backend) -> GenerationBackend {
        lock.withLock {
            if let b = backends[kind] { return b }
            let b = makeBackend(kind)
            backends[kind] = b
            return b
        }
    }

    /// The connection this server answers (weak: the connection owns the server).
    public private(set) weak var connection: NSXPCConnection?

    func attach(_ connection: NSXPCConnection) {
        self.connection = connection
        nonisolated(unsafe) let proxy = connection.remoteObjectProxyWithErrorHandler { _ in } as? GenerationClientXPC
        sendEvent = { data in proxy?.event(data) }
    }

    /// The app went away: stop the running job (its partial files are deleted).
    func connectionClosed() {
        let job = lock.withLock { current }
        job?.task.cancel()
    }

    var busyJobID: UUID? { lock.withLock { current?.id } }
    public var busyJobIDForTesting: UUID? { busyJobID }

    func send(_ jobID: UUID, _ payload: ServicePayload) {
        lock.withLock {
            let n = (seq[jobID] ?? 0) + 1
            seq[jobID] = n
            if let data = try? WireCoding.encode(ServiceEvent(jobID: jobID, seq: n, payload: payload)) { sendEvent?(data) }
        }
    }

    // MARK: GenerationServiceXPC

    public func hello(_ client: Data, reply: @escaping (Data?, NSError?) -> Void) {
        let probe = MLXArray([Float(1), 2]) + 1
        eval(probe)
        let ok = probe.sum().item(Float.self) == 5
        let info = ServiceInfo(
            pid: ProcessInfo.processInfo.processIdentifier, buildID: buildID,
            versions: ["SanaVideoMLX": SanaVideoMLX.version, "os": ProcessInfo.processInfo.operatingSystemVersionString],
            hardware: .current, mlxOK: ok)
        reply(try? WireCoding.encode(info), nil)
    }

    public func start(_ job: Data, reply: @escaping (NSError?) -> Void) {
        let spec: JobSpec
        do { spec = try WireCoding.decode(JobSpec.self, from: job) } catch {
            return reply(ServiceError("Bad job: \(error.localizedDescription)").nsError)
        }
        if spec.buildID != buildID {
            return reply(ServiceError("The helper is from another build; restart it.").nsError)
        }
        let control = GenerationControl()
        let runner = backend(spec.backend)
        var accepted = false
        lock.lock()
        if current == nil {
            let task: Task<Void, Never> = Task.detached(priority: .userInitiated) { [weak self] () async -> Void in
                await self?.run(spec, backend: runner, control: control)
            }
            current = (id: spec.id, task: task, control: control)
            accepted = true
        }
        lock.unlock()
        reply(accepted ? nil : ServiceError("The helper is already running a job.").nsError)
    }

    func run(_ spec: JobSpec, backend: GenerationBackend, control: GenerationControl) async {
        let activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "Generating a clip")
        let id = spec.id
        let interval = Int(memoryInterval * 1000)
        let sampler: Task<Void, Never> = Task.detached { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(interval))
                if Task.isCancelled { break }
                let snapshot: MemorySnapshot = backend.memory()
                self?.send(id, ServicePayload.generation(GenerationEvent.memory(snapshot)))
            }
        }
        let store = ModelStore(root: spec.storeRoot)
        var terminal: ServicePayload
        do {
            switch spec.kind {
            case .generate(let request):
                _ = try await backend.generate(request, store: store, control: control) { [weak self] event in
                    self?.send(id, .generation(event))
                }
            case .convert(let component, let bits):
                try await backend.convert(component, bits: bits, store: store) { [weak self] message, fraction in
                    self?.send(id, .convertProgress(message: message, fraction: fraction))
                }
            }
            terminal = .done
        } catch let paused as GenerationPaused {
            terminal = .paused(paused.checkpoint)
        } catch {
            terminal = error is CancellationError || Task.isCancelled ? .cancelled : .failed(ServiceError(error).message)
        }
        sampler.cancel()
        await sampler.value
        ProcessInfo.processInfo.endActivity(activity)
        // Free the slot before the last event, so the app can start the next job as soon as it sees it.
        lock.withLock {
            let n = (seq[id] ?? 0) + 1
            seq[id] = nil
            current = nil
            if let data = try? WireCoding.encode(ServiceEvent(jobID: id, seq: n, payload: terminal)) { sendEvent?(data) }
        }
    }

    public func pause(_ jobID: String, reply: @escaping (NSError?) -> Void) {
        let job = lock.withLock { current }
        guard let job, job.id.uuidString == jobID else { return reply(ServiceError("That job is not running.").nsError) }
        job.control.requestPause()
        reply(nil)
    }

    public func cancel(_ jobID: String, reply: @escaping (NSError?) -> Void) {
        let job = lock.withLock { current }
        guard let job, job.id.uuidString == jobID else { return reply(nil) }  // already over
        job.task.cancel()
        reply(nil)
    }

    public func rewrite(_ request: Data, reply: @escaping (Data?, NSError?) -> Void) {
        let r: RewriteRequest
        do { r = try WireCoding.decode(RewriteRequest.self, from: request) } catch {
            return reply(nil, ServiceError("Bad request: \(error.localizedDescription)").nsError)
        }
        if busyJobID != nil {
            return reply(nil, ServiceError("The rewriter preview is available when the queue is idle.").nsError)
        }
        let runner = backend(r.backend)
        let box = UncheckedBox(reply)
        Task.detached(priority: .userInitiated) {
            do { box.value(try WireCoding.encode(try await runner.rewrite(r)), nil) } catch {
                box.value(nil, ServiceError(error).nsError)
            }
        }
    }

    public func status(reply: @escaping (Data?) -> Void) {
        let busy = busyJobID
        let all = lock.withLock { Array(backends.values) }
        let box = UncheckedBox(reply)
        Task.detached {
            var loaded = false
            for b in all where await b.rewriterLoaded { loaded = true }
            box.value(try? WireCoding.encode(ServiceStatus(busyJobID: busy, rewriterLoaded: loaded)))
        }
    }

    public func unloadIdleModels(reply: @escaping () -> Void) {
        let all = lock.withLock { Array(backends.values) }
        let box = UncheckedBox(reply)
        Task.detached {
            for b in all { await b.unload() }
            box.value()
        }
    }

    public func crashForTesting(_ how: String) {
        // Internal experiment: lets the app (Advanced › Crash helper) and tests check crash recovery.
        switch how {
        case "exit": exit(9)
        case "abort": abort()
        case "hang": while true { sleep(1) }
        default: break
        }
    }
}

/// Accepts connections in the XPC service (one `GenerationServer` per connection; the app opens one).
public final class GenerationListenerDelegate: NSObject, NSXPCListenerDelegate, @unchecked Sendable {
    let buildID: String
    let makeBackend: @Sendable (Backend) -> GenerationBackend
    let memoryInterval: Double
    public private(set) var servers: [GenerationServer] = []

    public init(buildID: String, memoryInterval: Double = 1, makeBackend: @escaping @Sendable (Backend) -> GenerationBackend = GenerationServer.defaultBackends) {
        self.buildID = buildID
        self.memoryInterval = memoryInterval
        self.makeBackend = makeBackend
    }

    public func listener(_ listener: NSXPCListener, shouldAcceptNewConnection connection: NSXPCConnection) -> Bool {
        let server = GenerationServer(buildID: buildID, memoryInterval: memoryInterval, makeBackend: makeBackend)
        connection.exportedInterface = XPCInterfaces.service()
        connection.exportedObject = server
        connection.remoteObjectInterface = XPCInterfaces.client()
        server.attach(connection)
        connection.invalidationHandler = { [weak server] in server?.connectionClosed() }
        connection.resume()
        servers.append(server)
        return true
    }
}

/// Carries an XPC reply block (not Sendable, but safe to call once from any thread) into a task.
struct UncheckedBox<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
