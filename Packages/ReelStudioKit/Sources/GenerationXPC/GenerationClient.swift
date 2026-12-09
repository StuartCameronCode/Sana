// SPDX-License-Identifier: Apache-2.0
// App side of the XPC connection: async calls with timeouts, events as an AsyncStream, and reconnection after
// the helper was interrupted (crashed, killed for memory) or invalidated.

import Foundation
import SanaPipeline

public enum ClientEvent: Sendable, Equatable {
    case service(ServiceEvent)
    /// The helper process went away (crash, jetsam, OOM). The next call starts a new one.
    case helperInterrupted
    /// The connection can no longer be used (e.g. the service is missing). The next call makes a new connection.
    case helperInvalidated
}

/// What the app needs from the helper (the real client, or fakes in tests).
public protocol GenerationClientProtocol: AnyObject, Sendable {
    var events: AsyncStream<ClientEvent> { get }
    func hello() async throws -> ServiceInfo
    func start(_ job: JobSpec) async throws
    func pause(_ jobID: UUID) async throws
    func cancel(_ jobID: UUID) async throws
    func rewrite(_ request: RewriteRequest) async throws -> RewriteResult
    func status() async throws -> ServiceStatus
    func unloadIdleModels() async
    func crashForTesting(_ how: String)
    /// Drops the connection so the next call starts a fresh helper.
    func restart()
}

/// Receives the helper's events (exported to the helper).
final class ClientReceiver: NSObject, GenerationClientXPC, @unchecked Sendable {
    let continuation: AsyncStream<ClientEvent>.Continuation
    init(_ continuation: AsyncStream<ClientEvent>.Continuation) { self.continuation = continuation }

    func event(_ envelope: Data) {
        if let event = try? WireCoding.decode(ServiceEvent.self, from: envelope) {
            continuation.yield(.service(event))
        }
    }
}

/// Resumes a continuation exactly once (reply, error handler and timeout race).
final class Once<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<T, Error>?
    init(_ c: CheckedContinuation<T, Error>) { continuation = c }
    func resume(_ result: Result<T, Error>) {
        let c: CheckedContinuation<T, Error>? = lock.withLock {
            defer { continuation = nil }
            return continuation
        }
        c?.resume(with: result)
    }
}

public final class GenerationClient: GenerationClientProtocol, @unchecked Sendable {
    public let events: AsyncStream<ClientEvent>
    let continuation: AsyncStream<ClientEvent>.Continuation
    let makeConnection: @Sendable () -> NSXPCConnection
    let buildID: String
    private let lock = NSLock()
    private var connection: NSXPCConnection?
    private var generation = 0

    /// `makeConnection` defaults to the app's embedded service; tests pass an anonymous listener's endpoint.
    public init(buildID: String, makeConnection: (@Sendable () -> NSXPCConnection)? = nil) {
        (events, continuation) = AsyncStream.makeStream(of: ClientEvent.self, bufferingPolicy: .unbounded)
        self.buildID = buildID
        self.makeConnection = makeConnection ?? { NSXPCConnection(serviceName: GenerationServiceName.bundleID) }
    }

    deinit {
        connection?.invalidate()
        continuation.finish()
    }

    func currentConnection() -> NSXPCConnection {
        lock.withLock {
            if let connection { return connection }
            let c = makeConnection()
            generation += 1
            let mine = generation
            c.remoteObjectInterface = XPCInterfaces.service()
            c.exportedInterface = XPCInterfaces.client()
            c.exportedObject = ClientReceiver(continuation)
            let cont = continuation
            c.interruptionHandler = { [weak self] in
                // The helper died; the connection object stays usable and relaunches it on the next message, but we
                // drop it so a new helper starts clean.
                self?.drop(mine)
                cont.yield(.helperInterrupted)
            }
            c.invalidationHandler = { [weak self] in
                self?.drop(mine)
                cont.yield(.helperInvalidated)
            }
            c.resume()
            connection = c
            return c
        }
    }

    func drop(_ which: Int) {
        let old: NSXPCConnection? = lock.withLock {
            guard which == generation, let c = connection else { return nil }
            connection = nil
            return c
        }
        old?.interruptionHandler = nil
        old?.invalidationHandler = nil
        old?.invalidate()
    }

    public func restart() {
        let old: NSXPCConnection? = lock.withLock {
            defer { connection = nil }
            return connection
        }
        old?.interruptionHandler = nil
        old?.invalidationHandler = nil
        old?.invalidate()
    }

    /// One XPC call with a reply, an error handler and a timeout.
    func call<T: Sendable>(
        timeout: Double, _ body: @escaping (GenerationServiceXPC, Once<T>) -> Void
    ) async throws -> T {
        let c = currentConnection()
        return try await withCheckedThrowingContinuation { (k: CheckedContinuation<T, Error>) in
            let once = Once(k)
            let proxy = c.remoteObjectProxyWithErrorHandler { error in
                once.resume(.failure(ServiceError("The generator helper is not reachable: \(error.localizedDescription)")))
            }
            guard let service = proxy as? GenerationServiceXPC else {
                once.resume(.failure(ServiceError("The generator helper has the wrong interface.")))
                return
            }
            if timeout > 0 {
                DispatchQueue.global().asyncAfter(deadline: .now() + timeout) {
                    once.resume(.failure(ServiceError("The generator helper did not answer within \(Int(timeout)) s.")))
                }
            }
            body(service, once)
        }
    }

    public func hello() async throws -> ServiceInfo {
        let hello = try WireCoding.encode(ClientHello(buildID: buildID))
        let info: ServiceInfo = try await call(timeout: 20) { s, once in
            s.hello(hello) { data, error in
                if let error { return once.resume(.failure(ServiceError(error.localizedDescription))) }
                do { once.resume(.success(try WireCoding.decode(ServiceInfo.self, from: data ?? Data()))) } catch {
                    once.resume(.failure(error))
                }
            }
        }
        if info.buildID != buildID {
            restart()
            throw ServiceError("The generator helper is from another build (\(info.buildID)); restarted it.")
        }
        return info
    }

    func simple(timeout: Double, _ body: @escaping (GenerationServiceXPC, @escaping (NSError?) -> Void) -> Void) async throws {
        let _: Bool = try await call(timeout: timeout) { s, once in
            body(s) { error in
                if let error { once.resume(.failure(ServiceError(error.localizedDescription))) } else { once.resume(.success(true)) }
            }
        }
    }

    public func start(_ job: JobSpec) async throws {
        let data = try WireCoding.encode(job)
        try await simple(timeout: 30) { s, reply in s.start(data, reply: reply) }
    }

    public func pause(_ jobID: UUID) async throws {
        try await simple(timeout: 10) { s, reply in s.pause(jobID.uuidString, reply: reply) }
    }

    public func cancel(_ jobID: UUID) async throws {
        try await simple(timeout: 10) { s, reply in s.cancel(jobID.uuidString, reply: reply) }
    }

    public func rewrite(_ request: RewriteRequest) async throws -> RewriteResult {
        let data = try WireCoding.encode(request)
        return try await call(timeout: 300) { s, once in
            s.rewrite(data) { data, error in
                if let error { return once.resume(.failure(ServiceError(error.localizedDescription))) }
                do { once.resume(.success(try WireCoding.decode(RewriteResult.self, from: data ?? Data()))) } catch {
                    once.resume(.failure(error))
                }
            }
        }
    }

    public func status() async throws -> ServiceStatus {
        try await call(timeout: 10) { s, once in
            s.status { data in
                do { once.resume(.success(try WireCoding.decode(ServiceStatus.self, from: data ?? Data()))) } catch {
                    once.resume(.failure(error))
                }
            }
        }
    }

    public func unloadIdleModels() async {
        let _: Bool? = try? await call(timeout: 10) { s, once in s.unloadIdleModels { once.resume(.success(true)) } }
    }

    public func crashForTesting(_ how: String) {
        let c = currentConnection()
        (c.remoteObjectProxyWithErrorHandler { _ in } as? GenerationServiceXPC)?.crashForTesting(how)
    }
}
