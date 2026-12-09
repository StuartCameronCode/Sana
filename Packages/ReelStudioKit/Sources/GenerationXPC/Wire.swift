// SPDX-License-Identifier: Apache-2.0
// Wire protocol between Reel Studio and its GenerationService XPC helper. Every payload is a JSON-encoded Codable
// envelope passed as `Data`, so the Phase 3 types cross unchanged and no NSSecureCoding class lists are needed.

import Foundation
import SanaPipeline

public enum GenerationServiceName {
    public static let bundleID = "local.video25mac.ReelStudio.GenerationService"
}

/// Which pipeline the helper runs: the real models, or a fast synthetic one (UI work, tests, screenshots).
public enum Backend: String, Codable, Sendable, CaseIterable {
    case real, demo
}

public enum JobKind: Codable, Sendable, Equatable {
    case generate(GenerationRequest)
    /// Convert a downloaded component (DiT bits 8 or 4; VAEs ignore bits).
    case convert(ModelComponent, bits: Int)
}

public struct JobSpec: Codable, Sendable, Equatable {
    public var v = 1
    public var id: UUID
    public var kind: JobKind
    public var storeRoot: URL
    public var backend: Backend
    public var buildID: String

    public init(id: UUID = UUID(), kind: JobKind, storeRoot: URL, backend: Backend = .real, buildID: String) {
        self.id = id
        self.kind = kind
        self.storeRoot = storeRoot
        self.backend = backend
        self.buildID = buildID
    }
}

public enum ServicePayload: Codable, Sendable, Equatable {
    case generation(GenerationEvent)
    case convertProgress(message: String, fraction: Double?)
    /// The job finished (after `.generation(.finished)` for generation jobs).
    case done
    /// The job stopped after a step because a pause was requested (a `.generation(.paused)` event came first).
    case paused(CheckpointInfo)
    case failed(String)
    case cancelled
}

public struct ServiceEvent: Codable, Sendable, Equatable {
    public var v = 1
    public var jobID: UUID
    public var seq: Int
    public var payload: ServicePayload

    public init(jobID: UUID, seq: Int, payload: ServicePayload) {
        self.jobID = jobID
        self.seq = seq
        self.payload = payload
    }

    /// True for the last event of a job.
    public var isTerminal: Bool {
        switch payload {
        case .done, .paused, .failed, .cancelled: return true
        default: return false
        }
    }
}

public struct ClientHello: Codable, Sendable, Equatable {
    public var buildID: String
    public init(buildID: String) { self.buildID = buildID }
}

public struct ServiceInfo: Codable, Sendable, Equatable {
    public var pid: Int32
    public var buildID: String
    public var versions: [String: String]
    public var hardware: HardwareInfo
    /// A tiny MLX computation succeeded in the helper (the Metal library was found).
    public var mlxOK: Bool

    public init(pid: Int32, buildID: String, versions: [String: String], hardware: HardwareInfo, mlxOK: Bool) {
        self.pid = pid
        self.buildID = buildID
        self.versions = versions
        self.hardware = hardware
        self.mlxOK = mlxOK
    }
}

public struct RewriteRequest: Codable, Sendable, Equatable {
    public var prompt: String
    public var duration: Double
    public var storeRoot: URL
    public var rewriter: String
    public var backend: Backend

    public init(prompt: String, duration: Double, storeRoot: URL, rewriter: String = "small", backend: Backend = .real) {
        self.prompt = prompt
        self.duration = duration
        self.storeRoot = storeRoot
        self.rewriter = rewriter
        self.backend = backend
    }
}

public struct RewriteResult: Codable, Sendable, Equatable {
    public var modelPrompt: String
    public var seconds: Double
    public init(modelPrompt: String, seconds: Double) {
        self.modelPrompt = modelPrompt
        self.seconds = seconds
    }
}

public struct ServiceStatus: Codable, Sendable, Equatable {
    public var busyJobID: UUID?
    public var rewriterLoaded: Bool
    public init(busyJobID: UUID?, rewriterLoaded: Bool) {
        self.busyJobID = busyJobID
        self.rewriterLoaded = rewriterLoaded
    }
}

/// JSON coding shared by both sides.
public enum WireCoding {
    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(value)
    }

    public static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(type, from: data)
    }
}

/// An error that crossed the connection (its message is the helper's, unchanged).
public struct ServiceError: Error, LocalizedError, Sendable, Equatable {
    public var message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }

    public static let domain = "local.video25mac.GenerationService"

    public var nsError: NSError {
        NSError(domain: Self.domain, code: 1, userInfo: [NSLocalizedDescriptionKey: message])
    }

    public init(_ error: Error) {
        if let e = error as? ServiceError { self = e; return }
        if let e = error as? SanaError { self.init(e.message); return }
        self.init((error as NSError).localizedDescription)
    }
}

/// Methods of the helper (app → helper).
@objc public protocol GenerationServiceXPC {
    /// `ClientHello` → `ServiceInfo`.
    func hello(_ client: Data, reply: @escaping (Data?, NSError?) -> Void)
    /// `JobSpec`; replies when the job has started (events follow through `GenerationClientXPC`).
    func start(_ job: Data, reply: @escaping (NSError?) -> Void)
    func pause(_ jobID: String, reply: @escaping (NSError?) -> Void)
    func cancel(_ jobID: String, reply: @escaping (NSError?) -> Void)
    /// `RewriteRequest` → `RewriteResult`.
    func rewrite(_ request: Data, reply: @escaping (Data?, NSError?) -> Void)
    /// → `ServiceStatus`.
    func status(reply: @escaping (Data?) -> Void)
    func unloadIdleModels(reply: @escaping () -> Void)
    /// Debug builds only (ignored otherwise): "exit", "abort" or "hang".
    func crashForTesting(_ how: String)
}

/// Methods of the app (helper → app).
@objc public protocol GenerationClientXPC {
    /// One `ServiceEvent`.
    func event(_ envelope: Data)
}

public enum XPCInterfaces {
    public static func service() -> NSXPCInterface { NSXPCInterface(with: GenerationServiceXPC.self) }
    public static func client() -> NSXPCInterface { NSXPCInterface(with: GenerationClientXPC.self) }
}
