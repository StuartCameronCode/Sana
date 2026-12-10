// SPDX-License-Identifier: Apache-2.0
// Denoising checkpoints (pause after a step, resume after a crash) and the pause control of a running generation.

import Foundation
import MLX
import SanaVideoMLX

/// Shared between the host and a running generation: the host asks for a pause, the generator honours it after
/// the next denoising step.
public final class GenerationControl: @unchecked Sendable {
    private let lock = NSLock()
    private var pause = false

    public init() {}

    public func requestPause() { lock.withLock { pause = true } }
    public func cancelPause() { lock.withLock { pause = false } }
    public var pauseRequested: Bool { lock.withLock { pause } }
}

public struct CheckpointInfo: Codable, Sendable, Equatable {
    public enum Phase: String, Codable, Sendable {
        /// Saved after `step` of `total` denoising steps.
        case denoising
        /// Denoising finished: resuming skips the transformer and only decodes.
        case denoised
    }
    public var directory: URL
    public var step: Int
    public var total: Int
    public var phase: Phase

    public init(directory: URL, step: Int, total: Int, phase: Phase) {
        self.directory = directory
        self.step = step
        self.total = total
        self.phase = phase
    }
}

/// Thrown by the generator when it stopped after a step because a pause was requested.
public struct GenerationPaused: Error, Sendable, Equatable {
    public var checkpoint: CheckpointInfo
    public init(checkpoint: CheckpointInfo) { self.checkpoint = checkpoint }
}

/// `checkpoint.json` next to `checkpoint.safetensors`.
public struct CheckpointManifest: Codable, Sendable, Equatable {
    public var version = 1
    public var step: Int
    public var total: Int
    public var phase: CheckpointInfo.Phase
    public var prompts: [String]
    public var modelPrompts: [String]
    public var seed: UInt64
    public var fingerprint: String

    enum CodingKeys: String, CodingKey {
        case version, step, total, phase, prompts, modelPrompts = "model_prompts", seed, fingerprint
    }

    public init(
        step: Int, total: Int, phase: CheckpointInfo.Phase, prompts: [String], modelPrompts: [String], seed: UInt64,
        fingerprint: String
    ) {
        self.step = step
        self.total = total
        self.phase = phase
        self.prompts = prompts
        self.modelPrompts = modelPrompts
        self.seed = seed
        self.fingerprint = fingerprint
    }
}

public enum Checkpoint {
    public static let latentsName = "checkpoint.safetensors"
    public static let manifestName = "checkpoint.json"

    /// Hash of the request fields that determine the latents (not the prompts, which the manifest stores).
    public static func fingerprint(_ r: GenerationRequest) -> String {
        let fields = [
            r.variant.rawValue, "\(r.bits)", "\(r.numSteps)", "\(r.duration)", "\(r.fps)", "\(r.width)", "\(r.height)",
            "\(r.seed)", "\(r.textMaxLength)",
        ]
        return sha256Hex(of: Data(fields.joined(separator: "|").utf8))
    }

    public static func exists(in directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent(manifestName).path)
            && FileManager.default.fileExists(atPath: directory.appendingPathComponent(latentsName).path)
    }

    /// Writes latents and manifest (temporary file, then rename; the manifest last). The old manifest is removed
    /// before the latents are replaced, so a crash in between leaves no checkpoint rather than a manifest whose
    /// step does not match the latents.
    public static func save(video: MLXArray, audio: MLXArray, manifest: CheckpointManifest, to directory: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let latents = directory.appendingPathComponent(latentsName)
        let manifestURL = directory.appendingPathComponent(manifestName)
        let tmp = directory.appendingPathComponent(".checkpoint.tmp.safetensors")
        try? fm.removeItem(at: tmp)
        try SafetensorsIO.save(["video": video, "audio": audio], to: tmp)
        if fm.fileExists(atPath: manifestURL.path) { try fm.removeItem(at: manifestURL) }
        _ = try fm.replaceItemAt(latents, withItemAt: tmp)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: manifestURL, options: .atomic)
    }

    public static func loadManifest(from directory: URL) throws -> CheckpointManifest {
        let url = directory.appendingPathComponent(manifestName)
        guard let data = try? Data(contentsOf: url) else { throw SanaError("No checkpoint in \(directory.path).") }
        return try JSONDecoder().decode(CheckpointManifest.self, from: data)
    }

    public static func loadLatents(from directory: URL) throws -> (video: MLXArray, audio: MLXArray) {
        let arrays = try SafetensorsIO.load(directory.appendingPathComponent(latentsName))
        guard let video = arrays["video"], let audio = arrays["audio"] else {
            throw SanaError("Checkpoint in \(directory.path) is incomplete.")
        }
        return (video, audio)
    }

    /// The manifest, checked against the request it is resumed with.
    public static func validated(_ directory: URL, for r: GenerationRequest) throws -> CheckpointManifest {
        let manifest = try loadManifest(from: directory)
        if manifest.fingerprint != fingerprint(r) || manifest.seed != r.seed {
            throw SanaError("The checkpoint was made with different settings (model, steps, length, size or seed); start a new run.")
        }
        if manifest.prompts != r.prompts {
            throw SanaError("The checkpoint was made for a different prompt; start a new run.")
        }
        if manifest.total != r.numSteps || manifest.step < 0 || manifest.step > manifest.total {
            throw SanaError("The checkpoint's step count does not match the request.")
        }
        return manifest
    }

    public static func info(_ manifest: CheckpointManifest, directory: URL) -> CheckpointInfo {
        CheckpointInfo(directory: directory, step: manifest.step, total: manifest.total, phase: manifest.phase)
    }
}

/// GPU memory figures of this process (MLX allocator), in GB (10⁹ bytes).
public struct MemorySnapshot: Codable, Sendable, Equatable {
    public var activeGB: Double
    public var cacheGB: Double
    public var peakGB: Double
    public var limitGB: Double

    public init(activeGB: Double, cacheGB: Double, peakGB: Double, limitGB: Double) {
        self.activeGB = activeGB
        self.cacheGB = cacheGB
        self.peakGB = peakGB
        self.limitGB = limitGB
    }

    public static var current: MemorySnapshot {
        MemorySnapshot(
            activeGB: Double(Memory.activeMemory) / 1e9, cacheGB: Double(Memory.cacheMemory) / 1e9,
            peakGB: Double(Memory.peakMemory) / 1e9, limitGB: Double(Memory.memoryLimit) / 1e9)
    }
}
