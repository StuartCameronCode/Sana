// SPDX-License-Identifier: Apache-2.0
// Hardware detection, tier presets and the per-stage estimator (M4 Pro measurements from Phases 1-2).

import Foundation
import MLX
import SanaVideoMLX

public struct HardwareInfo: Codable, Sendable, Equatable {
    public var chip: String
    public var memoryBytes: UInt64
    /// GPU working-set budget (Metal's recommended maximum), bytes.
    public var gpuBudgetBytes: UInt64

    public init(chip: String, memoryBytes: UInt64, gpuBudgetBytes: UInt64? = nil) {
        self.chip = chip
        self.memoryBytes = memoryBytes
        let fallback = memoryBytes > 36 << 30 ? memoryBytes / 4 * 3 : memoryBytes / 3 * 2
        self.gpuBudgetBytes = gpuBudgetBytes ?? fallback
    }

    public var memoryGB: Double { Double(memoryBytes) / Double(1 << 30) }
    public var gpuBudgetGB: Double { Double(gpuBudgetBytes) / 1e9 }

    public static var current: HardwareInfo {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var buffer = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0)
        let chip = String(cString: buffer)
        let budget = UInt64(GPU.deviceInfo().maxRecommendedWorkingSetSize)
        return HardwareInfo(chip: chip, memoryBytes: ProcessInfo.processInfo.physicalMemory, gpuBudgetBytes: budget > 0 ? budget : nil)
    }
}

public struct TierPreset: Codable, Sendable, Equatable {
    public enum ID: Int, Codable, Sendable, CaseIterable {
        case gb32 = 32, gb48 = 48, gb64 = 64, gb96 = 96
    }
    public var id: ID
    public var defaultBits: Int
    public var experimental: Bool
    public var maxSecondsFull: Int  // 1344×768
    public var maxSecondsDraft: Int  // 960×544
    public var baseModelAllowed: Bool
    public var vae: VAEOptions
    /// Fixed memory limit (GB) or nil to use the GPU budget.
    public var memoryLimitGB: Double?
    /// Clip length from which spatial tiles are turned on (nil = never by default).
    public var tilesFromSeconds: Int?

    public static func preset(_ id: ID) -> TierPreset {
        switch id {
        case .gb32:
            return TierPreset(
                id: id, defaultBits: 4, experimental: true, maxSecondsFull: 5, maxSecondsDraft: 10, baseModelAllowed: false,
                vae: VAEOptions(chunking: .init(chunk: 2, context: 2, blend: 8), tiling: SpatialTiling(), convBudgetGB: 0.5),
                memoryLimitGB: 21, tilesFromSeconds: 1)
        case .gb48:
            return TierPreset(
                id: id, defaultBits: 8, experimental: false, maxSecondsFull: 10, maxSecondsDraft: 15, baseModelAllowed: true,
                vae: VAEOptions(), memoryLimitGB: nil, tilesFromSeconds: nil)
        case .gb64:
            return TierPreset(
                id: id, defaultBits: 8, experimental: false, maxSecondsFull: 15, maxSecondsDraft: 15, baseModelAllowed: true,
                vae: VAEOptions(), memoryLimitGB: nil, tilesFromSeconds: 15)
        case .gb96:
            return TierPreset(
                id: id, defaultBits: 16, experimental: false, maxSecondsFull: 15, maxSecondsDraft: 15, baseModelAllowed: true,
                vae: VAEOptions(), memoryLimitGB: nil, tilesFromSeconds: nil)
        }
    }

    /// The tier of a Mac with `memoryGB` of unified memory (36 GB machines use the 48 GB tier).
    public static func detect(memoryGB: Double) -> ID {
        if memoryGB >= 90 { return .gb96 }
        if memoryGB >= 60 { return .gb64 }
        if memoryGB >= 34 { return .gb48 }
        return .gb32
    }

    /// Requests at most this many seconds at this resolution (Draft = 960×544 or smaller).
    public func maxSeconds(width: Int, height: Int) -> Int {
        width * height > 960 * 544 ? maxSecondsFull : maxSecondsDraft
    }
}

/// Per-stage time and peak-memory estimate. Figures are M4 Pro (48 GB) measurements from Phases 1-2.
public struct Estimate: Codable, Sendable, Equatable {
    public struct StageEstimate: Codable, Sendable, Equatable {
        public var stage: Stage
        public var seconds: Double
        public var peakGB: Double
    }
    public var stages: [StageEstimate]
    public var tokens: Int
    public var passes: Int
    public var note = "Estimates from M4 Pro (48 GB) measurements; other chips differ."

    public var totalSeconds: Double { stages.reduce(0) { $0 + $1.seconds } }
    public var peakGB: Double { stages.map(\.peakGB).max() ?? 0 }
    public func stage(_ s: Stage) -> StageEstimate? { stages.first { $0.stage == s } }
}

public enum Estimator {
    static let referenceTokens = 16128.0  // 5 s at 1344×768

    public static func weightsGB(bits: Int) -> Double { [16: 34.0, 8: 18.3, 4: 10.0][bits] ?? 18.3 }

    public static func estimate(_ r: GenerationRequest) -> Estimate {
        let tokens = Double(r.tokens)
        let ratio = tokens / referenceTokens
        let secondsPerPass = 100.0 * ratio * (1 + 0.15 * max(0, ratio - 1))
        let passes = r.variant == .fewstep ? r.numSteps : 2 * r.numSteps - 2
        let clips = Double(r.prompts.count)
        var stages: [Estimate.StageEstimate] = []
        if r.promptMode == .rewrite {
            stages.append(.init(stage: .rewrite, seconds: 8 + 12 * clips, peakGB: 3.0))
        }
        stages.append(.init(stage: .textEncoder, seconds: 10 + 2 * clips, peakGB: 8.2))
        stages.append(.init(
            stage: .transformer, seconds: (20 + Double(passes) * secondsPerPass) * clips,
            peakGB: weightsGB(bits: r.bits) + 5.7 * ratio))
        if !r.noAudio {
            stages.append(.init(stage: .audioVAE, seconds: 3 + 1.5 * Double(r.duration) * clips, peakGB: 3.4))
        }
        let pixelRatio = Double(r.width * r.height) / Double(1344 * 768)
        let chunkRatio = Double(r.vae.chunking.chunk + 2 * r.vae.chunking.context) / 8
        var vaePeak = 6.7 * pixelRatio * chunkRatio
        if r.vae.tiling != nil { vaePeak = min(vaePeak, 3.5) }
        stages.append(.init(
            stage: .videoVAE, seconds: 42.3 * pixelRatio * Double(r.duration) / 5 * clips, peakGB: max(1.5, vaePeak)))
        return Estimate(stages: stages, tokens: r.tokens, passes: passes)
    }
}

/// Checks a request against the memory budget and applies the tier's memory settings.
public struct MemoryGuard: Sendable {
    public var hardware: HardwareInfo
    public var tier: TierPreset

    public init(hardware: HardwareInfo, tier: TierPreset.ID? = nil) {
        self.hardware = hardware
        self.tier = TierPreset.preset(tier ?? TierPreset.detect(memoryGB: hardware.memoryGB))
    }

    /// The memory limit in GB: the request's, the tier's, or the GPU budget.
    public func limitGB(_ r: GenerationRequest) -> Double {
        r.memoryLimitGB ?? tier.memoryLimitGB ?? hardware.gpuBudgetGB
    }

    /// Returns warnings; throws when the request does not fit (unless `force`).
    public func check(_ r: GenerationRequest, estimate: Estimate) throws -> [String] {
        var warnings: [String] = []
        let limit = limitGB(r)
        var problems: [String] = []
        for s in estimate.stages where s.peakGB > limit {
            problems.append(String(format: "%@ needs about %.1f GB (limit %.1f GB)", s.stage.rawValue, s.peakGB, limit))
        }
        let maxSeconds = tier.maxSeconds(width: r.width, height: r.height)
        if r.duration > maxSeconds {
            problems.append("the \(tier.id.rawValue) GB tier allows at most \(maxSeconds) s at \(r.width)×\(r.height)")
        }
        if r.variant == .base && !tier.baseModelAllowed {
            problems.append("the base model (30 steps) is not offered on the \(tier.id.rawValue) GB tier")
        }
        if !problems.isEmpty {
            let message = "Request does not fit: " + problems.joined(separator: "; ")
                + ". Try a shorter clip, the Draft size (960×544) or fewer bits (--bits 4), or pass --force."
            if !r.force { throw SanaError(message) }
            warnings.append(message + " (continuing: --force)")
        }
        if tier.experimental { warnings.append("The \(tier.id.rawValue) GB tier is experimental.") }
        return warnings
    }

    /// Request with the tier's VAE defaults applied where the request kept the defaults.
    public func applyingTierDefaults(_ r: GenerationRequest) -> GenerationRequest {
        var r = r
        if r.vae == VAEOptions() {
            r.vae = tier.vae
            if let from = tier.tilesFromSeconds, r.duration >= from, r.vae.tiling == nil { r.vae.tiling = SpatialTiling() }
            if tier.tilesFromSeconds == nil { r.vae.tiling = tier.vae.tiling }
        }
        return r
    }
}
