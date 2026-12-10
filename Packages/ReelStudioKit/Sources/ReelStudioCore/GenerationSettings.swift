// SPDX-License-Identifier: Apache-2.0
// The inspector's settings (model, length, frame, seed, advanced overrides), how they map to a GenerationRequest,
// and which choices this Mac can run (hardware tier, memory estimate, models on disk).

import Foundation
import SanaPipeline

public enum ModelMode: String, Codable, Sendable, CaseIterable, Identifiable {
    case fast4, fast8, quality30
    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .fast4: return "Fast · 4 steps"
        case .fast8: return "Fast · 8 steps"
        case .quality30: return "Quality · 30 steps"
        }
    }

    public var variant: ModelVariant { self == .quality30 ? .base : .fewstep }
    public var steps: Int {
        switch self {
        case .fast4: return 4
        case .fast8: return 8
        case .quality30: return 30
        }
    }
}

public enum FramePreset: String, Codable, Sendable, CaseIterable, Identifiable {
    case landscape, portrait, draft
    public var id: String { rawValue }

    public var size: (width: Int, height: Int) {
        switch self {
        case .landscape: return (1344, 768)
        case .portrait: return (768, 1344)
        case .draft: return (960, 544)
        }
    }

    public var label: String {
        switch self {
        case .landscape: return "16:9"
        case .portrait: return "9:16"
        case .draft: return "Draft"
        }
    }

    public var sizeLabel: String { "\(size.width)×\(size.height)" }
}

/// Overrides from Settings › Advanced (nil = automatic).
public struct AdvancedOverrides: Codable, Sendable, Equatable {
    public var simulatedTier: TierPreset.ID?
    public var bits: Int?
    public var memoryLimitGB: Double?
    public var force = false
    public var tiles: Bool?
    public var vaeChunk: Int?
    public var keepLatents = false
    /// Length in seconds other than 5/10/15 (testing; must keep duration × 24 a multiple of 8).
    public var durationOverride: Int?

    public init() {}
}

public struct GenerationSettings: Codable, Sendable, Equatable {
    public var mode: ModelMode = .fast8
    public var length: Int = 5
    public var frame: FramePreset = .landscape
    public var seed: UInt64 = 42
    /// Off = H3-free (base model only, video without sound).
    public var audio = true
    public var codec: VideoCodec = .hevc

    public static let lengths = [5, 10, 15]

    public init() {}

    public var duration: Int { length }

    /// Weight bits for this tier unless overridden.
    public func bits(tier: TierPreset, overrides: AdvancedOverrides) -> Int {
        overrides.bits ?? tier.defaultBits
    }

    /// The request for `prompt`. `promptMode` .fast passes a structured prompt through unchanged.
    public func request(
        prompt: String, promptMode: PromptMode, tier: TierPreset, overrides: AdvancedOverrides = .init(), outputDirectory: URL,
        fileStem: String? = nil
    ) -> GenerationRequest {
        var r = GenerationRequest(prompts: [prompt], outputDirectory: outputDirectory)
        r.promptMode = promptMode
        r.variant = audio ? mode.variant : .base
        r.steps = audio ? mode.steps : 30
        r.noAudio = !audio
        r.bits = bits(tier: tier, overrides: overrides)
        r.duration = overrides.durationOverride ?? length
        r.fps = 24
        (r.width, r.height) = frame.size
        r.seed = seed
        r.codec = codec
        r.tier = overrides.simulatedTier
        r.memoryLimitGB = overrides.memoryLimitGB
        r.force = overrides.force
        r.saveLatents = overrides.keepLatents
        r.fileStem = fileStem
        if overrides.tiles != nil || overrides.vaeChunk != nil {
            var vae = tier.vae
            if let chunk = overrides.vaeChunk { vae.chunking.chunk = chunk }
            if let tiles = overrides.tiles { vae.tiling = tiles ? SpatialTiling() : nil }
            // MemoryGuard replaces VAE options equal to the defaults with the tier's; a nudge keeps explicit choices.
            if vae == VAEOptions() { vae.convBudgetGB += 0.000_001 }
            r.vae = vae
        }
        return r
    }
}

/// Whether one choice is available, and why not.
public struct Availability: Sendable, Equatable {
    public var enabled: Bool
    public var reason: String?
    public var note: String?

    public static let ok = Availability(enabled: true, reason: nil, note: nil)
    public static func no(_ reason: String) -> Availability { Availability(enabled: false, reason: reason, note: nil) }
    public static func note(_ note: String) -> Availability { Availability(enabled: true, reason: nil, note: note) }
}

/// Decides what this Mac can run, from its tier, the memory estimate and the models on disk.
public struct CapabilityGate: Sendable {
    public var hardware: HardwareInfo
    public var tier: TierPreset
    public var overrides: AdvancedOverrides
    /// `ModelStore.readiness` for a request (injected for tests).
    public var readiness: @Sendable (GenerationRequest) -> [ReadinessIssue]

    public init(
        hardware: HardwareInfo, overrides: AdvancedOverrides = .init(),
        readiness: @escaping @Sendable (GenerationRequest) -> [ReadinessIssue] = { _ in [] }
    ) {
        self.hardware = hardware
        self.overrides = overrides
        self.tier = TierPreset.preset(overrides.simulatedTier ?? TierPreset.detect(memoryGB: hardware.memoryGB))
        self.readiness = readiness
    }

    public var guard_: MemoryGuard { MemoryGuard(hardware: hardware, tier: tier.id) }

    func request(_ s: GenerationSettings) -> GenerationRequest {
        s.request(prompt: "x", promptMode: .fast, tier: tier, overrides: overrides, outputDirectory: URL(fileURLWithPath: "/tmp"))
    }

    public func limitGB(_ s: GenerationSettings) -> Double {
        guard_.limitGB(guard_.applyingTierDefaults(request(s)))
    }

    public func estimate(_ s: GenerationSettings) -> Estimate {
        Estimator.estimate(guard_.applyingTierDefaults(request(s)))
    }

    public func mode(_ m: ModelMode, _ s: GenerationSettings) -> Availability {
        if m == .quality30 {
            if !tier.baseModelAllowed { return .no("Quality needs a Mac with 36 GB or more.") }
            var t = s
            t.mode = m
            let r = request(t)
            if readiness(r).contains(where: { if case .missing(.ditBase) = $0 { return true } else { return false } }) {
                return .no("Quality needs the base model — download it in Settings › Models.")
            }
            if tier.id == .gb48 { return .note("Slow on this Mac (\(Self.duration(estimate(t).totalSeconds)) for this clip).") }
        }
        if m == .fast8 && tier.id != .gb32 { return .note("Recommended for this Mac") }
        if m == .fast4 && tier.id == .gb32 { return .note("Recommended for this Mac") }
        return .ok
    }

    public func length(_ seconds: Int, _ s: GenerationSettings) -> Availability {
        var t = s
        t.length = seconds
        let (w, h) = t.frame.size
        let maxSeconds = tier.maxSeconds(width: w, height: h)
        if seconds > maxSeconds {
            let gb = estimate(t).peakGB
            return .no(String(format: "%d s needs about %.0f GB of GPU memory — not available on this Mac.", seconds, gb))
        }
        return .ok
    }

    public func frame(_ f: FramePreset, _ s: GenerationSettings) -> Availability {
        var t = s
        t.frame = f
        let maxSeconds = tier.maxSeconds(width: f.size.width, height: f.size.height)
        if s.length > maxSeconds { return .no("Up to \(maxSeconds) s at \(f.sizeLabel) on this Mac.") }
        return .ok
    }

    public func audioOff(_ s: GenerationSettings) -> Availability {
        if !tier.baseModelAllowed { return .no("Video-only (H3-free) needs the base model, which this Mac can't run.") }
        return .note("Uses the Apache-2.0 base model only (30 steps, no MiniMax H3 components); video without sound.")
    }

    /// Moves an invalid choice to the nearest valid one (e.g. after the tier or frame changed).
    public func normalized(_ s: GenerationSettings) -> GenerationSettings {
        var t = s
        if !mode(t.mode, t).enabled { t.mode = tier.id == .gb32 ? .fast4 : .fast8 }
        while !length(t.length, t).enabled, let shorter = GenerationSettings.lengths.last(where: { $0 < t.length }) {
            t.length = shorter
        }
        if !t.audio && !audioOff(t).enabled { t.audio = true }
        return t
    }

    /// Why the request can't run as is (memory guard or missing models), or nil.
    public func blockingReason(_ s: GenerationSettings) -> String? {
        let r = request(s)
        do { _ = try guard_.check(guard_.applyingTierDefaults(r), estimate: estimate(s)) } catch {
            return (error as? SanaError)?.message ?? error.localizedDescription
        }
        let missing = readiness(r).filter { if case .needsConversion = $0 { return false } else { return true } }
        if !missing.isEmpty { return "Some models are missing or their licences are not accepted — open Settings › Models." }
        return nil
    }

    public static func duration(_ seconds: Double) -> String {
        if seconds < 90 { return "≈ \(Int(seconds.rounded())) s" }
        let minutes = Int((seconds / 60).rounded())
        if minutes < 60 { return "≈ \(minutes) min" }
        return "≈ \(minutes / 60) h \(minutes % 60) min"
    }
}
