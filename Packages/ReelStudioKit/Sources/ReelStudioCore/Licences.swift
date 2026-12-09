// SPDX-License-Identifier: Apache-2.0
// What the licence screens show: model licences (with acceptance and the MiniMax H3 territory rule), Apache-2.0
// notices, software notices and the not-affiliated statement. Summaries only; the full texts are linked/fetched.

import Foundation
import Observation
import SanaPipeline

public struct LicenceEntry: Sendable, Identifiable, Equatable {
    public var id: LicenceID
    public var title: String
    public var licensor: String
    public var covers: [String]
    public var summary: [String]
    /// Shown as a prominent warning (MiniMax H3 territories).
    public var territoryWarning: String?
    public var attribution: String?
    /// Checkboxes the user must tick before "Accept".
    public var acknowledgements: [String]
    public var url: String
    public var needsAcceptance: Bool { id.needsAcceptance }
}

public enum LicenceCatalogue {
    public static let territoryWarning =
        "Not licensed in or into the United States, the European Union, the United Kingdom or South Korea — including using the model there or showing or sharing its clips there."
    public static let territoryShort = "Don't use it, or show or share its clips, in or into the US, EU, UK or South Korea."
    public static let exportReminder =
        "Made with MiniMax H3 components: don't share or show this clip in or into the US, EU, UK or South Korea, and don't use it to train AI models."
    public static let notAffiliated =
        "Working title. Runs the SANA-Video 2.5 model locally on this Mac. Not affiliated with or endorsed by NVIDIA, MiniMax, Lightricks or Alibaba (Qwen)."

    static func componentNames(_ licence: LicenceID) -> [String] {
        ModelComponent.allCases.filter { $0.licence == licence }.map(ModelCatalogue.title)
    }

    public static let models: [LicenceEntry] = [
        LicenceEntry(
            id: .minimaxH3, title: LicenceID.minimaxH3.title, licensor: "Nanonoble Pte. Ltd. (MiniMax); Hong Kong law",
            covers: componentNames(.minimaxH3),
            summary: [
                "Royalty-free use; companies whose products earn more than US$20M a year need written permission.",
                "Converted or quantised weights are Model Derivatives: keep them on your own Macs.",
                "Outputs must not be used to train or improve other AI models.",
                "Disclose machine-generated content when you publish it.",
                "The few-step model was distilled with MiniMax H3 as teacher, so its use follows this licence too.",
            ],
            territoryWarning: territoryWarning, attribution: "MiniMax H3",
            acknowledgements: [
                "I have read the MiniMax H3 Community Licence.",
                "I will not use it, or show or share its outputs, in or into the US, EU, UK or South Korea.",
            ],
            url: LicenceID.minimaxH3.url),
        LicenceEntry(
            id: .ltx2Community, title: LicenceID.ltx2Community.title, licensor: "Lightricks Ltd.; New York law",
            covers: componentNames(.ltx2Community),
            summary: [
                "Free for non-commercial research and development; an internal experiment qualifies.",
                "Organisations with annual revenue of US$10M or more need a paid licence for any other use.",
                "Converted weights are derivatives: keep notices; don't remove provenance or disclosure features.",
            ],
            territoryWarning: nil, attribution: "LTX-2 (Lightricks)",
            acknowledgements: ["I have read the LTX-2 Community Licence and use it for non-commercial research."],
            url: LicenceID.ltx2Community.url),
        LicenceEntry(
            id: .apache2, title: LicenceID.apache2.title, licensor: "NVIDIA (SANA-Video 2.5 base model); Alibaba Cloud (Qwen)",
            covers: componentNames(.apache2) + ["Qwen3-VL-4B-Instruct (text encoder)", "Qwen3-4B-Instruct-2507 (rewriter; MLX 4-bit build by mlx-community)"],
            summary: ["Free to use and modify, including commercially. Keep the licence and notices."],
            territoryWarning: nil, attribution: nil, acknowledgements: [], url: LicenceID.apache2.url),
    ]

    public static func entry(_ id: LicenceID) -> LicenceEntry { models.first { $0.id == id }! }

    public struct SoftwareNotice: Sendable, Identifiable, Equatable {
        public var id: String { name }
        public var name: String
        public var licence: String
        public var url: String
    }

    public static let software: [SoftwareNotice] = [
        SoftwareNotice(name: "SANA (port of sana_mlx; NVIDIA)", licence: "Apache-2.0", url: "https://github.com/NVlabs/Sana"),
        SoftwareNotice(name: "MLX Swift (Apple)", licence: "MIT", url: "https://github.com/ml-explore/mlx-swift"),
        SoftwareNotice(name: "mlx-swift-lm (Apple)", licence: "MIT", url: "https://github.com/ml-explore/mlx-swift-lm"),
        SoftwareNotice(name: "swift-transformers (Hugging Face)", licence: "Apache-2.0", url: "https://github.com/huggingface/swift-transformers"),
        SoftwareNotice(name: "swift-argument-parser (Apple)", licence: "Apache-2.0", url: "https://github.com/apple/swift-argument-parser"),
    ]
}

/// Display names and descriptions of the model components (Settings › Models).
public enum ModelCatalogue {
    public static func title(_ c: ModelComponent) -> String {
        switch c {
        case .ditFewstep: return "Few-step model"
        case .ditBase: return "Base model"
        case .textEncoder: return "Text encoder"
        case .audioVAE: return "Audio decoder"
        case .videoVAE: return "Video decoder"
        case .rewriter: return "Prompt rewriter"
        }
    }

    public static func detail(_ c: ModelComponent) -> String {
        switch c {
        case .ditFewstep: return "16.9B joint audio-video transformer (Fast 4 / 8 steps)"
        case .ditBase: return "For Quality · 30 steps and video-only clips"
        case .textEncoder: return "Qwen3-VL-4B, language part"
        case .audioVAE: return "MiniMax-H3 32 kHz VAE"
        case .videoVAE: return "LTX-2.5 VAE"
        case .rewriter: return "Qwen3-4B-Instruct (MLX 4-bit)"
        }
    }

    public static func licenceLabel(_ l: LicenceID) -> String {
        switch l {
        case .minimaxH3: return "MiniMax H3 Community"
        case .ltx2Community: return "LTX-2 Community"
        case .apache2: return "Apache 2.0"
        }
    }

    /// Components a Mac needs for Fast clips (the base model is optional).
    public static let required: [ModelComponent] = [.ditFewstep, .textEncoder, .audioVAE, .videoVAE]
}

public enum MemoryPressureLevel: String, Sendable {
    case normal, warning, critical
}

/// The system's memory pressure (DispatchSource), for the Generating screen.
@MainActor @Observable
public final class MemoryPressureMonitor {
    public private(set) var level: MemoryPressureLevel = .normal
    @ObservationIgnored var source: DispatchSourceMemoryPressure?

    public init() {}

    public func start() {
        guard source == nil else { return }
        let s = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .main)
        s.setEventHandler { [weak self] in
            let event = s.data
            MainActor.assumeIsolated {
                self?.level = event.contains(.critical) ? .critical : event.contains(.warning) ? .warning : .normal
            }
        }
        s.resume()
        source = s
    }
}
