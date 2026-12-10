// SPDX-License-Identifier: Apache-2.0
// Requests and events of the generation pipeline. Codable and Sendable so the Phase 4 XPC helper can forward them.

import Foundation
import SanaVideoMLX

public enum PromptMode: String, Codable, Sendable, CaseIterable {
    case rewrite, fast
}

public enum ModelVariant: String, Codable, Sendable, CaseIterable {
    case fewstep, base
}

public enum VideoCodec: String, Codable, Sendable, CaseIterable {
    case hevc, h264
}

/// Video VAE decoding options (temporal chunks, optional spatial tiles, convolution memory budget).
public struct VAEOptions: Codable, Sendable, Equatable {
    public var chunking = TemporalChunking()
    public var tiling: SpatialTiling? = nil
    public var convBudgetGB = 0.75
    public init(chunking: TemporalChunking = .init(), tiling: SpatialTiling? = nil, convBudgetGB: Double = 0.75) {
        self.chunking = chunking
        self.tiling = tiling
        self.convBudgetGB = convBudgetGB
    }
}

public struct GenerationRequest: Codable, Sendable, Equatable {
    public var prompts: [String]
    public var promptMode: PromptMode = .rewrite
    public var rewriter: String = "small"
    public var variant: ModelVariant = .fewstep
    /// Default: 8 for the few-step model, 30 for the base model.
    public var steps: Int? = nil
    /// 16 (bf16, read from the PyTorch checkpoint), 8 or 4.
    public var bits: Int = 8
    public var duration: Int = 5
    public var fps: Int = 24
    public var width: Int = 1344
    public var height: Int = 768
    public var seed: UInt64 = 42
    /// H3-free: base model only, the MiniMax audio VAE is never loaded and the MP4 is video-only.
    public var noAudio: Bool = false
    public var codec: VideoCodec = .hevc
    public var vae: VAEOptions = .init()
    public var sdpa: SDPAMode = .default
    public var memoryLimitGB: Double? = nil
    public var tier: TierPreset.ID? = nil
    public var force: Bool = false
    public var saveLatents: Bool = false
    public var textCache: Bool = true
    public var textMaxLength: Int = 1024
    public var outputDirectory: URL
    /// File name stem of the outputs (default `NNNN_seedS`); with several prompts `<stem>_<index>`.
    public var fileStem: String? = nil
    /// Write a checkpoint (latents + step) after every denoising step into this directory (one prompt only).
    public var checkpointDirectory: URL? = nil
    /// Resume from the checkpoint in this directory (written by an earlier run of the same request).
    public var resumeFrom: URL? = nil
    /// Emit a `.preview` event (latents projected to RGB) after every denoising step.
    public var latentPreview: Bool? = nil

    public init(prompts: [String], outputDirectory: URL) {
        self.prompts = prompts
        self.outputDirectory = outputDirectory
    }

    public var numSteps: Int { steps ?? (variant == .fewstep ? 8 : 30) }
    public var latentFrames: Int { duration * fps / 8 + 1 }
    public var latentShape: [Int] { [1, 128, latentFrames, height / 32, width / 32] }
    public var audioShape: [Int] { [1, duration * 40, 64] }
    public var tokens: Int { latentFrames * (height / 32) * (width / 32) }

    /// Throws on invalid flag combinations (one-line messages for the CLI).
    public func validate() throws {
        if prompts.isEmpty { throw SanaError("No prompt given.") }
        if noAudio && variant == .fewstep {
            throw SanaError("--no-audio (H3-free) needs the base model: the few-step model is MiniMax-H3 derived.")
        }
        if ![16, 8, 4].contains(bits) { throw SanaError("--bits must be 16, 8 or 4.") }
        if variant == .fewstep && ![4, 8].contains(numSteps) { throw SanaError("The few-step model supports 4 or 8 steps.") }
        if fps < 1 { throw SanaError("fps must be at least 1.") }
        if width < 32 || height < 32 { throw SanaError("Width and height must be at least 32.") }
        if width % 32 != 0 || height % 32 != 0 { throw SanaError("Width and height must be multiples of 32.") }
        if duration < 1 || duration > 15 { throw SanaError("Duration must be 1 to 15 seconds.") }
        if (duration * fps) % 8 != 0 { throw SanaError("duration × fps must be a multiple of 8.") }
        if (checkpointDirectory != nil || resumeFrom != nil) && prompts.count != 1 {
            throw SanaError("Checkpoints and resume need exactly one prompt.")
        }
        if let stem = fileStem, stem.isEmpty || stem.contains("/") { throw SanaError("Invalid file name stem.") }
    }
}

public enum Stage: String, Codable, Sendable, CaseIterable {
    case rewrite, textEncoder = "text_encoder", transformer, audioVAE = "audio_vae", videoVAE = "video_vae"
}

public struct StageRecord: Codable, Sendable, Equatable {
    public var name: String
    public var seconds: Double
    public var peakGB: Double
    enum CodingKeys: String, CodingKey { case name, seconds, peakGB = "peak_gb" }
    public init(name: String, seconds: Double, peakGB: Double) {
        self.name = name
        self.seconds = seconds
        self.peakGB = peakGB
    }
}

public struct ClipResult: Codable, Sendable, Equatable {
    public var index: Int
    public var video: URL
    public var promptFile: URL
    public var sidecar: URL
    public var latents: URL?
    public var prompt: String
    public var modelPrompt: String
    public var numTokens: Int

    public init(index: Int, video: URL, promptFile: URL, sidecar: URL, latents: URL?, prompt: String, modelPrompt: String, numTokens: Int) {
        self.index = index
        self.video = video
        self.promptFile = promptFile
        self.sidecar = sidecar
        self.latents = latents
        self.prompt = prompt
        self.modelPrompt = modelPrompt
        self.numTokens = numTokens
    }
}

public enum GenerationEvent: Codable, Sendable, Equatable {
    case estimate(Estimate)
    case stageStarted(Stage)
    /// Loading or running progress of a stage: `done` of `total` (steps, chunks, clips).
    case progress(Stage, done: Int, total: Int)
    case stageFinished(Stage, StageRecord)
    case warning(String)
    case clipSaved(ClipResult)
    case finished([ClipResult])
    /// Latents of the current denoising step projected to RGB (when `latentPreview` is set).
    case preview(LatentPreview)
    /// A checkpoint was written after a denoising step.
    case checkpoint(CheckpointInfo)
    /// The run stopped after a denoising step because a pause was requested; resume with `resumeFrom`.
    case paused(CheckpointInfo)
    /// The run resumed from a checkpoint after `step` denoising steps.
    case resumed(step: Int)
    /// GPU memory in use (sent by hosts such as the XPC helper; the generator itself does not emit it).
    case memory(MemorySnapshot)
    /// The stage's result came from a cache (text features of a prompt seen before).
    case cacheHit(Stage)
}
