// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/video25.py: the SANA-Video 2.5 joint video-audio transformer. A vision tower and an audio
// transformer run layer by layer; AV cross-attention lets each stream read the other.

import Foundation
import MLX
import MLXNN

public struct AudioTransformerConfig: Codable, Sendable, Equatable {
    public var latentChannels = 64
    public var hiddenSize = 1408
    public var depth = 40
    public var numHeads = 22
    public var videoHiddenSize = 4096
    public var textChannels = 15360
    public var mlpRatio = 4.0
    public var ropeTheta = 10000.0
    public var ropeTimeScale = 40.0
    public var tokensPerSecond = 40.0

    public init() {}

    enum CodingKeys: String, CodingKey {
        case latentChannels = "latent_channels", hiddenSize = "hidden_size", depth, numHeads = "num_heads"
        case videoHiddenSize = "video_hidden_size", textChannels = "text_channels", mlpRatio = "mlp_ratio"
        case ropeTheta = "rope_theta", ropeTimeScale = "rope_time_scale", tokensPerSecond = "tokens_per_second"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = AudioTransformerConfig.init()
        latentChannels = try c.decodeIfPresent(Int.self, forKey: .latentChannels) ?? d.latentChannels
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? d.hiddenSize
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? d.depth
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? d.numHeads
        videoHiddenSize = try c.decodeIfPresent(Int.self, forKey: .videoHiddenSize) ?? d.videoHiddenSize
        textChannels = try c.decodeIfPresent(Int.self, forKey: .textChannels) ?? d.textChannels
        mlpRatio = try c.decodeIfPresent(Double.self, forKey: .mlpRatio) ?? d.mlpRatio
        ropeTheta = try c.decodeIfPresent(Double.self, forKey: .ropeTheta) ?? d.ropeTheta
        ropeTimeScale = try c.decodeIfPresent(Double.self, forKey: .ropeTimeScale) ?? d.ropeTimeScale
        tokensPerSecond = try c.decodeIfPresent(Double.self, forKey: .tokensPerSecond) ?? d.tokensPerSecond
    }
}

public struct SanaVideo25Config: Codable, Sendable, Equatable {
    public var vision = VisionConfig()
    public var audio = AudioTransformerConfig()
    public var temporalStride = 8
    public var fewstep = false

    public init(vision: VisionConfig = .init(), audio: AudioTransformerConfig = .init(), temporalStride: Int = 8, fewstep: Bool = false) {
        self.vision = vision
        self.audio = audio
        self.temporalStride = temporalStride
        self.fewstep = fewstep
    }

    enum CodingKeys: String, CodingKey {
        case vision, audio, temporalStride = "temporal_stride", fewstep
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vision = try c.decodeIfPresent(VisionConfig.self, forKey: .vision) ?? VisionConfig()
        audio = try c.decodeIfPresent(AudioTransformerConfig.self, forKey: .audio) ?? AudioTransformerConfig()
        temporalStride = try c.decodeIfPresent(Int.self, forKey: .temporalStride) ?? 8
        fewstep = try c.decodeIfPresent(Bool.self, forKey: .fewstep) ?? false
    }

    /// The tiny configuration of `tests/test_sana_video25.py` (and of the parity fixtures).
    public static func tiny(fewstep: Bool = false) -> SanaVideo25Config {
        var v = VisionConfig()
        v.depth = 4
        v.hiddenSize = 128
        v.numHeads = 2
        v.inChannels = 8
        v.captionChannels = 128
        v.linearHeadDim = 64
        v.softmaxHeadDim = 128
        v.attnResBlockSize = 2
        v.textChannels = 64
        v.textGroupChannels = 32
        var a = AudioTransformerConfig()
        a.hiddenSize = 64
        a.depth = 4
        a.numHeads = 2
        a.videoHiddenSize = 128
        a.textChannels = 64
        return SanaVideo25Config(vision: v, audio: a, fewstep: fewstep)
    }
}

/// Centres of causal-VAE latent frames in seconds: frame zero, then `stride·k - (stride - 1)/2`.
public func videoTokenSeconds(thw: (Int, Int, Int), fps: MLXArray, temporalStride: Int) -> MLXArray {
    let frames = MLXArray(0 ..< thw.0).asType(.float32)
    let centers = MLX.where(frames .== 0, frames, frames * Float(temporalStride) - Float(temporalStride - 1) / 2)
    let seconds = centers.expandedDimensions(axis: 0) / fps.asType(.float32).expandedDimensions(axis: 1)
    return repeated(seconds, count: thw.1 * thw.2, axis: 1)
}

/// Attention with RMS-normalised heads, a per-head output gate (2·sigmoid) and optional time RoPE.
public final class GatedAttention: Module {
    let heads: Int
    let headDim: Int
    let theta: Float
    let timeScale: Float
    public var sdpaMode: SDPAMode = .default
    @ModuleInfo(key: "q") var q: Linear
    @ModuleInfo(key: "k") var k: Linear
    @ModuleInfo(key: "v") var v: Linear
    @ModuleInfo(key: "out") var out: Linear
    @ModuleInfo(key: "q_norm") var qNorm: TorchRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: TorchRMSNorm
    @ModuleInfo(key: "head_gate") var headGate: Linear

    public init(queryWidth: Int, contextWidth: Int, inner: Int, heads: Int, theta: Double = 10000, timeScale: Double = 40) {
        self.heads = heads
        headDim = inner / heads
        self.theta = Float(theta)
        self.timeScale = Float(timeScale)
        _q.wrappedValue = Linear(queryWidth, inner, bias: false)
        _k.wrappedValue = Linear(contextWidth, inner, bias: false)
        _v.wrappedValue = Linear(contextWidth, inner, bias: false)
        _out.wrappedValue = Linear(inner, queryWidth, bias: false)
        _qNorm.wrappedValue = TorchRMSNorm(inner / heads)
        _kNorm.wrappedValue = TorchRMSNorm(inner / heads)
        _headGate.wrappedValue = Linear(queryWidth, heads)
    }

    func splitHeads(_ value: MLXArray) -> MLXArray {
        value.reshaped(value.dim(0), value.dim(1), heads, headDim).transposed(0, 2, 1, 3)
    }

    public func callAsFunction(
        _ x: MLXArray, _ context: MLXArray, keyMask: MLXArray? = nil, querySeconds: MLXArray? = nil,
        keySeconds: MLXArray? = nil
    ) -> MLXArray {
        var qh = qNorm(splitHeads(q(x)))
        var kh = kNorm(splitHeads(k(context)))
        let vh = splitHeads(v(context))
        if let querySeconds, let keySeconds {
            qh = timeRope(qh, seconds: querySeconds, theta: theta, timeScale: timeScale)
            kh = timeRope(kh, seconds: keySeconds, theta: theta, timeScale: timeScale)
        }
        let mask = keyMask.map { $0[0..., .newAxis, .newAxis, 0...] }
        let z = sdpa(qh, kh, vh, mask: mask, mode: sdpaMode)
        let gate = (2 * sigmoid(headGate(x))).transposed(0, 2, 1).expandedDimensions(axis: -1)
        let (b, n) = (z.dim(0), z.dim(2))
        return out((z * gate).transposed(0, 2, 1, 3).reshaped(b, n, -1))
    }
}

/// Bidirectional audio ↔ video cross-attention; modulation rows: key scale/shift, query scale/shift, gate.
public final class AVCrossAttention: Module {
    @ParameterInfo(key: "audio_table") var audioTable: MLXArray
    @ParameterInfo(key: "video_table") var videoTable: MLXArray
    @ModuleInfo(key: "to_audio") var toAudio: GatedAttention
    @ModuleInfo(key: "to_video") var toVideo: GatedAttention

    public init(audioWidth: Int, videoWidth: Int, heads: Int, theta: Double = 10000, timeScale: Double = 40) {
        _audioTable.wrappedValue = MLXArray.zeros([5, audioWidth])
        _videoTable.wrappedValue = MLXArray.zeros([5, videoWidth])
        _toAudio.wrappedValue = GatedAttention(
            queryWidth: audioWidth, contextWidth: videoWidth, inner: audioWidth, heads: heads, theta: theta,
            timeScale: timeScale)
        _toVideo.wrappedValue = GatedAttention(
            queryWidth: videoWidth, contextWidth: audioWidth, inner: audioWidth, heads: heads, theta: theta,
            timeScale: timeScale)
    }

    public func callAsFunction(
        audio: MLXArray, video: MLXArray, audioMod: MLXArray, videoMod: MLXArray, audioSeconds: MLXArray,
        videoSeconds: MLXArray
    ) -> (MLXArray, MLXArray) {
        let am = audioMod + audioTable.expandedDimensions(axis: 0)
        let vm = videoMod + videoTable.expandedDimensions(axis: 0)
        func row(_ m: MLXArray, _ i: Int) -> MLXArray { m[0..., i, .newAxis] }
        let an = layerNormNoAffine(audio, eps: 1e-5)
        let vn = layerNormNoAffine(video, eps: 1e-5)
        let audioQuery = an * (1 + row(am, 2)) + row(am, 3)
        let videoKey = vn * (1 + row(vm, 2)) + row(vm, 3)
        let videoQuery = vn * (1 + row(vm, 0)) + row(vm, 1)
        let audioKey = an * (1 + row(am, 0)) + row(am, 1)
        let audioUpdate = toAudio(audioQuery, videoKey, querySeconds: audioSeconds, keySeconds: videoSeconds)
        let videoUpdate = toVideo(videoQuery, audioKey, querySeconds: videoSeconds, keySeconds: audioSeconds)
        return (row(am, 4) * audioUpdate, row(vm, 4) * videoUpdate)
    }
}

/// (audio_mod, av_audio_mod, av_video_mod).
public typealias AudioModulation = (audio: MLXArray, avAudio: MLXArray, avVideo: MLXArray)

/// One audio layer; it runs together with the vision layer of the same depth.
public final class AudioBlock: Module {
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    @ModuleInfo(key: "attn") public var attn: GatedAttention
    @ModuleInfo(key: "cross_attn") public var crossAttn: GatedAttention
    @ModuleInfo(key: "av_cross_attn") public var avCrossAttn: AVCrossAttention
    @ModuleInfo(key: "mlp") public var mlp: Mlp

    public init(_ cfg: AudioTransformerConfig) {
        let d = cfg.hiddenSize
        _scaleShiftTable.wrappedValue = MLXArray.zeros([9, d])
        _attn.wrappedValue = GatedAttention(
            queryWidth: d, contextWidth: d, inner: d, heads: cfg.numHeads, theta: cfg.ropeTheta,
            timeScale: cfg.ropeTimeScale)
        _crossAttn.wrappedValue = GatedAttention(queryWidth: d, contextWidth: d, inner: d, heads: cfg.numHeads)
        _avCrossAttn.wrappedValue = AVCrossAttention(
            audioWidth: d, videoWidth: cfg.videoHiddenSize, heads: cfg.numHeads, theta: cfg.ropeTheta,
            timeScale: cfg.ropeTimeScale)
        _mlp.wrappedValue = Mlp(d, hidden: Int(Double(d) * cfg.mlpRatio), bias: false)
    }

    /// `videoAttn()` runs the paired vision attention sublayer and returns `(h, delta)`. Returns the vision
    /// delta (with its AV update) and the new audio stream.
    public func callAsFunction(
        _ a: MLXArray, modulation: AudioModulation, text: MLXArray, textMask: MLXArray, audioSeconds: MLXArray,
        videoSeconds: MLXArray, videoAttn: () -> (MLXArray, MLXArray)
    ) -> (MLXArray, MLXArray) {
        let ssg = (modulation.audio + scaleShiftTable.expandedDimensions(axis: 0)).reshaped(a.dim(0), 3, 3, -1)
        func modulate(_ value: MLXArray, _ index: Int) -> MLXArray {
            layerNormNoAffine(value, eps: 1e-5) * (1 + ssg[0..., index, 1, .newAxis]) + ssg[0..., index, 0, .newAxis]
        }
        func residual(_ value: MLXArray, _ delta: MLXArray, _ index: Int) -> MLXArray {
            value + ssg[0..., index, 2, .newAxis] * delta
        }
        var a = a
        let x = modulate(a, 0)
        a = residual(a, attn(x, x, querySeconds: audioSeconds, keySeconds: audioSeconds), 0)
        a = residual(a, crossAttn(modulate(a, 1), text, keyMask: textMask), 1)
        let (h, d) = videoAttn()
        var delta = d
        let (audioUpdate, videoUpdate) = avCrossAttn(
            audio: a, video: h + delta, audioMod: modulation.avAudio, videoMod: modulation.avVideo,
            audioSeconds: audioSeconds, videoSeconds: videoSeconds)
        delta = delta + videoUpdate
        a = a + audioUpdate
        a = residual(a, mlp(modulate(a, 2)), 2)
        return (delta, a)
    }
}

public final class AudioTransformer: Module {
    public let config: AudioTransformerConfig
    @ModuleInfo(key: "x_embedder") public var xEmbedder: Linear
    @ModuleInfo(key: "y_norm") public var yNorm: TorchRMSNorm
    @ModuleInfo(key: "y_proj") public var yProj: Linear
    @ModuleInfo(key: "t_embedder") public var tEmbedder: [UnaryLayer]
    @ModuleInfo(key: "video_t_embedder") public var videoTEmbedder: [UnaryLayer]
    @ModuleInfo(key: "t_block") public var tBlock: Linear
    @ModuleInfo(key: "av_audio_affine") public var avAudioAffine: Linear
    @ModuleInfo(key: "av_video_affine") public var avVideoAffine: Linear
    @ModuleInfo(key: "av_audio_gate") public var avAudioGate: Linear
    @ModuleInfo(key: "av_video_gate") public var avVideoGate: Linear
    @ModuleInfo(key: "blocks") public var blocks: [AudioBlock]
    @ModuleInfo(key: "proj_out") public var projOut: Linear
    /// Few-step gap embedders; empty for the base model.
    @ModuleInfo(key: "t_delta_embedder") public var tDeltaEmbedder: [UnaryLayer]
    @ModuleInfo(key: "video_t_delta_embedder") public var videoTDeltaEmbedder: [UnaryLayer]

    public init(_ cfg: AudioTransformerConfig, fewstep: Bool = false) {
        config = cfg
        let d = cfg.hiddenSize, v = cfg.videoHiddenSize
        _xEmbedder.wrappedValue = Linear(cfg.latentChannels, d)
        _yNorm.wrappedValue = TorchRMSNorm(cfg.textChannels)
        _yProj.wrappedValue = Linear(cfg.textChannels, d, bias: false)
        _tEmbedder.wrappedValue = linearSiLULinear(128, d)
        _videoTEmbedder.wrappedValue = linearSiLULinear(128, d)
        _tBlock.wrappedValue = Linear(d, 9 * d)
        _avAudioAffine.wrappedValue = Linear(d, 4 * d)
        _avVideoAffine.wrappedValue = Linear(d, 4 * v)
        _avAudioGate.wrappedValue = Linear(d, d)
        _avVideoGate.wrappedValue = Linear(d, v)
        _blocks.wrappedValue = (0 ..< cfg.depth).map { _ in AudioBlock(cfg) }
        _projOut.wrappedValue = Linear(d, cfg.latentChannels)
        if fewstep {
            let a = linearSiLULinear(128, d), b = linearSiLULinear(128, d)
            zeroLastLinear(a)
            zeroLastLinear(b)
            _tDeltaEmbedder.wrappedValue = a
            _videoTDeltaEmbedder.wrappedValue = b
        } else {
            _tDeltaEmbedder.wrappedValue = []
            _videoTDeltaEmbedder.wrappedValue = []
        }
    }

    public func modulation(
        audioSigma: MLXArray, videoSigma: MLXArray, dtype: DType, audioGap: MLXArray? = nil,
        videoGap: MLXArray? = nil
    ) -> AudioModulation {
        let d = config.hiddenSize, v = config.videoHiddenSize
        var ta = runSequential(tEmbedder, timeFeatures(audioSigma).asType(dtype))
        var tv = runSequential(videoTEmbedder, timeFeatures(videoSigma).asType(dtype))
        if !tDeltaEmbedder.isEmpty, let audioGap, let videoGap {
            ta = ta + runSequential(tDeltaEmbedder, timeFeatures(audioGap).asType(dtype))
            tv = tv + runSequential(videoTDeltaEmbedder, timeFeatures(videoGap).asType(dtype))
        }
        ta = silu(ta)
        tv = silu(tv)
        let b = ta.dim(0)
        let audioMod = tBlock(ta).reshaped(b, 9, d)
        let avAudio = concatenated(
            [avAudioAffine(ta).reshaped(b, 4, d), avAudioGate(tv).expandedDimensions(axis: 1)], axis: 1)
        let avVideo = concatenated(
            [avVideoAffine(tv).reshaped(b, 4, v), avVideoGate(ta).expandedDimensions(axis: 1)], axis: 1)
        return (audioMod, avAudio, avVideo)
    }
}

/// Everything that depends only on the prompt (reused across denoising steps).
public struct EncodedText {
    public let y: MLXArray
    public let yMask: MLXArray
    public let audioText: MLXArray
    public let textMask: MLXArray
    public let textKV: [(MLXArray, MLXArray)]

    public var arrays: [MLXArray] { [y, yMask, audioText, textMask] + textKV.flatMap { [$0.0, $0.1] } }
}

/// Joint video-audio flow model. Both streams predict `noise - clean`.
public final class SanaVideo25Model: Module {
    public let config: SanaVideo25Config
    public let temporalStride: Int
    @ModuleInfo(key: "video") public var video: SanaVideo25Vision
    @ModuleInfo(key: "audio") public var audio: AudioTransformer

    public init(_ cfg: SanaVideo25Config = .init()) throws {
        if cfg.audio.depth != cfg.vision.depth || cfg.audio.videoHiddenSize != cfg.vision.hiddenSize {
            throw SanaError("Every audio layer pairs with one vision layer of the same width.")
        }
        config = cfg
        temporalStride = cfg.temporalStride
        _video.wrappedValue = SanaVideo25Vision(cfg.vision, fewstep: cfg.fewstep)
        _audio.wrappedValue = AudioTransformer(cfg.audio, fewstep: cfg.fewstep)
    }

    public var fewstep: Bool { video.deltaEmbedder != nil }

    /// Attention backend for every attention module.
    public func setSDPAMode(_ mode: SDPAMode) {
        for block in video.blocks {
            block.attn.sdpaMode = mode
            block.crossAttn.sdpaMode = mode
        }
        for block in audio.blocks {
            block.attn.sdpaMode = mode
            block.crossAttn.sdpaMode = mode
            block.avCrossAttn.toAudio.sdpaMode = mode
            block.avCrossAttn.toVideo.sdpaMode = mode
        }
    }

    public func audioSeconds(batch: Int, tokens: Int) -> MLXArray {
        let rate = Float(audio.config.tokensPerSecond)
        let seconds = (MLXArray(0 ..< tokens).asType(.float32) + 0.5) / rate
        return broadcast(seconds.expandedDimensions(axis: 0), to: [batch, tokens])
    }

    public func encodeText(_ text: MLXArray, mask: MLXArray) -> EncodedText {
        let textMask = mask.asType(.bool)
        let y = video.prepareCondition(text, mask: textMask)
        let dtype = audio.xEmbedder.weight.dtype
        let masked = MLX.where(textMask.expandedDimensions(axis: -1), text, MLXArray(Float(0)).asType(text.dtype))
        let audioText = audio.yProj(audio.yNorm(masked.asType(dtype)))
        let textKV = video.blocks.map { $0.crossAttn.keyValue(y) }
        return EncodedText(y: y, yMask: textMask, audioText: audioText, textMask: textMask, textKV: textKV)
    }

    /// video (B, C, T, H, W); audio (B, N, 64); sigmas (B,); fps (B,). Returns float32 `(video, audio)` outputs.
    public func callAsFunction(
        video videoIn: MLXArray, audio audioIn: MLXArray, videoSigma: MLXArray, audioSigma: MLXArray,
        text: MLXArray? = nil, textMask: MLXArray? = nil, fps: MLXArray,
        targetVideoSigma: MLXArray? = nil, targetAudioSigma: MLXArray? = nil,
        encodedText: EncodedText? = nil, rope: [String: RopeTable]? = nil, evalEachLayer: Bool = false
    ) throws -> (MLXArray, MLXArray) {
        if fewstep != (targetVideoSigma != nil && targetAudioSigma != nil) {
            throw SanaError("Target sigmas are required by the few-step model and only accepted by it.")
        }
        let v = video, s = audio
        let dtype = v.xEmbedder.proj.weight.dtype
        let batch = videoIn.dim(0)
        let thw = (videoIn.dim(2), videoIn.dim(3), videoIn.dim(4))
        guard let enc = encodedText ?? text.map({ encodeText($0, mask: textMask!) }) else {
            throw SanaError("Pass text and text_mask, or encoded_text.")
        }
        let rope = try rope ?? v.ropeTables(thw)

        let x = v.xEmbedder(videoIn.asType(dtype))
        let timestep = floor(videoSigma.asType(.float32) * 1000)  // PyTorch: (sigma * 1000).long().float()
        var t = v.tEmbedder(timestep)
        if let delta = v.deltaEmbedder, let targetVideoSigma {
            let gap = (videoSigma.asType(.float32) - targetVideoSigma.asType(.float32)) * 1000
            t = t + delta(gap).asType(t.dtype)
        }
        let t0 = runSequential(v.tBlock, t)

        var a = s.xEmbedder(audioIn.asType(s.xEmbedder.weight.dtype))
        var audioGap: MLXArray? = nil, videoGap: MLXArray? = nil
        if fewstep, let targetAudioSigma, let targetVideoSigma {
            audioGap = audioSigma - targetAudioSigma
            videoGap = videoSigma - targetVideoSigma
        }
        let modulation = s.modulation(
            audioSigma: audioSigma, videoSigma: videoSigma, dtype: a.dtype, audioGap: audioGap, videoGap: videoGap)
        let audioSeconds = self.audioSeconds(batch: batch, tokens: audioIn.dim(1))
        let videoSeconds = videoTokenSeconds(thw: thw, fps: fps, temporalStride: temporalStride)

        var sources = [x]
        var partial: MLXArray? = nil
        let attnRes = v.attnRes
        for index in 0 ..< v.blocks.count {
            let block = v.blocks[index], audioBlock = s.blocks[index]
            let layerRope = rope[v.blockAttentionTypes[index]]
            let currentSources = sources, currentPartial = partial
            let (delta, newA) = audioBlock(
                a, modulation: modulation, text: enc.audioText, textMask: enc.textMask, audioSeconds: audioSeconds,
                videoSeconds: videoSeconds,
                videoAttn: {
                    let h = BlockAttentionResidual.attend(attnRes.attnProj, currentSources, partial: currentPartial)
                    let delta = block.attnSublayer(
                        h, y: enc.y, t0: t0, mask: enc.yMask, rope: layerRope, textKV: enc.textKV[index])
                    return (h, delta)
                })
            a = newA
            let h = BlockAttentionResidual.attend(
                attnRes.mlpProj, sources, partial: partial.map { $0 + delta } ?? delta)
            let mlpOut = block.mlpSublayer(h, t0: t0)
            partial = partial.map { $0 + delta + mlpOut } ?? (delta + mlpOut)
            if (index + 1) % v.config.attnResBlockSize == 0 || index == v.blocks.count - 1 {
                sources.append(partial!)
                partial = nil
            }
            if evalEachLayer {
                eval(sources + [a] + (partial.map { [$0] } ?? []))
            }
        }

        let xOut = BlockAttentionResidual.attend(attnRes.finalProj, sources)
        let videoOut = v.unpatchify(v.finalLayer(xOut, t: t), thw: thw)
        let audioOut = s.projOut(layerNormNoAffine(a, eps: 1e-5))
        return (videoOut.asType(.float32), audioOut.asType(.float32))
    }
}
