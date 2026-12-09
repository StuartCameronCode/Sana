// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/sampler.py. Flow convention: x_sigma = (1 - sigma) x0 + sigma noise; the model predicts
// noise - x0. Noise comes from MLX random keys derived from the seed, bit-identical to the Python MLX port.

import Foundation
import MLX

public struct AVSamplerConfig: Codable, Sendable, Equatable {
    public var steps = 30
    public var videoShift = 12.0
    public var audioShift = 3.0
    public var videoCFGHighNoise = 3.0  // video CFG while video sigma > cfgThreshold
    public var videoCFG = 6.0
    public var cfgThreshold = 0.85
    public var audioCFG = 7.0
    public var videoCFGInterval = [0.5, 1.0]  // CFG = 1 outside these sigma ranges
    public var audioCFGInterval = [0.3, 1.0]
    public var videoCFGRescale = 0.7
    public var eta = 0.6

    public init(steps: Int = 30) { self.steps = steps }
}

public struct FewStepSamplerConfig: Codable, Sendable, Equatable {
    public var steps = 8  // 8 or 4
    public var audioShift = 2.0
    public var shiftTokens = [4290.0, 41400.0]
    public var shiftRange = [3.0, 22.141101]
    public var shiftMax = 18.0

    public init(steps: Int = 8) { self.steps = steps }
}

/// The few-step model was distilled on exactly these video noise levels (4 steps = every other point of 8).
public let fewstepVideoSigmas: [Int: [Double]] = [
    8: [0.9998332262, 0.9765623182, 0.9471688271, 0.9088703563, 0.8568977118, 0.7823363063, 0.6663702130, 0.4612543286],
    4: [0.9998332262, 0.9471688271, 0.8568977118, 0.6663702130],
]

/// Flow shift on a Double grid (schedules are computed on the CPU, like PyTorch does).
public func shiftSigma(_ sigma: [Double], shift: Double) -> [Double] {
    sigma.map { $0 == 1 ? 1.0 : shift * $0 / (1 + (shift - 1) * $0) }
}

/// Video and audio sigmas of the base sampler: one shared clock, separate flow shifts (float32 like PyTorch).
public func baseSigmas(_ cfg: AVSamplerConfig) -> (video: [Float], audio: [Float]) {
    // np.linspace(1, 0, steps + 1, dtype=float32): computed in float64 then cast to float32.
    let n = cfg.steps + 1
    let clock: [Double] = (0 ..< n).map { i in
        let step = (0.0 - 1.0) / Double(n - 1)
        return Double(Float(i == n - 1 ? 0.0 : 1.0 + Double(i) * step))
    }
    return (
        shiftSigma(clock, shift: cfg.videoShift).map { Float($0) },
        shiftSigma(clock, shift: cfg.audioShift).map { Float($0) }
    )
}

public func fewstepVideoShift(tokens: Int, _ cfg: FewStepSamplerConfig) -> Double {
    let (lo, hi) = (cfg.shiftTokens[0], cfg.shiftTokens[1])
    let (a, b) = (cfg.shiftRange[0], cfg.shiftRange[1])
    let ratio = min(1.0, max(0.0, (Double(tokens) - lo) / (hi - lo)))
    return min(exp(log(a) + (log(b) - log(a)) * ratio), cfg.shiftMax)
}

/// Video sigmas of the distilled grid (plus 0) and the audio sigmas that follow them on the shared clock.
public func fewstepSigmas(tokens: Int, _ cfg: FewStepSamplerConfig) throws -> (video: [Float], audio: [Float]) {
    guard let grid = fewstepVideoSigmas[cfg.steps] else {
        throw SanaError("The few-step model supports [4, 8] steps.")
    }
    let videoShift = fewstepVideoShift(tokens: tokens, cfg)
    let video = grid + [0.0]
    let audio = shiftSigma(shiftSigma(video, shift: 1.0 / videoShift), shift: cfg.audioShift)
    return (video.map { Float($0) }, audio.map { Float($0) })
}

/// Independent, reproducible noise for both streams (same keys as the Python port).
public func initialNoise(videoShape: [Int], audioShape: [Int], seed: UInt64) -> (MLXArray, MLXArray) {
    let videoSeed = seed
    let audioSeed = videoSeed &+ 0x9E37_79B9_7F4A_7C15  // mod 2^64
    let video = MLXRandom.normal(videoShape, key: MLXRandom.key(videoSeed % (1 << 63)))
    let audio = MLXRandom.normal(audioShape, key: MLXRandom.key(audioSeed % (1 << 63)))
    return (video, audio)
}

/// CFG rescale with the unbiased standard deviation (`torch.std`'s default).
public func rescaleCFG(cond: MLXArray, guided: MLXArray, phi: Double) -> MLXArray {
    let axes = Array(1 ..< cond.ndim)
    let ratio = std(cond, axes: axes, keepDims: true, ddof: 1)
        / maximum(std(guided, axes: axes, keepDims: true, ddof: 1), MLXArray(Float(1e-8)))
    return Float(phi) * (guided * ratio) + Float(1 - phi) * guided
}

/// The re-noising stream: key `seed + 7919`, split once per draw.
public struct NoiseStream {
    var key: MLXArray

    public init(seed: UInt64) { key = MLXRandom.key(seed &+ 7919) }

    public mutating func normal(_ shape: [Int]) -> MLXArray {
        let (next, sub) = MLXRandom.split(key: key)
        key = next
        return MLXRandom.normal(shape, key: sub)
    }

    /// Advances the stream by `draws` draws without generating noise (same key splits as `normal`).
    public mutating func skip(draws: Int) {
        for _ in 0 ..< max(0, draws) {
            let (next, _) = MLXRandom.split(key: key)
            key = next
        }
    }
}

/// Noise draws the base sampler makes in its first `steps` steps (video then audio, when the next sigma > 0).
public func baseNoiseDraws(_ cfg: AVSamplerConfig, steps: Int) -> Int {
    let (videoSigmas, audioSigmas) = baseSigmas(cfg)
    var draws = 0
    for i in 0 ..< min(steps, cfg.steps) {
        if videoSigmas[i + 1] > 0 { draws += 1 }
        if audioSigmas[i + 1] > 0 { draws += 1 }
    }
    return draws
}

/// Noise draws the few-step sampler makes in its first `steps` steps (video and audio after every step but the last).
public func fewstepNoiseDraws(_ cfg: FewStepSamplerConfig, steps: Int) -> Int {
    2 * max(0, min(steps, cfg.steps - 1))
}

func filled(_ count: Int, _ value: Float) -> MLXArray {
    MLXArray([Float](repeating: value, count: count))
}

/// Called after every step with (step, total).
public typealias SamplerProgress = (Int, Int) -> Void

/// Called after every step (after `eval`) with (step, total, predicted clean video latents, video, audio).
/// `video`/`audio` are the sampler state after `step` steps: passing them back with `startStep: step` resumes
/// bit-identically. Throwing stops sampling (used to pause).
public typealias SamplerStepHook = (_ step: Int, _ total: Int, _ x0Video: MLXArray, _ video: MLXArray, _ audio: MLXArray) throws -> Void

/// Optional per-call options passed to the model.
public struct ModelCallOptions {
    public var evalEachLayer = false
    public init(evalEachLayer: Bool = false) { self.evalEachLayer = evalEachLayer }
}

/// Denoise `video` (B, C, T, H, W) and `audio` (B, N, C) from pure noise with the base model (CFG).
/// Throws `CancellationError` if the current task is cancelled (checked before every model call).
public func sampleAV(
    model: SanaVideo25Model, video: MLXArray, audio: MLXArray, text: MLXArray, textMask: MLXArray,
    nullText: MLXArray, nullMask: MLXArray, fps: Int, cfg: AVSamplerConfig = .init(), seed: UInt64 = 0,
    options: ModelCallOptions = .init(), progress: SamplerProgress? = nil, startStep: Int = 0,
    onStep: SamplerStepHook? = nil
) throws -> (MLXArray, MLXArray) {
    let batch = audio.dim(0)
    let (videoSigmas, audioSigmas) = baseSigmas(cfg)
    var noise = NoiseStream(seed: seed)
    noise.skip(draws: baseNoiseDraws(cfg, steps: startStep))
    let nullText = broadcast(nullText, to: text.shape)
    let nullMask = broadcast(nullMask, to: textMask.shape)
    let fpsArray = filled(batch, Float(fps))
    let condText = model.encodeText(text, mask: textMask)
    let uncondText = model.encodeText(nullText, mask: nullMask)
    let thw = (video.dim(2), video.dim(3), video.dim(4))
    let rope = try model.video.ropeTables(thw)

    func inRange(_ sigma: Double, _ interval: [Double]) -> Bool { interval[0] <= sigma && sigma <= interval[1] }
    func step(_ x: MLXArray, _ velocity: MLXArray, _ s0: Float, _ s1: Float) -> MLXArray {
        let x0 = x - s0 * velocity
        var eps = x + (1 - s0) * velocity
        if s1 > 0 {
            eps = Float((1 - cfg.eta * cfg.eta).squareRoot()) * eps + Float(cfg.eta) * noise.normal(x.shape)
        }
        return (1 - s1) * x0 + s1 * eps
    }

    var video = video.asType(.float32)
    var audio = audio.asType(.float32)
    for i in max(0, startStep) ..< cfg.steps {
        let sv = videoSigmas[i], sa = audioSigmas[i]
        var wv = Double(sv) > cfg.cfgThreshold ? cfg.videoCFGHighNoise : cfg.videoCFG
        wv = inRange(Double(sv), cfg.videoCFGInterval) ? wv : 1.0
        let wa = inRange(Double(sa), cfg.audioCFGInterval) ? cfg.audioCFG : 1.0
        let sigmaV = filled(batch, sv)
        let sigmaA = filled(batch, sa)
        try Task.checkCancellation()
        var (v, a) = try model(
            video: video, audio: audio, videoSigma: sigmaV, audioSigma: sigmaA, fps: fpsArray,
            encodedText: condText, rope: rope, evalEachLayer: options.evalEachLayer)
        if wv != 1 || wa != 1 {
            eval(v, a)
            try Task.checkCancellation()
            let (vu, au) = try model(
                video: video, audio: audio, videoSigma: sigmaV, audioSigma: sigmaA, fps: fpsArray,
                encodedText: uncondText, rope: rope, evalEachLayer: options.evalEachLayer)
            if wv != 1 {
                v = rescaleCFG(cond: v, guided: vu + Float(wv) * (v - vu), phi: cfg.videoCFGRescale)
            }
            if wa != 1 {
                a = au + Float(wa) * (a - au)
            }
        }
        let x0 = onStep == nil ? nil : video - sv * v
        video = step(video, v, sv, videoSigmas[i + 1])
        audio = step(audio, a, sa, audioSigmas[i + 1])
        if let x0 { eval(video, audio, x0) } else { eval(video, audio) }
        if let onStep, let x0 { try onStep(i + 1, cfg.steps, x0, video, audio) }
        progress?(i + 1, cfg.steps)
    }
    return (video, audio)
}

/// Few-step sampling without guidance: predict the clean latents, re-noise to the next sigma, repeat.
public func sampleAVFewStep(
    model: SanaVideo25Model, video: MLXArray, audio: MLXArray, text: MLXArray, textMask: MLXArray, fps: Int,
    cfg: FewStepSamplerConfig = .init(), seed: UInt64 = 0, options: ModelCallOptions = .init(),
    progress: SamplerProgress? = nil, startStep: Int = 0, onStep: SamplerStepHook? = nil
) throws -> (MLXArray, MLXArray) {
    let batch = audio.dim(0)
    let tokens = video.dim(2) * video.dim(3) * video.dim(4)
    let (videoSigmas, audioSigmas) = try fewstepSigmas(tokens: tokens, cfg)
    var noise = NoiseStream(seed: seed)
    noise.skip(draws: fewstepNoiseDraws(cfg, steps: startStep))
    let fpsArray = filled(batch, Float(fps))
    let zero = MLXArray.zeros([batch])
    let encoded = model.encodeText(text, mask: textMask)
    let rope = try model.video.ropeTables((video.dim(2), video.dim(3), video.dim(4)))
    var video = video.asType(.float32)
    var audio = audio.asType(.float32)
    for i in max(0, startStep) ..< cfg.steps {
        let sv = videoSigmas[i], sa = audioSigmas[i]
        try Task.checkCancellation()
        let (v, a) = try model(
            video: video, audio: audio, videoSigma: filled(batch, sv),
            audioSigma: filled(batch, sa), fps: fpsArray, targetVideoSigma: zero,
            targetAudioSigma: zero, encodedText: encoded, rope: rope, evalEachLayer: options.evalEachLayer)
        video = video - sv * v
        audio = audio - sa * a
        let x0 = video
        if i < cfg.steps - 1 {
            let nv = videoSigmas[i + 1], na = audioSigmas[i + 1]
            video = (1 - nv) * video + nv * noise.normal(video.shape)
            audio = (1 - na) * audio + na * noise.normal(audio.shape)
        }
        if onStep != nil { eval(video, audio, x0) } else { eval(video, audio) }
        try onStep?(i + 1, cfg.steps, x0, video, audio)
        progress?(i + 1, cfg.steps)
    }
    return (video, audio)
}
