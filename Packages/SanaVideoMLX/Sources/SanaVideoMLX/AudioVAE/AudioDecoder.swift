// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/audio_vae.py: the MiniMax-H3 audio VAE decoder (dec_in_proj + BigVGAN). Channels-last
// (B, L, C), float32 throughout (the model degrades audibly in bfloat16). Weight norm is folded at conversion.

import Foundation
import MLX
import MLXNN

public enum AudioVAEConstants {
    public static let sampleRate = 32000
    public static let hopLength = 800
}

// MARK: - Kaiser-windowed sinc filter

/// Modified Bessel function of the first kind, order 0 (power series, as `np.i0` for these arguments).
func besselI0(_ x: Double) -> Double {
    var sum = 1.0, term = 1.0, k = 1.0
    let y = x * x / 4
    while true {
        term *= y / (k * k)
        sum += term
        if term < sum * 1e-17 { break }
        k += 1
    }
    return sum
}

/// `np.kaiser(m, beta)`.
func kaiserWindow(_ m: Int, beta: Double) -> [Double] {
    if m == 1 { return [1] }
    return (0 ..< m).map { n in
        let r = 2.0 * Double(n) / Double(m - 1) - 1.0
        return besselI0(beta * (1 - r * r).squareRoot()) / besselI0(beta)
    }
}

/// Kaiser-windowed sinc low-pass filter (the checkpoint stores the same values).
public func kaiserSincFilter1d(cutoff: Double, halfWidth: Double, kernelSize: Int) -> [Float] {
    let halfSize = kernelSize / 2
    let attenuation = 2.285 * Double(halfSize - 1) * Double.pi * (4 * halfWidth) + 7.95
    let beta: Double
    if attenuation > 50 {
        beta = 0.1102 * (attenuation - 8.7)
    } else if attenuation >= 21 {
        beta = 0.5842 * pow(attenuation - 21, 0.4) + 0.07886 * (attenuation - 21)
    } else {
        beta = 0
    }
    let window = kaiserWindow(kernelSize, beta: beta)
    let time: [Double] =
        kernelSize % 2 == 0
        ? (-halfSize ..< halfSize).map { Double($0) + 0.5 } : (0 ..< kernelSize).map { Double($0 - halfSize) }
    func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(Double.pi * x) / (Double.pi * x) }
    let filter = zip(window, time).map { 2 * cutoff * $0 * sinc(2 * cutoff * $1) }
    let total = filter.reduce(0, +)
    return filter.map { Float($0 / total) }
}

func edgePad(_ x: MLXArray, left: Int, right: Int) -> MLXArray {
    var parts: [MLXArray] = []
    if left > 0 { parts.append(repeated(x[0..., 0 ..< 1], count: left, axis: 1)) }
    parts.append(x)
    if right > 0 { parts.append(repeated(x[0..., (-1)...], count: right, axis: 1)) }
    return parts.count > 1 ? concatenated(parts, axis: 1) : x
}

// MARK: - Layers

/// Conv1d with PyTorch padding semantics; weight (O, K, I).
public final class AudioConv1d: Module, UnaryLayer {
    public var weight: MLXArray
    public var bias: MLXArray?
    let stride: Int, padding: Int, dilation: Int

    public init(_ cin: Int, _ cout: Int, kernel: Int, stride: Int = 1, padding: Int = 0, dilation: Int = 1, bias: Bool = true) {
        weight = MLXArray.zeros([cout, kernel, cin])
        self.bias = bias ? MLXArray.zeros([cout]) : nil
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv1d(x, weight, stride: stride, padding: padding, dilation: dilation)
        return bias.map { y + $0 } ?? y
    }
}

/// ConvTranspose1d with PyTorch semantics; weight (O, K, I).
public final class AudioConvTranspose1d: Module, UnaryLayer {
    public var weight: MLXArray
    public var bias: MLXArray
    let stride: Int, padding: Int

    public init(_ cin: Int, _ cout: Int, kernel: Int, stride: Int, padding: Int) {
        weight = MLXArray.zeros([cout, kernel, cin])
        bias = MLXArray.zeros([cout])
        self.stride = stride
        self.padding = padding
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        convTransposed1d(x, weight, stride: stride, padding: padding) + bias
    }
}

public final class SnakeBeta: Module, UnaryLayer {
    public var alpha: MLXArray
    public var beta: MLXArray

    public init(_ channels: Int) {
        alpha = MLXArray.zeros([channels])
        beta = MLXArray.zeros([channels])
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let a = exp(alpha), b = exp(beta)
        return x + (1.0 / (b + 1e-9)) * square(sin(a * x))
    }
}

public final class UpSample1d: Module, UnaryLayer {
    let ratio: Int, kernelSize: Int, pad: Int, padLeft: Int, padRight: Int
    @ParameterInfo(key: "filter") var filterTaps: MLXArray

    public init(ratio: Int = 2, kernelSize: Int = 12) {
        self.ratio = ratio
        self.kernelSize = kernelSize
        pad = kernelSize / ratio - 1
        padLeft = pad * ratio + (kernelSize - ratio) / 2
        padRight = pad * ratio + (kernelSize - ratio + 1) / 2
        _filterTaps.wrappedValue = MLXArray(
            kaiserSincFilter1d(cutoff: 0.5 / Double(ratio), halfWidth: 0.6 / Double(ratio), kernelSize: kernelSize))
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let channels = x.dim(-1)
        let padded = edgePad(x, left: pad, right: pad)
        let weight = broadcast(filterTaps[.newAxis, 0..., .newAxis], to: [channels, kernelSize, 1])
        let y = Float(ratio) * convTransposed1d(padded, weight, stride: ratio, groups: channels)
        return y[0..., padLeft ..< (y.dim(1) - padRight)]
    }
}

public final class LowPassFilter1d: Module, UnaryLayer {
    let padLeft: Int, padRight: Int, stride: Int, kernelSize: Int
    @ParameterInfo(key: "filter") var filterTaps: MLXArray

    public init(cutoff: Double, halfWidth: Double, stride: Int, kernelSize: Int) {
        let even = kernelSize % 2 == 0
        padLeft = kernelSize / 2 - (even ? 1 : 0)
        padRight = kernelSize / 2
        self.stride = stride
        self.kernelSize = kernelSize
        _filterTaps.wrappedValue = MLXArray(kaiserSincFilter1d(cutoff: cutoff, halfWidth: halfWidth, kernelSize: kernelSize))
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let channels = x.dim(-1)
        let padded = edgePad(x, left: padLeft, right: padRight)
        let weight = broadcast(filterTaps[.newAxis, 0..., .newAxis], to: [channels, kernelSize, 1])
        return conv1d(padded, weight, stride: stride, groups: channels)
    }
}

public final class DownSample1d: Module, UnaryLayer {
    @ModuleInfo(key: "lowpass") var lowpass: LowPassFilter1d

    public init(ratio: Int = 2, kernelSize: Int = 12) {
        _lowpass.wrappedValue = LowPassFilter1d(
            cutoff: 0.5 / Double(ratio), halfWidth: 0.6 / Double(ratio), stride: ratio, kernelSize: kernelSize)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray { lowpass(x) }
}

public final class Activation1d: Module, UnaryLayer {
    @ModuleInfo(key: "act") var act: SnakeBeta
    @ModuleInfo(key: "upsample") var upsample: UpSample1d
    @ModuleInfo(key: "downsample") var downsample: DownSample1d

    public init(_ channels: Int) {
        _act.wrappedValue = SnakeBeta(channels)
        _upsample.wrappedValue = UpSample1d()
        _downsample.wrappedValue = DownSample1d()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray { downsample(act(upsample(x))) }
}

public final class AMPBlock: Module, UnaryLayer {
    @ModuleInfo(key: "convs1") var convs1: [AudioConv1d]
    @ModuleInfo(key: "convs2") var convs2: [AudioConv1d]
    @ModuleInfo(key: "activations") var activations: [Activation1d]

    public init(_ channels: Int, kernel: Int, dilations: [Int]) {
        _convs1.wrappedValue = dilations.map {
            AudioConv1d(channels, channels, kernel: kernel, padding: (kernel * $0 - $0) / 2, dilation: $0)
        }
        _convs2.wrappedValue = dilations.map { _ in
            AudioConv1d(channels, channels, kernel: kernel, padding: (kernel - 1) / 2)
        }
        _activations.wrappedValue = (0 ..< 2 * dilations.count).map { _ in Activation1d(channels) }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = x
        for i in 0 ..< convs1.count {
            x = convs2[i](activations[2 * i + 1](convs1[i](activations[2 * i](x)))) + x
        }
        return x
    }
}

public final class BigVGANDecoder: Module {
    let numKernels: Int
    @ModuleInfo(key: "conv_pre") var convPre: AudioConv1d
    @ModuleInfo(key: "ups") var ups: [[AudioConvTranspose1d]]
    @ModuleInfo(key: "resblocks") var resblocks: [AMPBlock]
    @ModuleInfo(key: "activation_post") var activationPost: Activation1d
    @ModuleInfo(key: "conv_post") var convPost: AudioConv1d

    public init(inChannels: Int, initial: Int, rates: [Int], kernels: [Int], resblockKernels: [Int], resblockDilations: [[Int]]) {
        numKernels = resblockKernels.count
        _convPre.wrappedValue = AudioConv1d(inChannels, initial, kernel: 7, padding: 3)
        _ups.wrappedValue = zip(rates, kernels).enumerated().map { i, rk in
            [AudioConvTranspose1d(initial >> i, initial >> (i + 1), kernel: rk.1, stride: rk.0, padding: (rk.1 - rk.0) / 2)]
        }
        var blocks: [AMPBlock] = []
        var channels = initial
        for i in 0 ..< rates.count {
            channels = initial >> (i + 1)
            for (kernel, dilation) in zip(resblockKernels, resblockDilations) {
                blocks.append(AMPBlock(channels, kernel: kernel, dilations: dilation))
            }
        }
        _resblocks.wrappedValue = blocks
        _activationPost.wrappedValue = Activation1d(channels)
        _convPost.wrappedValue = AudioConv1d(channels, 1, kernel: 7, padding: 3, bias: false)
    }

    public func callAsFunction(_ x: MLXArray, evalStages: Bool = false) throws -> MLXArray {
        var x = convPre(x)
        for (i, up) in ups.enumerated() {
            x = up[0](x)
            let blocks = resblocks[(i * numKernels) ..< ((i + 1) * numKernels)]
            var residual = blocks.first!(x)
            for block in blocks.dropFirst() { residual = residual + block(x) }
            x = residual / Float(numKernels)
            if evalStages {
                eval(x)
                try Task.checkCancellation()
            }
        }
        x = convPost(activationPost(x))
        return clip(x, min: -1.0, max: 1.0)
    }
}

/// Configuration of the audio VAE (`config.json` of the H3 `audio_vae/` folder or of a converted directory).
public struct AudioVAEConfig: Sendable {
    public var latentChannels = 32
    public var latentDim = 2048
    public var decoderDim = 1024
    public var decoderRates = [5, 5, 2, 2, 2, 2, 2]
    public var decoderKernelSizes = [9, 9, 4, 4, 4, 4, 4]
    public var resblockKernelSizes = [3, 7, 11]
    public var resblockDilationSizes = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
    public var sampleRate = AudioVAEConstants.sampleRate
    public var latentsMean: [Float] = []
    public var latentsStd: [Float] = []

    public init(json: [String: Any]) throws {
        func ints(_ k: String) -> [Int]? { (json[k] as? [NSNumber])?.map(\.intValue) }
        latentChannels = (json["latent_channels"] as? NSNumber)?.intValue ?? latentChannels
        latentDim = (json["latent_dim"] as? NSNumber)?.intValue ?? latentDim
        decoderDim = (json["decoder_dim"] as? NSNumber)?.intValue ?? decoderDim
        decoderRates = ints("decoder_rates") ?? decoderRates
        decoderKernelSizes = ints("decoder_kernel_sizes") ?? decoderKernelSizes
        resblockKernelSizes = ints("resblock_kernel_sizes") ?? resblockKernelSizes
        if let d = json["resblock_dilation_sizes"] as? [[NSNumber]] { resblockDilationSizes = d.map { $0.map(\.intValue) } }
        sampleRate = (json["sampling_rate"] as? NSNumber)?.intValue ?? sampleRate
        guard let mean = json["latents_mean"] as? [NSNumber], let std = json["latents_std"] as? [NSNumber] else {
            throw SanaError("The audio VAE config has no latents_mean / latents_std.")
        }
        latentsMean = mean.map(\.floatValue)
        latentsStd = std.map(\.floatValue)
    }
}

/// `dec_in_proj` + BigVGAN; `decode` maps normalised stereo latents (B, T, 64) to waveforms (B, 2, T·hop).
public final class AudioDecoder: Module {
    public let config: AudioVAEConfig
    public let latentChannels: Int
    public let hopLength: Int
    public let sampleRate: Int
    let _mean: MLXArray
    let _std: MLXArray
    @ModuleInfo(key: "dec_in_proj") public var decInProj: AudioConv1d
    @ModuleInfo(key: "decoder") public var decoder: BigVGANDecoder

    public init(_ config: AudioVAEConfig) {
        self.config = config
        latentChannels = config.latentChannels
        hopLength = config.decoderRates.reduce(1, *)
        sampleRate = config.sampleRate
        _mean = MLXArray(config.latentsMean)
        _std = MLXArray(config.latentsStd)
        _decInProj.wrappedValue = AudioConv1d(config.latentChannels, config.latentDim, kernel: 1)
        _decoder.wrappedValue = BigVGANDecoder(
            inChannels: config.latentDim, initial: config.decoderDim, rates: config.decoderRates,
            kernels: config.decoderKernelSizes, resblockKernels: config.resblockKernelSizes,
            resblockDilations: config.resblockDilationSizes)
    }

    public var latentsMean: MLXArray { _mean }
    public var latentsStd: MLXArray { _std }

    /// Denormalised mono latents (B, T, C) -> waveforms (B, T·hop).
    public func decodeMono(_ latents: MLXArray) throws -> MLXArray {
        try decoder(decInProj(latents.asType(.float32)), evalStages: true)[.ellipsis, 0]
    }

    /// Normalised stereo latents (B, T, 2C) -> waveform (B, 2, T·hop), like `StereoAudioVAE.decode`.
    public func decode(_ latents: MLXArray, numSamples: Int? = nil) throws -> MLXArray {
        let (b, t) = (latents.dim(0), latents.dim(1))
        let c = latentChannels
        var z = latents.asType(.float32).reshaped(b, t, 2, c).transposed(0, 2, 1, 3).reshaped(b * 2, t, c)
        z = z * _std + _mean
        let waveform = try decodeMono(z).reshaped(b, 2, -1)
        if let numSamples { return waveform[.ellipsis, 0 ..< min(numSamples, waveform.dim(-1))] }
        return waveform
    }

    /// Load `config.json` + `model.safetensors` written by either converter.
    public static func fromPretrained(_ directory: URL) throws -> AudioDecoder {
        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw SanaError("\(directory.path) not found; convert the audio VAE first (video25-cli models convert).")
        }
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("config.json"))) as! [String: Any]
        let model = AudioDecoder(try AudioVAEConfig(json: json))
        let weights = try SafetensorsIO.load(directory.appendingPathComponent("model.safetensors"))
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(model.parameters())
        return model
    }
}
