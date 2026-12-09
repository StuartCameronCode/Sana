// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/video_vae.py (decoder network): Diffusers `AutoencoderKLLTX2Video`'s decoder, non-causal
// (edge frames replicated in time, zeros in space). Channels-last (B, T, H, W, C); Conv3d weights (O, kt, kh, kw, I).

import Foundation
import MLX
import MLXNN

/// Options shared by every convolution of a decoder (not parameters).
public final class VAEConvOptions: @unchecked Sendable {
    /// Memory budget for the temporary buffers of one 3-D convolution (smaller = more slices, same result).
    public var convBudgetBytes: Int = 750_000_000
    public init() {}
}

/// Diffusers `PerChannelRMSNorm` (no parameters); the fused kernel accumulates in float32.
func rmsNormChannels(_ x: MLXArray, eps: Float = 1e-8) -> MLXArray {
    MLXFast.rmsNorm(x, weight: nil, eps: eps)
}

/// 3-D convolution, valid in time and zero-padded in space, computed in slices of output frames that are
/// evaluated one at a time (≈18× output bytes per frame of im2col buffers). Exact.
public func slicedConv3d(_ x: MLXArray, weight: MLXArray, bias: MLXArray, spatialPadding: Int, budgetBytes: Int) -> MLXArray {
    let kt = weight.dim(1)
    let frames = x.dim(1) - kt + 1
    let (h, w) = (x.dim(2), x.dim(3))
    let padding = IntOrTriple((0, spatialPadding, spatialPadding))
    let perFrame = 18 * h * w * max(weight.dim(0), weight.dim(-1)) * x.dtype.size
    let step = max(1, budgetBytes / max(perFrame, 1))
    if step >= frames {
        return conv3d(x, weight, padding: padding) + bias
    }
    var outputs: [MLXArray] = []
    var start = 0
    while start < frames {
        let out = conv3d(x[0..., start ..< min(start + step + kt - 1, x.dim(1))], weight, padding: padding) + bias
        eval(out)
        outputs.append(out)
        start += step
    }
    return concatenated(outputs, axis: 1)
}

public final class VAEConv3d: Module {
    public var weight: MLXArray
    public var bias: MLXArray

    public init(_ cin: Int, _ cout: Int, kernel: Int) {
        weight = MLXArray.zeros([cout, kernel, kernel, kernel, cin])
        bias = MLXArray.zeros([cout])
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray { conv3d(x, weight) + bias }
}

/// `LTX2VideoCausalConv3d` with kernel 3: edge frames replicated in time, zeros in space.
public final class CausalConv3d: Module {
    let kernel: Int
    let options: VAEConvOptions
    @ModuleInfo(key: "conv") var conv: VAEConv3d

    public init(_ cin: Int, _ cout: Int, kernel: Int = 3, options: VAEConvOptions) {
        self.kernel = kernel
        self.options = options
        _conv.wrappedValue = VAEConv3d(cin, cout, kernel: kernel)
    }

    public func callAsFunction(_ x: MLXArray, causal: Bool = false) -> MLXArray {
        let k = kernel
        var x = x
        if causal {
            x = concatenated([repeated(x[0..., 0 ..< 1], count: k - 1, axis: 1), x], axis: 1)
        } else if k > 1 {
            let p = (k - 1) / 2
            x = concatenated(
                [repeated(x[0..., 0 ..< 1], count: p, axis: 1), x, repeated(x[0..., (-1)...], count: p, axis: 1)], axis: 1)
        }
        return slicedConv3d(x, weight: conv.weight, bias: conv.bias, spatialPadding: k / 2, budgetBytes: options.convBudgetBytes)
    }
}

public final class ResnetBlock3d: Module {
    @ModuleInfo(key: "conv1") var conv1: CausalConv3d
    @ModuleInfo(key: "conv2") var conv2: CausalConv3d
    @ModuleInfo(key: "norm3") var norm3: LayerNorm?
    @ModuleInfo(key: "conv_shortcut") var convShortcut: VAEConv3d?

    public init(_ cin: Int, _ cout: Int? = nil, eps: Float = 1e-6, options: VAEConvOptions) {
        let cout = cout ?? cin
        _conv1.wrappedValue = CausalConv3d(cin, cout, options: options)
        _conv2.wrappedValue = CausalConv3d(cout, cout, options: options)
        if cin != cout {
            _norm3.wrappedValue = LayerNorm(dimensions: cin, eps: eps, affine: true, bias: true)
            _convShortcut.wrappedValue = VAEConv3d(cin, cout, kernel: 1)
        } else {
            _norm3.wrappedValue = nil
            _convShortcut.wrappedValue = nil
        }
    }

    public func callAsFunction(_ x: MLXArray, causal: Bool = false) -> MLXArray {
        var h = conv1(silu(rmsNormChannels(x)), causal: causal)
        h = conv2(silu(rmsNormChannels(h)), causal: causal)
        var x = x
        if let norm3, let convShortcut { x = convShortcut(norm3(x)) }
        return h + x
    }
}

/// Channels (c, st, sh, sw) -> time/height/width, then drop the first `st - 1` frames (Diffusers order).
func depthToSpace(_ x: MLXArray, stride: (Int, Int, Int)) -> MLXArray {
    let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
    let (st, sh, sw) = stride
    let y = x.reshaped([b, t, h, w, c / (st * sh * sw), st, sh, sw])
        .transposed(0, 1, 5, 2, 6, 3, 7, 4).reshaped(b, t * st, h * sh, w * sw, -1)
    return y[0..., (st - 1)...]
}

public final class Upsampler3d: Module {
    let stride: (Int, Int, Int)
    let residual: Bool
    let upscaleFactor: Int
    @ModuleInfo(key: "conv") var conv: CausalConv3d

    public init(_ cin: Int, stride: (Int, Int, Int), residual: Bool, upscaleFactor: Int, options: VAEConvOptions) {
        self.stride = stride
        self.residual = residual
        self.upscaleFactor = upscaleFactor
        _conv.wrappedValue = CausalConv3d(cin, cin * stride.0 * stride.1 * stride.2 / upscaleFactor, options: options)
    }

    public func callAsFunction(_ x: MLXArray, causal: Bool = false) -> MLXArray {
        var y = depthToSpace(conv(x, causal: causal), stride: stride)
        if residual {
            let r = depthToSpace(x, stride: stride)
            y = y + tiled(r, repetitions: [1, 1, 1, 1, stride.0 * stride.1 * stride.2 / upscaleFactor])
        }
        return y
    }
}

public final class MidBlock3d: Module {
    @ModuleInfo(key: "resnets") var resnets: [ResnetBlock3d]

    public init(_ channels: Int, layers: Int, eps: Float, options: VAEConvOptions) {
        _resnets.wrappedValue = (0 ..< layers).map { _ in ResnetBlock3d(channels, eps: eps, options: options) }
    }

    public func callAsFunction(_ x: MLXArray, causal: Bool = false) -> MLXArray {
        resnets.reduce(x) { $1($0, causal: causal) }
    }
}

public final class UpBlock3d: Module {
    @ModuleInfo(key: "conv_in") var convIn: ResnetBlock3d?
    @ModuleInfo(key: "upsamplers") var upsamplers: [Upsampler3d]
    @ModuleInfo(key: "resnets") var resnets: [ResnetBlock3d]

    public init(
        _ cin: Int, _ cout: Int, layers: Int, eps: Float, scale: Bool, upsampleType: String, residual: Bool,
        upscaleFactor: Int, options: VAEConvOptions
    ) throws {
        _convIn.wrappedValue = cin != cout ? ResnetBlock3d(cin, cout, eps: eps, options: options) : nil
        if scale {
            let stride: (Int, Int, Int)
            switch upsampleType {
            case "spatial": stride = (1, 2, 2)
            case "temporal": stride = (2, 1, 1)
            case "spatiotemporal": stride = (2, 2, 2)
            default: throw SanaError("Unknown upsample type \(upsampleType)")
            }
            _upsamplers.wrappedValue = [
                Upsampler3d(cout * upscaleFactor, stride: stride, residual: residual, upscaleFactor: upscaleFactor, options: options)
            ]
        } else {
            _upsamplers.wrappedValue = []
        }
        _resnets.wrappedValue = (0 ..< layers).map { _ in ResnetBlock3d(cout, eps: eps, options: options) }
    }

    public func callAsFunction(_ x: MLXArray, causal: Bool = false, evalLayers: Bool = false) -> MLXArray {
        var x = x
        if let convIn { x = convIn(x, causal: causal) }
        for upsampler in upsamplers { x = upsampler(x, causal: causal) }
        for resnet in resnets {
            if evalLayers { eval(x) }
            x = resnet(x, causal: causal)
        }
        return x
    }
}

/// The LTX VAE `config.json` (only the decoder fields).
public struct VideoVAEConfig: Sendable {
    public var latentChannels: Int
    public var outChannels = 3
    public var decoderBlockOutChannels: [Int]
    public var decoderLayersPerBlock: [Int]
    public var decoderSpatioTemporalScaling: [Bool]
    public var upsampleResidual: [Bool]
    public var upsampleFactor: [Int]
    public var upsampleType: [String]  // already in decoder order
    public var resnetNormEps: Float = 1e-6
    public var patchSize = 4
    public var decoderCausal = false
    public var scalingFactor: Float = 1
    public var temporalCompressionRatio = 8

    public init(json: [String: Any]) throws {
        func ints(_ k: String) -> [Int]? { (json[k] as? [NSNumber])?.map(\.intValue) }
        func boolList(_ k: String, _ n: Int, _ d: Bool) -> [Bool] {
            if let list = json[k] as? [NSNumber] { return list.map(\.boolValue) }
            if let b = json[k] as? NSNumber { return Array(repeating: b.boolValue, count: n) }
            return Array(repeating: d, count: n)
        }
        guard let layers = ints("decoder_layers_per_block"), let channels = ints("decoder_block_out_channels"),
            let latent = (json["latent_channels"] as? NSNumber)?.intValue
        else { throw SanaError("The video VAE config lacks decoder fields.") }
        let n = layers.count
        if boolList("decoder_inject_noise", n, false).contains(true) || (json["timestep_conditioning"] as? NSNumber)?.boolValue == true {
            throw SanaError("Noise injection and timestep conditioning are not ported.")
        }
        if let mode = json["decoder_spatial_padding_mode"] as? String, mode != "zeros" {
            throw SanaError("Only zero spatial padding is ported.")
        }
        if let pt = (json["patch_size_t"] as? NSNumber)?.intValue, pt != 1 {
            throw SanaError("patch_size_t > 1 is not ported.")
        }
        latentChannels = latent
        outChannels = (json["out_channels"] as? NSNumber)?.intValue ?? 3
        decoderBlockOutChannels = channels.reversed()
        decoderLayersPerBlock = layers.reversed()
        decoderSpatioTemporalScaling = boolList("decoder_spatio_temporal_scaling", n - 1, true).reversed()
        upsampleResidual = boolList("upsample_residual", n - 1, true).reversed()
        upsampleFactor = (ints("upsample_factor") ?? Array(repeating: 2, count: n - 1)).reversed()
        if let types = json["upsample_type"] as? [String] {
            upsampleType = types
        } else if let types = json["decoder_upsample_type"] as? [String] {
            upsampleType = types.reversed()  // see diffusion/model/builder.py
        } else {
            throw SanaError("The video VAE config has no upsample_type.")
        }
        resnetNormEps = (json["resnet_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
        patchSize = (json["patch_size"] as? NSNumber)?.intValue ?? 4
        decoderCausal = (json["decoder_causal"] as? NSNumber)?.boolValue ?? false
        scalingFactor = (json["scaling_factor"] as? NSNumber)?.floatValue ?? 1
        temporalCompressionRatio = (json["temporal_compression_ratio"] as? NSNumber)?.intValue ?? 8
    }
}

/// `LTX2VideoDecoder3d` without timestep conditioning or noise injection (the LTX-2.3 VAE uses neither).
public final class Decoder3d: Module {
    let patchSize: Int
    let causal: Bool
    @ModuleInfo(key: "conv_in") var convIn: CausalConv3d
    @ModuleInfo(key: "mid_block") var midBlock: MidBlock3d
    @ModuleInfo(key: "up_blocks") var upBlocks: [UpBlock3d]
    @ModuleInfo(key: "conv_out") var convOut: CausalConv3d

    public init(_ cfg: VideoVAEConfig, options: VAEConvOptions) throws {
        patchSize = cfg.patchSize
        causal = cfg.decoderCausal
        let channels = cfg.decoderBlockOutChannels, layers = cfg.decoderLayersPerBlock
        let factor = cfg.upsampleFactor, eps = cfg.resnetNormEps
        var out = channels[0]
        _convIn.wrappedValue = CausalConv3d(cfg.latentChannels, out, options: options)
        _midBlock.wrappedValue = MidBlock3d(out, layers: layers[0], eps: eps, options: options)
        var blocks: [UpBlock3d] = []
        for i in 0 ..< channels.count {
            let cin = out / factor[i]
            out = channels[i] / factor[i]
            blocks.append(try UpBlock3d(
                cin, out, layers: layers[i + 1], eps: eps, scale: cfg.decoderSpatioTemporalScaling[i],
                upsampleType: cfg.upsampleType[i], residual: cfg.upsampleResidual[i], upscaleFactor: factor[i],
                options: options))
        }
        _upBlocks.wrappedValue = blocks
        _convOut.wrappedValue = CausalConv3d(out, cfg.outChannels * cfg.patchSize * cfg.patchSize, options: options)
    }

    /// Latents (B, T, H, W, C) -> pixels (B, 8(T-1)+1, 32H, 32W, 3) in about [-1, 1].
    public func callAsFunction(_ z: MLXArray, evalBlocks: Bool = false) -> MLXArray {
        var x = midBlock(convIn(z, causal: causal), causal: causal)
        for block in upBlocks {
            if evalBlocks { eval(x) }
            x = block(x, causal: causal, evalLayers: evalBlocks)
        }
        if evalBlocks { eval(x) }
        x = convOut(silu(rmsNormChannels(x)), causal: causal)
        let (b, t, h, w) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let p = patchSize
        // channel = c·p·p + i·p + j; pixel (h·p + j, w·p + i)
        x = x.reshaped([b, t, h, w, -1, p, p])
        return x.transposed(0, 1, 2, 6, 3, 5, 4).reshaped(b, t, h * p, w * p, -1)
    }
}
