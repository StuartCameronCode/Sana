// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/video2.py: the SANA-Video 2.0 vision tower as used by SANA-Video 2.5 (inference only).

import Foundation
import MLX
import MLXNN

/// Dense-attention anchor layers, spread uniformly (`sana_video2.get_softmax_layer_indices`).
public func softmaxLayerIndices(depth: Int, softmaxRatio: Double = 0.25) -> [Int] {
    let anchorCount = max(1, Int(Double(depth) * softmaxRatio))
    let step = Double(depth) / Double(anchorCount)
    return (0 ..< anchorCount).map { Int(Double($0 + 1) * step) - 1 }
}

public struct VisionConfig: Codable, Sendable, Equatable {
    public var depth = 40
    public var hiddenSize = 4096
    public var numHeads = 32
    public var inChannels = 128
    public var captionChannels = 4096
    public var linearHeadDim = 128
    public var softmaxHeadDim = 256
    public var mlpRatio = 4.0
    public var softmaxRatio = 0.25
    public var attnResBlockSize = 8
    public var textChannels = 15360
    public var textGroupChannels = 2560
    public var normEps = 1e-5
    public var fp32LinearAttention = true

    public init() {}

    enum CodingKeys: String, CodingKey {
        case depth, hiddenSize = "hidden_size", numHeads = "num_heads", inChannels = "in_channels"
        case captionChannels = "caption_channels", linearHeadDim = "linear_head_dim"
        case softmaxHeadDim = "softmax_head_dim", mlpRatio = "mlp_ratio", softmaxRatio = "softmax_ratio"
        case attnResBlockSize = "attn_res_block_size", textChannels = "text_channels"
        case textGroupChannels = "text_group_channels", normEps = "norm_eps"
        case fp32LinearAttention = "fp32_linear_attention"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = VisionConfig.init()
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? d.depth
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? d.hiddenSize
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? d.numHeads
        inChannels = try c.decodeIfPresent(Int.self, forKey: .inChannels) ?? d.inChannels
        captionChannels = try c.decodeIfPresent(Int.self, forKey: .captionChannels) ?? d.captionChannels
        linearHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearHeadDim) ?? d.linearHeadDim
        softmaxHeadDim = try c.decodeIfPresent(Int.self, forKey: .softmaxHeadDim) ?? d.softmaxHeadDim
        mlpRatio = try c.decodeIfPresent(Double.self, forKey: .mlpRatio) ?? d.mlpRatio
        softmaxRatio = try c.decodeIfPresent(Double.self, forKey: .softmaxRatio) ?? d.softmaxRatio
        attnResBlockSize = try c.decodeIfPresent(Int.self, forKey: .attnResBlockSize) ?? d.attnResBlockSize
        textChannels = try c.decodeIfPresent(Int.self, forKey: .textChannels) ?? d.textChannels
        textGroupChannels = try c.decodeIfPresent(Int.self, forKey: .textGroupChannels) ?? d.textGroupChannels
        normEps = try c.decodeIfPresent(Double.self, forKey: .normEps) ?? d.normEps
        fp32LinearAttention =
            try c.decodeIfPresent(Bool.self, forKey: .fp32LinearAttention) ?? d.fp32LinearAttention
    }
}

/// Base class of the two self-attention kinds of a vision block (`attn`).
public class VisionSelfAttention: Module {
    public var sdpaMode: SDPAMode = .default
    public func callAsFunction(_ x: MLXArray, rope: RopeTable?) -> MLXArray { fatalError("abstract") }
}

/// Bidirectional gated linear attention (non-anchor layers), token-first form `q (vᵀk)ᵀ`; float32 sums.
public final class GatedLinearAttention: VisionSelfAttention {
    let heads: Int
    let headDim: Int
    let fp32: Bool
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: SanaRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: SanaRMSNorm
    @ModuleInfo(key: "beta_proj") var betaProj: Linear
    @ModuleInfo(key: "output_gate") var outputGate: Linear
    @ModuleInfo(key: "o_norm") var oNorm: SanaRMSNorm

    public init(dim: Int, headDim: Int, normEps: Float = 1e-5, fp32: Bool = true) {
        heads = dim / headDim
        self.headDim = headDim
        self.fp32 = fp32
        _qkv.wrappedValue = Linear(dim, 3 * dim, bias: false)
        _proj.wrappedValue = Linear(dim, dim)
        _qNorm.wrappedValue = SanaRMSNorm(dim, eps: normEps)
        _kNorm.wrappedValue = SanaRMSNorm(dim, eps: normEps)
        _betaProj.wrappedValue = Linear(dim, dim / headDim)
        _outputGate.wrappedValue = Linear(dim, dim)
        _oNorm.wrappedValue = SanaRMSNorm(headDim, eps: normEps)
    }

    public override func callAsFunction(_ x: MLXArray, rope: RopeTable?) -> MLXArray {
        let (b, n, c) = (x.dim(0), x.dim(1), x.dim(2))
        let parts = split(qkv(x), parts: 3, axis: -1)
        let dtype = parts[0].dtype
        var q = qNorm(parts[0]).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        var k = kNorm(parts[1]).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        var v = parts[2].reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        if let rope {
            q = applyRope(q, rope)
            k = applyRope(k, rope)
        }
        let beta = sigmoid(betaProj(x)).transposed(0, 2, 1).expandedDimensions(axis: -1)  // (B, heads, N, 1)
        k = k * beta
        if fp32 {
            q = q.asType(.float32)
            k = k.asType(.float32)
            v = v.asType(.float32)
        }
        let keyValue = matmul(v.transposed(0, 1, 3, 2), k)  // (B, heads, dim, dim)
        var out = matmul(q, keyValue.transposed(0, 1, 3, 2)).asType(dtype)
        out = oNorm(out)
        out = out.transposed(0, 2, 1, 3).reshaped(b, n, c)
        return proj(out * sigmoid(outputGate(x)))
    }
}

/// Dense anchor attention with 3-D RoPE and a learned output gate.
public final class GatedSoftmaxAttention: VisionSelfAttention {
    let heads: Int
    let headDim: Int
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: SanaRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: SanaRMSNorm
    @ModuleInfo(key: "output_gate") var outputGate: Linear

    public init(dim: Int, headDim: Int, normEps: Float = 1e-5) {
        heads = dim / headDim
        self.headDim = headDim
        _qkv.wrappedValue = Linear(dim, 3 * dim, bias: false)
        _proj.wrappedValue = Linear(dim, dim)
        _qNorm.wrappedValue = SanaRMSNorm(dim, eps: normEps)
        _kNorm.wrappedValue = SanaRMSNorm(dim, eps: normEps)
        _outputGate.wrappedValue = Linear(dim, dim)
    }

    public override func callAsFunction(_ x: MLXArray, rope: RopeTable?) -> MLXArray {
        let (b, n, c) = (x.dim(0), x.dim(1), x.dim(2))
        let parts = split(qkv(x), parts: 3, axis: -1)
        var q = qNorm(parts[0]).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        var k = kNorm(parts[1]).reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        let v = parts[2].reshaped(b, n, heads, headDim).transposed(0, 2, 1, 3)
        if let rope {
            q = applyRope(q, rope)
            k = applyRope(k, rope)
        }
        let out = sdpa(q, k, v, mode: sdpaMode).transposed(0, 2, 1, 3).reshaped(b, n, c)
        return proj(out * sigmoid(outputGate(x)))
    }
}

/// Text cross-attention with RMS-normalised q/k and an additive padding mask `(1 - mask) · -10000`.
public final class MultiHeadCrossAttention: Module {
    let numHeads: Int
    let headDim: Int
    public var sdpaMode: SDPAMode = .default
    @ModuleInfo(key: "q_linear") var qLinear: Linear
    @ModuleInfo(key: "kv_linear") var kvLinear: Linear
    @ModuleInfo(key: "proj") var proj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: SanaRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: SanaRMSNorm

    public init(dModel: Int, numHeads: Int) {
        self.numHeads = numHeads
        headDim = dModel / numHeads
        _qLinear.wrappedValue = Linear(dModel, dModel)
        _kvLinear.wrappedValue = Linear(dModel, 2 * dModel)
        _proj.wrappedValue = Linear(dModel, dModel)
        _qNorm.wrappedValue = SanaRMSNorm(dModel, eps: 1e-6)
        _kNorm.wrappedValue = SanaRMSNorm(dModel, eps: 1e-6)
    }

    /// Project the text once; the result is reused for every denoising step.
    public func keyValue(_ cond: MLXArray) -> (MLXArray, MLXArray) {
        let b = cond.dim(0), c = cond.dim(-1)
        let parts = split(kvLinear(cond.reshaped(b, -1, c)), parts: 2, axis: -1)
        let k = kNorm(parts[0]).reshaped(b, -1, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = parts[1].reshaped(b, -1, numHeads, headDim).transposed(0, 2, 1, 3)
        return (k, v)
    }

    public func callAsFunction(
        _ x: MLXArray, cond: MLXArray?, mask: MLXArray? = nil, kv: (MLXArray, MLXArray)? = nil
    ) -> MLXArray {
        let (b, n, c) = (x.dim(0), x.dim(1), x.dim(2))
        let q = qNorm(qLinear(x)).reshaped(b, n, numHeads, headDim).transposed(0, 2, 1, 3)
        let (k, v) = kv ?? keyValue(cond!)
        var additive: MLXArray? = nil
        if let mask {
            additive = ((1 - mask.asType(q.dtype)) * -10000.0)[0..., .newAxis, .newAxis, 0...]
        }
        let out = sdpa(q, k, v, mask: additive, mode: sdpaMode).transposed(0, 2, 1, 3).reshaped(b, n, c)
        return proj(out)
    }
}

/// One hybrid-attention layer, called as two sublayers (attention + text, then MLP) by Attention Residuals.
public final class SanaVideo2Block: Module {
    @ModuleInfo(key: "attn") public var attn: VisionSelfAttention
    @ModuleInfo(key: "cross_attn") public var crossAttn: MultiHeadCrossAttention
    @ModuleInfo(key: "mlp") public var mlp: SwiGLU
    @ParameterInfo(key: "scale_shift_table") public var scaleShiftTable: MLXArray

    public init(_ cfg: VisionConfig, attention: String) {
        let d = cfg.hiddenSize
        if attention == "linear" {
            _attn.wrappedValue = GatedLinearAttention(
                dim: d, headDim: cfg.linearHeadDim, normEps: Float(cfg.normEps), fp32: cfg.fp32LinearAttention)
        } else {
            _attn.wrappedValue = GatedSoftmaxAttention(
                dim: d, headDim: cfg.softmaxHeadDim, normEps: Float(cfg.normEps))
        }
        _crossAttn.wrappedValue = MultiHeadCrossAttention(dModel: d, numHeads: cfg.numHeads)
        _mlp.wrappedValue = SwiGLU(d, hidden: Int(Double(d) * cfg.mlpRatio), out: d)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([6, d])
    }

    func modulation(_ t0: MLXArray) -> [MLXArray] {
        let m = scaleShiftTable.expandedDimensions(axis: 0) + t0.reshaped(t0.dim(0), 6, -1)
        return (0 ..< 6).map { m[0..., $0 ..< ($0 + 1)] }
    }

    public func attnSublayer(
        _ hidden: MLXArray, y: MLXArray?, t0: MLXArray, mask: MLXArray?, rope: RopeTable?,
        textKV: (MLXArray, MLXArray)?
    ) -> MLXArray {
        let m = modulation(t0)
        let attnDelta = m[2] * attn(t2iModulate(layerNormNoAffine(hidden, eps: 1e-6), shift: m[0], scale: m[1]), rope: rope)
        return attnDelta + crossAttn(hidden + attnDelta, cond: y, mask: mask, kv: textKV)
    }

    public func mlpSublayer(_ hidden: MLXArray, t0: MLXArray) -> MLXArray {
        let m = modulation(t0)
        return m[5] * mlp(t2iModulate(layerNormNoAffine(hidden, eps: 1e-6), shift: m[3], scale: m[4]))
    }
}

/// Softmax over depth of RMS-normalised block outputs (keys), with a learned query per sublayer.
public final class BlockAttentionResidual: Module {
    @ModuleInfo(key: "attn_proj") public var attnProj: Linear
    @ModuleInfo(key: "mlp_proj") public var mlpProj: Linear
    @ModuleInfo(key: "final_proj") public var finalProj: Linear

    public init(_ hiddenSize: Int) {
        _attnProj.wrappedValue = Linear(hiddenSize, 1, bias: false)
        _mlpProj.wrappedValue = Linear(hiddenSize, 1, bias: false)
        _finalProj.wrappedValue = Linear(hiddenSize, 1, bias: false)
    }

    public static func attend(_ projection: Linear, _ sources: [MLXArray], partial: MLXArray? = nil) -> MLXArray {
        let all = sources + (partial.map { [$0] } ?? [])
        if all.count == 1 { return all[0] }
        let query = projection.weight.reshaped(-1).asType(.float32)
        let logits = stacked(all.map { matmul(rmsNormalize($0, eps: 1e-6).asType(.float32), query) })  // (n, B, T)
        let weights = softmax(logits, axis: 0)
        var out = weights[0].expandedDimensions(axis: -1) * all[0].asType(.float32)
        for i in 1 ..< all.count {
            out = out + weights[i].expandedDimensions(axis: -1) * all[i].asType(.float32)
        }
        return out.asType(all[0].dtype)
    }
}

public final class T2IFinalLayer: Module {
    @ModuleInfo(key: "linear") public var linear: Linear
    @ParameterInfo(key: "scale_shift_table") public var scaleShiftTable: MLXArray

    public init(hiddenSize: Int, outChannels: Int) {
        _linear.wrappedValue = Linear(hiddenSize, outChannels)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([2, hiddenSize])
    }

    public func callAsFunction(_ x: MLXArray, t: MLXArray) -> MLXArray {
        let m = scaleShiftTable.expandedDimensions(axis: 0) + t.expandedDimensions(axis: 1)
        return linear(t2iModulate(layerNormNoAffine(x, eps: 1e-6), shift: m[0..., 0 ..< 1], scale: m[0..., 1 ..< 2]))
    }
}

/// Per-layer RMS normalisation of the concatenated Qwen3-VL hidden states, then a projection.
public final class TextProjection: Module {
    let groupChannels: Int
    let eps: Float
    let scale: Float
    @ModuleInfo(key: "projection") public var projection: Linear

    public init(inChannels: Int, outChannels: Int, groupChannels: Int, eps: Float = 1e-6) {
        self.groupChannels = groupChannels
        self.eps = eps
        scale = Float((Double(outChannels) / Double(inChannels)).squareRoot())
        _projection.wrappedValue = Linear(inChannels, outChannels, bias: false)
    }

    public func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        var grouped = x.reshaped(Array(x.shape.dropLast()) + [-1, groupChannels])
        grouped = rmsNormalize(grouped, eps: eps)
        let y = projection(grouped.reshaped(x.shape) * scale)
        return y * mask.expandedDimensions(axis: -1).asType(y.dtype)
    }
}

/// `PatchEmbedMS3D` with patch and kernel size (1, 1, 1): a per-voxel linear map.
public final class PatchEmbed: Module {
    @ModuleInfo(key: "proj") public var proj: Linear

    public init(inChannels: Int, embedDim: Int) {
        _proj.wrappedValue = Linear(inChannels, embedDim)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {  // (B, C, T, H, W) -> (B, T·H·W, D)
        proj(x.reshaped(x.dim(0), x.dim(1), -1).transposed(0, 2, 1))
    }
}

public final class CaptionEmbedder: Module {
    @ModuleInfo(key: "y_proj") public var yProj: Mlp

    public init(inChannels: Int, hiddenSize: Int) {
        _yProj.wrappedValue = Mlp(inChannels, hidden: hiddenSize, out: hiddenSize)
    }
}

/// SANA-Video 2.0 tower conditioned on multi-layer Qwen3-VL features (`SanaVideo25Vision`).
public final class SanaVideo25Vision: Module {
    public let config: VisionConfig
    public let blockAttentionTypes: [String]
    @ModuleInfo(key: "x_embedder") public var xEmbedder: PatchEmbed
    @ModuleInfo(key: "t_embedder") public var tEmbedder: TimestepEmbedder
    @ModuleInfo(key: "t_block") public var tBlock: [UnaryLayer]
    @ModuleInfo(key: "y_embedder") public var yEmbedder: CaptionEmbedder
    @ModuleInfo(key: "attention_y_norm") public var attentionYNorm: SanaRMSNorm
    @ModuleInfo(key: "text_conditioning_projection") public var textConditioningProjection: TextProjection
    @ModuleInfo(key: "blocks") public var blocks: [SanaVideo2Block]
    @ModuleInfo(key: "final_layer") public var finalLayer: T2IFinalLayer
    @ModuleInfo(key: "attn_res") public var attnRes: BlockAttentionResidual
    @ModuleInfo(key: "delta_embedder") public var deltaEmbedder: TimestepEmbedder?

    public init(_ cfg: VisionConfig, fewstep: Bool = false) {
        config = cfg
        let d = cfg.hiddenSize
        _xEmbedder.wrappedValue = PatchEmbed(inChannels: cfg.inChannels, embedDim: d)
        _tEmbedder.wrappedValue = TimestepEmbedder(d)
        _tBlock.wrappedValue = [SiLU(), Linear(d, 6 * d)]
        _yEmbedder.wrappedValue = CaptionEmbedder(inChannels: cfg.captionChannels, hiddenSize: d)
        _attentionYNorm.wrappedValue = SanaRMSNorm(d, eps: Float(cfg.normEps))
        _textConditioningProjection.wrappedValue = TextProjection(
            inChannels: cfg.textChannels, outChannels: d, groupChannels: cfg.textGroupChannels)
        let anchors = Set(softmaxLayerIndices(depth: cfg.depth, softmaxRatio: cfg.softmaxRatio))
        let types = (0 ..< cfg.depth).map { anchors.contains($0) ? "softmax" : "linear" }
        blockAttentionTypes = types
        _blocks.wrappedValue = types.map { SanaVideo2Block(cfg, attention: $0) }
        _finalLayer.wrappedValue = T2IFinalLayer(hiddenSize: d, outChannels: cfg.inChannels)
        _attnRes.wrappedValue = BlockAttentionResidual(d)
        if fewstep {
            let delta = TimestepEmbedder(d)
            zeroLastLinear(delta.mlp)
            _deltaEmbedder.wrappedValue = delta
        } else {
            _deltaEmbedder.wrappedValue = nil
        }
    }

    public func ropeTables(_ thw: (Int, Int, Int)) throws -> [String: RopeTable] {
        [
            "linear": try wanRopeTables(headDim: config.linearHeadDim, thw: thw),
            "softmax": try wanRopeTables(headDim: config.softmaxHeadDim, thw: thw),
        ]
    }

    /// Text features (B, L, 15360) and boolean mask (B, L) -> conditioning tokens (B, L, D).
    public func prepareCondition(_ text: MLXArray, mask: MLXArray) -> MLXArray {
        let dtype = xEmbedder.proj.weight.dtype
        let y = textConditioningProjection(text.asType(dtype), mask: mask)
        return attentionYNorm(yEmbedder.yProj(y))
    }

    public func unpatchify(_ x: MLXArray, thw: (Int, Int, Int)) -> MLXArray {
        x.reshaped(x.dim(0), thw.0, thw.1, thw.2, -1).transposed(0, 4, 1, 2, 3)
    }
}
