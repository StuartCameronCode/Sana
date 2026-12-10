// Qwen3 language model with hidden-state taps, for the SANA-Video 2.5 text encoder (Qwen3-VL-4B text tower).
// Adapted from Qwen3.swift in mlx-swift-lm (Copyright © 2024-2026 Apple Inc., MIT licence) and mlx-lm's
// qwen3.py; written here because mlx-swift-lm keeps its layers fileprivate (no access to hidden states).
// SPDX-License-Identifier: MIT AND Apache-2.0

import Foundation
import MLX
import MLXNN

/// `text_config` of the Qwen3-VL `config.json` (or a plain Qwen3 config).
public struct Qwen3TextConfig: Sendable, Equatable {
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var intermediateSize: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var vocabSize: Int
    public var ropeTheta: Float

    public init(json: [String: Any]) throws {
        let c = (json["text_config"] as? [String: Any]) ?? json
        func int(_ k: String) throws -> Int {
            guard let v = (c[k] as? NSNumber)?.intValue else { throw SanaError("Qwen3 config lacks \(k)") }
            return v
        }
        hiddenSize = try int("hidden_size")
        numHiddenLayers = try int("num_hidden_layers")
        intermediateSize = try int("intermediate_size")
        numAttentionHeads = try int("num_attention_heads")
        numKeyValueHeads = try int("num_key_value_heads")
        headDim = (c["head_dim"] as? NSNumber)?.intValue ?? hiddenSize / numAttentionHeads
        rmsNormEps = (c["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
        vocabSize = try int("vocab_size")
        let rope = (c["rope_scaling"] as? [String: Any]) ?? (c["rope_parameters"] as? [String: Any]) ?? [:]
        let type = (rope["rope_type"] as? String) ?? (rope["type"] as? String) ?? "default"
        if type != "default" { throw SanaError("Unsupported RoPE scaling \(rope)") }
        // With text-only input the interleaved multimodal RoPE has equal t/h/w positions = plain 1-D RoPE.
        guard let theta = (c["rope_theta"] as? NSNumber)?.floatValue ?? (rope["rope_theta"] as? NSNumber)?.floatValue else {
            throw SanaError("rope_theta is missing from the model config.")
        }
        ropeTheta = theta
    }
}

final class Qwen3Attention: Module {
    let heads: Int, kvHeads: Int, headDim: Int, scale: Float, theta: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ c: Qwen3TextConfig) {
        heads = c.numAttentionHeads
        kvHeads = c.numKeyValueHeads
        headDim = c.headDim
        scale = pow(Float(c.headDim), -0.5)
        theta = c.ropeTheta
        _qProj.wrappedValue = Linear(c.hiddenSize, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, c.hiddenSize, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, causal: Bool) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, l, heads, -1)).transposed(0, 2, 1, 3)
        var k = kNorm(kProj(x).reshaped(b, l, kvHeads, -1)).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, l, kvHeads, -1).transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(q, dimensions: headDim, traditional: false, base: theta, scale: 1, offset: 0)
        k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: theta, scale: 1, offset: 0)
        let out = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: causal ? .causal : .none)
        return oProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

final class Qwen3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    init(_ dim: Int, _ hidden: Int) {
        _gateProj.wrappedValue = Linear(dim, hidden, bias: false)
        _downProj.wrappedValue = Linear(hidden, dim, bias: false)
        _upProj.wrappedValue = Linear(dim, hidden, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { downProj(silu(gateProj(x)) * upProj(x)) }
}

final class Qwen3Block: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen3Attention
    @ModuleInfo(key: "mlp") var mlp: Qwen3MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ c: Qwen3TextConfig) {
        _selfAttn.wrappedValue = Qwen3Attention(c)
        _mlp.wrappedValue = Qwen3MLP(c.hiddenSize, c.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, causal: Bool) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), causal: causal)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

/// Qwen3 decoder stack (`embed_tokens`, `layers`, `norm`) that exposes hidden-state taps.
public final class Qwen3TextModel: Module {
    public let config: Qwen3TextConfig
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen3Block]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(_ c: Qwen3TextConfig) {
        config = c
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabSize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.numHiddenLayers).map { _ in Qwen3Block(c) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    /// Concatenated taps (1, n, hidden·taps.count) for token ids (n,). Index 0 = embeddings, k = output of layer k,
    /// the last layer's index is taken after the final norm (Hugging Face `hidden_states`).
    public func hiddenStates(_ ids: [Int], taps: [Int]) -> MLXArray {
        var h = embedTokens(MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0))
        let causal = h.dim(1) > 1
        var collected: [Int: MLXArray] = taps.contains(0) ? [0: h] : [:]
        let last = layers.count
        for (i, layer) in layers.enumerated() {
            h = layer(h, causal: causal)
            let index = i + 1
            if taps.contains(index) && index != last { collected[index] = h }
        }
        if taps.contains(last) { collected[last] = norm(h) }
        return concatenated(taps.map { collected[$0]! }, axis: -1)
    }

    public static let hfPrefix = "model.language_model."

    /// Hugging Face Qwen3-VL keys -> model keys; the vision tower and lm_head are dropped.
    public static func remapWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (k, v) in weights where k.hasPrefix(hfPrefix) { out[String(k.dropFirst(hfPrefix.count))] = v }
        return out
    }

    /// Load the `text_encoder/` folder (config.json + *.safetensors shards), lazily, cast to `dtype`, strict.
    public static func load(folder: URL, dtype: DType = .bfloat16) throws -> Qwen3TextModel {
        let json = try readJSONObject(folder.appendingPathComponent("config.json"))
        let model = Qwen3TextModel(try Qwen3TextConfig(json: json))
        var weights: [String: MLXArray] = [:]
        let files = try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { $0.hasSuffix(".safetensors") }.sorted()
        for file in files {
            for (k, v) in remapWeights(try SafetensorsIO.load(folder.appendingPathComponent(file))) {
                weights[k] = v.asType(dtype)
            }
        }
        try DiTWeights.checkKeys(model, weights)
        try model.update(parameters: .unflattened(weights), verify: .all)
        eval(model.parameters())
        return model
    }
}

/// Tokenizer used by the text encoder: ids without special tokens.
public protocol TextTokenizer {
    func encode(_ text: String) throws -> [Int]
}

/// Port of `text_encoder.TextEncoder`: template, tokenize, truncate, hidden-state taps, drop the prefix, pad.
public final class TextFeatureExtractor {
    public static let defaultTaps = [6, 12, 18, 24, 30, 36]
    public let model: Qwen3TextModel
    public let tokenizer: TextTokenizer
    public let taps: [Int]
    public let maxLength: Int
    public let prefixLength: Int

    public init(model: Qwen3TextModel, tokenizer: TextTokenizer, taps: [Int] = defaultTaps, maxLength: Int = 1024) throws {
        self.model = model
        self.tokenizer = tokenizer
        self.taps = taps
        self.maxLength = maxLength
        prefixLength = try tokenizer.encode(Self.templatePrefix).count
    }

    public static var templatePrefix: String {
        String(PromptConstants.template[..<PromptConstants.template.range(of: "{}")!.lowerBound])
    }

    public static func applyTemplate(_ prompt: String) -> String {
        PromptConstants.template.replacingOccurrences(of: "{}", with: prompt)
    }

    public func numTokens(_ prompt: String) throws -> Int {
        try tokenizer.encode(Self.applyTemplate(prompt)).count - prefixLength
    }

    /// Template, tokenize and truncate like the PyTorch encoder (`maxLength + prefix` tokens).
    public func tokenIds(_ prompt: String) throws -> [Int] {
        Array(try tokenizer.encode(Self.applyTemplate(prompt)).prefix(maxLength + prefixLength))
    }

    /// Features (1, maxLength, hidden·taps) and a boolean mask (1, maxLength).
    public func callAsFunction(_ prompt: String) throws -> (MLXArray, MLXArray) {
        let hidden = model.hiddenStates(try tokenIds(prompt), taps: taps)[0..., prefixLength...]
        let n = hidden.dim(1)
        let features = concatenated(
            [hidden, MLXArray.zeros([1, maxLength - n, hidden.dim(-1)], dtype: hidden.dtype)], axis: 1)
        let mask = MLXArray(0 ..< maxLength).expandedDimensions(axis: 0) .< n
        eval(features, mask)
        return (features, mask)
    }
}
