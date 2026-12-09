// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/weights.py: load PyTorch SANA-Video 2.5 checkpoints, quantize, save/load MLX directories.
// Files are interchangeable with the Python converter's output.

import Foundation
import MLX
import MLXNN

public enum DiTWeights {
    public static let configFile = "config.json"
    public static let weightsFile = "model.safetensors"

    /// Buffers that SanaVideo25Vision deletes; older checkpoints may still carry them.
    static func isIgnored(_ key: String) -> Bool {
        key == "video.pos_embed" || key == "video.y_embedder.y_embedding"
    }

    static func isFewstepKey(_ key: String) -> Bool {
        key.hasPrefix("video.delta_embedder.") || key.hasPrefix("audio.t_delta_embedder.")
            || key.hasPrefix("audio.video_t_delta_embedder.")
    }

    /// `^(video|audio)\.blocks\.\d+\.`
    public static func isQuantizablePath(_ path: String) -> Bool {
        for tower in ["video.blocks.", "audio.blocks."] where path.hasPrefix(tower) {
            let rest = path.dropFirst(tower.count)
            let digits = rest.prefix { $0.isNumber }
            return !digits.isEmpty && rest.dropFirst(digits.count).first == "."
        }
        return false
    }

    /// PyTorch key/value -> MLX key/value, or nil to drop it.
    public static func remapKey(_ key: String, _ value: MLXArray) -> (String, MLXArray)? {
        if isIgnored(key) { return nil }
        if key == "video.x_embedder.proj.weight" && value.ndim == 5 {
            return (key, value.reshaped(value.dim(0), value.dim(1)))
        }
        return (key, value)
    }

    public static func convertState(_ state: [String: MLXArray], dtype: DType? = nil) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in state {
            guard let (k, v) = remapKey(key, value) else { continue }
            out[k] = (dtype != nil && v.dtype.isFloating) ? v.asType(dtype!) : v
        }
        return out
    }

    /// Throws if names or shapes differ from the model's parameters (first 8 of each list).
    public static func checkKeys(_ model: Module, _ state: [String: MLXArray]) throws {
        var expected: [String: [Int]] = [:]
        for (k, v) in model.parameters().flattened() { expected[k] = v.shape }
        let missing = Set(expected.keys).subtracting(state.keys).sorted()
        let unexpected = Set(state.keys).subtracting(expected.keys).sorted()
        let wrong = Set(expected.keys).intersection(state.keys).filter { expected[$0]! != state[$0]!.shape }.sorted()
        if missing.isEmpty && unexpected.isEmpty && wrong.isEmpty { return }
        var details: [String] = []
        for (name, keys) in [("missing", missing), ("unexpected", unexpected), ("wrong shape", wrong)] where !keys.isEmpty {
            details.append("\(keys.count) \(name): \(keys.prefix(8).joined(separator: ", "))\(keys.count > 8 ? " …" : "")")
        }
        throw SanaError("Weights do not match the model: " + details.joined(separator: "; "))
    }

    /// Linear layers inside the transformer blocks whose input width divides the group size.
    public static func quantizePredicate(groupSize: Int = 64) -> (String, Module) -> Bool {
        { path, module in
            guard let linear = module as? Linear, !(module is QuantizedLinear) else { return false }
            return isQuantizablePath(path) && linear.weight.dim(-1) % groupSize == 0 && linear.weight.dim(0) >= 8
        }
    }

    /// Quantize the block projections in place. With `evalPerBlock`, each block is evaluated right after
    /// quantization, so the full-precision weights of only one block exist at a time.
    public static func quantizeModel(_ model: SanaVideo25Model, bits: Int, groupSize: Int = 64, evalPerBlock: Bool = true) {
        let predicate = quantizePredicate(groupSize: groupSize)
        if !evalPerBlock {
            quantize(model: model, groupSize: groupSize, bits: bits, filter: predicate)
            return
        }
        for (prefix, blocks) in [("video", model.video.blocks as [Module]), ("audio", model.audio.blocks as [Module])] {
            for (index, block) in blocks.enumerated() {
                quantize(model: block, groupSize: groupSize, bits: bits) { path, module in
                    predicate("\(prefix).blocks.\(index).\(path)", module)
                }
                eval(block.parameters())
            }
        }
    }

    public static func buildModel(_ config: SanaVideo25Config, bits: Int? = nil, groupSize: Int = 64) throws -> SanaVideo25Model {
        let model = try SanaVideo25Model(config)
        if let bits, bits < 16 {
            quantize(model: model, groupSize: groupSize, bits: bits, filter: quantizePredicate(groupSize: groupSize))
        }
        return model
    }

    /// Strict load of a parameter dictionary into a model (after `checkKeys`).
    public static func load(_ model: Module, _ weights: [String: MLXArray]) throws {
        try checkKeys(model, weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
    }

    /// `config.json` of a converted directory.
    public struct DirectoryMeta: Codable, Sendable {
        public struct Quantization: Codable, Sendable, Equatable {
            public var bits: Int
            public var groupSize: Int
            enum CodingKeys: String, CodingKey { case bits, groupSize = "group_size" }
            public init(bits: Int, groupSize: Int) {
                self.bits = bits
                self.groupSize = groupSize
            }
        }
        public var model: String = "SanaVideo25"
        public var config: SanaVideo25Config
        public var quantization: Quantization?
        public var dtype: String?
        public var source: String?
        public var files: [String]?
        public var bytes: Int?

        public init(config: SanaVideo25Config, quantization: Quantization?, dtype: String? = nil, source: String? = nil, files: [String]? = nil, bytes: Int? = nil) {
            self.config = config
            self.quantization = quantization
            self.dtype = dtype
            self.source = source
            self.files = files
            self.bytes = bytes
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(model, forKey: .model)
            try c.encode(config, forKey: .config)
            try c.encode(quantization, forKey: .quantization)  // explicit null, like Python
            try c.encodeIfPresent(dtype, forKey: .dtype)
            try c.encodeIfPresent(source, forKey: .source)
            try c.encodeIfPresent(files, forKey: .files)
            try c.encodeIfPresent(bytes, forKey: .bytes)
        }
    }

    public static func readMeta(_ directory: URL) throws -> DirectoryMeta {
        let data = try Data(contentsOf: directory.appendingPathComponent(configFile))
        return try JSONDecoder().decode(DirectoryMeta.self, from: data)
    }

    static func writeMeta(_ meta: DirectoryMeta, to directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(meta).write(to: directory.appendingPathComponent(configFile))
    }

    /// Save a model's parameters as one `model.safetensors` plus `config.json` (`save_mlx`).
    public static func save(
        _ model: SanaVideo25Model, to directory: URL, bits: Int?, groupSize: Int = 64
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try SafetensorsIO.save(weights, metadata: ["format": "mlx"], to: directory.appendingPathComponent(weightsFile))
        let q = (bits ?? 16) < 16 ? DirectoryMeta.Quantization(bits: bits!, groupSize: groupSize) : nil
        try writeMeta(DirectoryMeta(config: model.config, quantization: q), to: directory)
    }

    /// Load a directory written by `save` / the converters (Swift or Python).
    public static func loadMLX(_ directory: URL, dtype: DType? = nil) throws -> SanaVideo25Model {
        let meta = try readMeta(directory)
        let model = try buildModel(meta.config, bits: meta.quantization?.bits, groupSize: meta.quantization?.groupSize ?? 64)
        var weights = try SafetensorsIO.loadShards(in: directory)
        if let dtype {  // quantization scales/biases keep their dtype
            for (k, v) in weights where v.dtype.isFloating && !k.hasSuffix(".scales") && !k.hasSuffix(".biases") {
                weights[k] = v.asType(dtype)
            }
        }
        try load(model, weights)
        return model
    }

    /// Build the model for a PyTorch-layout checkpoint (few-step detected from its keys) and load it strictly.
    public static func loadTorchCheckpoint(_ url: URL, config: SanaVideo25Config = .init(), dtype: DType = .bfloat16) throws -> SanaVideo25Model {
        let state = convertState(try SafetensorsIO.load(url), dtype: dtype)
        var config = config
        config.fewstep = state.keys.contains(where: isFewstepKey)
        let model = try SanaVideo25Model(config)
        try load(model, state)
        return model
    }
}
