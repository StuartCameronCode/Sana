// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXNN

/// Port of `weights.convert_checkpoint`: PyTorch checkpoint → MLX directory, tensor by tensor, ≈`shardBytes`
/// shards. Peak memory stays around one shard plus one tensor. Block Linears are quantized to `bits` (8 or 4);
/// everything else (and everything at 16 bits) is stored in `dtype`. Output equals the Python converter's.
public enum DiTConverter {
    public struct Result: Sendable {
        public var files: [String]
        public var bytes: Int
        public var fewstep: Bool
    }

    public static func convert(
        checkpoint: URL, outDir: URL, bits: Int = 8, groupSize: Int = 64, dtype: DType = .bfloat16,
        shardBytes: Int = 2 << 30, config: SanaVideo25Config = .init(), sourceLabel: String? = nil,
        log: (String) -> Void = { print($0) }, progress: ((Int, Int) -> Void)? = nil
    ) throws -> Result {
        var state = DiTWeights.convertState(try SafetensorsIO.load(checkpoint))  // lazy
        var config = config
        config.fewstep = state.keys.contains(where: DiTWeights.isFewstepKey)
        let model = try SanaVideo25Model(config)  // lazy parameters: names and shapes only
        try DiTWeights.checkKeys(model, state)
        let predicate = DiTWeights.quantizePredicate(groupSize: groupSize)
        var quantizedPaths = Set<String>()
        if bits < 16 {
            for (path, module) in model.leafModules().flattened() where predicate(path, module) {
                quantizedPaths.insert(path)
            }
        }

        let fm = FileManager.default
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        for name in (try? fm.contentsOfDirectory(atPath: outDir.path)) ?? []
        where name.hasPrefix("model") && name.hasSuffix(".safetensors") {
            try fm.removeItem(at: outDir.appendingPathComponent(name))
        }
        var shards: [String] = []
        var current: [String: MLXArray] = [:]
        var currentBytes = 0, totalBytes = 0

        func flush() throws {
            guard !current.isEmpty else { return }
            let name = String(format: "model-%05d.safetensors", shards.count + 1)
            try SafetensorsIO.save(current, metadata: ["format": "mlx"], to: outDir.appendingPathComponent(name))
            shards.append(name)
            log(String(format: "  wrote %@ (%.2f GB)", name, Double(currentBytes) / 1e9))
            current = [:]
            currentBytes = 0
            Memory.clearCache()
        }

        let keys = state.keys.sorted()
        for (n, key) in keys.enumerated() {
            try Task.checkCancellation()
            let value = state.removeValue(forKey: key)!
            let modulePath = String(key[..<key.lastIndex(of: ".")!])
            var items: [String: MLXArray]
            if key.hasSuffix(".weight") && quantizedPaths.contains(modulePath) {
                let (wq, scales, biases) = quantized(value.asType(dtype), groupSize: groupSize, bits: bits)
                items = [key: wq, "\(modulePath).scales": scales, "\(modulePath).biases": biases!]
            } else {
                items = [key: value.dtype.isFloating ? value.asType(dtype) : value]
            }
            eval(Array(items.values))
            for (k, v) in items {
                current[k] = v
                currentBytes += v.nbytes
                totalBytes += v.nbytes
            }
            if currentBytes >= shardBytes { try flush() }
            progress?(n + 1, keys.count)
        }
        try flush()
        var final: [String] = []
        for (index, name) in shards.enumerated() {
            let target = String(format: "model-%05d-of-%05d.safetensors", index + 1, shards.count)
            try fm.moveItem(at: outDir.appendingPathComponent(name), to: outDir.appendingPathComponent(target))
            final.append(target)
        }
        let meta = DiTWeights.DirectoryMeta(
            config: config,
            quantization: bits < 16 ? .init(bits: bits, groupSize: groupSize) : nil,
            dtype: dtype.pythonName, source: sourceLabel ?? checkpoint.path, files: final, bytes: totalBytes)
        try DiTWeights.writeMeta(meta, to: outDir)
        return Result(files: final, bytes: totalBytes, fewstep: config.fewstep)
    }
}
