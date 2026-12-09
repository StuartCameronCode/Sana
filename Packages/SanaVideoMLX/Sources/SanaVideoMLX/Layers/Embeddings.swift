// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXNN

/// `TimestepEmbedder.timestep_embedding`: [cos, sin] of `t × exp(-log(maxPeriod) k / half)`.
public func sinusoidalEmbedding(_ t: MLXArray, dim: Int, maxPeriod: Double = 10000) -> MLXArray {
    let half = dim / 2
    let freqs = exp(-Float(log(maxPeriod)) * MLXArray(0 ..< half).asType(.float32) / Float(half))
    let args = t.asType(.float32).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
    var embedding = concatenated([cos(args), sin(args)], axis: -1)
    if dim % 2 == 1 {
        embedding = concatenated([embedding, zeros(like: embedding[0..., 0 ..< 1])], axis: -1)
    }
    return embedding
}

/// Audio-tower noise-level features: 64 frequencies of `sigma × 1000` (not truncated).
public func timeFeatures(_ sigma: MLXArray) -> MLXArray {
    let frequencies = exp(-Float(log(10000.0)) * MLXArray(0 ..< 64).asType(.float32) / 64)
    let angles = sigma.asType(.float32).expandedDimensions(axis: 1) * 1000.0 * frequencies.expandedDimensions(axis: 0)
    return concatenated([cos(angles), sin(angles)], axis: -1)
}

/// `sana_blocks.TimestepEmbedder`: 256-d sinusoid → Linear → SiLU → Linear (keys `mlp.0` / `mlp.2`).
public final class TimestepEmbedder: Module, UnaryLayer {
    let frequencyEmbeddingSize: Int
    @ModuleInfo(key: "mlp") public var mlp: [UnaryLayer]

    public init(_ hiddenSize: Int, frequencyEmbeddingSize: Int = 256) {
        self.frequencyEmbeddingSize = frequencyEmbeddingSize
        _mlp.wrappedValue = linearSiLULinear(frequencyEmbeddingSize, hiddenSize)
    }

    public func callAsFunction(_ t: MLXArray) -> MLXArray {
        let dtype = (mlp[0] as! Linear).weight.dtype
        return runSequential(mlp, sinusoidalEmbedding(t, dim: frequencyEmbeddingSize).asType(dtype))
    }
}
