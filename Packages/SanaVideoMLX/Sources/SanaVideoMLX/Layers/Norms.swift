// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

import MLX
import MLXNN

/// Parameter-free RMS normalisation computed in float32, returned in `x`'s dtype.
public func rmsNormalize(_ x: MLXArray, eps: Float, axis: Int = -1) -> MLXArray {
    let x32 = x.asType(.float32)
    return (x32 * rsqrt(mean(x32 * x32, axis: axis, keepDims: true) + eps)).asType(x.dtype)
}

/// `torch.nn.RMSNorm(eps=None)` uses the machine epsilon of its input dtype.
public func torchDefaultEps(_ dtype: DType) -> Float {
    switch dtype {
    case .float16: return 0.0009765625
    case .bfloat16: return 0.0078125
    default: return 1.1920928955078125e-07
    }
}

/// `diffusion.model.norms.RMSNorm`: weight × RMS-normalised input (float32 statistics) over `normDim`.
public final class SanaRMSNorm: Module, UnaryLayer {
    public var weight: MLXArray
    let eps: Float
    let normDim: Int

    public init(_ dim: Int, eps: Float = 1e-6, normDim: Int = -1) {
        self.weight = MLXArray.ones([dim])
        self.eps = eps
        self.normDim = normDim
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if normDim == -1 {
            return MLXFast.rmsNorm(x, weight: weight.asType(x.dtype), eps: eps)
        }
        var shape = [Int](repeating: 1, count: x.ndim)
        shape[(normDim + x.ndim) % x.ndim] = -1
        let x32 = x.asType(.float32)
        let normed = x32 * rsqrt(mean(x32 * x32, axis: normDim, keepDims: true) + eps)
        return (weight.reshaped(shape).asType(.float32) * normed).asType(x.dtype)
    }
}

/// `torch.nn.RMSNorm(dim)` with `eps=None`: the epsilon follows the input dtype.
public final class TorchRMSNorm: Module, UnaryLayer {
    public var weight: MLXArray

    public init(_ dim: Int) { self.weight = MLXArray.ones([dim]) }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight.asType(x.dtype), eps: torchDefaultEps(x.dtype))
    }
}

/// LayerNorm without affine parameters.
public func layerNormNoAffine(_ x: MLXArray, eps: Float) -> MLXArray {
    MLXFast.layerNorm(x, eps: eps)
}
