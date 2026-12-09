// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

import MLX
import MLXNN

public func t2iModulate(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
    x * (1 + scale) + shift
}

/// timm `Mlp`: fc1 → GELU(tanh) → fc2.
public final class Mlp: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(_ inFeatures: Int, hidden: Int, out: Int? = nil, bias: Bool = true) {
        _fc1.wrappedValue = Linear(inFeatures, hidden, bias: bias)
        _fc2.wrappedValue = Linear(hidden, out ?? inFeatures, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(geluApproximate(fc1(x)))
    }
}

public final class SwiGLU: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") public var gateProj: Linear
    @ModuleInfo(key: "up_proj") public var upProj: Linear
    @ModuleInfo(key: "down_proj") public var downProj: Linear

    public init(_ inFeatures: Int, hidden: Int, out: Int, bias: Bool = true) {
        _gateProj.wrappedValue = Linear(inFeatures, hidden, bias: bias)
        _upProj.wrappedValue = Linear(inFeatures, hidden, bias: bias)
        _downProj.wrappedValue = Linear(hidden, out, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

/// Runs a Python-style list of layers (`[Linear, SiLU, Linear]` keeps the `.0` / `.2` keys).
public func runSequential(_ layers: [UnaryLayer], _ x: MLXArray) -> MLXArray {
    layers.reduce(x) { $1($0) }
}

/// `[Linear(i, h), SiLU, Linear(h, h)]`.
public func linearSiLULinear(_ inFeatures: Int, _ hidden: Int) -> [UnaryLayer] {
    [Linear(inFeatures, hidden), SiLU(), Linear(hidden, hidden)]
}

/// Zero the last Linear of a `[Linear, SiLU, Linear]` stack (few-step gap embedders start as no-ops).
func zeroLastLinear(_ layers: [UnaryLayer]) {
    if let last = layers.last as? Linear {
        last.update(parameters: ModuleParameters.unflattened([
            "weight": zeros(like: last.weight), "bias": zeros(like: last.bias!),
        ]))
    }
}
