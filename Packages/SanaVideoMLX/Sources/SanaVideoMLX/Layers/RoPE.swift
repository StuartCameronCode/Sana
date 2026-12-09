// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX

/// cos/sin tables `(N, headDim/2)`.
public struct RopeTable {
    public let cos: MLXArray
    public let sin: MLXArray
    public init(cos: MLXArray, sin: MLXArray) {
        self.cos = cos
        self.sin = sin
    }
}

/// cos/sin tables of the Wan 3-D RoPE used by SANA-Video 2.0. Angles are computed in `Double` on the CPU (like
/// the PyTorch reference) and stored as float32. Split per head: t = D/2 - 2⌊D/6⌋, h = w = ⌊D/6⌋ frequencies.
public func wanRopeTables(
    headDim: Int, thw: (Int, Int, Int), theta: Double = 10000, maxSeqLen: Int = 1024
) throws -> RopeTable {
    let (f, h, w) = thw
    if max(f, h, w) > maxSeqLen {
        throw SanaError("RoPE supports at most \(maxSeqLen) positions per axis, got \(thw).")
    }
    let hDim = 2 * (headDim / 6)
    let wDim = hDim
    let tDim = headDim - hDim - wDim
    func freqs(_ dim: Int) -> [Double] {
        stride(from: 0, to: dim, by: 2).prefix(dim / 2).map { 1.0 / pow(theta, Double($0) / Double(dim)) }
    }
    let ft = freqs(tDim), fh = freqs(hDim), fw = freqs(wDim)
    let width = ft.count + fh.count + fw.count
    var cosValues = [Float](repeating: 0, count: f * h * w * width)
    var sinValues = cosValues
    var index = 0
    for ti in 0 ..< f {
        for hi in 0 ..< h {
            for wi in 0 ..< w {
                for v in ft { let a = Double(ti) * v; cosValues[index] = Float(Foundation.cos(a)); sinValues[index] = Float(Foundation.sin(a)); index += 1 }
                for v in fh { let a = Double(hi) * v; cosValues[index] = Float(Foundation.cos(a)); sinValues[index] = Float(Foundation.sin(a)); index += 1 }
                for v in fw { let a = Double(wi) * v; cosValues[index] = Float(Foundation.cos(a)); sinValues[index] = Float(Foundation.sin(a)); index += 1 }
            }
        }
    }
    return RopeTable(
        cos: MLXArray(cosValues, [f * h * w, width]), sin: MLXArray(sinValues, [f * h * w, width]))
}

/// Rotate interleaved (even, odd) channel pairs of `x` `(..., N, D)` by tables `(N, D/2)`. float32 math.
public func applyRope(_ x: MLXArray, _ rope: RopeTable) -> MLXArray {
    let shape = x.shape
    let pairs = x.asType(.float32).reshaped(Array(shape.dropLast()) + [shape.last! / 2, 2])
    let a = pairs[.ellipsis, 0]
    let b = pairs[.ellipsis, 1]
    let rotated = stacked([a * rope.cos - b * rope.sin, a * rope.sin + b * rope.cos], axis: -1)
    return rotated.reshaped(shape).asType(x.dtype)
}

/// Rotate `x` `(B, heads, N, D)` by timestamps `seconds` `(B, N)` (`sana_video25.time_rope`).
public func timeRope(_ x: MLXArray, seconds: MLXArray, theta: Float, timeScale: Float) -> MLXArray {
    let d = x.dim(-1)
    let inv = pow(MLXArray(theta), -MLXArray(stride(from: 0, to: d, by: 2).map { Float($0) }) / Float(d))
    let phase = seconds.asType(.float32)[0..., .newAxis, 0..., .newAxis] * timeScale * inv
    let c = cos(phase).asType(x.dtype)
    let s = sin(phase).asType(x.dtype)
    let a = x[.ellipsis, .stride(from: 0, by: 2)]
    let b = x[.ellipsis, .stride(from: 1, by: 2)]
    return stacked([a * c - b * s, a * s + b * c], axis: -1).reshaped(x.shape)
}
