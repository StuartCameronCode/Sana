// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX

/// Attention backend. `chunked` splits the queries into chunks of `chunk` tokens (bounds memory at head dim 256,
/// where MLX materialises the scores); sequences of at most `chunk` queries always use one fused call.
public enum SDPAMode: Codable, Sendable, Equatable, Hashable {
    case fused
    case chunked(chunk: Int)

    public static let `default` = SDPAMode.chunked(chunk: 2048)

    public init(name: String, chunk: Int = 2048) throws {
        switch name {
        case "fused": self = .fused
        case "chunked": self = .chunked(chunk: chunk)
        default: throw SanaError("Unknown SDPA mode \(name).")
        }
    }
}

/// Scaled dot-product attention on `(B, heads, N, D)` tensors with scale `1/sqrt(D)`.
/// `mask` is additive (same dtype as `q`) or boolean (`true` = attend), broadcastable to `(B, heads, Nq, Nk)`.
public func sdpa(
    _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, mask: MLXArray? = nil, mode: SDPAMode = .default
) -> MLXArray {
    let scale = Float(1.0 / Double(q.dim(-1)).squareRoot())
    func call(_ q: MLXArray, _ mask: MLXArray?) -> MLXArray {
        MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask.map { .array($0) } ?? .none)
    }
    guard case .chunked(let chunk) = mode, q.dim(2) > chunk else {
        return call(q, mask)
    }
    var outputs: [MLXArray] = []
    var start = 0
    while start < q.dim(2) {
        let end = min(start + chunk, q.dim(2))
        var partMask = mask
        if let mask, mask.dim(-2) != 1 {
            partMask = mask[.ellipsis, start ..< end, 0...]
        }
        let part = call(q[0..., 0..., start ..< end], partMask)
        eval(part)  // keeps one chunk of scores alive at a time
        outputs.append(part)
        start = end
    }
    return concatenated(outputs, axis: 2)
}
