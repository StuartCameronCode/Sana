// SPDX-License-Identifier: Apache-2.0
// Latent preview: the predicted clean video latents of a denoising step projected from 128 channels to RGB at
// latent resolution, so a bad generation can be cancelled early. Until a projection has been fitted on this Mac
// (from a finished clip's latents and decoded frames), the top three principal components are used.

import Foundation
import MLX
import SanaVideoMLX

/// RGB frames at latent resolution: `frames` × `height` × `width` × 3 bytes.
public struct LatentPreview: Codable, Sendable, Equatable {
    public var step: Int
    public var total: Int
    public var width: Int
    public var height: Int
    public var frames: Int
    public var rgb: Data
    /// "pca" or "fitted".
    public var method: String

    public init(step: Int, total: Int, width: Int, height: Int, frames: Int, rgb: Data, method: String) {
        self.step = step
        self.total = total
        self.width = width
        self.height = height
        self.frames = frames
        self.rgb = rgb
        self.method = method
    }
}

/// A linear map from latent channels to RGB in [0, 1]: rgb = matrix · x + bias.
public struct PreviewProjection: Codable, Sendable, Equatable {
    public var channels: Int
    /// 3 × channels, row-major.
    public var matrix: [Float]
    public var bias: [Float]
    /// The video VAE manifest this projection was fitted against (refit when the decoder changes).
    public var videoVAEManifestSHA: String?
    public var samples: Int

    public init(channels: Int, matrix: [Float], bias: [Float], videoVAEManifestSHA: String? = nil, samples: Int = 0) {
        self.channels = channels
        self.matrix = matrix
        self.bias = bias
        self.videoVAEManifestSHA = videoVAEManifestSHA
        self.samples = samples
    }

    public static func load(_ url: URL) -> PreviewProjection? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(PreviewProjection.self, from: data)
    }

    public func save(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }
}

public enum LatentPreviewProjector {
    /// Latents (1, C, T, H, W) → preview, with `projection` when it matches the channel count, else PCA.
    public static func preview(_ latents: MLXArray, step: Int, total: Int, projection: PreviewProjection? = nil) -> LatentPreview {
        let c = latents.dim(1), t = latents.dim(2), h = latents.dim(3), w = latents.dim(4)
        // (C, N) with N = T·H·W in frame-major order
        let x = latents[0].asType(.float32).reshaped(c, t * h * w)
        let rgb: MLXArray
        let method: String
        if let p = projection, p.channels == c {
            let m = MLXArray(p.matrix).reshaped(3, c)
            rgb = clip(matmul(m, x) + MLXArray(p.bias).reshaped(3, 1), min: 0, max: 1)
            method = "fitted"
        } else {
            rgb = normalizePercentiles(matmul(principalComponents(x, count: 3), x - x.mean(axis: 1, keepDims: true)))
            method = "pca"
        }
        // (3, N) → (N, 3) bytes
        let bytes = (rgb.transposed(1, 0) * 255).round().asType(.uint8)
        eval(bytes)
        return LatentPreview(
            step: step, total: total, width: w, height: h, frames: t, rgb: Data(bytes.asArray(UInt8.self)), method: method)
    }

    /// Top `count` eigenvectors (count × C) of the channel covariance, by power iteration with deflation on the CPU.
    /// Signs are fixed so the largest-magnitude coefficient is positive (stable colours from step to step).
    public static func principalComponents(_ x: MLXArray, count: Int) -> MLXArray {
        let c = x.dim(0), n = x.dim(1)
        let centered = x - x.mean(axis: 1, keepDims: true)
        let cov = matmul(centered, centered.transposed(1, 0)) / Float(max(1, n))
        var a = cov.asArray(Float.self)
        var vectors: [Float] = []
        for k in 0 ..< count {
            var v = (0 ..< c).map { i in Float(1 + ((i * 7 + k * 13) % 11)) }  // deterministic start
            var lambda: Float = 0
            for _ in 0 ..< 100 {
                var next = [Float](repeating: 0, count: c)
                for i in 0 ..< c {
                    var s: Float = 0
                    for j in 0 ..< c { s += a[i * c + j] * v[j] }
                    next[i] = s
                }
                let norm = next.reduce(0) { $0 + $1 * $1 }.squareRoot()
                if norm < 1e-20 { break }
                lambda = norm
                v = next.map { $0 / norm }
            }
            if let maxIndex = v.indices.max(by: { abs(v[$0]) < abs(v[$1]) }), v[maxIndex] < 0 { v = v.map { -$0 } }
            vectors += v
            for i in 0 ..< c { for j in 0 ..< c { a[i * c + j] -= lambda * v[i] * v[j] } }
        }
        return MLXArray(vectors).reshaped(count, c)
    }

    /// Each row mapped from its 1st..99th percentile to [0, 1].
    static func normalizePercentiles(_ y: MLXArray) -> MLXArray {
        let sorted = MLX.sorted(y, axis: 1)
        let n = y.dim(1)
        let lo = sorted[0..., max(0, Int(Double(n) * 0.01)) ..< max(1, Int(Double(n) * 0.01) + 1)]
        let hi = sorted[0..., min(n - 1, Int(Double(n) * 0.99)) ..< min(n, Int(Double(n) * 0.99) + 1)]
        return clip((y - lo) / maximum(hi - lo, MLXArray(Float(1e-6))), min: 0, max: 1)
    }

    /// Least-squares fit (with a small ridge) of latent pixels → RGB in [0, 1]. `latents` (1, C, T, H, W) and
    /// `targets` (T, H, W, 3) in [0, 1] at latent resolution. At most `maxSamples` pixels are used.
    public static func fit(latents: MLXArray, targets: MLXArray, ridge: Float = 1e-3, maxSamples: Int = 20000) -> PreviewProjection {
        let c = latents.dim(1), t = latents.dim(2), h = latents.dim(3), w = latents.dim(4)
        let n = t * h * w
        var x = latents[0].asType(.float32).reshaped(c, n).transposed(1, 0)  // (N, C)
        var y = targets.asType(.float32).reshaped(n, 3)
        let stride = max(1, n / maxSamples)
        if stride > 1 {
            let idx = MLXArray(Array(Swift.stride(from: 0, to: n, by: stride)).map(Int32.init))
            x = x.take(idx, axis: 0)
            y = y.take(idx, axis: 0)
        }
        let rows = x.dim(0)
        let xb = concatenated([x, MLXArray.ones([rows, 1])], axis: 1)  // (N, C + 1)
        let gram = matmul(xb.transposed(1, 0), xb) + ridge * Float(rows) * MLXArray.eye(c + 1)
        let rhs = matmul(xb.transposed(1, 0), y)  // (C + 1, 3)
        let solution = solve(gram, rhs, stream: .cpu)  // (C + 1, 3)
        eval(solution)
        let s = solution.asArray(Float.self)
        var matrix = [Float](repeating: 0, count: 3 * c)
        for k in 0 ..< 3 { for j in 0 ..< c { matrix[k * c + j] = s[j * 3 + k] } }
        let bias = (0 ..< 3).map { s[c * 3 + $0] }
        return PreviewProjection(channels: c, matrix: matrix, bias: bias, samples: rows)
    }
}

/// Collects decoded frames at latent resolution while the video VAE streams blocks (pixel frame 0 for latent
/// frame 0, frame 8t for latent frame t), for `LatentPreviewProjector.fit`.
public final class PreviewFitCollector {
    let latentFrames: Int
    let scale: Int
    let temporalRatio: Int
    var framesSeen = 0
    var pooled: [Int: MLXArray] = [:]

    public init(latentFrames: Int, scale: Int = 32, temporalRatio: Int = 8) {
        self.latentFrames = latentFrames
        self.scale = scale
        self.temporalRatio = temporalRatio
    }

    /// A decoded block (F, H, W, 3) in [-1, 1].
    public func add(_ block: MLXArray) {
        let f = block.dim(0), h = block.dim(1), w = block.dim(2)
        for i in 0 ..< f {
            let index = framesSeen + i
            guard index % temporalRatio == 0 else { continue }
            let t = index / temporalRatio
            guard t < latentFrames else { continue }
            let frame = (clip(block[i].asType(.float32), min: -1, max: 1) + 1) / 2
            let p = frame.reshaped(h / scale, scale, w / scale, scale, 3).mean(axes: [1, 3])
            eval(p)
            pooled[t] = p
        }
        framesSeen += f
    }

    /// (T, h, w, 3) targets when every latent frame has a pixel frame.
    public var targets: MLXArray? {
        guard pooled.count == latentFrames else { return nil }
        return stacked((0 ..< latentFrames).map { pooled[$0]! }, axis: 0)
    }
}
