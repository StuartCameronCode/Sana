import Foundation
import MLX
import Testing
@testable import SanaVideoMLX

@Suite(.serialized) struct LayersTests {
    @Test(arguments: [64, 128, 256]) func ropeMatchesComplexReference(headDim: Int) throws {
        let thw = (3, 5, 7)
        let rope = try wanRopeTables(headDim: headDim, thw: thw)
        let hDim = 2 * (headDim / 6), tDim = headDim - 2 * hDim
        // Complex-number reference: (x_even + i x_odd) * exp(i angle).
        func freqs(_ dim: Int, _ n: Int) -> [[Double]] {
            (0 ..< n).map { p in stride(from: 0, to: dim, by: 2).prefix(dim / 2).map { Double(p) / pow(10000, Double($0) / Double(dim)) } }
        }
        let ft = freqs(tDim, 3), fh = freqs(hDim, 5), fw = freqs(hDim, 7)
        var angles: [Double] = []
        for t in 0 ..< 3 { for h in 0 ..< 5 { for w in 0 ..< 7 { angles += ft[t] + fh[h] + fw[w] } } }
        let n = 3 * 5 * 7
        let x = MLXRandom.normal([2, n, headDim], key: MLXRandom.key(0))
        let xs = x.asArray(Float.self)
        var ref = [Float](repeating: 0, count: xs.count)
        for b in 0 ..< 2 {
            for i in 0 ..< n {
                for j in 0 ..< headDim / 2 {
                    let base = (b * n + i) * headDim + 2 * j
                    let a = Double(xs[base]), c = Double(xs[base + 1]), ang = angles[i * headDim / 2 + j]
                    ref[base] = Float(a * cos(ang) - c * sin(ang))
                    ref[base + 1] = Float(a * sin(ang) + c * cos(ang))
                }
            }
        }
        let out = applyRope(x, rope)
        #expect(maxAbsDiff(out, MLXArray(ref, x.shape)) < 1e-5)
    }

    @Test(arguments: [64, 128]) func ropeTablesMatchPython(headDim: Int) throws {
        let rope = try wanRopeTables(headDim: headDim, thw: (3, 5, 7))
        let (t, _) = Fixtures.extra
        #expect(maxAbsDiff(rope.cos, t["rope.\(headDim).cos"]!) <= 1e-7)
        #expect(maxAbsDiff(rope.sin, t["rope.\(headDim).sin"]!) <= 1e-7)
    }

    @Test func ropeRejectsTooManyPositions() {
        #expect(throws: SanaError.self) { _ = try wanRopeTables(headDim: 64, thw: (1, 1025, 1)) }
    }

    @Test func chunkedSDPAMatchesFused() {
        let q = MLXRandom.normal([1, 2, 100, 256], key: MLXRandom.key(1))
        let k = MLXRandom.normal([1, 2, 100, 256], key: MLXRandom.key(2))
        let v = MLXRandom.normal([1, 2, 100, 256], key: MLXRandom.key(3))
        let keep = MLXRandom.uniform(0 ..< 1, [1, 1, 1, 100], key: MLXRandom.key(4)) .> 0.2
        let mask = MLX.where(keep, MLXArray(Float(0)), MLXArray(Float(-1e4)))
        let fused = sdpa(q, k, v, mask: mask, mode: .fused)
        let chunked = sdpa(q, k, v, mask: mask, mode: .chunked(chunk: 32))
        expectClose(chunked, fused, 1e-5)
        // A mask with a query axis is sliced per chunk.
        let full = broadcast(mask, to: [1, 1, 100, 100])
        expectClose(sdpa(q, k, v, mask: full, mode: .chunked(chunk: 32)), fused, 1e-5)
    }

    @Test func sanaRMSNormAxisMinusTwo() {
        let x = MLXRandom.normal([2, 3, 8, 5], key: MLXRandom.key(5))
        let norm = SanaRMSNorm(8, eps: 1e-5, normDim: -2)
        norm.weight = MLXArray(0 ..< 8).asType(.float32) / 4
        let ref = x / sqrt(mean(x * x, axis: -2, keepDims: true) + 1e-5) * (MLXArray(0 ..< 8).asType(.float32) / 4).reshaped(8, 1)
        #expect(maxAbsDiff(norm(x), ref) < 1e-5)
    }

    @Test func torchDefaultEpsValues() {
        #expect(torchDefaultEps(.float32) == Float.ulpOfOne)
        #expect(torchDefaultEps(.bfloat16) == 1.0 / 128)
        #expect(torchDefaultEps(.float16) == 1.0 / 1024)
    }

    @Test func softmaxAnchorLayers() {
        #expect(softmaxLayerIndices(depth: 40) == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
        #expect(softmaxLayerIndices(depth: 4) == [3])
    }

    @Test func videoTokenSecondsCentres() {
        let s = videoTokenSeconds(thw: (3, 1, 2), fps: MLXArray([Float(24)]), temporalStride: 8)
        let expected: [Float] = [0, 0, 4.5 / 24, 4.5 / 24, 12.5 / 24, 12.5 / 24]
        #expect(maxAbsDiff(s, MLXArray(expected, [1, 6])) < 1e-7)
    }
}
