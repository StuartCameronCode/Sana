// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/video_vae.VideoDecoder (denormalize, untiled decode, decode_iter) plus spatial tiles
// (Swift-only; no Python reference: tested against untiled decoding).

import Foundation
import MLX
import MLXNN

/// Temporal chunking of `decode_iter`: chunks of `chunk` latent frames, `context` extra latent frames on both
/// sides (decoded and discarded), `blend` pixel frames cross-faded at each join.
public struct TemporalChunking: Codable, Sendable, Equatable {
    public var chunk: Int
    public var context: Int
    public var blend: Int
    public init(chunk: Int = 4, context: Int = 2, blend: Int = 8) {
        self.chunk = chunk
        self.context = context
        self.blend = blend
    }
}

/// Spatial tiles in latent pixels: `tile`×`tile` latent tiles overlapping by `overlap`, blended with
/// trapezoidal weights in pixel space and normalised by the weight sum.
public struct SpatialTiling: Codable, Sendable, Equatable {
    public var tile: Int
    public var overlap: Int
    public init(tile: Int = 16, overlap: Int = 4) {
        self.tile = tile
        self.overlap = overlap
    }

    /// Decodes every tile with `decodeTile(latentRows, latentColumns)` (frames, rows·scale, columns·scale, C)
    /// and blends them: trapezoidal weights over the `overlap·scale` pixels shared with a neighbour, normalised
    /// by the weight sum. Exact when every tile returns the same pixels for shared positions.
    public func blend(
        height h: Int, width w: Int, scale: Int, decodeTile: (Range<Int>, Range<Int>) throws -> MLXArray
    ) throws -> MLXArray {
        let hs = starts(size: h), ws = starts(size: w)
        let th = min(tile, h), tw = min(tile, w)
        func ramp(_ length: Int, first: Bool, last: Bool) -> MLXArray {
            let n = length * scale, ov = overlap * scale
            var values = [Float](repeating: 1, count: n)
            for i in 0 ..< n {
                if !first && i < ov { values[i] = min(values[i], Float(i + 1) / Float(ov + 1)) }
                if !last && i >= n - ov { values[i] = min(values[i], Float(n - i) / Float(ov + 1)) }
            }
            return MLXArray(values)
        }
        var out: MLXArray? = nil
        var weightSum = MLXArray.zeros([h * scale, w * scale])
        for (hi, y0) in hs.enumerated() {
            let wy = ramp(th, first: hi == 0, last: hi == hs.count - 1)
            for (wi, x0) in ws.enumerated() {
                try Task.checkCancellation()
                let wx = ramp(tw, first: wi == 0, last: wi == ws.count - 1)
                let pixels = try decodeTile(y0 ..< (y0 + th), x0 ..< (x0 + tw))
                if out == nil { out = MLXArray.zeros([pixels.dim(0), h * scale, w * scale, pixels.dim(3)]) }
                let weight = wy.expandedDimensions(axis: 1) * wx.expandedDimensions(axis: 0)
                let ys = (y0 * scale) ..< ((y0 + th) * scale), xs = (x0 * scale) ..< ((x0 + tw) * scale)
                out![0..., ys, xs] = out![0..., ys, xs] + pixels * weight[.newAxis, 0..., 0..., .newAxis]
                weightSum[ys, xs] = weightSum[ys, xs] + weight
                eval(out!, weightSum)
                Memory.clearCache()
            }
        }
        return out! / weightSum[.newAxis, 0..., 0..., .newAxis]
    }

    /// Tile start positions covering `size` latent pixels; the last tile ends at `size`.
    public func starts(size: Int) -> [Int] {
        if size <= tile { return [0] }
        let step = max(1, tile - overlap)
        var out: [Int] = []
        var s = 0
        while s + tile < size {
            out.append(s)
            s += step
        }
        out.append(size - tile)
        return out
    }
}

public final class VideoDecoder: Module {
    public let config: VideoVAEConfig
    public let options: VAEConvOptions
    @ModuleInfo(key: "decoder") public var decoder: Decoder3d
    @ParameterInfo(key: "latents_mean") public var latentsMean: MLXArray
    @ParameterInfo(key: "latents_std") public var latentsStd: MLXArray

    public init(_ config: VideoVAEConfig, options: VAEConvOptions = .init()) throws {
        self.config = config
        self.options = options
        _decoder.wrappedValue = try Decoder3d(config, options: options)
        _latentsMean.wrappedValue = MLXArray.zeros([config.latentChannels])
        _latentsStd.wrappedValue = MLXArray.ones([config.latentChannels])
    }

    public var scalingFactor: Float { config.scalingFactor }
    public var temporalRatio: Int { config.temporalCompressionRatio }

    /// SANA latents (B, C, T, H, W) -> VAE latents (B, T, H, W, C): `z · std / scaling_factor + mean`.
    public func denormalize(_ latents: MLXArray) -> MLXArray {
        let z = latents.transposed(0, 2, 3, 4, 1).asType(.float32)
        return z * latentsStd / scalingFactor + latentsMean
    }

    /// Untiled decode (the CUDA behaviour): (B, C, T, H, W) -> (B, F, H', W', 3) float32 in about [-1, 1].
    public func decode(_ latents: MLXArray, dtype: DType = .bfloat16) -> MLXArray {
        decoder(denormalize(latents).asType(dtype), evalBlocks: true).asType(.float32)
    }

    /// Decode a window of VAE latents (1, T, H, W, C) to float32 pixels (F, H', W', 3), optionally in tiles.
    public func decodeWindow(_ z: MLXArray, tiling: SpatialTiling? = nil) throws -> MLXArray {
        guard let tiling else { return decoder(z, evalBlocks: true)[0].asType(.float32) }
        let (h, w) = (z.dim(2), z.dim(3))
        let hs = tiling.starts(size: h), ws = tiling.starts(size: w)
        if hs.count == 1 && ws.count == 1 { return decoder(z, evalBlocks: true)[0].asType(.float32) }
        return try tiling.blend(height: h, width: w, scale: 32) { ys, xs in
            decoder(z[0..., 0..., ys, xs], evalBlocks: true)[0].asType(.float32)
        }
    }

    /// Port of `decode_iter`: calls `onBlock` with float32 pixel blocks (F_i, H', W', 3) that concatenate to the
    /// full `8(T-1)+1` frames. Checks for task cancellation between chunks and tiles.
    public func decodeChunks(
        _ latents: MLXArray, chunking: TemporalChunking = .init(), tiling: SpatialTiling? = nil,
        dtype: DType = .bfloat16, progress: ((Int, Int) -> Void)? = nil, onBlock: (MLXArray) throws -> Void
    ) throws {
        let z = denormalize(latents).asType(dtype)
        let total = z.dim(1), ratio = temporalRatio
        let (chunk, context, blend) = (chunking.chunk, chunking.context, chunking.blend)
        var pending: MLXArray? = nil  // the previous chunk's last frames, held back to blend
        let chunkCount = (total + chunk - 1) / chunk
        var start = 0, index = 0
        while start < total {
            try Task.checkCancellation()
            let stop = min(start + chunk, total)
            let loCtx = max(0, start - context), hiCtx = min(total, stop + context)
            let windowLo = ratio * loCtx
            let ownLo = start == 0 ? 0 : ratio * start - ratio + 1
            let ownHi = ratio * (stop - 1)
            let overlap = pending != nil ? min(blend, ownLo - windowLo) : 0
            let pixels = try decodeWindow(z[0..., loCtx ..< hiCtx], tiling: tiling)
            var frames = pixels[(ownLo - overlap - windowLo) ..< (ownHi + 1 - windowLo)] * 1  // copy: frees `pixels`
            eval(frames)
            if let p = pending {
                let m = min(overlap, p.dim(0))
                if p.dim(0) > m { try onBlock(p[0 ..< (p.dim(0) - m)]) }
                frames = frames[(overlap - m)...]
                if m > 0 {
                    let weights = (MLXArray(1 ... m).asType(.float32) / Float(m + 1)).reshaped(m, 1, 1, 1)
                    let blended = p[(p.dim(0) - m)...] * (1 - weights) + frames[0 ..< m] * weights
                    frames = concatenated([blended, frames[m...]], axis: 0)
                    eval(frames)
                }
            }
            if stop == total {
                try onBlock(frames)
                pending = nil
            } else {
                let keep = min(blend, frames.dim(0))
                if frames.dim(0) > keep { try onBlock(frames[0 ..< (frames.dim(0) - keep)]) }
                pending = frames[(frames.dim(0) - keep)...]
            }
            Memory.clearCache()
            index += 1
            progress?(index, chunkCount)
            start = stop
        }
    }

    /// Collects `decodeChunks` blocks into one array (tests).
    public func decodeChunked(_ latents: MLXArray, chunking: TemporalChunking = .init(), tiling: SpatialTiling? = nil, dtype: DType = .bfloat16) throws -> (MLXArray, [Int]) {
        var blocks: [MLXArray] = []
        try decodeChunks(latents, chunking: chunking, tiling: tiling, dtype: dtype) { blocks.append($0) }
        return (concatenated(blocks, axis: 0), blocks.map { $0.dim(0) })
    }

    public static func fromPretrained(_ directory: URL, options: VAEConvOptions = .init()) throws -> VideoDecoder {
        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw SanaError("\(directory.path) not found; convert the video VAE first (video25-cli models convert).")
        }
        let json = try readJSONObject(directory.appendingPathComponent("config.json"))
        let model = try VideoDecoder(try VideoVAEConfig(json: json), options: options)
        let weights = try SafetensorsIO.load(directory.appendingPathComponent("model.safetensors"))
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(model.parameters())
        return model
    }
}
