// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Ports of audio_vae.convert_state / tools/mlx/convert_audio_vae.py and video_vae.convert_state /
// tools/mlx/convert_video_vae.py. Output directories are interchangeable with the Python converters'.

import Foundation
import MLX

func readJSONObject(_ url: URL) throws -> [String: Any] {
    guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
        throw SanaError("\(url.path) is not a JSON object")
    }
    return json
}

func writeJSONObject(_ json: [String: Any], to url: URL) throws {
    let data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    try data.write(to: url)
}

public enum AudioVAEConverter {
    /// `torch.nn.utils.weight_norm` with dim 0: w = g·v/‖v‖ (norm over every axis but the first), in Double.
    public static func foldWeightNorm(g: MLXArray, v: MLXArray) -> MLXArray {
        let vs = v.asType(.float32).asArray(Float.self)
        let gs = g.asType(.float32).asArray(Float.self)
        let rows = v.dim(0), per = vs.count / rows
        var out = [Float](repeating: 0, count: vs.count)
        for r in 0 ..< rows {
            var sum = 0.0
            for j in 0 ..< per { let x = Double(vs[r * per + j]); sum += x * x }
            let norm = sum.squareRoot()
            let gr = Double(gs[r])
            for j in 0 ..< per { out[r * per + j] = Float(gr * Double(vs[r * per + j]) / norm) }
        }
        return MLXArray(out, v.shape)
    }

    /// PyTorch decoder state dict (`decoder.*`, `dec_in_proj.*`) -> MLX `AudioDecoder` weights (float32).
    public static func convertState(_ state: [String: MLXArray], decoderRates: Int) -> [String: MLXArray] {
        let transposed = Set((0 ..< decoderRates).map { "decoder.ups.\($0).0." })
        var out: [String: MLXArray] = [:]
        for (key0, value0) in state {
            guard key0.hasPrefix("decoder.") || key0.hasPrefix("dec_in_proj.") else { continue }
            if key0.hasSuffix("weight_v") { continue }
            var key = key0
            var value = value0.asType(.float32)
            if key.hasSuffix("weight_g") {
                let base = String(key.dropLast("weight_g".count))
                value = foldWeightNorm(g: value, v: state[base + "weight_v"]!)
                key = base + "weight"
            }
            if key.hasSuffix(".filter") {
                out[key] = value.reshaped(-1)
            } else if key.hasSuffix(".weight") && value.ndim == 3 {
                let prefix = String(key.dropLast("weight".count))
                // Conv1d (O, I, K) -> (O, K, I); ConvTranspose1d (I, O, K) -> (O, K, I).
                out[key] = transposed.contains(prefix) ? value.transposed(1, 2, 0) : value.transposed(0, 2, 1)
            } else {
                out[key] = value
            }
        }
        return out
    }

    /// Convert the H3 `audio_vae/` folder (config.json + diffusion_pytorch_model.safetensors) to `outDir`.
    /// `licenceFiles` (LICENSE / NOTICE of the source repo) are copied next to the weights.
    public static func convert(folder: URL, outDir: URL, licenceFiles: [URL] = []) throws {
        var config = try readJSONObject(folder.appendingPathComponent("config.json"))
        config = config.filter { !$0.key.hasPrefix("_") }
        let rates = (config["decoder_rates"] as? [Any])?.count ?? 7
        let state = try SafetensorsIO.load(folder.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        let weights = convertState(state, decoderRates: rates)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        try SafetensorsIO.save(weights, to: outDir.appendingPathComponent("model.safetensors"))
        try writeJSONObject(config, to: outDir.appendingPathComponent("config.json"))
        for file in licenceFiles {
            let target = outDir.appendingPathComponent(file.lastPathComponent)
            try? FileManager.default.removeItem(at: target)
            try FileManager.default.copyItem(at: file, to: target)
        }
    }
}

public enum VideoVAEConverter {
    public static let notice =
        "Converted from Efficient-Large-Model/LTX-2.3-Diffusers (vae/), LTX-2.x weights by Lightricks under the "
        + "LTX-2 Community License (https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). Modified: decoder "
        + "weights only, convolution layout transposed for MLX, dtype changed.\n"

    /// Diffusers VAE state dict -> MLX `VideoDecoder` weights (decoder and latent statistics only), float32.
    public static func convertState(_ state: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value0) in state where key.hasPrefix("decoder.") || key == "latents_mean" || key == "latents_std" {
            let value = value0.asType(.float32)
            out[key] = value.ndim == 5 ? value.transposed(0, 2, 3, 4, 1) : value  // (O,I,kt,kh,kw) -> (O,kt,kh,kw,I)
        }
        return out
    }

    /// Convert the LTX-2.3 Diffusers `vae/` folder; weights in `dtype`, latent statistics in float32.
    public static func convert(folder: URL, outDir: URL, dtype: DType = .bfloat16) throws {
        var config = try readJSONObject(folder.appendingPathComponent("config.json"))
        config = config.filter { !$0.key.hasPrefix("_") }
        let state = try SafetensorsIO.load(folder.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        var weights = convertState(state)
        for (k, v) in weights where !k.hasPrefix("latents_") { weights[k] = v.asType(dtype) }
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        try SafetensorsIO.save(weights, to: outDir.appendingPathComponent("model.safetensors"))
        try writeJSONObject(config, to: outDir.appendingPathComponent("config.json"))
        try notice.write(to: outDir.appendingPathComponent("NOTICE.txt"), atomically: true, encoding: .utf8)
    }
}
