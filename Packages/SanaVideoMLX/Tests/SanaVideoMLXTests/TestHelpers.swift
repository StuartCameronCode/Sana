import Foundation
import MLX
import Testing
@testable import SanaVideoMLX

enum Fixtures {
    static func url(_ name: String) -> URL {
        Bundle.module.url(forResource: name, withExtension: "safetensors", subdirectory: "Fixtures")!
    }

    nonisolated(unsafe) static let tiny: [String: MLXArray] = try! loadArrays(url: url("sana_video25_tiny"))
    nonisolated(unsafe) static let phase2: ([String: MLXArray], [String: String]) = try! loadArraysAndMetadata(
        url: url("phase2_tiny"))
    nonisolated(unsafe) static let extra: ([String: MLXArray], [String: String]) = try! loadArraysAndMetadata(
        url: url("swift_extra"))

    static func prefixed(_ tensors: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (k, v) in tensors where k.hasPrefix(prefix) { out[String(k.dropFirst(prefix.count))] = v }
        return out
    }

    static func phase2Meta(_ key: String) -> Any {
        try! JSONSerialization.jsonObject(with: phase2.1[key]!.data(using: .utf8)!)
    }

    static func extraMeta(_ key: String) -> Any {
        try! JSONSerialization.jsonObject(with: extra.1[key]!.data(using: .utf8)!, options: [.fragmentsAllowed])
    }
}

/// Max |out − ref| ÷ max |ref| (as Python's `assert_close`).
func relativeError(_ out: MLXArray, _ ref: MLXArray) -> Float {
    let error = abs(out.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
    let scale = max(abs(ref.asType(.float32)).max().item(Float.self), 1e-6)
    return error / scale
}

func expectClose(
    _ out: MLXArray, _ ref: MLXArray, _ rel: Float = 1e-4, _ comment: String = "",
    sourceLocation: SourceLocation = #_sourceLocation
) {
    #expect(out.shape == ref.shape, "shape \(out.shape) vs \(ref.shape) \(comment)", sourceLocation: sourceLocation)
    guard out.shape == ref.shape else { return }
    let e = relativeError(out, ref)
    #expect(e < rel, "relative error \(e) >= \(rel) \(comment)", sourceLocation: sourceLocation)
}

func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
    abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
}

/// MLX tests share the default stream and global state: run them one at a time.
@globalActor actor MLXTestActor {
    static let shared = MLXTestActor()
}

enum TinyModels {
    /// The base and few-step tiny models with the fixture weights, in float32.
    nonisolated(unsafe) static let models: [String: SanaVideo25Model] = {
        var out: [String: SanaVideo25Model] = [:]
        for variant in ["base", "fewstep"] {
            var state = Fixtures.prefixed(Fixtures.tiny, "base.weight.")
            if variant == "fewstep" {
                state.merge(Fixtures.prefixed(Fixtures.tiny, "fewstep.weight.")) { _, n in n }
            }
            state = DiTWeights.convertState(state, dtype: .float32)
            let model = try! SanaVideo25Model(.tiny(fewstep: variant == "fewstep"))
            try! DiTWeights.load(model, state)
            out[variant] = model
        }
        return out
    }()

    static var inputs: [String: MLXArray] {
        var values = Fixtures.prefixed(Fixtures.tiny, "input.")
        values["text_mask"] = values["text_mask"]!.asType(.bool)
        return values
    }

    static let thw = (3, 4, 6)
}
