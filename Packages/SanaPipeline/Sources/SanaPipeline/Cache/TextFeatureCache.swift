// SPDX-License-Identifier: Apache-2.0
// Text features on disk, keyed by encoder identity, max length and prompt (same file format as Python's cache).

import Foundation
import MLX
import SanaVideoMLX

public struct TextFeatureCache: Sendable {
    public let root: URL

    public static var defaultRoot: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("video25/text")
    }

    public init(root: URL = TextFeatureCache.defaultRoot) { self.root = root }

    public func url(encoderID: String, maxLength: Int, prompt: String) -> URL {
        let digest = sha256Hex(of: Data("\(encoderID)|\(maxLength)|\(prompt)".utf8))
        return root.appendingPathComponent(String(digest.prefix(32)) + ".safetensors")
    }

    public func get(encoderID: String, maxLength: Int, prompt: String) -> (MLXArray, MLXArray)? {
        let url = url(encoderID: encoderID, maxLength: maxLength, prompt: prompt)
        guard FileManager.default.fileExists(atPath: url.path), let data = try? SafetensorsIO.load(url),
            let features = data["features"], let mask = data["mask"]
        else { return nil }
        return (features, mask.asType(.bool))
    }

    public func put(encoderID: String, maxLength: Int, prompt: String, features: MLXArray, mask: MLXArray) throws {
        let url = url(encoderID: encoderID, maxLength: maxLength, prompt: prompt)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try SafetensorsIO.save(["features": features, "mask": mask.asType(.uint8)], to: url)
    }
}
