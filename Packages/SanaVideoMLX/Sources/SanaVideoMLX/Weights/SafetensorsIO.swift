// SPDX-License-Identifier: Apache-2.0
// Thin helpers over mlx-swift's safetensors I/O, plus streaming sha256.

import CryptoKit
import Foundation
import MLX

public enum SafetensorsIO {
    /// Lazy load: tensors are read from disk when they are first evaluated.
    public static func load(_ url: URL) throws -> [String: MLXArray] {
        try loadArrays(url: url)
    }

    public static func loadWithMetadata(_ url: URL) throws -> ([String: MLXArray], [String: String]) {
        try loadArraysAndMetadata(url: url)
    }

    public static func save(_ arrays: [String: MLXArray], metadata: [String: String] = [:], to url: URL) throws {
        try MLX.save(arrays: arrays, metadata: metadata, url: url)
    }

    /// Loads every `model*.safetensors` file of a directory, sorted by name.
    public static func loadShards(in directory: URL, prefix: String = "model") throws -> [String: MLXArray] {
        let files = try shardFiles(in: directory, prefix: prefix)
        var out: [String: MLXArray] = [:]
        for file in files {
            out.merge(try load(file)) { _, new in new }
        }
        return out
    }

    public static func shardFiles(in directory: URL, prefix: String = "model") throws -> [URL] {
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path)
            .filter { $0.hasPrefix(prefix) && $0.hasSuffix(".safetensors") }
            .sorted()
        if names.isEmpty {
            throw SanaError("No \(prefix)*.safetensors in \(directory.path)")
        }
        return names.map { directory.appendingPathComponent($0) }
    }
}

/// sha256 of a file, streamed in 8 MB blocks.
public func sha256Hex(of url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
        let data = try handle.read(upToCount: 8 << 20) ?? Data()
        if data.isEmpty { break }
        hasher.update(data: data)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

public func sha256Hex(of data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

/// Expands a leading `~` in a path.
public func expandPath(_ path: String) -> URL {
    URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
}

extension DType {
    /// Python-style name, as written into `config.json` by the Python converter (`mlx.core.bfloat16`).
    public var pythonName: String {
        switch self {
        case .bfloat16: return "mlx.core.bfloat16"
        case .float16: return "mlx.core.float16"
        case .float32: return "mlx.core.float32"
        default: return "mlx.core.\(self)"
        }
    }

    public var isFloating: Bool {
        self == .float32 || self == .float16 || self == .bfloat16 || self == .float64
    }
}
