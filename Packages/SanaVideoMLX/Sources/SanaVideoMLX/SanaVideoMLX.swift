// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0

/// MLX Swift port of the SANA-Video 2.5 pipeline components (see `Docs/phase3.md`).
public enum SanaVideoMLX {
    public static let version = "0.1.0"
}

/// Errors thrown by the model, sampler, converters and loaders.
public struct SanaError: Error, CustomStringConvertible, Equatable, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}
