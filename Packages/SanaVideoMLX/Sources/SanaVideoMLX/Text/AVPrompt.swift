// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Port of sana_mlx/prompt.py (structured audio-video prompts). NSRegularExpression (ICU) supports the
// lookbehind of the Python pattern.

import Foundation

public enum AVPrompt {
    public static let fields = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"]
    /// MLX builds of the rewriters (4-bit, Apache-2.0 like the originals).
    public static let rewriters = [
        "small": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "large": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    ]

    nonisolated(unsafe) static let fieldRegex = try! NSRegularExpression(
        pattern: "(?:^|(?<=\\s))(" + fields.joined(separator: "|") + ")\\s*:\\s*")

    static func strip(_ s: String) -> String { s.trimmingCharacters(in: .whitespacesAndNewlines) }

    /// The sections of a structured prompt, or nil when `text` is plain text.
    public static func parse(_ text: String) -> [String: String]? {
        let ns = text as NSString
        let matches = fieldRegex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        guard let first = matches.first, ns.substring(with: first.range(at: 1)) == fields[0] else { return nil }
        var out: [String: String] = [:]
        for (i, match) in matches.enumerated() {
            let name = ns.substring(with: match.range(at: 1))
            let start = match.range.location + match.range.length
            let end = i + 1 < matches.count ? matches[i + 1].range.location : ns.length
            if out[name] == nil { out[name] = strip(ns.substring(with: NSRange(location: start, length: end - start))) }
        }
        return out
    }

    /// Serialise a prompt into the model's prompt format. Plain text becomes the description section.
    public static func format(_ prompt: String) -> String {
        format(fields: parse(prompt) ?? [fields[0]: strip(prompt)])
    }

    public static func format(fields values: [String: String]) -> String {
        fields.compactMap { key in
            guard let value = values[key], !value.isEmpty else { return nil }
            return "\(key): \(strip(value))"
        }.joined(separator: "\n\n")
    }

    /// `Duration: {d:g} seconds. Idea: {prompt}`.
    public static func rewriteUserMessage(_ prompt: String, duration: Double) -> String {
        "Duration: \(formatG(duration)) seconds. Idea: \(strip(prompt))"
    }

    /// Python's `{:g}` for the durations used here (integers and short decimals).
    static func formatG(_ value: Double) -> String {
        if value == value.rounded() && abs(value) < 1e15 { return String(Int(value)) }
        return String(format: "%g", value)
    }
}
