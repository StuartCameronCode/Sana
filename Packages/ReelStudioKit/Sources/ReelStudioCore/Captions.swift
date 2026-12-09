// SPDX-License-Identifier: Apache-2.0
// Captions from the prompt's dialogue: every <d>[Language] …</d> of a shot is placed inside that shot's time range
// (in proportion to its length), shown as an overlay in the player and exported as SRT. Text stays verbatim.

import Foundation
import SanaPipeline

public struct Cue: Codable, Sendable, Equatable, Hashable {
    public var start: Double
    public var end: Double
    public var speaker: String?
    public var language: String
    public var text: String

    public init(start: Double, end: Double, speaker: String?, language: String, text: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.language = language
        self.text = text
    }

    /// "S1: “text”" style label for the overlay.
    public var label: String { speaker.map { "\($0): \(text)" } ?? text }
}

public enum CaptionBuilder {
    static let dialogue = try! NSRegularExpression(pattern: #"<d>\s*\[([^\]]+)\]\s*([\s\S]*?)</d>"#)
    static let speaker = try! NSRegularExpression(pattern: #"\((S\d+)\)"#)
    public static let minimumSeconds = 1.2

    /// Shot start times (seconds) of a model prompt.
    public static func shotStarts(modelPrompt: String) -> [Double] {
        let description = AVPrompt.parse(modelPrompt)?[AVPrompt.fields[0]] ?? modelPrompt
        var starts: [Double] = []
        for chunk in StructuredPrompt.shotChunks(description) {
            let s = Double(chunk.start ?? Int((starts.last ?? 0) * 1000)) / 1000
            starts.append(s)
        }
        return starts.isEmpty ? [0] : starts
    }

    /// Dialogue of one shot: (speaker id or nil, language, text) in order.
    public static func lines(in text: String) -> [(speaker: String?, language: String, text: String)] {
        let ns = text as NSString
        var out: [(String?, String, String)] = []
        for m in dialogue.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
            let before = ns.substring(to: m.range.location)
            let mentions = speaker.matches(in: before, range: NSRange(location: 0, length: (before as NSString).length))
            let who = mentions.last.map { (before as NSString).substring(with: $0.range(at: 1)) }
            out.append((who, ns.substring(with: m.range(at: 1)), ns.substring(with: m.range(at: 2))))
        }
        return out
    }

    public static func cues(modelPrompt: String, duration: Double) -> [Cue] {
        let description = AVPrompt.parse(modelPrompt)?[AVPrompt.fields[0]] ?? modelPrompt
        let chunks = StructuredPrompt.shotChunks(description)
        var cues: [Cue] = []
        var starts = chunks.map { Double($0.start ?? 0) / 1000 }
        for i in starts.indices.dropFirst() where starts[i] < starts[i - 1] { starts[i] = starts[i - 1] }
        for (i, chunk) in chunks.enumerated() {
            let lines = lines(in: chunk.text)
            guard !lines.isEmpty else { continue }
            let lo = min(starts[i], duration)
            let hi = min(i + 1 < starts.count ? starts[i + 1] : duration, duration)
            let span = max(0, hi - lo)
            let weights = lines.map { Double(max(1, $0.text.count)) }
            let total = weights.reduce(0, +)
            var lengths = weights.map { span * $0 / total }
            if Double(lines.count) * minimumSeconds <= span {
                // Raise short cues to the minimum, taking the time from the longer ones.
                for _ in 0 ..< lines.count {
                    let short = lengths.indices.filter { lengths[$0] < minimumSeconds }
                    if short.isEmpty { break }
                    let need = short.reduce(0) { $0 + minimumSeconds - lengths[$1] }
                    let long = lengths.indices.filter { lengths[$0] > minimumSeconds }
                    let spare = long.reduce(0) { $0 + lengths[$1] - minimumSeconds }
                    for j in short { lengths[j] = minimumSeconds }
                    for j in long { lengths[j] -= (lengths[j] - minimumSeconds) / spare * need }
                }
            } else {
                lengths = lines.map { _ in span / Double(lines.count) }
            }
            var t = lo
            for (line, length) in zip(lines, lengths) {
                cues.append(Cue(start: t, end: min(hi, t + length), speaker: line.speaker, language: line.language, text: line.text))
                t += length
            }
        }
        return cues
    }

    public static func cue(at time: Double, in cues: [Cue]) -> Cue? {
        cues.first { time >= $0.start && time < $0.end }
    }

    static func srtTime(_ t: Double) -> String {
        let ms = Int((max(0, t) * 1000).rounded())
        return String(format: "%02d:%02d:%02d,%03d", ms / 3_600_000, (ms / 60000) % 60, (ms / 1000) % 60, ms % 1000)
    }

    /// SubRip text (1-based indices, `HH:MM:SS,mmm`, blank line between cues).
    public static func srt(_ cues: [Cue]) -> String {
        cues.enumerated().map { i, c in
            "\(i + 1)\n\(srtTime(c.start)) --> \(srtTime(c.end))\n\(c.label)\n"
        }.joined(separator: "\n")
    }
}
