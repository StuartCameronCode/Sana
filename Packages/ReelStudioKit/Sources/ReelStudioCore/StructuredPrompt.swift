// SPDX-License-Identifier: Apache-2.0
// The structured prompt editor's document and its serialisation into the SANA-Video 2.5 prompt format:
//   integrated_multimodal_description: [Shot 1] … [Shot 2] At 00:05.000, the camera cuts to … Name with voice (S1)
//   says: <d>[English] words, verbatim</d> …
//   overall_soundscape: … (N/A = silence)
//   non_diegetic_music: … (N/A = no score)

import Foundation
import SanaPipeline

public struct Speaker: Codable, Sendable, Equatable, Identifiable, Hashable {
    /// "S1", "S2", …
    public var id: String
    public var name: String
    public var voice: String

    public init(id: String, name: String = "", voice: String = "") {
        self.id = id
        self.name = name
        self.voice = voice
    }

    public var displayName: String { name.isEmpty ? id : name }
}

public struct DialogueLine: Codable, Sendable, Equatable, Identifiable, Hashable {
    public var id: UUID
    public var speakerID: String
    public var language: String
    /// Spoken words, verbatim (never translated or reworded).
    public var text: String

    public init(id: UUID = UUID(), speakerID: String, language: String = "English", text: String) {
        self.id = id
        self.speakerID = speakerID
        self.language = language
        self.text = text
    }
}

public struct Shot: Codable, Sendable, Equatable, Identifiable, Hashable {
    public var id: UUID
    /// Cut time in milliseconds (0 for the first shot).
    public var startMS: Int
    public var description: String
    public var lines: [DialogueLine]

    public init(id: UUID = UUID(), startMS: Int, description: String = "", lines: [DialogueLine] = []) {
        self.id = id
        self.startMS = startMS
        self.description = description
        self.lines = lines
    }
}

public struct StructuredPrompt: Codable, Sendable, Equatable {
    /// Lead-in of shot 1, e.g. "Live-action, cinematic,".
    public var style: String
    public var shots: [Shot]
    public var speakers: [Speaker]
    public var soundscape: String
    public var soundscapeNA: Bool
    public var music: String
    public var musicNA: Bool
    /// Adds the upstream instruction not to burn dialogue into the picture as subtitles.
    public var noBurnedInSubtitles: Bool
    public var durationSeconds: Int

    public static let subtitleInstruction =
        "Do not display spoken dialogue as subtitles or captions anywhere in the video. Text naturally present within the scene is allowed."
    public static let languages = [
        "English", "Spanish", "French", "German", "Italian", "Portuguese", "Japanese", "Korean", "Mandarin Chinese",
        "Cantonese", "Hindi", "Arabic", "Russian",
    ]

    public init(
        style: String = "", shots: [Shot] = [Shot(startMS: 0)], speakers: [Speaker] = [], soundscape: String = "",
        soundscapeNA: Bool = false, music: String = "", musicNA: Bool = true, noBurnedInSubtitles: Bool = true,
        durationSeconds: Int = 5
    ) {
        self.style = style
        self.shots = shots
        self.speakers = speakers
        self.soundscape = soundscape
        self.soundscapeNA = soundscapeNA
        self.music = music
        self.musicNA = musicNA
        self.noBurnedInSubtitles = noBurnedInSubtitles
        self.durationSeconds = durationSeconds
    }

    public var hasDialogue: Bool { shots.contains { !$0.lines.isEmpty } }

    public func speaker(_ id: String) -> Speaker? { speakers.first { $0.id == id } }

    /// Next free speaker id (S1, S2, …).
    public var nextSpeakerID: String {
        var n = 1
        while speakers.contains(where: { $0.id == "S\(n)" }) { n += 1 }
        return "S\(n)"
    }

    // MARK: Time format

    /// `MM:SS.mmm`.
    public static func timestamp(_ ms: Int) -> String {
        String(format: "%02d:%02d.%03d", ms / 60000, (ms % 60000) / 1000, ms % 1000)
    }

    /// `M:SS` or `M:SS.s` for labels.
    public static func shortTime(_ ms: Int) -> String {
        let tenths = (ms % 1000) / 100
        let base = String(format: "%d:%02d", ms / 60000, (ms % 60000) / 1000)
        return tenths == 0 ? base : base + ".\(tenths)"
    }

    public func endMS(of index: Int) -> Int {
        index + 1 < shots.count ? shots[index + 1].startMS : durationSeconds * 1000
    }

    // MARK: Serialisation

    static func sentence(_ text: String) -> String {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = t.last else { return t }
        return ".!?…\"”’)".contains(last) ? t : t + "."
    }

    func lineSentence(_ line: DialogueLine, introduced: inout Set<String>) -> String {
        let speaker = speaker(line.speakerID) ?? Speaker(id: line.speakerID)
        var who = speaker.name.trimmingCharacters(in: .whitespaces)
        if who.isEmpty { who = "A speaker" }
        if !introduced.contains(speaker.id) {
            introduced.insert(speaker.id)
            let voice = speaker.voice.trimmingCharacters(in: .whitespaces)
            if !voice.isEmpty { who += " with \(voice)" }
        }
        return "\(who) (\(speaker.id)) says: <d>[\(line.language)] \(line.text)</d>"
    }

    /// The `integrated_multimodal_description` section.
    public var description: String {
        var introduced = Set<String>()
        var parts: [String] = []
        for (i, shot) in shots.enumerated() {
            var head = i == 0 ? "[Shot 1]" : "[Shot \(i + 1)] At \(Self.timestamp(shot.startMS)), the camera cuts to"
            var body = shot.description.trimmingCharacters(in: .whitespacesAndNewlines)
            if i == 0 {
                var lead = style.trimmingCharacters(in: .whitespaces)
                if !lead.isEmpty && !",;:".contains(lead.last!) { lead += "," }
                if !lead.isEmpty { body = body.isEmpty ? lead : lead + " " + body }
            }
            var text = body.isEmpty ? "" : Self.sentence(body)
            for line in shot.lines {
                text += (text.isEmpty ? "" : " ") + lineSentence(line, introduced: &introduced)
            }
            if !text.isEmpty { head += " " + text }
            parts.append(head)
        }
        if noBurnedInSubtitles && hasDialogue { parts.append(Self.subtitleInstruction) }
        return parts.joined(separator: " ")
    }

    public var fields: [String: String] {
        var f = [AVPrompt.fields[0]: description]
        let sound = soundscape.trimmingCharacters(in: .whitespacesAndNewlines)
        let score = music.trimmingCharacters(in: .whitespacesAndNewlines)
        if soundscapeNA { f[AVPrompt.fields[1]] = "N/A" } else if !sound.isEmpty { f[AVPrompt.fields[1]] = sound }
        if musicNA { f[AVPrompt.fields[2]] = "N/A" } else if !score.isEmpty { f[AVPrompt.fields[2]] = score }
        return f
    }

    /// The prompt the model receives.
    public func serialize() -> String { AVPrompt.format(fields: fields) }

    // MARK: Parsing

    static let shotMarker = try! NSRegularExpression(pattern: #"\[Shot\s+(\d+)\]\s*"#)
    static let cutPrefix = try! NSRegularExpression(
        pattern: #"^At\s+(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\s*,?\s*(?:the\s+(?:camera|shot)\s+cuts\s+to\s*)?"#, options: [.caseInsensitive])
    static let editorLine = try! NSRegularExpression(
        pattern: #"(?:^|(?<=[.!?…"”’)] )|(?<=</d> ))([^.!?<>()\[\]]{1,160}?) \((S\d+)\) says: <d>\[([^\]]+)\] ([\s\S]*?)</d>"#)
    static let speakerMention = try! NSRegularExpression(pattern: #"\((S\d+)\)"#)

    /// Splits a description into shots: (number, start ms or nil, text after the marker and cut prefix).
    public static func shotChunks(_ description: String) -> [(start: Int?, text: String)] {
        let ns = description as NSString
        let matches = shotMarker.matches(in: description, range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return [(0, description.trimmingCharacters(in: .whitespacesAndNewlines))] }
        var chunks: [(Int?, String)] = []
        let before = ns.substring(to: matches[0].range.location).trimmingCharacters(in: .whitespacesAndNewlines)
        for (i, m) in matches.enumerated() {
            let start = m.range.location + m.range.length
            let end = i + 1 < matches.count ? matches[i + 1].range.location : ns.length
            var text = ns.substring(with: NSRange(location: start, length: end - start)).trimmingCharacters(in: .whitespacesAndNewlines)
            if i == 0 && !before.isEmpty { text = before + " " + text }
            var ms: Int? = i == 0 ? 0 : nil
            let t = text as NSString
            if i > 0, let cut = cutPrefix.firstMatch(in: text, range: NSRange(location: 0, length: t.length)) {
                let minutes = Int(t.substring(with: cut.range(at: 1))) ?? 0
                let seconds = Int(t.substring(with: cut.range(at: 2))) ?? 0
                var millis = 0
                if cut.range(at: 3).location != NSNotFound {
                    let frac = t.substring(with: cut.range(at: 3))
                    millis = (Int(frac) ?? 0) * [100, 10, 1][frac.count - 1]
                }
                ms = (minutes * 60 + seconds) * 1000 + millis
                text = t.substring(from: cut.range.location + cut.range.length)
            }
            chunks.append((ms, text.trimmingCharacters(in: .whitespacesAndNewlines)))
        }
        return chunks
    }

    /// Best-effort parse of any structured or plain prompt. Lines written in the editor's own form
    /// (`Name (S1) says: <d>[Lang] …</d>`) become dialogue lines; anything else stays in the shot text, so nothing
    /// is lost and serialising again reproduces the text.
    public static func parse(_ prompt: String, durationSeconds: Int) -> StructuredPrompt {
        let fields = AVPrompt.parse(prompt) ?? [AVPrompt.fields[0]: prompt.trimmingCharacters(in: .whitespacesAndNewlines)]
        var result = StructuredPrompt(shots: [], musicNA: false, noBurnedInSubtitles: false, durationSeconds: durationSeconds)
        var description = fields[AVPrompt.fields[0]] ?? ""
        if description.contains(subtitleInstruction) {
            result.noBurnedInSubtitles = true
            description = description.replacingOccurrences(of: subtitleInstruction, with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var speakers: [String: Speaker] = [:]
        var speakerOrder: [String] = []
        func note(_ id: String) {
            if speakers[id] == nil { speakers[id] = Speaker(id: id); speakerOrder.append(id) }
        }
        let chunks = shotChunks(description)
        for (i, chunk) in chunks.enumerated() {
            var shot = Shot(startMS: chunk.start ?? (i == 0 ? 0 : (result.shots.last?.startMS ?? 0) + 1000))
            let text = chunk.text
            let ns = text as NSString
            var keep = ""
            var cursor = 0
            for m in editorLine.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
                keep += ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                cursor = m.range.location + m.range.length
                let intro = ns.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespaces)
                let id = ns.substring(with: m.range(at: 2))
                note(id)
                var name = intro, voice = ""
                if let r = intro.range(of: " with ") {
                    name = String(intro[..<r.lowerBound])
                    voice = String(intro[r.upperBound...])
                }
                if name == "A speaker" { name = "" }
                if speakers[id]!.name.isEmpty { speakers[id]!.name = name }
                if speakers[id]!.voice.isEmpty { speakers[id]!.voice = voice }
                shot.lines.append(DialogueLine(
                    speakerID: id, language: ns.substring(with: m.range(at: 3)), text: ns.substring(with: m.range(at: 4))))
            }
            keep += ns.substring(from: cursor)
            for m in speakerMention.matches(in: keep, range: NSRange(location: 0, length: (keep as NSString).length)) {
                note((keep as NSString).substring(with: m.range(at: 1)))
            }
            shot.description = keep.trimmingCharacters(in: .whitespacesAndNewlines)
            result.shots.append(shot)
        }
        if result.shots.isEmpty { result.shots = [Shot(startMS: 0)] }
        result.speakers = speakerOrder.map { speakers[$0]! }
        let sound = fields[AVPrompt.fields[1]]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let score = fields[AVPrompt.fields[2]]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        result.soundscapeNA = sound.uppercased() == "N/A"
        result.soundscape = result.soundscapeNA ? "" : sound
        result.musicNA = score.uppercased() == "N/A" || score.uppercased().hasPrefix("N/A")
        result.music = result.musicNA ? "" : score
        return result
    }

    // MARK: Editing

    /// Problems that should be fixed before generating (empty = fine).
    public func validate() -> [String] {
        var problems: [String] = []
        if shots.first?.startMS != 0 { problems.append("Shot 1 must start at 0:00.") }
        for i in 1 ..< max(1, shots.count) where shots[i].startMS <= shots[i - 1].startMS {
            problems.append("Shot \(i + 1) must start after shot \(i).")
        }
        if let last = shots.last, last.startMS >= durationSeconds * 1000 {
            problems.append("Shot \(shots.count) starts after the end of the \(durationSeconds)-second clip.")
        }
        for (i, shot) in shots.enumerated() {
            if shot.description.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && shot.lines.isEmpty {
                problems.append("Shot \(i + 1) has no description.")
            }
            for line in shot.lines {
                if speaker(line.speakerID) == nil { problems.append("Shot \(i + 1): speaker \(line.speakerID) is not in the speaker list.") }
                if line.text.contains("<d>") || line.text.contains("</d>") || line.text.contains("[Shot") {
                    problems.append("Shot \(i + 1): dialogue can't contain <d>, </d> or [Shot.")
                }
                if line.text.trimmingCharacters(in: .whitespaces).isEmpty { problems.append("Shot \(i + 1) has an empty line.") }
            }
        }
        return problems
    }

    /// Scales cut times to a new clip length (rounded to 100 ms).
    public mutating func retime(to seconds: Int) {
        let old = Double(max(1, durationSeconds))
        for i in shots.indices where i > 0 {
            shots[i].startMS = Int((Double(shots[i].startMS) * Double(seconds) / old / 100).rounded()) * 100
        }
        durationSeconds = seconds
    }

    /// Adds a shot by splitting the last one in half.
    public mutating func addShot() {
        let lastStart = shots.last?.startMS ?? 0
        let end = durationSeconds * 1000
        let start = max(lastStart + 100, ((lastStart + end) / 2 / 100) * 100)
        shots.append(Shot(startMS: min(start, end - 100)))
    }

    /// Moves the cut before shot `index` (≥ 1), keeping at least 0.5 s per shot, snapped to 0.1 s.
    public mutating func moveCut(_ index: Int, toMS ms: Int) {
        guard index > 0, index < shots.count else { return }
        let lo = shots[index - 1].startMS + 500
        let hi = endMS(of: index) - 500
        guard lo <= hi else { return }
        shots[index].startMS = min(hi, max(lo, (ms + 50) / 100 * 100))
    }

    /// Removes a speaker that no line uses.
    @discardableResult
    public mutating func removeSpeaker(_ id: String) -> Bool {
        if shots.contains(where: { $0.lines.contains { $0.speakerID == id } }) { return false }
        speakers.removeAll { $0.id == id }
        return true
    }
}
