// SPDX-License-Identifier: Apache-2.0
// The clip library: a SwiftData index over the clips folder. Sidecar JSON files next to each MP4 are the source of
// truth, so the index can always be rebuilt (and clips made with video25-cli show up too).

import Foundation
import Observation
import SanaPipeline
import SwiftData

@Model
public final class ClipRecord {
    @Attribute(.unique) public var id: UUID
    public var createdAt: Date
    public var title: String
    public var idea: String
    public var modelPrompt: String
    public var structuredJSON: Data?
    public var requestJSON: Data
    public var videoPath: String
    public var sidecarPath: String
    public var seed: Int64
    public var duration: Int
    public var width: Int
    public var height: Int
    public var variant: String
    public var bits: Int
    public var steps: Int
    public var hasDialogue: Bool
    public var h3Free: Bool
    public var favourite: Bool
    public var stagesJSON: Data
    public var totalSeconds: Double
    public var device: String
    /// Made by the demo backend (synthetic; excluded from estimate calibration).
    public var isDemo: Bool = false
    public var collections: [ClipCollection] = []

    public init(
        id: UUID = UUID(), createdAt: Date = Date(), title: String, idea: String, modelPrompt: String, structuredJSON: Data?,
        requestJSON: Data, videoPath: String, sidecarPath: String, seed: Int64, duration: Int, width: Int, height: Int,
        variant: String, bits: Int, steps: Int, hasDialogue: Bool, h3Free: Bool, stagesJSON: Data, totalSeconds: Double,
        device: String
    ) {
        self.id = id
        self.createdAt = createdAt
        self.title = title
        self.idea = idea
        self.modelPrompt = modelPrompt
        self.structuredJSON = structuredJSON
        self.requestJSON = requestJSON
        self.videoPath = videoPath
        self.sidecarPath = sidecarPath
        self.seed = seed
        self.duration = duration
        self.width = width
        self.height = height
        self.variant = variant
        self.bits = bits
        self.steps = steps
        self.hasDialogue = hasDialogue
        self.h3Free = h3Free
        self.favourite = false
        self.stagesJSON = stagesJSON
        self.totalSeconds = totalSeconds
        self.device = device
    }

    public var videoURL: URL { URL(fileURLWithPath: videoPath) }
    public var sidecarURL: URL { URL(fileURLWithPath: sidecarPath) }
    public var request: GenerationRequest? { try? JSONDecoder().decode(GenerationRequest.self, from: requestJSON) }
    public var structured: StructuredPrompt? { structuredJSON.flatMap { try? JSONDecoder().decode(StructuredPrompt.self, from: $0) } }
    public var stages: [StageRecord] { (try? JSONDecoder().decode([StageRecord].self, from: stagesJSON)) ?? [] }
    public var fileExists: Bool { FileManager.default.fileExists(atPath: videoPath) }

    /// "dialogue" / "score" / "ambience" badge from the prompt.
    public var kindBadge: String {
        if hasDialogue { return "dialogue" }
        let fields = AVPrompt.parse(modelPrompt) ?? [:]
        if let music = fields[AVPrompt.fields[2]], !music.uppercased().hasPrefix("N/A") { return "score" }
        return h3Free ? "video only" : "ambience"
    }

    public var modelLabel: String {
        (variant == "base" ? "Quality · \(steps) steps" : "Fast · \(steps) steps") + " (\(bits == 16 ? "bf16" : "\(bits)-bit"))"
    }

    /// Credits shown next to the clip (MiniMax H3 attribution when its components were used).
    public var attribution: [String] {
        var a: [String] = []
        if !h3Free { a.append("Sound: MiniMax H3 audio VAE") }
        if variant == "fewstep" { a.append("Few-step model distilled from MiniMax H3") }
        a.append("Video decoder: LTX-2")
        return a
    }
}

@Model
public final class ClipCollection {
    @Attribute(.unique) public var id: UUID
    public var name: String
    public var createdAt: Date
    @Relationship(inverse: \ClipRecord.collections) public var clips: [ClipRecord] = []

    public init(name: String) {
        id = UUID()
        self.name = name
        createdAt = Date()
    }
}

public enum LibraryFilter: Hashable, Sendable {
    case all, favourites, dialogue
    case collection(UUID)
}

@MainActor @Observable
public final class LibraryIndex {
    @ObservationIgnored public let container: ModelContainer
    @ObservationIgnored public var context: ModelContext { container.mainContext }
    /// Bumped on every change so views re-fetch.
    public private(set) var revision = 0

    public static func makeContainer(url: URL? = nil, inMemory: Bool = false) throws -> ModelContainer {
        let schema = Schema([ClipRecord.self, ClipCollection.self])
        let config = inMemory
            ? ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)
            : ModelConfiguration(schema: schema, url: url ?? AppPaths.default.libraryStore)
        return try ModelContainer(for: schema, configurations: [config])
    }

    public init(container: ModelContainer) {
        self.container = container
    }

    func changed() {
        try? context.save()
        revision += 1
    }

    public func clips(_ filter: LibraryFilter = .all, search: String = "") -> [ClipRecord] {
        let all = (try? context.fetch(FetchDescriptor<ClipRecord>(sortBy: [SortDescriptor(\.createdAt, order: .reverse)]))) ?? []
        let filtered: [ClipRecord]
        switch filter {
        case .all: filtered = all
        case .favourites: filtered = all.filter(\.favourite)
        case .dialogue: filtered = all.filter(\.hasDialogue)
        case .collection(let id): filtered = all.filter { $0.collections.contains { $0.id == id } }
        }
        let q = search.trimmingCharacters(in: .whitespaces).lowercased()
        return q.isEmpty ? filtered : filtered.filter {
            $0.title.lowercased().contains(q) || $0.idea.lowercased().contains(q) || $0.modelPrompt.lowercased().contains(q)
        }
    }

    public func clip(_ id: UUID) -> ClipRecord? {
        try? context.fetch(FetchDescriptor<ClipRecord>(predicate: #Predicate { $0.id == id })).first
    }

    public func clip(video: URL) -> ClipRecord? {
        let path = video.standardizedFileURL.path
        return try? context.fetch(FetchDescriptor<ClipRecord>(predicate: #Predicate { $0.videoPath == path })).first
    }

    public var collections: [ClipCollection] {
        (try? context.fetch(FetchDescriptor<ClipCollection>(sortBy: [SortDescriptor(\.name)]))) ?? []
    }

    /// Adds a finished clip from its sidecar (or returns the existing record).
    @discardableResult
    public func add(sidecarAt url: URL, video: URL, title: String? = nil, source: PromptSource? = nil) throws -> ClipRecord {
        if let existing = clip(video: video) { return existing }
        let sidecar = try JSONDecoder().decode(Sidecar.self, from: Data(contentsOf: url))
        let r = sidecar.request
        let created = (try? video.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? Date()
        let idea = source?.idea ?? sidecar.prompt
        let record = ClipRecord(
            createdAt: created, title: title ?? Self.title(for: source?.structured, idea: idea, modelPrompt: sidecar.modelPrompt),
            idea: idea, modelPrompt: sidecar.modelPrompt,
            structuredJSON: source?.structured.flatMap { try? JSONEncoder().encode($0) },
            requestJSON: try JSONEncoder().encode(r), videoPath: video.standardizedFileURL.path,
            sidecarPath: url.standardizedFileURL.path, seed: Int64(bitPattern: r.seed), duration: r.duration, width: r.width,
            height: r.height, variant: r.variant.rawValue, bits: r.bits, steps: r.numSteps,
            hasDialogue: sidecar.modelPrompt.contains("<d>"), h3Free: sidecar.h3Free,
            stagesJSON: try JSONEncoder().encode(sidecar.stages), totalSeconds: sidecar.totalSeconds,
            device: "\(sidecar.device.chip) · \(Int(sidecar.device.memoryGB.rounded())) GB")
        record.isDemo = sidecar.model.contains("demo backend")
        context.insert(record)
        changed()
        return record
    }

    /// Short title: the first words of the idea or the first shot.
    public static func title(for structured: StructuredPrompt?, idea: String, modelPrompt: String) -> String {
        var text = idea
        if let s = structured { text = s.shots.first?.description ?? "" }
        if text.isEmpty || AVPrompt.parse(text) != nil {
            text = StructuredPrompt.parse(modelPrompt, durationSeconds: 5).shots.first?.description ?? modelPrompt
        }
        let words = text.replacingOccurrences(of: "\n", with: " ").split(separator: " ").prefix(6).joined(separator: " ")
        let trimmed = words.trimmingCharacters(in: CharacterSet(charactersIn: ".,;: "))
        return trimmed.isEmpty ? "Untitled clip" : trimmed.prefix(1).uppercased() + trimmed.dropFirst()
    }

    /// Indexes sidecars in `folder` (and one level of subfolders) that are not in the library yet.
    @discardableResult
    public func importSidecars(in folder: URL) -> Int {
        let fm = FileManager.default
        var files: [URL] = []
        let top = (try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
        for url in top {
            if (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                files += (try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)) ?? []
            } else {
                files.append(url)
            }
        }
        var added = 0
        for json in files where json.pathExtension == "json" {
            let video = json.deletingPathExtension().appendingPathExtension("mp4")
            guard fm.fileExists(atPath: video.path), clip(video: video) == nil else { continue }
            if (try? add(sidecarAt: json, video: video)) != nil { added += 1 }
        }
        return added
    }

    public func setFavourite(_ clip: ClipRecord, _ on: Bool) {
        clip.favourite = on
        changed()
    }

    @discardableResult
    public func addCollection(_ name: String) -> ClipCollection {
        let c = ClipCollection(name: name)
        context.insert(c)
        changed()
        return c
    }

    public func rename(_ c: ClipCollection, to name: String) {
        c.name = name
        changed()
    }

    public func delete(_ c: ClipCollection) {
        context.delete(c)
        changed()
    }

    public func add(_ clip: ClipRecord, to c: ClipCollection) {
        if !clip.collections.contains(where: { $0.id == c.id }) { clip.collections.append(c) }
        changed()
    }

    public func remove(_ clip: ClipRecord, from c: ClipCollection) {
        clip.collections.removeAll { $0.id == c.id }
        changed()
    }

    /// Removes the record; with `trashFiles` the clip's files go to the Trash.
    public func delete(_ clip: ClipRecord, trashFiles: Bool) {
        if trashFiles {
            let base = clip.videoURL.deletingPathExtension()
            for ext in ["mp4", "json", "txt"] {
                let url = base.appendingPathExtension(ext)
                if FileManager.default.fileExists(atPath: url.path) { try? FileManager.default.trashItem(at: url, resultingItemURL: nil) }
            }
        }
        context.delete(clip)
        changed()
    }

    /// Removes every record and indexes the folder again.
    public func rebuild(from folder: URL) {
        for c in clips() { context.delete(c) }
        changed()
        importSidecars(in: folder)
    }

    /// (estimate, measured) pairs of this Mac's clips, oldest first, for `StageCalibration.fit`.
    public func calibrationHistory(hardware: HardwareInfo) -> [(estimate: Estimate, records: [StageRecord])] {
        clips().reversed().compactMap { clip in
            guard !clip.isDemo, clip.device.hasPrefix(hardware.chip), let r = clip.request, !clip.stages.isEmpty else { return nil }
            return (Estimator.estimate(MemoryGuard(hardware: hardware, tier: r.tier).applyingTierDefaults(r)), clip.stages)
        }
    }
}
