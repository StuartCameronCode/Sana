// SPDX-License-Identifier: Apache-2.0
// Where the app keeps its files, its preferences, autosaved drafts and output file names.

import Foundation
import GenerationXPC
import SanaPipeline

public struct AppPaths: Sendable {
    public var support: URL

    public init(support: URL) { self.support = support }

    public static var `default`: AppPaths {
        if let sandbox = AppPaths.sandbox { return AppPaths(support: sandbox.appendingPathComponent("Support")) }
        return AppPaths(support: FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Reel Studio"))
    }

    /// `-ReelStudioSandbox <folder>` (launch argument): keep the queue, library, drafts, preferences and clips in
    /// that folder instead of the user's (for demos, screenshots and tests).
    public static var sandbox: URL? {
        UserDefaults.standard.string(forKey: "ReelStudioSandbox").map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
    }

    public var preferencesFile: URL { support.appendingPathComponent("preferences.json") }

    public var queue: URL { support.appendingPathComponent("queue.json") }
    public var jobs: URL { support.appendingPathComponent("Jobs") }
    public var drafts: URL { support.appendingPathComponent("drafts.json") }
    public var libraryStore: URL { support.appendingPathComponent("Library.store") }

    public static var defaultOutputFolder: URL {
        FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask)[0].appendingPathComponent("Reel Studio")
    }
}

/// User settings (stored as one JSON value in UserDefaults).
public struct AppPreferences: Codable, Sendable, Equatable {
    public var storeRoot: URL = ModelStore.defaultRoot
    public var outputFolder: URL = AppPaths.defaultOutputFolder
    public var defaultCodec: VideoCodec = .hevc
    public var showMenuBarExtra = true
    public var keepRunningWhenClosed = true
    public var notifications = true
    public var defaultMode: ModelMode = .fast8
    public var backend: Backend = .real
    public var overrides = AdvancedOverrides()
    public var acknowledgedTerritoryNotice = false
    public var rewriterEnabled = true

    public init() {}

    static let key = "ReelStudioPreferences"

    public static func load(_ defaults: UserDefaults = .standard) -> AppPreferences {
        var prefs: AppPreferences
        if let sandbox = AppPaths.sandbox, defaults === UserDefaults.standard {
            prefs = (try? Data(contentsOf: AppPaths.default.preferencesFile)).flatMap { try? JSONDecoder().decode(AppPreferences.self, from: $0) }
                ?? AppPreferences()
            if prefs == AppPreferences() { prefs.outputFolder = sandbox.appendingPathComponent("Clips") }
        } else {
            prefs = defaults.data(forKey: key).flatMap { try? JSONDecoder().decode(AppPreferences.self, from: $0) } ?? AppPreferences()
        }
        if defaults.bool(forKey: "ReelStudioDemoBackend") { prefs.backend = .demo }  // -ReelStudioDemoBackend YES
        return prefs
    }

    public func save(_ defaults: UserDefaults = .standard) {
        guard let data = try? JSONEncoder().encode(self) else { return }
        if AppPaths.sandbox != nil, defaults === UserDefaults.standard {
            let url = AppPaths.default.preferencesFile
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: url, options: .atomic)
        } else {
            defaults.set(data, forKey: Self.key)
        }
    }
}

/// The compose and structured editors' unsaved state, autosaved between launches.
public struct Drafts: Codable, Sendable, Equatable {
    public var idea = ""
    public var rewrittenPreview: String?
    public var rewrittenFor: String?
    public var structured = StructuredPrompt(
        shots: [Shot(startMS: 0)], speakers: [], soundscape: "", soundscapeNA: false, music: "", musicNA: true,
        noBurnedInSubtitles: true, durationSeconds: 5)
    public var settings = GenerationSettings()
    public var structuredMode = false

    public init() {}

    public static func load(_ url: URL) -> Drafts {
        (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode(Drafts.self, from: $0) } ?? Drafts()
    }

    public func save(_ url: URL) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(self) { try? data.write(to: url, options: .atomic) }
    }
}

public enum ClipNaming {
    /// `NNNN_seedS` with NNNN one more than the highest number in `folder`.
    public static func nextStem(in folder: URL, seed: UInt64) -> String {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        let highest = names.compactMap { name -> Int? in
            guard name.count > 5, name.dropFirst(4).hasPrefix("_seed") else { return nil }
            return Int(name.prefix(4))
        }.max() ?? -1
        return String(format: "%04d_seed%llu", highest + 1, seed)
    }
}
