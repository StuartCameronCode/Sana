// SPDX-License-Identifier: Apache-2.0
// Model store: where every component lives, its status, licence records, downloads (adopting files already in
// the Hugging Face cache), conversion with sha256 manifests, and verification.

import Foundation
import MLX
import SanaVideoMLX

public enum LicenceID: String, Codable, Sendable, CaseIterable {
    case minimaxH3 = "minimax-h3"
    case ltx2Community = "ltx-2-community"
    case apache2 = "apache-2.0"

    public var needsAcceptance: Bool { self != .apache2 }

    public var title: String {
        switch self {
        case .minimaxH3: return "MiniMax H3 Community Licence"
        case .ltx2Community: return "LTX-2 Community Licence"
        case .apache2: return "Apache License 2.0"
        }
    }

    public var summary: String {
        switch self {
        case .minimaxH3:
            return """
                Covers the SANA-Video 2.5 few-step transformer and the MiniMax-H3 audio VAE. You may not use or display \
                outputs in or into the United States, the European Union, the United Kingdom or South Korea, and outputs \
                must not be used to train other models. Read the full licence before accepting.
                """
        case .ltx2Community:
            return """
                Covers the LTX-2.3 video VAE (Lightricks). Free for non-commercial research use and for organisations \
                below the licence's revenue threshold; see https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x.
                """
        case .apache2:
            return "Apache License 2.0: no acceptance record needed."
        }
    }

    public var url: String {
        switch self {
        case .minimaxH3: return "https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/blob/main/LICENSE_MiniMax_H3"
        case .ltx2Community: return "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x"
        case .apache2: return "https://www.apache.org/licenses/LICENSE-2.0"
        }
    }
}

public struct LicenceRecord: Codable, Sendable, Equatable {
    public var licence: LicenceID
    public var components: [String]
    public var licenceFileSHA256: String?
    public var acceptedAt: String
    public var user: String

    enum CodingKeys: String, CodingKey {
        case licence, components, licenceFileSHA256 = "licence_file_sha256", acceptedAt = "accepted_at", user
    }
}

public enum ModelComponent: String, Codable, Sendable, CaseIterable {
    case ditFewstep = "dit-fewstep", ditBase = "dit-base", textEncoder = "text-encoder"
    case audioVAE = "audio-vae", videoVAE = "video-vae", rewriter = "rewriter"

    public var repo: String {
        switch self {
        case .ditFewstep, .ditBase, .textEncoder: return "Efficient-Large-Model/SANA-Video_2.5"
        case .audioVAE: return "MiniMaxAI/MiniMax-H3"
        case .videoVAE: return "Efficient-Large-Model/LTX-2.3-Diffusers"
        case .rewriter: return "mlx-community/Qwen3-4B-Instruct-2507-4bit"
        }
    }

    /// Files (or folder prefixes ending in `/`) of the source repository.
    public var sourceFiles: [String] {
        switch self {
        case .ditFewstep: return ["checkpoints/SANA_Video_2.5_fewstep.safetensors", "config.json", "LICENSE_MiniMax_H3", "NOTICE"]
        case .ditBase: return ["checkpoints/SANA_Video_2.5.safetensors", "config.json", "NOTICE"]
        case .textEncoder: return ["text_encoder/"]
        case .audioVAE: return ["audio_vae/", "LICENSE"]
        case .videoVAE: return ["vae/"]
        case .rewriter: return [""]
        }
    }

    public var licence: LicenceID {
        switch self {
        case .ditFewstep, .audioVAE: return .minimaxH3
        case .videoVAE: return .ltx2Community
        case .ditBase, .textEncoder, .rewriter: return .apache2
        }
    }

    /// Approximate download size (GB), for the disk-space check.
    public var downloadGB: Double {
        switch self {
        case .ditFewstep, .ditBase: return 34
        case .textEncoder: return 8.9
        case .audioVAE: return 1.0
        case .videoVAE: return 1.5
        case .rewriter: return 2.3
        }
    }
}

public struct ComponentStatus: Codable, Sendable, Equatable {
    public enum Source: String, Codable, Sendable { case missing, huggingFaceCache = "hf-cache", downloaded }
    public var component: ModelComponent
    public var source: Source
    public var sourcePath: String?
    public var converted: [String: Bool]  // converted dir name -> present
    public var licence: LicenceID
    public var licenceAccepted: Bool
    public var bytes: Int64
}

/// `manifest.json` of a converted directory.
public struct ConversionManifest: Codable, Sendable, Equatable {
    public struct FileEntry: Codable, Sendable, Equatable {
        public var sha256: String
        public var bytes: Int64
    }
    public var converter: String
    public var converterVersion: String
    public var component: String
    public var source: String
    public var sourceSHA256: String?
    public var bits: Int?
    public var groupSize: Int?
    public var createdAt: String
    public var files: [String: FileEntry]

    enum CodingKeys: String, CodingKey {
        case converter, converterVersion = "converter_version", component, source, sourceSHA256 = "source_sha256", bits
        case groupSize = "group_size", createdAt = "created_at", files
    }
}

public final class ModelStore: @unchecked Sendable {
    public let root: URL
    public let hfCache: URL
    let lock = NSLock()

    public static var defaultRoot: URL { expandPath("~/Models/sana-video25-mlx") }

    public static var defaultHFCache: URL {
        let env = ProcessInfo.processInfo.environment
        if let hub = env["HF_HUB_CACHE"] { return expandPath(hub) }
        if let home = env["HF_HOME"] { return expandPath(home).appendingPathComponent("hub") }
        return expandPath("~/.cache/huggingface/hub")
    }

    public init(root: URL = ModelStore.defaultRoot, hfCache: URL = ModelStore.defaultHFCache) {
        self.root = root
        self.hfCache = hfCache
    }

    // MARK: Paths

    public func ditDirectory(_ variant: ModelVariant, bits: Int) -> URL { root.appendingPathComponent("\(variant.rawValue)-\(bits)bit") }
    public var audioVAEDirectory: URL { root.appendingPathComponent("audio_vae") }
    public var videoVAEDirectory: URL { root.appendingPathComponent("video_vae") }
    var downloadsRoot: URL { root.appendingPathComponent("sources") }

    /// The snapshot folder of `repo` in the Hugging Face cache (refs/main), if present.
    public func hfSnapshot(_ repo: String) -> URL? {
        let base = hfCache.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
        let fm = FileManager.default
        if let rev = try? String(contentsOf: base.appendingPathComponent("refs/main"), encoding: .utf8) {
            let url = base.appendingPathComponent("snapshots/\(rev.trimmingCharacters(in: .whitespacesAndNewlines))")
            if fm.fileExists(atPath: url.path) { return url }
        }
        let snapshots = (try? fm.contentsOfDirectory(atPath: base.appendingPathComponent("snapshots").path)) ?? []
        return snapshots.sorted().last.map { base.appendingPathComponent("snapshots/\($0)") }
    }

    /// Where a source file of a component lives: the store's own download, else the HF cache.
    public func sourceFile(_ component: ModelComponent, _ path: String) -> URL? {
        let fm = FileManager.default
        let own = downloadsRoot.appendingPathComponent(component.repo).appendingPathComponent(path)
        if fm.fileExists(atPath: own.path) { return own }
        if let snap = hfSnapshot(component.repo) {
            let url = snap.appendingPathComponent(path)
            if fm.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    public func checkpoint(_ variant: ModelVariant) -> URL? {
        sourceFile(variant == .fewstep ? .ditFewstep : .ditBase, variant == .fewstep
            ? "checkpoints/SANA_Video_2.5_fewstep.safetensors" : "checkpoints/SANA_Video_2.5.safetensors")
    }

    public var textEncoderFolder: URL? { sourceFile(.textEncoder, "text_encoder") }

    public func rewriterFolder(_ name: String) -> URL? {
        if name.hasPrefix("/") || name.hasPrefix("~") { return expandPath(name) }
        let repo = AVPrompt.rewriters[name] ?? name
        let own = downloadsRoot.appendingPathComponent(repo)
        if FileManager.default.fileExists(atPath: own.appendingPathComponent("config.json").path) { return own }
        return hfSnapshot(repo)
    }

    /// Text-encoder identity for the feature cache: snapshot revision + config.json sha256.
    public func textEncoderID() -> String {
        guard let folder = textEncoderFolder else { return "missing" }
        let config = (try? sha256Hex(of: folder.appendingPathComponent("config.json"))) ?? "?"
        return "\(folder.deletingLastPathComponent().lastPathComponent)|\(config)"
    }

    // MARK: Licences

    public var licencesURL: URL { root.appendingPathComponent("licences.json") }

    public func licenceRecords() -> [LicenceRecord] {
        guard let data = try? Data(contentsOf: licencesURL) else { return [] }
        return (try? JSONDecoder().decode([LicenceRecord].self, from: data)) ?? []
    }

    public func isAccepted(_ licence: LicenceID) -> Bool {
        !licence.needsAcceptance || licenceRecords().contains { $0.licence == licence }
    }

    public func licenceFile(_ licence: LicenceID) -> URL? {
        switch licence {
        case .minimaxH3: return sourceFile(.ditFewstep, "LICENSE_MiniMax_H3") ?? sourceFile(.audioVAE, "LICENSE")
        case .ltx2Community: return nil
        case .apache2: return nil
        }
    }

    @discardableResult
    public func accept(_ licence: LicenceID, user: String = NSUserName(), date: Date = Date()) throws -> LicenceRecord {
        try lock.withLock {
            var records = licenceRecords().filter { $0.licence != licence }
            let record = LicenceRecord(
                licence: licence, components: ModelComponent.allCases.filter { $0.licence == licence }.map(\.rawValue),
                licenceFileSHA256: try licenceFile(licence).map { try sha256Hex(of: $0) },
                acceptedAt: ISO8601DateFormatter().string(from: date), user: user)
            records.append(record)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(records).write(to: licencesURL)
            return record
        }
    }

    /// Throws unless the component's licence has an acceptance record.
    public func requireLicence(_ component: ModelComponent) throws {
        if !isAccepted(component.licence) {
            throw SanaError(
                "\(component.rawValue) is covered by the \(component.licence.title); accept it first: "
                    + "video25-cli models accept \(component.licence.rawValue) (or --accept-licences).")
        }
    }

    // MARK: Status

    public func status() -> [ComponentStatus] {
        ModelComponent.allCases.map { component in
            let fm = FileManager.default
            var source = ComponentStatus.Source.missing
            var path: String?
            let main = component.sourceFiles[0]
            if fm.fileExists(atPath: downloadsRoot.appendingPathComponent(component.repo).appendingPathComponent(main).path) {
                source = .downloaded
                path = downloadsRoot.appendingPathComponent(component.repo).appendingPathComponent(main).path
            } else if let snap = hfSnapshot(component.repo), fm.fileExists(atPath: snap.appendingPathComponent(main).path) {
                source = .huggingFaceCache
                path = snap.appendingPathComponent(main).path
            }
            var converted: [String: Bool] = [:]
            var bytes: Int64 = 0
            func dirBytes(_ url: URL) -> Int64 {
                ((try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: [.fileSizeKey])) ?? [])
                    .reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
            }
            switch component {
            case .ditFewstep, .ditBase:
                for bits in [8, 4] {
                    let dir = ditDirectory(component == .ditFewstep ? .fewstep : .base, bits: bits)
                    let ok = fm.fileExists(atPath: dir.appendingPathComponent("config.json").path)
                    converted[dir.lastPathComponent] = ok
                    if ok { bytes += dirBytes(dir) }
                }
            case .audioVAE:
                converted["audio_vae"] = fm.fileExists(atPath: audioVAEDirectory.appendingPathComponent("model.safetensors").path)
                if converted["audio_vae"]! { bytes += dirBytes(audioVAEDirectory) }
            case .videoVAE:
                converted["video_vae"] = fm.fileExists(atPath: videoVAEDirectory.appendingPathComponent("model.safetensors").path)
                if converted["video_vae"]! { bytes += dirBytes(videoVAEDirectory) }
            case .textEncoder, .rewriter:
                break
            }
            return ComponentStatus(
                component: component, source: source, sourcePath: path, converted: converted, licence: component.licence,
                licenceAccepted: isAccepted(component.licence), bytes: bytes)
        }
    }

    // MARK: Download

    public static func freeDiskGB(at url: URL) -> Double {
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path) && probe.path != "/" { probe.deleteLastPathComponent() }
        let values = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return Double(values?.volumeAvailableCapacityForImportantUsage ?? 0) / 1e9
    }

    /// Makes the component's source files available: adopts them from the HF cache (size check, and sha256 when
    /// `verify`), otherwise downloads them (resumable) into `<root>/sources/<repo>/`.
    public func download(
        _ component: ModelComponent, downloader: HFDownloader = HFDownloader(), revision: String = "main", verify: Bool = false,
        log: @escaping @Sendable (String) -> Void = { print($0) },
        progress: (@Sendable (String, Int64, Int64?) -> Void)? = nil
    ) async throws {
        try requireLicence(component)
        var files: [HFFileInfo] = []
        for entry in component.sourceFiles {
            if entry.isEmpty || entry.hasSuffix("/") {
                files += try await downloader.listFiles(repo: component.repo, revision: revision, prefix: entry.isEmpty ? nil : entry)
            } else {
                let dir = (entry as NSString).deletingLastPathComponent
                files += try await downloader.listFiles(repo: component.repo, revision: revision, prefix: dir.isEmpty ? nil : dir)
                    .filter { $0.path == entry }
            }
        }
        var missing: [HFFileInfo] = []
        let snapshot = hfSnapshot(component.repo)
        for file in files {
            if let snapshot, try adopt(file, from: snapshot, verify: verify) {
                log("  adopted \(file.path) from the Hugging Face cache")
                continue
            }
            let own = downloadsRoot.appendingPathComponent(component.repo).appendingPathComponent(file.path)
            if let size = try? FileManager.default.attributesOfItem(atPath: own.path)[.size] as? Int64, size == file.size {
                continue
            }
            missing.append(file)
        }
        let needGB = Double(missing.reduce(0) { $0 + $1.size }) / 1e9
        let freeGB = Self.freeDiskGB(at: downloadsRoot)
        if needGB > 0 && needGB + 5 > freeGB {
            throw SanaError(String(format: "Not enough disk space: %.1f GB to download, %.1f GB free (keeping 5 GB spare).", needGB, freeGB))
        }
        for file in missing {
            try Task.checkCancellation()
            let dest = downloadsRoot.appendingPathComponent(component.repo).appendingPathComponent(file.path)
            log("  downloading \(file.path) (\(String(format: "%.2f", Double(file.size) / 1e9)) GB)")
            try await downloader.download(
                downloader.resolveURL(repo: component.repo, revision: revision, path: file.path), to: dest,
                expectedSize: file.size, sha256: file.sha256) { done, total in progress?(file.path, done, total) }
        }
    }

    /// True if `file` exists in the HF cache snapshot with the right size (and LFS sha256: the blob name).
    func adopt(_ file: HFFileInfo, from snapshot: URL, verify: Bool) throws -> Bool {
        let url = snapshot.appendingPathComponent(file.path)
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path), let size = try? fm.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64,
            size == file.size
        else { return false }
        if let sha = file.sha256 {
            let blob = url.resolvingSymlinksInPath().lastPathComponent
            if blob != sha { return false }  // LFS blobs are named by their sha256
            if verify, try sha256Hex(of: url) != sha { return false }
        }
        return true
    }

    // MARK: Conversion

    public func convert(
        _ component: ModelComponent, bits: Int = 8, groupSize: Int = 64, log: @escaping (String) -> Void = { print($0) }
    ) throws {
        try requireLicence(component)
        let fm = FileManager.default
        switch component {
        case .ditFewstep, .ditBase:
            let variant: ModelVariant = component == .ditFewstep ? .fewstep : .base
            guard let checkpoint = checkpoint(variant) else { throw SanaError("\(component.rawValue): checkpoint not found; download it first.") }
            let out = ditDirectory(variant, bits: bits)
            let free = Self.freeDiskGB(at: root)
            let need = Estimator.weightsGB(bits: bits) + 2
            if need > free { throw SanaError(String(format: "Not enough disk space to convert: %.0f GB needed, %.1f GB free.", need, free)) }
            log("Converting \(checkpoint.lastPathComponent) to \(out.path) (\(bits)-bit)")
            _ = try DiTConverter.convert(checkpoint: checkpoint, outDir: out, bits: bits, groupSize: groupSize, log: log)
            try writeManifest(component, directory: out, source: checkpoint, bits: bits, groupSize: groupSize)
        case .audioVAE:
            guard let folder = sourceFile(.audioVAE, "audio_vae") else { throw SanaError("audio-vae: source not found; download it first.") }
            let licence = [sourceFile(.audioVAE, "LICENSE")].compactMap { $0 }
            try AudioVAEConverter.convert(folder: folder, outDir: audioVAEDirectory, licenceFiles: licence)
            try writeManifest(component, directory: audioVAEDirectory, source: folder.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        case .videoVAE:
            guard let folder = sourceFile(.videoVAE, "vae") else { throw SanaError("video-vae: source not found; download it first.") }
            try VideoVAEConverter.convert(folder: folder, outDir: videoVAEDirectory)
            try writeManifest(component, directory: videoVAEDirectory, source: folder.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        case .textEncoder, .rewriter:
            log("\(component.rawValue) is used as downloaded; nothing to convert.")
        }
        _ = fm
    }

    public func writeManifest(_ component: ModelComponent, directory: URL, source: URL, bits: Int? = nil, groupSize: Int? = nil) throws {
        var files: [String: ConversionManifest.FileEntry] = [:]
        for name in try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        where name != "manifest.json" && !name.hasPrefix(".") {
            let url = directory.appendingPathComponent(name)
            let size = (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            files[name] = .init(sha256: try sha256Hex(of: url), bytes: size)
        }
        let blob = source.resolvingSymlinksInPath().lastPathComponent
        let manifest = ConversionManifest(
            converter: "video25-mac SanaVideoMLX", converterVersion: SanaVideoMLX.version, component: component.rawValue,
            source: source.path, sourceSHA256: blob.count == 64 ? blob : nil, bits: bits, groupSize: groupSize,
            createdAt: ISO8601DateFormatter().string(from: Date()), files: files)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(manifest).write(to: directory.appendingPathComponent("manifest.json"))
    }

    /// Recomputes the hashes of a converted directory. Returns the files that differ (empty = OK). Directories
    /// without a manifest (e.g. converted by the Python tools) throw unless `writeManifest` is set.
    public func verify(directory: URL, component: ModelComponent, writeManifestIfMissing: Bool = false) throws -> [String] {
        let url = directory.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: url) else {
            if writeManifestIfMissing {
                try writeManifest(component, directory: directory, source: URL(fileURLWithPath: "unknown (pre-existing)"))
                return []
            }
            throw SanaError("\(directory.lastPathComponent) has no manifest.json (pass --write-manifest to create one).")
        }
        let manifest = try JSONDecoder().decode(ConversionManifest.self, from: data)
        var bad: [String] = []
        for (name, entry) in manifest.files.sorted(by: { $0.key < $1.key }) {
            let file = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: file.path), (try? sha256Hex(of: file)) == entry.sha256 else {
                bad.append(name)
                continue
            }
        }
        return bad
    }
}
