// SPDX-License-Identifier: Apache-2.0
// Model store helpers for the app: licence texts before acceptance, withdrawing acceptance, and whether a request
// has everything it needs on disk.

import Foundation
import SanaVideoMLX

/// Something a request needs that is not ready.
public enum ReadinessIssue: Codable, Sendable, Equatable, Hashable {
    /// Source files are missing: download the component.
    case missing(ModelComponent)
    /// Sources are present but the converted directory is not: the first run converts (slow) or convert first.
    case needsConversion(ModelComponent, bits: Int)
    /// The licence has no acceptance record.
    case licence(LicenceID)
}

extension ModelStore {
    public var licenceTextDirectory: URL { root.appendingPathComponent("licences") }

    /// Where the full licence text is published (fetchable without accepting it).
    public static func licenceTextURL(_ licence: LicenceID) -> URL? {
        switch licence {
        case .minimaxH3:
            return HFDownloader.endpoint.appendingPathComponent(
                "\(ModelComponent.ditFewstep.repo)/resolve/main/LICENSE_MiniMax_H3")
        case .ltx2Community: return URL(string: "https://raw.githubusercontent.com/Lightricks/LTX-2/main/LICENSE-2_x")
        case .apache2: return nil
        }
    }

    /// The licence text: a downloaded copy, the cache, or a fetch (cached in `<root>/licences/<id>.txt`).
    public func fetchLicenceText(_ licence: LicenceID, session: URLSession = .shared, token: String? = HFDownloader.defaultToken()) async throws -> String {
        if let local = licenceFile(licence), let text = try? String(contentsOf: local, encoding: .utf8) { return text }
        let cached = licenceTextDirectory.appendingPathComponent("\(licence.rawValue).txt")
        if let text = try? String(contentsOf: cached, encoding: .utf8), !text.isEmpty { return text }
        guard let url = Self.licenceTextURL(licence) else { throw SanaError("No licence text to fetch for \(licence.title).") }
        var request = URLRequest(url: url, timeoutInterval: 30)
        if let token, url.host == HFDownloader.endpoint.host { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        let (data, response) = try await session.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200, let text = String(data: data, encoding: .utf8), !text.isEmpty else {
            throw SanaError("Could not fetch the \(licence.title) (HTTP \((response as? HTTPURLResponse)?.statusCode ?? -1)).")
        }
        try FileManager.default.createDirectory(at: licenceTextDirectory, withIntermediateDirectories: true)
        try text.write(to: cached, atomically: true, encoding: .utf8)
        return text
    }

    public func acceptedRecord(_ licence: LicenceID) -> LicenceRecord? {
        licenceRecords().first { $0.licence == licence }
    }

    /// Removes the acceptance record of `licence` (the components it covers then refuse to load).
    public func revoke(_ licence: LicenceID) throws {
        try lock.withLock {
            let records = licenceRecords().filter { $0.licence != licence }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            try encoder.encode(records).write(to: licencesURL)
        }
    }

    public func ditReady(_ variant: ModelVariant, bits: Int) -> Bool {
        if bits == 16 { return checkpoint(variant) != nil }
        return FileManager.default.fileExists(atPath: ditDirectory(variant, bits: bits).appendingPathComponent("config.json").path)
    }

    public var audioVAEReady: Bool {
        FileManager.default.fileExists(atPath: audioVAEDirectory.appendingPathComponent("model.safetensors").path)
    }

    public var videoVAEReady: Bool {
        FileManager.default.fileExists(atPath: videoVAEDirectory.appendingPathComponent("model.safetensors").path)
    }

    /// What `r` needs that is not on disk (or not accepted). Empty: ready to run.
    public func readiness(for r: GenerationRequest) -> [ReadinessIssue] {
        var issues: [ReadinessIssue] = []
        func licence(_ c: ModelComponent) {
            if !isAccepted(c.licence), !issues.contains(.licence(c.licence)) { issues.append(.licence(c.licence)) }
        }
        if r.promptMode == .rewrite && rewriterFolder(r.rewriter) == nil { issues.append(.missing(.rewriter)) }
        if textEncoderFolder == nil { issues.append(.missing(.textEncoder)) }
        let dit: ModelComponent = r.variant == .fewstep ? .ditFewstep : .ditBase
        licence(dit)
        if !ditReady(r.variant, bits: r.bits) {
            issues.append(checkpoint(r.variant) == nil ? .missing(dit) : .needsConversion(dit, bits: r.bits))
        }
        if !r.noAudio {
            licence(.audioVAE)
            if !audioVAEReady {
                issues.append(sourceFile(.audioVAE, "audio_vae") == nil ? .missing(.audioVAE) : .needsConversion(.audioVAE, bits: 32))
            }
        }
        licence(.videoVAE)
        if !videoVAEReady {
            issues.append(sourceFile(.videoVAE, "vae") == nil ? .missing(.videoVAE) : .needsConversion(.videoVAE, bits: 16))
        }
        return issues
    }

    /// The fitted latent-preview projection (refit when the video VAE changes).
    public var previewProjectionURL: URL { root.appendingPathComponent("preview_projection.json") }

    public var videoVAEManifestSHA: String? {
        try? sha256Hex(of: videoVAEDirectory.appendingPathComponent("manifest.json"))
    }

    public func previewProjection() -> PreviewProjection? {
        guard let p = PreviewProjection.load(previewProjectionURL) else { return nil }
        return p.videoVAEManifestSHA == videoVAEManifestSHA ? p : nil
    }

    public func savePreviewProjection(_ p: PreviewProjection) throws {
        var p = p
        p.videoVAEManifestSHA = videoVAEManifestSHA
        try p.save(previewProjectionURL)
    }
}
