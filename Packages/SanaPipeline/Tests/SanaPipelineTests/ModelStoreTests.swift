import CryptoKit
import Foundation
import SanaPipeline
import Testing

/// Serves `files` (path -> bytes) with Range support; records requests.
final class StubProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var files: [String: Data] = [:]
    nonisolated(unsafe) static var requests: [URLRequest] = []
    nonisolated(unsafe) static var ignoreRange = false
    nonisolated(unsafe) static var etag = "\"v1\""
    nonisolated(unsafe) static var redirects: [String: URL] = [:]

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.requests.append(request)
        let url = request.url!
        if let target = Self.redirects[url.path] {
            let response = HTTPURLResponse(url: url, statusCode: 302, httpVersion: nil, headerFields: ["Location": target.absoluteString])!
            client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        guard let data = Self.files[url.path] else {
            client?.urlProtocol(self, didReceive: HTTPURLResponse(url: url, statusCode: 404, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        var status = 200
        var body = data
        if !Self.ignoreRange, let range = request.value(forHTTPHeaderField: "Range"), range.hasPrefix("bytes="),
            let start = Int(range.dropFirst(6).dropLast()), request.value(forHTTPHeaderField: "If-Range").map({ $0 == Self.etag }) ?? true
        {
            if start >= data.count {
                status = 416
                body = Data()
            } else {
                status = 206
                body = data.subdata(in: start ..< data.count)
            }
        }
        let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: ["ETag": Self.etag, "Content-Length": "\(body.count)"])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}

    static func reset() {
        files = [:]
        requests = []
        ignoreRange = false
        etag = "\"v1\""
        redirects = [:]
    }
}

func stubDownloader(token: String? = "secret") -> HFDownloader {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [StubProtocol.self]
    return HFDownloader(endpoint: URL(string: "https://huggingface.co")!, token: token, configuration: config)
}

func sha(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }

@Suite(.serialized) struct HFDownloaderTests {
    let payload = Data((0 ..< 100_000).map { UInt8($0 % 251) })

    @Test func resumesFromPartFile() async throws {
        StubProtocol.reset()
        StubProtocol.files["/r/resolve/main/f.bin"] = payload
        let dest = tempDir().appendingPathComponent("f.bin")
        try payload.prefix(40_000).write(to: dest.appendingPathExtension("part"))
        try "\"v1\"".write(to: dest.appendingPathExtension("part.etag"), atomically: true, encoding: .utf8)
        let d = stubDownloader()
        try await d.download(d.resolveURL(repo: "r", revision: "main", path: "f.bin"), to: dest, expectedSize: Int64(payload.count), sha256: sha(payload))
        #expect(try Data(contentsOf: dest) == payload)
        #expect(StubProtocol.requests.last?.value(forHTTPHeaderField: "Range") == "bytes=40000-")
        #expect(!FileManager.default.fileExists(atPath: dest.appendingPathExtension("part").path))
    }

    @Test func completePartFileIsNotDownloadedAgain() async throws {
        StubProtocol.reset()
        StubProtocol.files["/r/resolve/main/f.bin"] = payload
        let dest = tempDir().appendingPathComponent("f.bin")
        try payload.write(to: dest.appendingPathExtension("part"))  // finished, but not yet verified and renamed
        let d = stubDownloader()
        try await d.download(d.resolveURL(repo: "r", revision: "main", path: "f.bin"), to: dest, expectedSize: Int64(payload.count), sha256: sha(payload))
        #expect(try Data(contentsOf: dest) == payload)
        #expect(StubProtocol.requests.isEmpty)
    }

    @Test func restartsWhenServerIgnoresRangeOrETagChanged() async throws {
        StubProtocol.reset()
        StubProtocol.files["/r/resolve/main/f.bin"] = payload
        StubProtocol.ignoreRange = true
        let dest = tempDir().appendingPathComponent("f.bin")
        try Data(repeating: 7, count: 30_000).write(to: dest.appendingPathExtension("part"))  // stale bytes
        let d = stubDownloader()
        try await d.download(d.resolveURL(repo: "r", revision: "main", path: "f.bin"), to: dest, expectedSize: Int64(payload.count), sha256: sha(payload))
        #expect(try Data(contentsOf: dest) == payload)
    }

    @Test func checksumMismatchDeletesFile() async throws {
        StubProtocol.reset()
        StubProtocol.files["/r/resolve/main/f.bin"] = payload
        let dest = tempDir().appendingPathComponent("f.bin")
        let d = stubDownloader()
        await #expect(throws: SanaError.self) {
            try await d.download(d.resolveURL(repo: "r", revision: "main", path: "f.bin"), to: dest, expectedSize: Int64(payload.count), sha256: String(repeating: "0", count: 64))
        }
        #expect(!FileManager.default.fileExists(atPath: dest.path))
        #expect(!FileManager.default.fileExists(atPath: dest.appendingPathExtension("part").path))
    }

    @Test func tokenGoesToHuggingFaceOnly() async throws {
        StubProtocol.reset()
        StubProtocol.files["/blob/f.bin"] = payload
        StubProtocol.redirects["/r/resolve/main/f.bin"] = URL(string: "https://cdn.example.com/blob/f.bin")!
        let dest = tempDir().appendingPathComponent("f.bin")
        let d = stubDownloader()
        try await d.download(d.resolveURL(repo: "r", revision: "main", path: "f.bin"), to: dest, expectedSize: Int64(payload.count))
        let first = StubProtocol.requests.first { $0.url?.host == "huggingface.co" }
        let cdn = StubProtocol.requests.first { $0.url?.host == "cdn.example.com" }
        #expect(first?.value(forHTTPHeaderField: "Authorization") == "Bearer secret")
        #expect(cdn != nil && cdn?.value(forHTTPHeaderField: "Authorization") == nil)
    }

    @Test func listsFilesWithLFSHashes() async throws {
        StubProtocol.reset()
        let json = """
            [{"type":"file","path":"vae/config.json","size":12},
             {"type":"file","path":"vae/w.safetensors","size":5,"lfs":{"oid":"abc","size":99}},
             {"type":"directory","path":"vae"}]
            """
        StubProtocol.files["/api/models/o/r/tree/main"] = Data(json.utf8)
        let files = try await stubDownloader().listFiles(repo: "o/r", prefix: "vae/")
        #expect(files == [HFFileInfo(path: "vae/config.json", size: 12, sha256: nil), HFFileInfo(path: "vae/w.safetensors", size: 99, sha256: "abc")])
    }
}

@Suite(.serialized) struct ModelStoreTests {
    /// A fake HF cache with the LTX `vae/` folder as blobs named by sha256.
    func fakeCache(_ files: [String: Data], repo: String) throws -> URL {
        let hub = tempDir()
        let base = hub.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
        let snap = base.appendingPathComponent("snapshots/abc123")
        try FileManager.default.createDirectory(at: base.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: base.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try "abc123".write(to: base.appendingPathComponent("refs/main"), atomically: true, encoding: .utf8)
        for (path, data) in files {
            let blob = base.appendingPathComponent("blobs/" + sha(data))
            try data.write(to: blob)
            let link = snap.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.createSymbolicLink(at: link, withDestinationURL: blob)
        }
        return hub
    }

    @Test func refusesLicensedComponentsWithoutRecord() throws {
        let store = ModelStore(root: tempDir(), hfCache: tempDir())
        #expect(throws: SanaError.self) { try store.requireLicence(.videoVAE) }
        #expect(throws: SanaError.self) { try store.requireLicence(.ditFewstep) }
        try store.requireLicence(.textEncoder)  // Apache-2.0
        let record = try store.accept(.ltx2Community, user: "tester")
        #expect(record.components == ["video-vae"])
        try store.requireLicence(.videoVAE)
        #expect(throws: SanaError.self) { try store.requireLicence(.audioVAE) }
        let saved = try JSONDecoder().decode([LicenceRecord].self, from: Data(contentsOf: store.licencesURL))
        #expect(saved.map(\.licence) == [.ltx2Community])
    }

    @Test func adoptsHFCacheFilesInsteadOfDownloading() async throws {
        let config = Data("{\"a\":1}".utf8), weights = Data(repeating: 3, count: 1000)
        let hub = try fakeCache(["vae/config.json": config, "vae/diffusion_pytorch_model.safetensors": weights], repo: ModelComponent.videoVAE.repo)
        let store = ModelStore(root: tempDir(), hfCache: hub)
        try store.accept(.ltx2Community, user: "tester")
        StubProtocol.reset()
        let listing = """
            [{"type":"file","path":"vae/config.json","size":\(config.count)},
             {"type":"file","path":"vae/diffusion_pytorch_model.safetensors","size":\(weights.count),"lfs":{"oid":"\(sha(weights))","size":\(weights.count)}}]
            """
        StubProtocol.files["/api/models/\(ModelComponent.videoVAE.repo)/tree/main"] = Data(listing.utf8)
        try await store.download(.videoVAE, downloader: stubDownloader(), verify: true, log: { _ in })
        #expect(!StubProtocol.requests.contains { $0.url!.path.contains("/resolve/") })
        #expect(store.status().first { $0.component == .videoVAE }?.source == .huggingFaceCache)
        #expect(store.sourceFile(.videoVAE, "vae")?.path.hasPrefix(hub.path) == true)
    }

    @Test func downloadsMissingFilesIntoStore() async throws {
        let weights = Data(repeating: 5, count: 2048)
        let store = ModelStore(root: tempDir(), hfCache: tempDir())
        try store.accept(.minimaxH3, user: "tester")
        StubProtocol.reset()
        let repo = ModelComponent.audioVAE.repo
        StubProtocol.files["/api/models/\(repo)/tree/main"] = Data("""
            [{"type":"file","path":"audio_vae/diffusion_pytorch_model.safetensors","size":2048,"lfs":{"oid":"\(sha(weights))","size":2048}},
             {"type":"file","path":"LICENSE","size":3}]
            """.utf8)
        StubProtocol.files["/\(repo)/resolve/main/audio_vae/diffusion_pytorch_model.safetensors"] = weights
        StubProtocol.files["/\(repo)/resolve/main/LICENSE"] = Data("lic".utf8)
        try await store.download(.audioVAE, downloader: stubDownloader(), log: { _ in })
        let file = try #require(store.sourceFile(.audioVAE, "audio_vae/diffusion_pytorch_model.safetensors"))
        #expect(try Data(contentsOf: file) == weights)
        #expect(store.status().first { $0.component == .audioVAE }?.source == .downloaded)
    }

    @Test func manifestDetectsChangedFiles() throws {
        let store = ModelStore(root: tempDir(), hfCache: tempDir())
        let dir = store.videoVAEDirectory
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data("w".utf8).write(to: dir.appendingPathComponent("model.safetensors"))
        try Data("{}".utf8).write(to: dir.appendingPathComponent("config.json"))
        #expect(throws: SanaError.self) { try store.verify(directory: dir, component: .videoVAE) }
        try store.writeManifest(.videoVAE, directory: dir, source: URL(fileURLWithPath: "/x"))
        #expect(try store.verify(directory: dir, component: .videoVAE).isEmpty)
        try Data("tampered".utf8).write(to: dir.appendingPathComponent("model.safetensors"))
        #expect(try store.verify(directory: dir, component: .videoVAE) == ["model.safetensors"])
    }

    @Test func rewriterResolvesFromHFCache() throws {
        let hub = try fakeCache(["config.json": Data("{}".utf8)], repo: "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        let store = ModelStore(root: tempDir(), hfCache: hub)
        #expect(store.rewriterFolder("small")?.lastPathComponent == "abc123")
        #expect(store.rewriterFolder("/abs/path")?.path == "/abs/path")
    }
}
