// SPDX-License-Identifier: Apache-2.0
// Resumable Hugging Face downloads over URLSession: `.part` files with Range resume (206) or restart (200 /
// changed ETag), sha256 verification against the LFS oid before an atomic rename, and the user's HF token sent
// to huggingface.co only (dropped on redirects to other hosts).

import CryptoKit
import Foundation
import SanaVideoMLX

public struct HFFileInfo: Codable, Sendable, Equatable {
    public var path: String
    public var size: Int64
    /// sha256 of an LFS file (nil for small git files).
    public var sha256: String?
    public init(path: String, size: Int64, sha256: String?) {
        self.path = path
        self.size = size
        self.sha256 = sha256
    }
}

public final class HFDownloader: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    public static let endpoint = URL(string: "https://huggingface.co")!
    let endpoint: URL
    let token: String?
    private let lock = NSLock()
    private var states: [Int: TaskState] = [:]
    private var sessionRef: URLSession?

    final class TaskState {
        var handle: FileHandle?
        var response: HTTPURLResponse?
        var received: Int64 = 0
        var restart = false
        var progress: ((Int64) -> Void)?
        var completion: ((Result<HTTPURLResponse, Error>) -> Void)?
        var have: Int64 = 0
        var partURL: URL
        init(partURL: URL) { self.partURL = partURL }
    }

    /// `configuration` lets tests install a `URLProtocol` stub.
    public init(endpoint: URL = HFDownloader.endpoint, token: String? = HFDownloader.defaultToken(), configuration: URLSessionConfiguration = .default) {
        self.endpoint = endpoint
        self.token = token
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        super.init()
        sessionRef = URLSession(configuration: configuration, delegate: self, delegateQueue: queue)
    }

    var urlSession: URLSession { sessionRef! }

    /// `HF_TOKEN`, else `~/.cache/huggingface/token`.
    public static func defaultToken() -> String? {
        if let t = ProcessInfo.processInfo.environment["HF_TOKEN"], !t.isEmpty { return t }
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/token")
        let token = (try? String(contentsOf: url, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        return token?.isEmpty == false ? token : nil
    }

    func authorize(_ request: inout URLRequest) {
        if let token, let host = request.url?.host, host == endpoint.host || host.hasSuffix(".huggingface.co") {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
    }

    /// Files of a repository with sizes and LFS sha256 (`/api/models/{repo}/tree/{revision}?recursive=1`).
    public func listFiles(repo: String, revision: String = "main", prefix: String? = nil) async throws -> [HFFileInfo] {
        var components = URLComponents(url: endpoint.appendingPathComponent("api/models/\(repo)/tree/\(revision)"), resolvingAgainstBaseURL: false)!
        components.queryItems = [URLQueryItem(name: "recursive", value: "1")] + (prefix.map { [URLQueryItem(name: "path", value: $0)] } ?? [])
        var request = URLRequest(url: components.url!)
        authorize(&request)
        let (data, response) = try await urlSession.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw SanaError("Listing \(repo) failed: HTTP \((response as? HTTPURLResponse)?.statusCode ?? -1)")
        }
        guard let items = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw SanaError("Unexpected listing for \(repo)")
        }
        return items.compactMap { item in
            guard (item["type"] as? String) == "file", let path = item["path"] as? String else { return nil }
            let lfs = item["lfs"] as? [String: Any]
            let size = (lfs?["size"] as? NSNumber)?.int64Value ?? (item["size"] as? NSNumber)?.int64Value ?? 0
            return HFFileInfo(path: path, size: size, sha256: lfs?["oid"] as? String)
        }.filter { prefix == nil || $0.path.hasPrefix(prefix!) }
    }

    public func resolveURL(repo: String, revision: String, path: String) -> URL {
        endpoint.appendingPathComponent("\(repo)/resolve/\(revision)/\(path)")
    }

    /// Downloads to `destination` through `destination.part`, resuming a partial file. Verifies `sha256` when given.
    public func download(
        _ url: URL, to destination: URL, expectedSize: Int64? = nil, sha256: String? = nil,
        progress: (@Sendable (Int64, Int64?) -> Void)? = nil
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        let part = destination.appendingPathExtension("part")
        let etagURL = destination.appendingPathExtension("part.etag")
        if !fm.fileExists(atPath: part.path) { fm.createFile(atPath: part.path, contents: nil) }
        var have = (try? fm.attributesOfItem(atPath: part.path)[.size] as? Int64) ?? 0
        let savedETag = try? String(contentsOf: etagURL, encoding: .utf8)
        if let expectedSize, have > expectedSize { have = 0; try Data().write(to: part) }

        // A .part file that is already complete (e.g. interrupted before the checksum or rename) needs no request:
        // asking for `bytes=<size>-` would get 416 and restart the whole download.
        let complete = expectedSize.map { have == $0 && have > 0 } ?? false
        for attempt in 0 ..< (complete ? 0 : 2) {
            var request = URLRequest(url: url)
            authorize(&request)
            if have > 0 {
                request.setValue("bytes=\(have)-", forHTTPHeaderField: "Range")
                if let savedETag { request.setValue(savedETag, forHTTPHeaderField: "If-Range") }
            }
            let response = try await run(request, part: part, have: have) { received in
                progress?(received, expectedSize)
            }
            if response.statusCode == 416, have > 0, attempt == 0 {
                have = 0  // range not satisfiable: start over
                try Data().write(to: part)
                continue
            }
            guard response.statusCode == 200 || response.statusCode == 206 else {
                throw SanaError("Download of \(url.lastPathComponent) failed: HTTP \(response.statusCode)")
            }
            if let etag = response.value(forHTTPHeaderField: "ETag") {
                try? etag.write(to: etagURL, atomically: true, encoding: .utf8)
            }
            break
        }
        let size = (try fm.attributesOfItem(atPath: part.path)[.size] as? Int64) ?? 0
        if let expectedSize, size != expectedSize {
            throw SanaError("Download of \(url.lastPathComponent) is incomplete (\(size) of \(expectedSize) bytes); run again to resume.")
        }
        if let sha256 {
            let actual = try sha256Hex(of: part)
            if actual != sha256 {
                try? fm.removeItem(at: part)
                try? fm.removeItem(at: etagURL)
                throw SanaError("Checksum mismatch for \(url.lastPathComponent): expected \(sha256), got \(actual). The file was deleted.")
            }
        }
        try? fm.removeItem(at: destination)
        try fm.moveItem(at: part, to: destination)
        try? fm.removeItem(at: etagURL)
    }

    func run(_ request: URLRequest, part: URL, have: Int64, progress: @escaping (Int64) -> Void) async throws -> HTTPURLResponse {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<HTTPURLResponse, Error>) in
                let task = urlSession.dataTask(with: request)
                let state = TaskState(partURL: part)
                state.have = have
                state.progress = progress
                state.completion = { continuation.resume(with: $0) }
                lock.withLock { states[task.taskIdentifier] = state }
                task.resume()
            }
        } onCancel: {
            urlSession.getAllTasks { $0.forEach { $0.cancel() } }
        }
    }

    // MARK: URLSessionDataDelegate

    public func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let state = lock.withLock({ states[dataTask.taskIdentifier] }), let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            return
        }
        state.response = http
        do {
            if http.statusCode == 200 {
                // Server ignored the Range header (or the ETag changed): start the file over.
                try Data().write(to: state.partURL)
                state.received = 0
            } else if http.statusCode == 206 {
                state.received = state.have
            } else {
                completionHandler(.allow)
                return
            }
            let handle = try FileHandle(forWritingTo: state.partURL)
            try handle.seekToEnd()
            state.handle = handle
            completionHandler(.allow)
        } catch {
            state.completion?(.failure(error))
            state.completion = nil
            completionHandler(.cancel)
        }
    }

    public func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard let state = lock.withLock({ states[dataTask.taskIdentifier] }) else { return }
        if let handle = state.handle {
            try? handle.write(contentsOf: data)
            state.received += Int64(data.count)
            state.progress?(state.received)
        }
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let state = lock.withLock({ states.removeValue(forKey: task.taskIdentifier) }) else { return }
        try? state.handle?.close()
        if let error {
            state.completion?(.failure((error as? URLError)?.code == .cancelled ? CancellationError() : error))
        } else if let response = state.response {
            state.completion?(.success(response))
        } else {
            state.completion?(.failure(SanaError("No response from \(task.originalRequest?.url?.host ?? "server")")))
        }
    }

    public func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var request = request
        if let host = request.url?.host, !(host == endpoint.host || host.hasSuffix(".huggingface.co")) {
            request.setValue(nil, forHTTPHeaderField: "Authorization")  // the token goes to huggingface.co only
        }
        completionHandler(request)
    }
}
