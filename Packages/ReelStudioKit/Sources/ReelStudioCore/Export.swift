// SPDX-License-Identifier: Apache-2.0
// Export a clip: HEVC / H.264 (.mp4) or ProRes 422 (.mov) with AAC 48 kHz or LPCM audio, a WAV of the sound,
// the sidecar JSON (with attribution and licences) and SRT captions. Runs in the app process with AVFoundation
// only (AVAssetReader → AVAssetWriter) and keeps the "AI-generated" disclosure in the metadata.

import AVFoundation
import Foundation
import SanaPipeline

public enum ExportVideoFormat: String, Codable, Sendable, CaseIterable, Identifiable {
    case hevc, h264, prores422
    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .hevc: return "HEVC (hardware)"
        case .h264: return "H.264"
        case .prores422: return "ProRes 422"
        }
    }
    public var fileExtension: String { self == .prores422 ? "mov" : "mp4" }
    public var codec: AVVideoCodecType {
        switch self {
        case .hevc: return .hevc
        case .h264: return .h264
        case .prores422: return .proRes422
        }
    }
}

public enum ExportAudioFormat: String, Codable, Sendable, CaseIterable, Identifiable {
    case aac48k, lpcm
    public var id: String { rawValue }
    public var label: String { self == .aac48k ? "AAC 48 kHz" : "Linear PCM 48 kHz" }
}

public struct ExportOptions: Codable, Sendable, Equatable {
    public var video: ExportVideoFormat = .hevc
    public var audio: ExportAudioFormat = .aac48k
    public var includeVideo = true
    public var wav = false
    public var sidecar = true
    public var srt = true

    public init() {}

    /// ProRes files carry LPCM audio.
    public var effectiveAudio: ExportAudioFormat { video == .prores422 ? .lpcm : audio }
}

public enum Exporter {
    /// Exports `video` (with its sidecar) into `folder` as `<stem>.<ext>` etc. Returns the files written.
    /// Refuses to overwrite unless `overwrite`.
    public static func export(
        video: URL, sidecar: URL?, cues: [Cue], options: ExportOptions, to folder: URL, stem: String, overwrite: Bool = false,
        progress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> [URL] {
        let fm = FileManager.default
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        var planned: [URL] = []
        if options.includeVideo { planned.append(folder.appendingPathComponent("\(stem).\(options.video.fileExtension)")) }
        if options.wav { planned.append(folder.appendingPathComponent("\(stem).wav")) }
        if options.sidecar, sidecar != nil { planned.append(folder.appendingPathComponent("\(stem).json")) }
        if options.srt, !cues.isEmpty { planned.append(folder.appendingPathComponent("\(stem).srt")) }
        if !overwrite, let existing = planned.first(where: { fm.fileExists(atPath: $0.path) }) {
            throw SanaError("\(existing.lastPathComponent) already exists in \(folder.path).")
        }
        let asset = AVURLAsset(url: video)
        let hasAudio = !(try await asset.loadTracks(withMediaType: .audio)).isEmpty
        var written: [URL] = []
        if options.includeVideo {
            let out = planned[0]
            try? fm.removeItem(at: out)
            try await transcode(asset: asset, to: out, options: options, progress: progress)
            written.append(out)
        }
        if options.wav && hasAudio {
            let out = folder.appendingPathComponent("\(stem).wav")
            try? fm.removeItem(at: out)
            try await writeWAV(asset: asset, to: out)
            written.append(out)
        }
        if options.sidecar, let sidecar {
            let out = folder.appendingPathComponent("\(stem).json")
            try enrichedSidecar(sidecar).write(to: out, options: .atomic)
            written.append(out)
        }
        if options.srt, !cues.isEmpty {
            let out = folder.appendingPathComponent("\(stem).srt")
            try CaptionBuilder.srt(cues).write(to: out, atomically: true, encoding: .utf8)
            written.append(out)
        }
        progress?(1)
        return written
    }

    /// The sidecar plus `attribution`, `licences` and the export time.
    static func enrichedSidecar(_ url: URL) throws -> Data {
        var json = (try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]) ?? [:]
        let h3Free = json["h3_free"] as? Bool ?? false
        let request = json["request"] as? [String: Any]
        let fewstep = (request?["variant"] as? String) == "fewstep"
        var attribution: [String] = []
        var licences: [String] = []
        if !h3Free || fewstep {
            attribution.append("MiniMax H3")
            licences.append("MiniMax H3 Community Licence (not licensed in or into the US, EU, UK or South Korea; outputs may not train other AI models)")
        }
        attribution += ["SANA-Video 2.5", "LTX-2 video VAE (Lightricks)", "Qwen3-VL-4B text encoder"]
        licences += ["LTX-2 Community Licence (video VAE)", "Apache-2.0 (SANA-Video 2.5 base model, Qwen text encoder and rewriter)"]
        json["attribution"] = attribution
        json["licences"] = licences
        json["exported_at"] = ISO8601DateFormatter().string(from: Date())
        return try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    }

    static func disclosure(_ asset: AVAsset) async -> String {
        let items = (try? await asset.load(.metadata)) ?? []
        for item in items {
            if let s = try? await item.load(.stringValue), s.contains("AI-generated") { return s }
        }
        return MediaConstants.disclosure
    }

    static func metadata(_ comment: String) -> [AVMetadataItem] {
        [AVMetadataIdentifier.commonIdentifierDescription, .quickTimeMetadataComment, .quickTimeUserDataComment].map { id in
            let item = AVMutableMetadataItem()
            item.identifier = id
            item.value = comment as NSString
            return item
        }
    }

    static func transcode(asset: AVURLAsset, to out: URL, options: ExportOptions, progress: (@Sendable (Double) -> Void)?) async throws {
        let videoTrack = try await asset.loadTracks(withMediaType: .video)[0]
        let audioTrack = try await asset.loadTracks(withMediaType: .audio).first
        let size = try await videoTrack.load(.naturalSize)
        let duration = try await asset.load(.duration).seconds
        let fps = try await videoTrack.load(.nominalFrameRate)

        let reader = try AVAssetReader(asset: asset)
        let videoOut = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        videoOut.alwaysCopiesSampleData = false
        reader.add(videoOut)
        var audioOut: AVAssetReaderTrackOutput?
        if let audioTrack {
            let o = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ])
            reader.add(o)
            audioOut = o
        }

        let writer = try AVAssetWriter(outputURL: out, fileType: options.video == .prores422 ? .mov : .mp4)
        var videoSettings: [String: Any] = [
            AVVideoCodecKey: options.video.codec, AVVideoWidthKey: Int(size.width), AVVideoHeightKey: Int(size.height),
        ]
        switch options.video {
        case .hevc: videoSettings[AVVideoCompressionPropertiesKey] = [AVVideoQualityKey: 0.85, AVVideoExpectedSourceFrameRateKey: fps]
        case .h264:
            videoSettings[AVVideoCompressionPropertiesKey] = [
                AVVideoAverageBitRateKey: 20_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ]
        case .prores422: break
        }
        let videoIn = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        videoIn.expectsMediaDataInRealTime = false
        writer.add(videoIn)
        var audioIn: AVAssetWriterInput?
        if audioOut != nil {
            let settings: [String: Any] = options.effectiveAudio == .aac48k
                ? [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 256_000]
                : [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16,
                   AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false]
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: settings)
            a.expectsMediaDataInRealTime = false
            writer.add(a)
            audioIn = a
        }
        writer.metadata = metadata(await disclosure(asset))

        guard reader.startReading() else { throw reader.error ?? SanaError("Cannot read the clip.") }
        guard writer.startWriting() else { throw writer.error ?? SanaError("Cannot write \(out.lastPathComponent).") }
        writer.startSession(atSourceTime: .zero)

        let pump = Pump()
        let video = Box((videoIn, videoOut))
        let audio = Box((audioIn, audioOut))
        let readerBox = Box(reader)
        await withTaskCancellationHandler {
            async let v: Void = pump.run(input: video.value.0, output: video.value.1, queue: DispatchQueue(label: "export.video")) { time in
                if duration > 0 { progress?(min(0.99, time / duration)) }
            }
            async let a: Void = {
                if let i = audio.value.0, let o = audio.value.1 {
                    await pump.run(input: i, output: o, queue: DispatchQueue(label: "export.audio"), onSample: nil)
                }
            }()
            _ = await (v, a)
        } onCancel: {
            pump.cancel()
            readerBox.value.cancelReading()
        }
        if Task.isCancelled || pump.cancelled {
            writer.cancelWriting()
            try? FileManager.default.removeItem(at: out)
            throw CancellationError()
        }
        if reader.status == .failed { writer.cancelWriting(); throw reader.error ?? SanaError("Reading failed.") }
        await writer.finishWriting()
        if writer.status != .completed { throw writer.error ?? SanaError("Writing \(out.lastPathComponent) failed.") }
    }

    /// Copies samples from a reader output to a writer input until the output is empty.
    final class Pump: @unchecked Sendable {
        private let lock = NSLock()
        private var stop = false
        var cancelled: Bool { lock.withLock { stop } }
        func cancel() { lock.withLock { stop = true } }

        func run(
            input: AVAssetWriterInput, output: AVAssetReaderOutput, queue: DispatchQueue, onSample: (@Sendable (Double) -> Void)?
        ) async {
            nonisolated(unsafe) let input = input
            nonisolated(unsafe) let output = output
            final class Flag: @unchecked Sendable { var finished = false }
            let flag = Flag()
            await withCheckedContinuation { (k: CheckedContinuation<Void, Never>) in
                input.requestMediaDataWhenReady(on: queue) {
                    while input.isReadyForMoreMediaData && !flag.finished {
                        if self.cancelled {
                            flag.finished = true
                            input.markAsFinished()
                            k.resume()
                            return
                        }
                        if let sample = output.copyNextSampleBuffer() {
                            if !input.append(sample) {
                                flag.finished = true
                                input.markAsFinished()
                                k.resume()
                                return
                            }
                            onSample?(CMSampleBufferGetPresentationTimeStamp(sample).seconds)
                        } else {
                            flag.finished = true
                            input.markAsFinished()
                            k.resume()
                            return
                        }
                    }
                }
            }
        }
    }

    static func writeWAV(asset: AVURLAsset, to out: URL) async throws {
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else { return }
        let reader = try AVAssetReader(asset: asset)
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        reader.add(output)
        let writer = try AVAssetWriter(outputURL: out, fileType: .wav)
        let input = AVAssetWriterInput(mediaType: .audio, outputSettings: settings)
        input.expectsMediaDataInRealTime = false
        writer.add(input)
        guard reader.startReading(), writer.startWriting() else { throw writer.error ?? reader.error ?? SanaError("Cannot write the WAV file.") }
        writer.startSession(atSourceTime: .zero)
        await Pump().run(input: input, output: output, queue: DispatchQueue(label: "export.wav"), onSample: nil)
        await writer.finishWriting()
        if writer.status != .completed { throw writer.error ?? SanaError("Writing the WAV file failed.") }
    }
}

/// Min/max envelope of a clip's audio for drawing (per channel, `buckets` columns).
public struct Waveform: Sendable, Equatable {
    public var channels: [[(min: Float, max: Float)]]
    public var sampleRate: Double
    public var duration: Double

    public static func == (a: Waveform, b: Waveform) -> Bool {
        a.sampleRate == b.sampleRate && a.duration == b.duration && a.channels.count == b.channels.count
            && zip(a.channels, b.channels).allSatisfy { x, y in x.count == y.count && zip(x, y).allSatisfy { $0 == $1 } }
    }

    /// Reads the first audio track as float PCM. Nil when the clip has no audio.
    public static func extract(from url: URL, buckets: Int = 600) async throws -> Waveform? {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else { return nil }
        let formats = try await track.load(.formatDescriptions)
        let asbd = formats.first.flatMap { CMAudioFormatDescriptionGetStreamBasicDescription($0)?.pointee }
        let rate = asbd?.mSampleRate ?? 32000
        let channelCount = max(1, Int(asbd?.mChannelsPerFrame ?? 2))
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
        ])
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? SanaError("Cannot read audio.") }
        var samples: [Float] = []
        while let buffer = output.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(buffer) else { continue }
            let length = CMBlockBufferGetDataLength(block)
            var chunk = [Float](repeating: 0, count: length / 4)
            _ = chunk.withUnsafeMutableBytes { CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: $0.baseAddress!) }
            samples += chunk
        }
        let frames = samples.count / channelCount
        var channels: [[(min: Float, max: Float)]] = Array(repeating: [], count: channelCount)
        let n = max(1, min(buckets, frames))
        for b in 0 ..< n {
            let lo = b * frames / n, hi = max(lo + 1, (b + 1) * frames / n)
            for c in 0 ..< channelCount {
                var mn: Float = 0, mx: Float = 0
                var i = lo
                while i < min(hi, frames) {
                    let v = samples[i * channelCount + c]
                    mn = Swift.min(mn, v)
                    mx = Swift.max(mx, v)
                    i += 1
                }
                channels[c].append((mn, mx))
            }
        }
        return Waveform(channels: channels, sampleRate: rate, duration: Double(frames) / rate)
    }
}

/// Hands AVFoundation objects (not Sendable, used from one queue at a time) to concurrent code.
struct Box<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
