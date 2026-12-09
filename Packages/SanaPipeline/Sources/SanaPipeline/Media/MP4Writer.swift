// SPDX-License-Identifier: Apache-2.0
// AVAssetWriter MP4 muxer: HEVC or H.264 video, 32 kHz stereo AAC, interleaved by timestamp, with an
// "AI-generated" disclosure in the metadata. Frames arrive as float32 [-1, 1] blocks from the VAE decoder.

import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import MLX
import SanaVideoMLX

public enum MediaConstants {
    public static let disclosure = "AI-generated with SANA-Video 2.5 (MLX Swift)"
}

/// Decoder output in [-1, 1] -> BGRA uint8 bytes (F, H, W, 4), as the CUDA script maps it:
/// clip((x + 1) / 2, 0, 1) · 255, truncated.
public func framesToBGRA(_ frames: MLXArray) -> MLXArray {
    let u8 = (clip((frames.asType(.float32) + 1) / 2, min: 0, max: 1) * 255).asType(.uint8)
    let alpha = MLXArray.full(Array(u8.shape.dropLast()) + [1], values: MLXArray(UInt8(255)))
    return concatenated([u8[.ellipsis, 2 ..< 3], u8[.ellipsis, 1 ..< 2], u8[.ellipsis, 0 ..< 1], alpha], axis: -1)
}

public final class MP4Writer {
    public let url: URL
    let writer: AVAssetWriter
    let videoInput: AVAssetWriterInput
    let adaptor: AVAssetWriterInputPixelBufferAdaptor
    let audioInput: AVAssetWriterInput?
    let width: Int, height: Int, fps: Int, sampleRate: Int
    var audioFormat: CMAudioFormatDescription?
    var waveform: [Float] = []  // interleaved stereo
    var audioFrames = 0
    var audioWritten = 0
    public private(set) var framesWritten = 0

    /// `waveform` (2, S) in [-1, 1], or nil for a video-only file (H3-free).
    public init(
        url: URL, width: Int, height: Int, fps: Int, codec: VideoCodec, waveform: MLXArray?, sampleRate: Int = 32000,
        comment: String = MediaConstants.disclosure
    ) throws {
        self.url = url
        self.width = width
        self.height = height
        self.fps = fps
        self.sampleRate = sampleRate
        try? FileManager.default.removeItem(at: url)
        writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let compression: [String: Any] =
            codec == .hevc
            ? [AVVideoQualityKey: 0.85, AVVideoExpectedSourceFrameRateKey: fps]
            : [AVVideoAverageBitRateKey: 20_000_000, AVVideoExpectedSourceFrameRateKey: fps,
               AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]
        videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: codec == .hevc ? AVVideoCodecType.hevc : AVVideoCodecType.h264,
            AVVideoWidthKey: width, AVVideoHeightKey: height, AVVideoCompressionPropertiesKey: compression,
        ])
        videoInput.expectsMediaDataInRealTime = false
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoInput, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
        ])
        guard writer.canAdd(videoInput) else { throw SanaError("Cannot add the video track.") }
        writer.add(videoInput)
        if let waveform {
            let input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
                AVEncoderBitRateKey: 192_000,
            ])
            input.expectsMediaDataInRealTime = false
            guard writer.canAdd(input) else { throw SanaError("Cannot add the audio track.") }
            writer.add(input)
            audioInput = input
            let clipped = clip(waveform.asType(.float32), min: -1, max: 1)
            self.waveform = clipped.transposed(1, 0).asArray(Float.self)  // (S, 2) interleaved
            audioFrames = clipped.dim(1)
            var asbd = AudioStreamBasicDescription(
                mSampleRate: Float64(sampleRate), mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, mBytesPerPacket: 8,
                mFramesPerPacket: 1, mBytesPerFrame: 8, mChannelsPerFrame: 2, mBitsPerChannel: 32, mReserved: 0)
            var format: CMAudioFormatDescription?
            CMAudioFormatDescriptionCreate(
                allocator: kCFAllocatorDefault, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0,
                magicCookie: nil, extensions: nil, formatDescriptionOut: &format)
            audioFormat = format
        } else {
            audioInput = nil
        }
        let description = AVMutableMetadataItem()
        description.identifier = .commonIdentifierDescription
        description.value = comment as NSString
        let qtComment = AVMutableMetadataItem()
        qtComment.identifier = .quickTimeMetadataComment
        qtComment.value = comment as NSString
        let udta = AVMutableMetadataItem()
        udta.identifier = .quickTimeUserDataComment
        udta.value = comment as NSString
        writer.metadata = [description, qtComment, udta]
        guard writer.startWriting() else { throw writer.error ?? SanaError("Cannot start writing \(url.path)") }
        writer.startSession(atSourceTime: .zero)
    }

    /// Waits until `input` takes more data. While the video input waits, audio is written ahead so the writer's
    /// interleaving never stalls on a track that has nothing queued.
    func waitUntilReady(_ input: AVAssetWriterInput) throws {
        let start = Date()
        while !input.isReadyForMoreMediaData {
            if writer.status == .failed { throw writer.error ?? SanaError("The MP4 writer failed.") }
            if Date().timeIntervalSince(start) > 30 {
                throw SanaError("The MP4 writer stalled (\(input.mediaType.rawValue) input not ready for 30 s; frames \(framesWritten), audio \(audioWritten)/\(audioFrames)).")
            }
            if input === videoInput, let audio = audioInput, audio.isReadyForMoreMediaData, audioWritten < audioFrames {
                try appendAudioChunk(limit: audioFrames)
                continue
            }
            usleep(1000)
        }
    }

    /// Appends up to 1024 samples (not past `limit`).
    func appendAudioChunk(limit: Int) throws {
        guard let input = audioInput, let format = audioFormat else { return }
        let count = min(1024, min(limit, audioFrames) - audioWritten)
        guard count > 0 else { return }
        let bytes = count * 8
        var block: CMBlockBuffer?
        var status = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault, memoryBlock: nil, blockLength: bytes, blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil, offsetToData: 0, dataLength: bytes, flags: kCMBlockBufferAssureMemoryNowFlag,
            blockBufferOut: &block)
        guard status == noErr, let block else { throw SanaError("CMBlockBuffer error \(status)") }
        let offset = audioWritten * 8
        status = waveform.withUnsafeBytes { raw in
            CMBlockBufferReplaceDataBytes(with: raw.baseAddress! + offset, blockBuffer: block, offsetIntoDestination: 0, dataLength: bytes)
        }
        guard status == noErr else { throw SanaError("CMBlockBuffer copy error \(status)") }
        var sample: CMSampleBuffer?
        status = CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            allocator: kCFAllocatorDefault, dataBuffer: block, formatDescription: format, sampleCount: count,
            presentationTimeStamp: CMTime(value: CMTimeValue(audioWritten), timescale: CMTimeScale(sampleRate)),
            packetDescriptions: nil, sampleBufferOut: &sample)
        guard status == noErr, let sample else { throw SanaError("CMSampleBuffer error \(status)") }
        guard input.append(sample) else { throw writer.error ?? SanaError("Appending audio failed.") }
        audioWritten += count
        if audioWritten >= audioFrames { finishAudio() }
    }

    /// Marks the audio track finished once all of it is written: otherwise the writer's interleaving holds the
    /// video back waiting for audio past the clip's end (seen with HEVC, which keeps more frames in flight).
    var audioFinished = false
    func finishAudio() {
        guard !audioFinished, let input = audioInput else { return }
        input.markAsFinished()
        audioFinished = true
    }

    /// Appends audio up to `frame` samples while the audio input takes data (best effort; never blocks).
    func appendAudio(upTo frame: Int) throws {
        guard let input = audioInput else { return }
        while audioWritten < min(frame, audioFrames) && input.isReadyForMoreMediaData {
            try appendAudioChunk(limit: frame)
        }
    }

    /// Appends a block of float32 frames (F, H, W, 3) in [-1, 1].
    public func append(frames block: MLXArray) throws {
        let n = block.dim(0)
        guard block.dim(1) == height && block.dim(2) == width else {
            throw SanaError("Frame size \(block.dim(2))×\(block.dim(1)) does not match \(width)×\(height).")
        }
        // Interleave: audio up to the end of this block first, so neither input stalls.
        try appendAudio(upTo: (framesWritten + n) * sampleRate / fps)
        let bgra = framesToBGRA(block)
        eval(bgra)
        let bytes = bgra.asData(access: .noCopyIfContiguous).data
        let frameBytes = width * height * 4
        for i in 0 ..< n {
            try waitUntilReady(videoInput)
            guard let pool = adaptor.pixelBufferPool else { throw writer.error ?? SanaError("No pixel buffer pool.") }
            var buffer: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &buffer)
            guard let buffer else { throw SanaError("Cannot allocate a pixel buffer.") }
            CVPixelBufferLockBaseAddress(buffer, [])
            let base = CVPixelBufferGetBaseAddress(buffer)!
            let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
            bytes.withUnsafeBytes { raw in
                let src = raw.baseAddress! + i * frameBytes
                for y in 0 ..< height {
                    memcpy(base + y * rowBytes, src + y * width * 4, width * 4)
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, [])
            let time = CMTime(value: CMTimeValue(framesWritten), timescale: CMTimeScale(fps))
            guard adaptor.append(buffer, withPresentationTime: time) else {
                throw writer.error ?? SanaError("Appending frame \(framesWritten) failed.")
            }
            framesWritten += 1
        }
    }

    /// Writes the remaining audio, closes the file.
    public func finish() async throws {
        videoInput.markAsFinished()
        if let audio = audioInput {
            while audioWritten < audioFrames {
                try waitUntilReady(audio)
                try appendAudioChunk(limit: audioFrames)
            }
            finishAudio()
        }
        await writer.finishWriting()
        if writer.status != .completed {
            throw writer.error ?? SanaError("Writing \(url.path) failed (status \(writer.status.rawValue)).")
        }
    }

    /// Stops writing and deletes the partial file.
    public func cancel() {
        if writer.status == .writing { writer.cancelWriting() }
        try? FileManager.default.removeItem(at: url)
    }
}
