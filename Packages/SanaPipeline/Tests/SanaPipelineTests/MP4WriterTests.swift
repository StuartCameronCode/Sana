import AVFoundation
import Foundation
import MLX
import SanaPipeline
import Testing

@Suite(.serialized) struct MP4WriterTests {
    @Test func framesToBGRAMapsLikePython() {
        let x = MLXArray([-1.5, -1, 0, 0.5, 1, 2] as [Float]).reshaped(1, 1, 2, 3)
        let bgra = framesToBGRA(x).asArray(UInt8.self)
        // pixel 0 = (-1.5, -1, 0) -> RGB (0, 0, 127) -> BGRA (127, 0, 0, 255)
        #expect(Array(bgra[0 ..< 4]) == [127, 0, 0, 255] as [UInt8])
        // pixel 1 = (0.5, 1, 2) -> RGB (191, 255, 255)
        #expect(Array(bgra[4 ..< 8]) == [255, 255, 191, 255] as [UInt8])
    }

    @Test(arguments: [VideoCodec.h264, .hevc]) func writesInterleavedAV(codec: VideoCodec) async throws {
        let url = tempDir().appendingPathComponent("clip.mp4")
        let seconds = 2, fps = 24
        let t = MLXArray(0 ..< 32000 * seconds).asType(.float32) / 32000
        let wave = stacked([sin(2 * Float.pi * 440 * t), sin(2 * Float.pi * 660 * t)] .map { $0 * 0.5 })
        let writer = try MP4Writer(url: url, width: 96, height: 64, fps: fps, codec: codec, waveform: wave)
        for block in 0 ..< 6 {
            let frames = MLXArray.full([8, 64, 96, 3], values: MLXArray(Float(block) / 3 - 1))
            try writer.append(frames: frames)
        }
        try await writer.finish()
        let info = try await inspect(url)
        #expect(info.frames == 48)
        #expect(info.audioChannels == 2 && info.sampleRate == 32000)
        #expect(abs(info.seconds - 2) < 0.1)
        let asset = AVURLAsset(url: url)
        let metadata = try await asset.load(.metadata)
        var strings: [String] = []
        for item in metadata { if let s = try await item.load(.stringValue) { strings.append(s) } }
        #expect(strings.contains { $0.contains("AI-generated") })
        try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
    }

    @Test func videoOnly() async throws {
        let url = tempDir().appendingPathComponent("v.mp4")
        let writer = try MP4Writer(url: url, width: 64, height: 64, fps: 24, codec: .h264, waveform: nil)
        try writer.append(frames: MLXArray.zeros([5, 64, 64, 3]))
        try await writer.finish()
        let info = try await inspect(url)
        #expect(info.audioChannels == nil && info.frames == 5)
    }

    @Test func wrongSizeThrowsAndCancelRemoves() throws {
        let url = tempDir().appendingPathComponent("x.mp4")
        let writer = try MP4Writer(url: url, width: 64, height: 64, fps: 24, codec: .h264, waveform: nil)
        #expect(throws: SanaError.self) { try writer.append(frames: MLXArray.zeros([1, 32, 64, 3])) }
        writer.cancel()
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }
}
