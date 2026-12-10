import Foundation
import MLX
import Testing
@testable import SanaVideoMLX

let samplerTolerance: Float = 2e-4

@Suite(.serialized) struct SamplerTests {
    @Test(arguments: [8, 4], [16 * 24 * 42, 31 * 24 * 42, 46 * 24 * 42, 2000])
    func fewstepGrids(steps: Int, tokens: Int) throws {
        let cfg = FewStepSamplerConfig(steps: steps)
        let prefix = "sampler.fewstep\(steps).tokens\(tokens)"
        let shift = fewstepVideoShift(tokens: tokens, cfg)
        let ref = Double(Fixtures.tiny["\(prefix).video_shift"]![0].item(Float.self))
        #expect(abs(shift - ref) <= 1e-6 * abs(ref))
        let (video, audio) = try fewstepSigmas(tokens: tokens, cfg)
        for (a, b) in zip(video.dropLast(), fewstepVideoSigmas[steps]!) { #expect(abs(Double(a) - b) <= 1e-7) }
        #expect(video.last == 0)
        #expect(maxAbsDiff(MLXArray(audio), Fixtures.tiny["\(prefix).audio_sigmas"]!) <= 1e-6)
    }

    @Test func baseGrids() {
        let (video, audio) = baseSigmas(AVSamplerConfig())
        #expect(maxAbsDiff(MLXArray(video), Fixtures.tiny["sampler.base.video_sigmas"]!) <= 1e-7)
        #expect(maxAbsDiff(MLXArray(audio), Fixtures.tiny["sampler.base.audio_sigmas"]!) <= 1e-6)
    }

    @Test func fewstepRejectsOtherStepCounts() {
        #expect(throws: SanaError.self) { _ = try fewstepSigmas(tokens: 1000, FewStepSamplerConfig(steps: 6)) }
    }

    @Test func rescaleCFGUsesUnbiasedStd() {
        let t = Fixtures.tiny
        let out = rescaleCFG(cond: t["sampler.rescale.cond"]!, guided: t["sampler.rescale.guided"]!, phi: 0.7)
        expectClose(out, t["sampler.rescale.out"]!, 1e-5)
    }

    @Test func initialNoiseIsBitIdenticalToPython() {
        let (t, meta) = Fixtures.extra
        var (v, a) = initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 42)
        #expect(arrayEqual(v, t["noise.seed42.video"]!).item(Bool.self))
        #expect(arrayEqual(a, t["noise.seed42.audio"]!).item(Bool.self))
        let big = UInt64((try! JSONSerialization.jsonObject(with: meta["noise_seedbig"]!.data(using: .utf8)!, options: .fragmentsAllowed)) as! String)!
        (v, a) = initialNoise(videoShape: [2, 3], audioShape: [4], seed: big)
        #expect(arrayEqual(v, t["noise.seedbig.video"]!).item(Bool.self))
        #expect(arrayEqual(a, t["noise.seedbig.audio"]!).item(Bool.self))
        var stream = NoiseStream(seed: 42)
        for i in 0 ..< 3 {
            #expect(arrayEqual(stream.normal([2, 5]), t["noise.stream42.\(i)"]!).item(Bool.self))
        }
        let c = initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 43).0
        #expect(!arrayEqual(v, c).item(Bool.self))
    }

    @Test func tinyFewstepSamplingMatchesPython() throws {
        let i = TinyModels.inputs
        var runs: [(MLXArray, MLXArray)] = []
        for _ in 0 ..< 2 {
            let (v, a) = initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 7)
            runs.append(try sampleAVFewStep(
                model: TinyModels.models["fewstep"]!, video: v, audio: a, text: i["text"]!, textMask: i["text_mask"]!,
                fps: 24, cfg: FewStepSamplerConfig(steps: 4), seed: 7))
        }
        #expect(arrayEqual(runs[0].0, runs[1].0).item(Bool.self))
        #expect(arrayEqual(runs[0].1, runs[1].1).item(Bool.self))
        // One tiny forward agrees with Python MLX to ~2e-6 (MLX core builds differ); four steps of re-noising with
        // random weights amplify that to ~2e-5, and CFG (weights 6-7) in the base run to ~7e-5.
        expectClose(runs[0].0, Fixtures.extra.0["sample.fewstep4.video"]!, samplerTolerance)
        expectClose(runs[0].1, Fixtures.extra.0["sample.fewstep4.audio"]!, samplerTolerance)
    }

    @Test func tinyBaseSamplingMatchesPython() throws {
        let i = TinyModels.inputs
        let (v, a) = initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 7)
        var calls: [[Int]] = []
        let out = try sampleAV(
            model: TinyModels.models["base"]!, video: v, audio: a, text: i["text"]!, textMask: i["text_mask"]!,
            nullText: zeros(like: i["text"]!), nullMask: zeros(like: i["text_mask"]!), fps: 24,
            cfg: AVSamplerConfig(steps: 3), seed: 7, progress: { calls.append([$0, $1]) })
        #expect(calls == [[1, 3], [2, 3], [3, 3]])
        expectClose(out.0, Fixtures.extra.0["sample.base3.video"]!, samplerTolerance)
        expectClose(out.1, Fixtures.extra.0["sample.base3.audio"]!, samplerTolerance)
    }

    @Test func samplingStopsWhenCancelled() async throws {
        let i = TinyModels.inputs
        let task = Task { () throws -> Int in
            var steps = 0
            let (v, a) = initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 7)
            _ = try sampleAVFewStep(
                model: TinyModels.models["fewstep"]!, video: v, audio: a, text: i["text"]!, textMask: i["text_mask"]!,
                fps: 24, cfg: FewStepSamplerConfig(steps: 8), seed: 7,
                progress: { s, _ in steps = s; if s == 2 { withUnsafeCurrentTask { $0?.cancel() } } })
            return steps
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
    }

    // MARK: Resume and step hook (Phase 4: pause after step, crash recovery, latent preview)

    struct Snapshot { var video: MLXArray; var audio: MLXArray; var x0: MLXArray }

    func fewstepRun(steps: Int, start: Int = 0, from: (MLXArray, MLXArray)? = nil, hook: SamplerStepHook? = nil) throws -> (MLXArray, MLXArray) {
        let i = TinyModels.inputs
        let (v, a) = from ?? initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 7)
        return try sampleAVFewStep(
            model: TinyModels.models["fewstep"]!, video: v, audio: a, text: i["text"]!, textMask: i["text_mask"]!,
            fps: 24, cfg: FewStepSamplerConfig(steps: steps), seed: 7, startStep: start, onStep: hook)
    }

    func baseRun(steps: Int, start: Int = 0, from: (MLXArray, MLXArray)? = nil, hook: SamplerStepHook? = nil) throws -> (MLXArray, MLXArray) {
        let i = TinyModels.inputs
        let (v, a) = from ?? initialNoise(videoShape: [1, 8, 3, 4, 6], audioShape: [1, 12, 64], seed: 7)
        return try sampleAV(
            model: TinyModels.models["base"]!, video: v, audio: a, text: i["text"]!, textMask: i["text_mask"]!,
            nullText: zeros(like: i["text"]!), nullMask: zeros(like: i["text_mask"]!), fps: 24,
            cfg: AVSamplerConfig(steps: steps), seed: 7, startStep: start, onStep: hook)
    }

    @Test(arguments: [4, 8]) func fewstepResumeIsBitIdentical(steps: Int) throws {
        var states: [Int: Snapshot] = [:]
        let full = try fewstepRun(steps: steps) { step, total, x0, v, a in
            #expect(total == steps)
            states[step] = Snapshot(video: v, audio: a, x0: x0)
        }
        #expect(states.keys.sorted() == Array(1 ... steps))
        // The last step does not re-noise: its x0 is the output.
        #expect(arrayEqual(states[steps]!.x0, full.0).item(Bool.self))
        for k in 1 ..< steps {
            let resumed = try fewstepRun(steps: steps, start: k, from: (states[k]!.video, states[k]!.audio))
            #expect(arrayEqual(resumed.0, full.0).item(Bool.self), "video differs when resuming at \(k)")
            #expect(arrayEqual(resumed.1, full.1).item(Bool.self), "audio differs when resuming at \(k)")
        }
        // Resuming at the end returns the state unchanged.
        let end = try fewstepRun(steps: steps, start: steps, from: (states[steps]!.video, states[steps]!.audio))
        #expect(arrayEqual(end.0, full.0).item(Bool.self))
        // A hook does not change the result.
        let plain = try fewstepRun(steps: steps)
        #expect(arrayEqual(plain.0, full.0).item(Bool.self))
    }

    @Test func baseResumeIsBitIdentical() throws {
        let steps = 4
        var states: [Int: Snapshot] = [:]
        let full = try baseRun(steps: steps) { step, _, x0, v, a in states[step] = Snapshot(video: v, audio: a, x0: x0) }
        #expect(states.count == steps)
        for k in 1 ..< steps {
            let resumed = try baseRun(steps: steps, start: k, from: (states[k]!.video, states[k]!.audio))
            #expect(arrayEqual(resumed.0, full.0).item(Bool.self), "video differs when resuming at \(k)")
            #expect(arrayEqual(resumed.1, full.1).item(Bool.self), "audio differs when resuming at \(k)")
        }
        let plain = try baseRun(steps: steps)
        #expect(arrayEqual(plain.0, full.0).item(Bool.self))
    }

    @Test func noiseSkipMatchesDraws() {
        var a = NoiseStream(seed: 3)
        var b = NoiseStream(seed: 3)
        _ = a.normal([2]); _ = a.normal([3, 3])
        b.skip(draws: 2)
        #expect(arrayEqual(a.normal([4]), b.normal([4])).item(Bool.self))
        #expect(fewstepNoiseDraws(FewStepSamplerConfig(steps: 4), steps: 4) == 6)
        #expect(fewstepNoiseDraws(FewStepSamplerConfig(steps: 4), steps: 2) == 4)
        // The base grid ends at sigma 0: the last step draws nothing.
        #expect(baseNoiseDraws(AVSamplerConfig(steps: 3), steps: 3) == 4)
    }

    struct Stop: Error {}

    @Test func throwingHookStopsSampling() throws {
        var seen: [Int] = []
        #expect(throws: Stop.self) {
            _ = try fewstepRun(steps: 4) { step, _, _, _, _ in
                seen.append(step)
                if step == 2 { throw Stop() }
            }
        }
        #expect(seen == [1, 2])
    }
}
