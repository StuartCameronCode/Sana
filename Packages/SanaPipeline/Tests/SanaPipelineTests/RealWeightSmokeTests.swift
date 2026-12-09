import Foundation
import MLX
import SanaPipeline
import Testing

/// Real weights vs the Python MLX port's goldens (Tools/python/make_goldens.py). Run with scripts/test-real.sh.
///
/// Thresholds are set from the measured noise floor of the bf16 model, not from rounding of a single op: the Swift
/// build compiles its own Metal kernels, so some results differ by 1 ulp from the Python wheel's (same MLX core
/// 0.32.5), and the 40-layer bf16 video tower amplifies any rounding flip. Python against itself with a 1e-6
/// relative input perturbation gives: one pass video cosine 0.99943 (rel RMS 3.4%), audio 0.99999 (0.5%); four
/// few-step steps video cosine 0.990-0.992 (rel RMS 13-14%), audio 0.99994-0.99996 (~1%). Swift vs Python sits
/// inside that band (Docs/phase3.md).
enum Real {
    static let enabled = ProcessInfo.processInfo.environment["VIDEO25_REAL_WEIGHTS"] == "1"
    static let store = ModelStore()
    static var goldens: URL {
        ProcessInfo.processInfo.environment["VIDEO25_GOLDENS"].map { expandPath($0) }
            ?? store.root.appendingPathComponent("goldens/swift-smoke-v1")
    }
    static func load(_ name: String) throws -> [String: MLXArray] {
        try SafetensorsIO.load(goldens.appendingPathComponent(name + ".safetensors"))
    }
    static func prompts() throws -> [String] {
        let (_, meta) = try SafetensorsIO.loadWithMetadata(goldens.appendingPathComponent("text.safetensors"))
        return try JSONDecoder().decode([String].self, from: Data(meta["prompts"]!.utf8))
    }
}

func cosine(_ a: MLXArray, _ b: MLXArray) -> Float {
    let x = a.asType(.float32).reshaped(-1), y = b.asType(.float32).reshaped(-1)
    return ((x * y).sum() / (sqrt((x * x).sum()) * sqrt((y * y).sum()) + 1e-12)).item(Float.self)
}

func relRMS(_ a: MLXArray, _ ref: MLXArray) -> Float {
    let d = a.asType(.float32) - ref.asType(.float32)
    return (sqrt((d * d).mean()) / (sqrt((ref.asType(.float32) * ref.asType(.float32)).mean()) + 1e-12)).item(Float.self)
}

func snrDB(_ a: MLXArray, ref: MLXArray) -> Float {
    let d = a.asType(.float32) - ref.asType(.float32)
    return 10 * log10((ref.asType(.float32) * ref.asType(.float32)).sum() / ((d * d).sum() + 1e-20)).item(Float.self)
}

/// PSNR of [-1, 1] frames on the 0...1 scale.
func psnrDB(_ a: MLXArray, ref: MLXArray) -> Float {
    let d = (clip(a.asType(.float32), min: -1, max: 1) - clip(ref.asType(.float32), min: -1, max: 1)) / 2
    return (10 * log10(1 / ((d * d).mean() + 1e-20))).item(Float.self)
}

@Suite(.serialized, .enabled(if: Real.enabled)) struct RealWeightSmokeTests {
    @Test func textTokensAndFeatures() async throws {
        let golden = try Real.load("text")
        let folder = try #require(Real.store.textEncoderFolder)
        let extractor = try TextFeatureExtractor(
            model: try Qwen3TextModel.load(folder: folder), tokenizer: try await HFTextTokenizer.load(folder: folder))
        for (i, prompt) in try Real.prompts().enumerated() {
            #expect(try extractor.tokenIds(prompt) == golden["ids.\(i)"]!.asArray(Int32.self).map(Int.init), "prompt \(i)")
            let (f, m) = try extractor(prompt)
            #expect(m.asArray(Bool.self) == golden["mask.\(i)"]!.asType(.bool).asArray(Bool.self))
            let n = m.asType(.int32).sum().item(Int.self)
            guard n > 0 else { continue }
            let width = f.dim(-1) / 6
            for tap in 0 ..< 6 {
                let ours = f[0..., 0 ..< n, (tap * width) ..< ((tap + 1) * width)]
                let ref = golden["features.\(i)"]![0..., 0 ..< n, (tap * width) ..< ((tap + 1) * width)]
                let c = cosine(ours, ref), r = relRMS(ours, ref)
                print("text prompt \(i) tap \(tap): cosine \(c), rel RMS \(r)")
                // Deep taps drift in bf16 (36 layers): worst seen cosine 0.99964, rel RMS 2.7% (tap 36, the "" prompt).
                #expect(c >= 0.999 && r <= 5e-2, "prompt \(i) tap \(tap): cosine \(c), rel RMS \(r)")
            }
        }
    }

    @Test func noiseIsBitIdentical() throws {
        let golden = try Real.load("dit")
        let (v, a) = initialNoise(videoShape: [1, 128, 4, 12, 21], audioShape: [1, 40, 64], seed: 42)
        let g = golden["noise.video"]!
        print("noise: max diff video \(abs(v - g).max().item(Float.self)) audio \(abs(a - golden["noise.audio"]!).max().item(Float.self)); ours \(v.reshaped(-1)[0 ..< 3].asArray(Float.self)) golden \(g.reshaped(-1)[0 ..< 3].asArray(Float.self)) dtype \(g.dtype) shape \(g.shape)")
        // At most 1 ulp (the erfinv kernel of the Swift metallib vs the Python wheel's).
        #expect(abs(v - golden["noise.video"]!).max().item(Float.self) <= 1e-7)
        #expect(abs(a - golden["noise.audio"]!).max().item(Float.self) <= 1e-7)
    }

    @Test func singleForwardMatchesPython() throws {
        let golden = try Real.load("dit"), text = try Real.load("text"), ref = try Real.load("fwd0")
        let model = try DiTWeights.loadMLX(Real.store.ditDirectory(.fewstep, bits: 8))
        let (vs, asg) = try fewstepSigmas(tokens: 4 * 12 * 21, FewStepSamplerConfig(steps: 4))
        let zero = MLXArray.zeros([1])
        let (v, a) = try model(
            video: golden["noise.video"]!, audio: golden["noise.audio"]!, videoSigma: MLXArray([vs[0]]),
            audioSigma: MLXArray([asg[0]]), text: text["features.0"]!, textMask: text["mask.0"]!.asType(.bool),
            fps: MLXArray([Float(24)]), targetVideoSigma: zero, targetAudioSigma: zero, evalEachLayer: true)
        eval(v, a)
        let cv = cosine(v, ref["video"]!), ca = cosine(a, ref["audio"]!)
        let rv = relRMS(v, ref["video"]!), ra = relRMS(a, ref["audio"]!)
        print(String(format: "DiT one pass: video cosine %.6f rel RMS %.2e; audio cosine %.6f rel RMS %.2e", cv, rv, ca, ra))
        #expect(cv >= 0.999 && rv <= 6e-2)
        #expect(ca >= 0.9999 && ra <= 1e-2)
    }

    @Test func fewstepFinalLatentsMatchPython() throws {
        let golden = try Real.load("dit"), text = try Real.load("text")
        let model = try DiTWeights.loadMLX(Real.store.ditDirectory(.fewstep, bits: 8))
        let t0 = Date()
        let (v, a) = try sampleAVFewStep(
            model: model, video: golden["noise.video"]!, audio: golden["noise.audio"]!, text: text["features.0"]!,
            textMask: text["mask.0"]!.asType(.bool), fps: 24, cfg: FewStepSamplerConfig(steps: 4), seed: 42,
            options: .init(evalEachLayer: true))
        eval(v, a)
        let cv = cosine(v, golden["final.video"]!), ca = cosine(a, golden["final.audio"]!)
        let rv = relRMS(v, golden["final.video"]!), ra = relRMS(a, golden["final.audio"]!)
        print(String(format: "DiT 4 steps in %.1f s: video cosine %.6f rel RMS %.2e; audio cosine %.6f rel RMS %.2e",
                     Date().timeIntervalSince(t0), cv, rv, ca, ra))
        #expect(cv >= 0.985 && rv <= 0.2)
        #expect(ca >= 0.9999 && ra <= 2e-2)
    }

    @Test func audioVAEOnGoldenLatents() throws {
        let golden = try Real.load("dit"), ref = try Real.load("audio")["waveform"]!
        let decoder = try AudioDecoder.fromPretrained(Real.store.audioVAEDirectory)
        let w = try decoder.decode(golden["final.audio"]!, numSamples: 32000)
        let snr = snrDB(w, ref: ref)
        print("audio VAE SNR \(snr) dB")
        #expect(w.shape == ref.shape)
        #expect(snr >= 60)
    }

    @Test func videoVAEOnGoldenLatents() throws {
        let golden = try Real.load("dit"), ref = try Real.load("video")["frames"]!
        let decoder = try VideoDecoder.fromPretrained(Real.store.videoVAEDirectory)
        let (frames, _) = try decoder.decodeChunked(golden["final.video"]!)
        let p = psnrDB(frames, ref: ref)
        print("video VAE PSNR \(p) dB vs Python")
        #expect(frames.shape == ref.shape)
        #expect(p >= 45)
        // Spatial tiles (Swift-only) on real latents vs untiled. Default tiles (16/4) split the 21-wide latents;
        // 8/2 also splits the height (reported only: small tiles cut the decoder's receptive field).
        let (tiled, _) = try decoder.decodeChunked(golden["final.video"]!, tiling: SpatialTiling())
        let pt = psnrDB(tiled, ref: frames)
        let (small, _) = try decoder.decodeChunked(golden["final.video"]!, tiling: SpatialTiling(tile: 8, overlap: 2))
        print("spatial tiles (16/4) PSNR \(pt) dB vs untiled; (8/2) \(psnrDB(small, ref: frames)) dB")
        #expect(pt >= 40)
    }
}
