// SPDX-License-Identifier: Apache-2.0
// video25-cli: SANA-Video 2.5 text -> video + audio on Apple silicon (MLX Swift). Internal experiment.

import ArgumentParser
import Foundation
import MLX
import SanaPipeline

@main
struct Video25CLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "video25-cli", abstract: "SANA-Video 2.5 text to video with audio, on MLX Swift.",
        version: SanaPipeline.version,
        subcommands: [Generate.self, Rewrite.self, Models.self, Info.self, EstimateCommand.self, Bench.self])
}

func eprint(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

struct ModelOptions: ParsableArguments {
    @Option(name: .customLong("models-dir"), help: "Converted-model root.") var modelsDir = "~/Models/sana-video25-mlx"
    var store: ModelStore { ModelStore(root: expandPath(modelsDir)) }
}

struct RequestOptions: ParsableArguments {
    @Option(help: "Prompt (repeatable).") var prompt: [String] = []
    @Option(name: .customLong("txt-file"), help: "File with one prompt per line.") var txtFile: String?
    @Option(name: .customLong("prompt-mode")) var promptMode: PromptMode = .rewrite
    @Option(help: "Rewriter: small, large, a repo id or a folder.") var rewriter = "small"
    @Flag(help: "Few-step (default) or base model.") var variant: ModelVariant = .fewstep
    @Option var steps: Int?
    @Option var duration = 5
    @Option var fps = 24
    @Option var height = 768
    @Option var width = 1344
    @Option var seed: UInt64 = 42
    @Option(help: "16, 8 or 4 (default: the tier's).") var bits: Int?
    @Option(name: .customLong("work-dir"), help: "Output folder.") var workDir = "output/video25"
    @Option(name: .customLong("vae-chunk")) var vaeChunk: Int?
    @Option(name: .customLong("vae-context")) var vaeContext: Int?
    @Option(name: .customLong("vae-blend")) var vaeBlend: Int?
    @Option(name: .customLong("vae-tile"), help: "Spatial tile size in latents (0 = off).") var vaeTile: Int?
    @Option var sdpa = "chunked"
    @Option(name: .customLong("memory-limit-gb")) var memoryLimitGB: Double?
    @Option(help: "Tier preset: 32, 48, 64 or 96 (default: detected).") var tier: Int?
    @Flag(name: .customLong("save-latents")) var saveLatents = false
    @Flag(name: [.customLong("no-audio"), .customLong("h3-free")], help: "Base model only; video-only MP4.") var noAudio = false
    @Flag(name: .customLong("no-text-cache")) var noTextCache = false
    @Option var codec: VideoCodec = .hevc
    @Flag(help: "Run even if the memory guard refuses.") var force = false

    func request(hardware: HardwareInfo, requirePrompt: Bool = true) throws -> GenerationRequest {
        var prompts = prompt
        if let txtFile {
            prompts += try String(contentsOf: expandPath(txtFile), encoding: .utf8).split(separator: "\n")
                .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }
        var r = GenerationRequest(prompts: prompts, outputDirectory: expandPath(workDir))
        r.promptMode = promptMode
        r.rewriter = rewriter
        r.variant = variant
        r.steps = steps
        r.duration = duration
        r.fps = fps
        r.height = height
        r.width = width
        r.seed = seed
        if let tier {
            guard let id = TierPreset.ID(rawValue: tier) else { throw ValidationError("--tier must be 32, 48, 64 or 96.") }
            r.tier = id
        }
        let preset = TierPreset.preset(r.tier ?? TierPreset.detect(memoryGB: hardware.memoryGB))
        r.bits = bits ?? preset.defaultBits
        if vaeChunk != nil || vaeContext != nil || vaeBlend != nil || vaeTile != nil {
            var v = preset.vae
            v.chunking = TemporalChunking(
                chunk: vaeChunk ?? v.chunking.chunk, context: vaeContext ?? v.chunking.context, blend: vaeBlend ?? v.chunking.blend)
            if let t = vaeTile { v.tiling = t > 0 ? SpatialTiling(tile: t, overlap: max(1, t / 4)) : nil }
            r.vae = v
        }
        r.sdpa = try SDPAMode(name: sdpa)
        r.memoryLimitGB = memoryLimitGB
        r.saveLatents = saveLatents
        r.noAudio = noAudio
        r.textCache = !noTextCache
        r.codec = codec
        r.force = force
        if !requirePrompt && r.prompts.isEmpty { r.prompts = [""] }
        try r.validate()
        return r
    }
}

extension PromptMode: ExpressibleByArgument {}
extension VideoCodec: ExpressibleByArgument {}
extension ModelVariant: EnumerableFlag {
    public static func name(for value: ModelVariant) -> NameSpecification { .customLong(value.rawValue) }
}
extension ModelComponent: ExpressibleByArgument {}
extension LicenceID: ExpressibleByArgument {}

func printEstimate(_ e: Estimate, limitGB: Double) {
    print(String(format: "Estimate (%d tokens, %d transformer passes, memory limit %.1f GB):", e.tokens, e.passes, limitGB))
    for s in e.stages {
        print("  " + s.stage.rawValue.padding(toLength: 13, withPad: " ", startingAt: 0) + String(format: " %7.0f s   peak %5.1f GB", s.seconds, s.peakGB))
    }
    print(String(format: "  total         %7.0f s   peak %5.1f GB", e.totalSeconds, e.peakGB))
    print("  " + e.note)
}

/// Cancels `task` on Ctrl-C (a second Ctrl-C exits at once).
func cancelOnInterrupt(_ task: Task<Void, Error>) -> DispatchSourceSignal {
    signal(SIGINT, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    var count = 0
    source.setEventHandler {
        count += 1
        if count > 1 { exit(130) }
        eprint("\nCancelling (Ctrl-C again to quit at once)...")
        task.cancel()
    }
    source.resume()
    return source
}

struct Generate: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Generate clips (MP4 + prompt .txt + JSON sidecar).")
    @OptionGroup var options: RequestOptions
    @OptionGroup var models: ModelOptions
    @Flag(name: .customLong("accept-licences"), help: "Record acceptance of the MiniMax H3 and LTX-2 licences.") var acceptLicences = false

    func run() async throws {
        let hardware = HardwareInfo.current
        let request = try options.request(hardware: hardware)
        let store = models.store
        if acceptLicences {
            for l in LicenceID.allCases where l.needsAcceptance && !store.isAccepted(l) {
                try store.accept(l)
                print("Recorded acceptance of the \(l.title) (\(l.url)).")
            }
        }
        let generator = Generator(components: .store(store), hardware: hardware)
        let guard_ = MemoryGuard(hardware: hardware, tier: request.tier)
        let start = Date()
        let task = Task<Void, Error> {
            var lastStage = ""
            for try await event in generator.generate(request) {
                switch event {
                case .estimate(let e):
                    printEstimate(e, limitGB: guard_.limitGB(guard_.applyingTierDefaults(request)))
                case .warning(let w): eprint("Warning: \(w)")
                case .stageStarted(let s):
                    lastStage = s.rawValue
                    print("[\(s.rawValue)] ...")
                case .progress(let s, let done, let total):
                    let unit = s == .transformer ? "step" : s == .videoVAE ? "chunk" : "item"
                    print(String(format: "  %@ %@ %d/%d  (%.0f s, peak %.1f GB)", lastStage, unit, done, total,
                                 Date().timeIntervalSince(start), Double(Memory.peakMemory) / 1e9))
                case .stageFinished(let s, let r):
                    print(String(format: "[%@] %.1f s, peak %.2f GB", s.rawValue, r.seconds, r.peakGB))
                case .clipSaved(let c): print("Saved \(c.video.path)")
                case .cacheHit(let s): print("[\(s.rawValue)] cached")
                case .preview, .checkpoint, .paused, .resumed, .memory: break
                case .finished(let clips):
                    print(String(format: "Done: %d clip(s) in %.1f s.", clips.count, Date().timeIntervalSince(start)))
                }
                fflush(stdout)
            }
        }
        let source = cancelOnInterrupt(task)
        defer { source.cancel() }
        do {
            try await task.value
        } catch is CancellationError {
            eprint("Cancelled; no partial MP4 was kept.")
            throw ExitCode(130)
        } catch let e as SanaError {
            eprint("Error: \(e.message)")
            throw ExitCode.failure
        }
    }
}

struct Models: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Model store: status, download, convert, verify, licence acceptance.",
        subcommands: [Status.self, Download.self, Convert.self, Verify.self, Accept.self])

    struct Status: ParsableCommand {
        @OptionGroup var models: ModelOptions
        func run() throws {
            let store = models.store
            print("Model root: \(store.root.path)\nHF cache:   \(store.hfCache.path)")
            for s in store.status() {
                let conv = s.converted.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value ? "yes" : "no")" }.joined(separator: " ")
                print(String(format: "  %-12@ source %-9@ licence %-16@ %@  %@", s.component.rawValue as NSString,
                             s.source.rawValue as NSString, s.licence.rawValue as NSString,
                             (s.licenceAccepted ? "accepted" : "NOT accepted") as NSString, conv as NSString))
            }
            print(String(format: "Free disk: %.1f GB", ModelStore.freeDiskGB(at: store.root)))
        }
    }

    struct Download: AsyncParsableCommand {
        @OptionGroup var models: ModelOptions
        @Argument(help: "Components (default: all needed for the few-step model).") var components: [ModelComponent] = []
        @Flag(help: "Recompute sha256 of adopted HF-cache files.") var verify = false
        @Option var revision = "main"
        func run() async throws {
            let store = models.store
            let list = components.isEmpty ? [.ditFewstep, .textEncoder, .audioVAE, .videoVAE, .rewriter] : components
            let task = Task<Void, Error> {
                for c in list {
                    print("\(c.rawValue) (\(c.repo)):")
                    try await store.download(c, revision: revision, verify: verify, progress: { path, done, total in
                        if let total, total > 0, done % (256 << 20) < (1 << 20) {
                            print(String(format: "    %@ %.1f%%", path, Double(done) / Double(total) * 100))
                        }
                    })
                }
            }
            let source = cancelOnInterrupt(task)
            defer { source.cancel() }
            do { try await task.value } catch let e as SanaError { eprint("Error: \(e.message)"); throw ExitCode.failure }
        }
    }

    struct Convert: ParsableCommand {
        @OptionGroup var models: ModelOptions
        @Argument var components: [ModelComponent] = [.ditFewstep, .audioVAE, .videoVAE]
        @Option(parsing: .upToNextOption, help: "DiT bits (8 and/or 4).") var bits: [Int] = [8]
        func run() throws {
            let store = models.store
            do {
                for c in components {
                    for b in (c == .ditFewstep || c == .ditBase ? bits : [8]) { try store.convert(c, bits: b) }
                }
            } catch let e as SanaError { eprint("Error: \(e.message)"); throw ExitCode.failure }
        }
    }

    struct Verify: ParsableCommand {
        @OptionGroup var models: ModelOptions
        @Flag(name: .customLong("write-manifest"), help: "Create manifest.json where missing (trusts the files).") var writeManifest = false
        func run() throws {
            let store = models.store
            var failed = false
            let dirs: [(URL, ModelComponent)] = [
                (store.ditDirectory(.fewstep, bits: 8), .ditFewstep), (store.ditDirectory(.fewstep, bits: 4), .ditFewstep),
                (store.ditDirectory(.base, bits: 8), .ditBase), (store.ditDirectory(.base, bits: 4), .ditBase),
                (store.audioVAEDirectory, .audioVAE), (store.videoVAEDirectory, .videoVAE),
            ]
            for (dir, c) in dirs where FileManager.default.fileExists(atPath: dir.path) {
                do {
                    let bad = try store.verify(directory: dir, component: c, writeManifestIfMissing: writeManifest)
                    print("\(dir.lastPathComponent): \(bad.isEmpty ? "OK" : "MISMATCH " + bad.joined(separator: ", "))")
                    failed = failed || !bad.isEmpty
                } catch let e as SanaError {
                    print("\(dir.lastPathComponent): \(e.message)")
                    failed = true
                }
            }
            if failed { throw ExitCode.failure }
        }
    }

    struct Accept: ParsableCommand {
        @OptionGroup var models: ModelOptions
        @Argument var licences: [LicenceID] = [.minimaxH3, .ltx2Community]
        func run() throws {
            for l in licences where l.needsAcceptance {
                print("\(l.title)\n  \(l.summary)\n  \(l.url)")
                let r = try models.store.accept(l)
                print("  accepted by \(r.user) at \(r.acceptedAt)")
            }
        }
    }
}

struct Info: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Chip, memory, GPU budget and the detected tier.")
    func run() throws {
        let h = HardwareInfo.current
        let t = TierPreset.preset(TierPreset.detect(memoryGB: h.memoryGB))
        print("Chip:        \(h.chip)")
        print(String(format: "Memory:      %.0f GB (GPU budget %.1f GB)", h.memoryGB, h.gpuBudgetGB))
        print("Tier:        \(t.id.rawValue) GB\(t.experimental ? " (experimental)" : "")")
        print("  default bits \(t.defaultBits); up to \(t.maxSecondsFull) s at 1344×768, \(t.maxSecondsDraft) s at 960×544; base model \(t.baseModelAllowed ? "yes" : "no")")
        print("  VAE chunk \(t.vae.chunking.chunk)/\(t.vae.chunking.context)/\(t.vae.chunking.blend), tiles \(t.vae.tiling == nil ? "off" : "on"), limit \(t.memoryLimitGB.map { String(format: "%.0f GB", $0) } ?? "GPU budget")")
    }
}

struct EstimateCommand: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "estimate", abstract: "Time and peak memory per stage.")
    @OptionGroup var options: RequestOptions
    func run() throws {
        let h = HardwareInfo.current
        var r = try options.request(hardware: h, requirePrompt: false)
        let g = MemoryGuard(hardware: h, tier: r.tier)
        r = g.applyingTierDefaults(r)
        let e = Estimator.estimate(r)
        printEstimate(e, limitGB: g.limitGB(r))
        do {
            for w in try g.check(r, estimate: e) { print("Warning: \(w)") }
            print("Fits.")
        } catch let e as SanaError { print(e.message); throw ExitCode.failure }
    }
}

struct Bench: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Time one transformer pass (real weights, random inputs).")
    @OptionGroup var models: ModelOptions
    @Option var bits = 8
    @Option var duration = 5
    @Option var height = 768
    @Option var width = 1344
    @Option var passes = 2
    @Option var sdpa = "chunked"
    func run() throws {
        let store = models.store
        do { try store.requireLicence(.ditFewstep) } catch let e as SanaError { eprint("Error: \(e.message)"); throw ExitCode.failure }
        let dir = store.ditDirectory(.fewstep, bits: bits)
        var t0 = Date()
        let model = try DiTWeights.loadMLX(dir)
        model.setSDPAMode(try SDPAMode(name: sdpa))
        eval(model.parameters())
        print(String(format: "Loaded %@ in %.1f s (%.1f GB active)", dir.lastPathComponent, Date().timeIntervalSince(t0), Double(Memory.activeMemory) / 1e9))
        let frames = duration * 24 / 8 + 1
        let (video, audio) = initialNoise(videoShape: [1, 128, frames, height / 32, width / 32], audioShape: [1, duration * 40, 64], seed: 0)
        let text = MLXRandom.normal([1, 300, model.config.vision.textChannels], key: MLXRandom.key(1)).asType(.bfloat16)
        let mask = MLXArray.ones([1, 300]).asType(.bool)
        let encoded = model.encodeText(text, mask: mask)
        let rope = try model.video.ropeTables((frames, height / 32, width / 32))
        for i in 0 ..< passes {
            Memory.peakMemory = 0
            t0 = Date()
            let (v, a) = try model(
                video: video, audio: audio, videoSigma: MLXArray([Float(0.9)]), audioSigma: MLXArray([Float(0.9)]), text: text,
                textMask: mask, fps: MLXArray([Float(24)]), targetVideoSigma: model.fewstep ? MLXArray([Float(0.5)]) : nil,
                targetAudioSigma: model.fewstep ? MLXArray([Float(0.5)]) : nil, encodedText: encoded, rope: rope, evalEachLayer: true)
            eval(v, a)
            print(String(format: "pass %d: %.1f s, peak %.2f GB", i + 1, Date().timeIntervalSince(t0), Double(Memory.peakMemory) / 1e9))
        }
    }
}

struct Rewrite: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Rewrite a plain prompt into the structured audio-video prompt.")
    @OptionGroup var models: ModelOptions
    @Option var prompt: String
    @Option var rewriter = "small"
    @Option var duration = 5.0
    func run() async throws {
        guard let folder = models.store.rewriterFolder(rewriter) else { throw ValidationError("Rewriter \(rewriter) not found.") }
        let t0 = Date()
        let r = try await PromptRewriter.load(folder: folder)
        let t1 = Date()
        let out = try await r.rewrite(prompt, duration: duration)
        eprint(String(format: "load %.1f s, rewrite %.1f s, peak %.2f GB", t1.timeIntervalSince(t0), Date().timeIntervalSince(t1), Double(Memory.peakMemory) / 1e9))
        print(out)
    }
}
