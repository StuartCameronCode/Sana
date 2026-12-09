import Foundation
import SanaPipeline
import Testing

@Suite struct MemoryGuardTests {
    let gb: UInt64 = 1 << 30

    func request(_ seconds: Int, width: Int = 1344, height: Int = 768, bits: Int = 8, variant: ModelVariant = .fewstep) -> GenerationRequest {
        var r = GenerationRequest(prompts: ["x"], outputDirectory: URL(fileURLWithPath: "/tmp"))
        r.duration = seconds
        r.width = width
        r.height = height
        r.bits = bits
        r.variant = variant
        return r
    }

    @Test func tierDetection() {
        #expect(TierPreset.detect(memoryGB: 24) == .gb32)
        #expect(TierPreset.detect(memoryGB: 32) == .gb32)
        #expect(TierPreset.detect(memoryGB: 36) == .gb48)
        #expect(TierPreset.detect(memoryGB: 48) == .gb48)
        #expect(TierPreset.detect(memoryGB: 64) == .gb64)
        #expect(TierPreset.detect(memoryGB: 128) == .gb96)
    }

    @Test func m4Pro48FitsFiveSecondsAt8Bit() throws {
        let g = MemoryGuard(hardware: HardwareInfo(chip: "M4 Pro", memoryBytes: 48 * gb, gpuBudgetBytes: 38_654_705_664))
        let r = request(5)
        let e = Estimator.estimate(r)
        #expect(e.passes == 8)
        // Phase 2 measured: transformer peak 23.98 GB, VAE 6.7 GB.
        #expect(abs(e.stage(.transformer)!.peakGB - 24.0) < 1.0)
        #expect(abs(e.stage(.videoVAE)!.peakGB - 6.7) < 0.5)
        #expect(try g.check(r, estimate: e).isEmpty)
    }

    @Test func tooLongThrowsWithAdviceUnlessForced() throws {
        let g = MemoryGuard(hardware: HardwareInfo(chip: "M4 Pro", memoryBytes: 48 * gb))
        var r = request(15)
        #expect(throws: SanaError.self) { try g.check(r, estimate: Estimator.estimate(r)) }
        do { _ = try g.check(r, estimate: Estimator.estimate(r)) } catch let e as SanaError { #expect(e.message.contains("--force")) }
        r.force = true
        #expect(try g.check(r, estimate: Estimator.estimate(r)).first?.contains("--force") == true)
        #expect(try g.check(request(15, width: 960, height: 544), estimate: Estimator.estimate(request(15, width: 960, height: 544))).isEmpty)
    }

    @Test func tier32IsExperimental4BitWithTiles() throws {
        let g = MemoryGuard(hardware: HardwareInfo(chip: "M2", memoryBytes: 32 * gb))
        #expect(g.tier.id == .gb32 && g.tier.defaultBits == 4)
        var r = request(5, bits: 4)
        r = g.applyingTierDefaults(r)
        #expect(r.vae.tiling != nil && r.vae.chunking.chunk == 2)
        #expect(g.limitGB(r) == 21)
        let warnings = try g.check(r, estimate: Estimator.estimate(r))
        #expect(warnings.contains { $0.contains("experimental") })
        #expect(throws: SanaError.self) { try g.check(request(5, bits: 8), estimate: Estimator.estimate(request(5, bits: 8))) }
        let base = request(5, bits: 4, variant: .base)
        #expect(throws: SanaError.self) { try g.check(base, estimate: Estimator.estimate(base)) }
    }

    @Test func explicitVAEOptionsAreKept() {
        let g = MemoryGuard(hardware: HardwareInfo(chip: "M2", memoryBytes: 32 * gb))
        var r = request(5)
        r.vae = VAEOptions(chunking: .init(chunk: 3, context: 1, blend: 4))
        #expect(g.applyingTierDefaults(r).vae == r.vae)
    }

    @Test func requestValidationAndShapes() throws {
        let r = request(5)
        #expect(r.latentShape == [1, 128, 16, 24, 42] as [Int])
        #expect(r.audioShape == [1, 200, 64] as [Int])
        #expect(r.tokens == 16128)
        #expect(r.numSteps == 8)
        var bad = r
        bad.width = 1000
        #expect(throws: SanaError.self) { try bad.validate() }
        bad = r
        bad.bits = 6
        #expect(throws: SanaError.self) { try bad.validate() }
        bad = r
        bad.fps = 0
        #expect(throws: SanaError.self) { try bad.validate() }
        bad = r
        bad.height = 0
        #expect(throws: SanaError.self) { try bad.validate() }
    }

    @Test func requestAndEventsAreCodable() throws {
        var r = request(5)
        r.vae.tiling = SpatialTiling()
        let data = try JSONEncoder().encode(r)
        #expect(try JSONDecoder().decode(GenerationRequest.self, from: data) == r)
        let events: [GenerationEvent] = [.stageStarted(.transformer), .progress(.videoVAE, done: 1, total: 4), .warning("w")]
        #expect(try JSONDecoder().decode([GenerationEvent].self, from: JSONEncoder().encode(events)) == events)
    }
}
