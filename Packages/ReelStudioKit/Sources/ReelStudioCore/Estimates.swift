// SPDX-License-Identifier: Apache-2.0
// Estimates calibrated to this Mac (the Phase 3 estimator is M4 Pro based), and the time left of a running job.

import Foundation
import SanaPipeline

/// Per-stage factors measured ÷ estimated, from this Mac's recent clips.
public struct StageCalibration: Codable, Sendable, Equatable {
    public var factors: [String: Double]

    public init(factors: [String: Double] = [:]) { self.factors = factors }

    public func factor(_ s: Stage) -> Double { factors[s.rawValue] ?? 1 }

    /// Median of the last `window` ratios per stage, clamped to 0.25–4. `history` is oldest first.
    public static func fit(history: [(estimate: Estimate, records: [StageRecord])], window: Int = 5) -> StageCalibration {
        var ratios: [String: [Double]] = [:]
        for (estimate, records) in history {
            for record in records {
                guard let stage = Stage(rawValue: record.name), let est = estimate.stage(stage), est.seconds > 0 else { continue }
                ratios[record.name, default: []].append(record.seconds / est.seconds)
            }
        }
        var factors: [String: Double] = [:]
        for (name, values) in ratios {
            let recent = Array(values.suffix(window)).sorted()
            let mid = recent.count / 2
            let median = recent.count % 2 == 1 ? recent[mid] : (recent[mid - 1] + recent[mid]) / 2
            factors[name] = min(4, max(0.25, median))
        }
        return StageCalibration(factors: factors)
    }

    public func seconds(_ e: Estimate) -> [Stage: Double] {
        Dictionary(uniqueKeysWithValues: e.stages.map { ($0.stage, $0.seconds * factor($0.stage)) })
    }

    public func totalSeconds(_ e: Estimate) -> Double { seconds(e).values.reduce(0, +) }
}

/// Time left of a running generation, from its events.
public struct ETAModel: Sendable, Equatable {
    public private(set) var planned: [Stage: Double] = [:]
    public private(set) var order: [Stage] = []
    public private(set) var finished: [Stage: Double] = [:]
    public private(set) var current: Stage?
    public private(set) var currentStart: Date?
    public private(set) var started: Date?
    /// (step done, time) of denoising progress events.
    public private(set) var steps: [(Int, Date)] = []
    public private(set) var totalSteps = 0
    public private(set) var stageProgress: (done: Int, total: Int)?
    let calibration: StageCalibration

    public init(calibration: StageCalibration = .init()) { self.calibration = calibration }

    public static func == (a: ETAModel, b: ETAModel) -> Bool {
        a.planned == b.planned && a.finished == b.finished && a.current == b.current && a.steps.map(\.0) == b.steps.map(\.0)
    }

    public mutating func handle(_ event: GenerationEvent, at now: Date = Date()) {
        if started == nil { started = now }
        switch event {
        case .estimate(let e):
            planned = calibration.seconds(e)
            order = e.stages.map(\.stage)
        case .stageStarted(let s):
            current = s
            currentStart = now
            stageProgress = nil
        case .progress(let s, let done, let total):
            stageProgress = (done, total)
            if s == .transformer {
                totalSteps = total
                steps.append((done, now))
            }
        case .stageFinished(let s, let record):
            finished[s] = record.seconds
            if current == s { current = nil }
        case .resumed:
            // Stages before denoising are mostly skipped on resume.
            for s in [Stage.rewrite, .textEncoder] { planned[s] = min(planned[s] ?? 0, 5) }
        default:
            break
        }
    }

    /// Seconds per denoising step, measured from the second progress event on (the first includes loading).
    public var secondsPerStep: Double? {
        guard steps.count >= 2, let first = steps.first, let last = steps.last, last.0 > first.0 else { return nil }
        return last.1.timeIntervalSince(first.1) / Double(last.0 - first.0)
    }

    public func remaining(at now: Date = Date()) -> Double {
        var left = 0.0
        var reachedCurrent = current == nil
        for s in order {
            if finished[s] != nil { continue }
            let plan = planned[s] ?? 0
            if s == current {
                reachedCurrent = true
                let elapsed = currentStart.map { now.timeIntervalSince($0) } ?? 0
                if s == .transformer, let spp = secondsPerStep, let last = steps.last {
                    left += Double(totalSteps - last.0) * spp - min(spp, now.timeIntervalSince(last.1))
                } else {
                    left += max(plan - elapsed, plan * 0.05)
                }
            } else if reachedCurrent || current == nil {
                left += plan
            }
        }
        return max(0, left)
    }

    public func fraction(at now: Date = Date()) -> Double {
        let elapsed = started.map { now.timeIntervalSince($0) } ?? 0
        let left = remaining(at: now)
        return elapsed + left > 0 ? min(1, elapsed / (elapsed + left)) : 0
    }
}
