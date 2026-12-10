// SPDX-License-Identifier: Apache-2.0
// Screen 3 — Generating: stage stepper, latent preview, time left, GPU memory, pause/cancel, and the queue.

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct GeneratingView: View {
    @Environment(AppModel.self) var model

    var body: some View {
        HStack(spacing: 0) {
            Group {
                if let job = model.displayedJob {
                    JobDetail(job: job)
                } else {
                    ContentUnavailableView {
                        Label("Nothing in the queue", systemImage: "film.stack")
                    } description: {
                        Text("Generated clips appear in the library. Compose a new clip to start.")
                    } actions: {
                        Button("New clip") { model.sidebar = .newClip }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            Divider()
            QueueSidebar()
                .frame(width: 300)
        }
        .navigationTitle("Queue")
    }
}

struct JobDetail: View {
    @Environment(AppModel.self) var model
    let job: Job
    @State var confirmCancel = false

    var body: some View {
        let running = model.runner.running?.jobID == job.id ? model.runner.running : nil
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(job.title).font(.title2.weight(.semibold)).lineLimit(2)
                    Text(job.summary).font(.callout).foregroundStyle(.secondary)
                }
                if let running, job.generation != nil {
                    StageStepper(state: running)
                    HStack(alignment: .top, spacing: 16) {
                        LatentPreviewView(preview: running.preview, aspect: aspect)
                            .frame(maxWidth: .infinity)
                        VStack(spacing: 14) {
                            TimeCard(state: running)
                            MemoryCard(state: running)
                        }
                        .frame(width: 270)
                    }
                    controls(running)
                } else if let running {
                    Card("Converting") {
                        Text(running.convertMessage ?? "Starting…")
                        ProgressView(value: running.convertFraction ?? 0)
                        Text("Conversion runs in the generator helper and writes into the model folder.").font(.caption).foregroundStyle(.secondary)
                    }
                    Button("Cancel", role: .destructive) { model.runner.cancel(job.id) }
                } else {
                    stateCard
                }
                if !(running?.warnings.isEmpty ?? true) {
                    ForEach(running!.warnings, id: \.self) { Label($0, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange) }
                }
            }
            .padding(24)
        }
        .confirmationDialog("Cancel “\(job.title)”?", isPresented: $confirmCancel) {
            Button("Cancel job", role: .destructive) { model.runner.cancel(job.id) }
        } message: {
            Text("Partial files are deleted. Pause instead to continue later.")
        }
    }

    var aspect: CGFloat {
        guard let r = job.generation?.request else { return 16 / 9 }
        return CGFloat(r.width) / CGFloat(r.height)
    }

    func controls(_ running: RunningState) -> some View {
        HStack {
            Button {
                model.runner.pause(job.id)
            } label: {
                Label(running.pauseRequested ? "Pausing after step \((running.progress?.done ?? 0) + 1)…" : "Pause after step", systemImage: "pause.fill")
            }
            .disabled(running.pauseRequested || running.currentStage != .transformer)
            .help("Saves the latents after the current denoising step and frees the GPU memory.")
            Button(role: .destructive) { confirmCancel = true } label: { Label("Cancel", systemImage: "xmark") }
            Spacer()
            Text("Generation runs in a helper process; closing the window keeps it going.").font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder var stateCard: some View {
        switch job.state {
        case .queued:
            Card {
                Label("Waiting in the queue", systemImage: "clock")
                Text("Starts when the jobs above it finish.").font(.caption).foregroundStyle(.secondary)
                Button("Remove from queue", role: .destructive) { model.queue.remove(job.id) }
            }
        case .paused(let cp):
            Card {
                Label("Paused after step \(cp.step) of \(cp.total)", systemImage: "pause.circle")
                Text("The latents are saved; the GPU memory is free.").font(.caption).foregroundStyle(.secondary)
                HStack {
                    Button("Resume") { model.resume(job.id) }.buttonStyle(.borderedProminent)
                    Button("Remove", role: .destructive) { model.queue.remove(job.id) }
                }
            }
        case .interrupted(let reason, let cp), .failed(let reason, let cp):
            let checkpoint = cp ?? job.lastCheckpoint
            Card {
                Label(reason, systemImage: "exclamationmark.octagon").foregroundStyle(.red)
                if job.interruptions >= 2 { Text("Stopped \(job.interruptions) times — consider a shorter clip or Draft size.").font(.caption).foregroundStyle(.secondary) }
                HStack {
                    Button(checkpoint.map { $0.phase == .denoised ? "Resume (decode only)" : "Resume from step \($0.step)" } ?? "Try again") { model.resume(job.id) }
                        .buttonStyle(.borderedProminent)
                    if job.lastStage == .videoVAE || job.lastStage == .audioVAE || checkpoint?.phase == .denoised {
                        Button("Retry with lower memory") { model.retryLowerMemory(job.id) }
                    }
                    Button("Remove", role: .destructive) { model.queue.remove(job.id) }
                }
            }
        case .running:
            ProgressView("Starting the generator helper…")
        case .cancelled:
            Card { Label("Cancelled", systemImage: "xmark.circle") }
        case .done(let video):
            Card {
                Label("Done", systemImage: "checkmark.circle").foregroundStyle(.green)
                if let video, let clip = model.library.clip(video: video) {
                    Button("Open clip") { model.openClip = clip.id }.buttonStyle(.borderedProminent)
                }
            }
        }
    }
}

struct StageStepper: View {
    let state: RunningState

    var body: some View {
        HStack(spacing: 0) {
            ForEach(Array(steps.enumerated()), id: \.offset) { i, step in
                HStack(spacing: 8) {
                    ZStack {
                        Circle().fill(step.tint.opacity(step.active ? 1 : 0.18)).frame(width: 26, height: 26)
                        Image(systemName: step.icon).font(.caption.bold()).foregroundStyle(step.active ? .white : step.tint)
                    }
                    VStack(alignment: .leading, spacing: 1) {
                        Text(step.title).font(.callout.weight(step.active ? .semibold : .regular))
                        Text(step.detail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                }
                if i < steps.count - 1 {
                    Rectangle().fill(.secondary.opacity(0.3)).frame(height: 1).frame(minWidth: 8, maxWidth: 30).padding(.horizontal, 6)
                }
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
    }

    struct Step {
        var title: String
        var detail: String
        var icon: String
        var tint: Color
        var active: Bool
    }

    var steps: [Step] {
        var out: [Step] = []
        for stage in state.stages {
            let title = QueueRunner.stageTitle(stage)
            switch state.stageStatus[stage] ?? .waiting {
            case .waiting:
                out.append(Step(title: title, detail: "waiting", icon: "circle", tint: .secondary, active: false))
            case .skipped(let why):
                out.append(Step(title: title, detail: why, icon: "arrow.right", tint: .secondary, active: false))
            case .done(let seconds):
                let detail = state.cached.contains(stage) ? "cached · \(Int(seconds.rounded())) s" : "done · \(Int(seconds.rounded())) s"
                out.append(Step(title: title, detail: detail, icon: "checkmark", tint: .green, active: false))
            case .running:
                var detail = "running"
                if let p = state.progress {
                    detail = stage == .transformer ? "step \(p.done) of \(p.total)" : stage == .videoVAE ? "chunk \(p.done) of \(p.total)" : "\(p.done) of \(p.total)"
                }
                out.append(Step(title: title, detail: detail, icon: "ellipsis", tint: .accentColor, active: true))
            }
        }
        let saved = state.savedClip != nil
        out.append(Step(title: "Save MP4", detail: saved ? "done" : "waiting", icon: saved ? "checkmark" : "circle", tint: saved ? .green : .secondary, active: false))
        return out
    }
}

struct LatentPreviewView: View {
    let preview: LatentPreview?
    let aspect: CGFloat
    @State var frame = 0
    @State var playing = true

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ZStack {
                RoundedRectangle(cornerRadius: 12).fill(.black.opacity(0.85))
                if let preview, let image = preview.cgImage(frame: min(frame, preview.frames - 1)) {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .interpolation(.high)
                        .aspectRatio(contentMode: .fit)
                        .blur(radius: 1.5)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                } else {
                    VStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text("The preview appears after the first denoising step.").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .aspectRatio(aspect, contentMode: .fit)
            if let preview {
                HStack {
                    Button { playing.toggle() } label: { Image(systemName: playing ? "pause.fill" : "play.fill") }.buttonStyle(.borderless)
                    Slider(value: Binding(get: { Double(frame) }, set: { frame = Int($0); playing = false }), in: 0 ... Double(max(1, preview.frames - 1)), step: 1)
                    Text("frame \(frame + 1) of \(preview.frames)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                Text("Latent preview · step \(preview.step) of \(preview.total) — a blurry preview straight from the latents (\(preview.method == "fitted" ? "fitted colours" : "principal components")); the decoder makes the real frames at the end.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .task(id: preview?.frames) {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(1000 / 6))
                if playing, let n = preview?.frames, n > 0 { frame = (frame + 1) % n }
            }
        }
    }
}

extension LatentPreview {
    /// One latent frame as an RGB image (rgb is T×H×W×3 bytes).
    func cgImage(frame: Int) -> CGImage? {
        let size = width * height * 3
        guard frame >= 0, frame < frames, rgb.count >= (frame + 1) * size else { return nil }
        let slice = rgb.subdata(in: frame * size ..< (frame + 1) * size)
        guard let provider = CGDataProvider(data: slice as CFData) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

struct TimeCard: View {
    let state: RunningState

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { ctx in
            Card("Time left") {
                Text(CapabilityGate.duration(state.eta.remaining(at: ctx.date))).font(.system(size: 30, weight: .semibold).monospacedDigit())
                ProgressView(value: state.eta.fraction(at: ctx.date))
                Group {
                    if let spp = state.eta.secondsPerStep {
                        Text(String(format: "%.0f s per step · started %@", spp, state.startedAt.formatted(date: .omitted, time: .shortened)))
                    } else {
                        Text("Started \(state.startedAt.formatted(date: .omitted, time: .shortened)) · the rate is measured from step 2")
                    }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct MemoryCard: View {
    @Environment(AppModel.self) var model
    let state: RunningState

    var body: some View {
        Card("GPU memory") {
            if let m = state.memory {
                Text(String(format: "%.1f GB of %.0f GB limit", m.activeGB, m.limitGB)).font(.title3.monospacedDigit())
                ProgressView(value: min(1, m.activeGB / max(1, m.limitGB))).tint(m.activeGB / max(1, m.limitGB) > 0.9 ? .orange : .accentColor)
                Text(String(format: "peak %.1f GB · cache %.1f GB", m.peakGB, m.cacheGB)).font(.caption).foregroundStyle(.secondary)
            } else {
                Text("—").font(.title3)
            }
            let level = model.memoryPressure.level
            Label("Memory pressure: \(level.rawValue)", systemImage: level == .normal ? "checkmark.circle" : "exclamationmark.triangle")
                .font(.caption).foregroundStyle(level == .normal ? Color.secondary : level == .warning ? .orange : .red)
        }
    }
}

struct QueueSidebar: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Queue").font(.headline)
                Spacer()
                if model.queue.jobs.contains(where: { $0.state.isFinished }) {
                    Button("Clear finished") { model.queue.clearFinished() }.buttonStyle(.link).font(.caption)
                }
            }
            .padding(12)
            List(selection: $model.selectedJob) {
                ForEach(model.queue.jobs.filter { !$0.state.isFinished }) { job in
                    QueueRow(job: job).tag(job.id)
                }
                .onMove { from, to in
                    let active = model.queue.jobs.filter { !$0.state.isFinished }
                    guard let i = from.first else { return }
                    model.queue.move(active[i].id, before: to < active.count ? active[to].id : nil)
                }
                .onDelete { offsets in
                    let active = model.queue.jobs.filter { !$0.state.isFinished }
                    for i in offsets { model.queue.remove(active[i].id) }
                }
                let finished = model.queue.jobs.filter { $0.state.isFinished }
                if !finished.isEmpty {
                    Section("Finished") {
                        ForEach(finished.reversed()) { QueueRow(job: $0).tag($0.id) }
                    }
                }
            }
            .listStyle(.sidebar)
            .onDeleteCommand {
                if let id = model.selectedJob { model.queue.remove(id) }
            }
            Text("Generation runs in a helper process. Closing the window keeps the queue going; progress also shows in the menu bar.")
                .font(.caption).foregroundStyle(.secondary).padding(12)
        }
    }
}

struct QueueRow: View {
    @Environment(AppModel.self) var model
    let job: Job

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Image(systemName: icon).foregroundStyle(tint)
                Text(job.title).lineLimit(1)
            }
            Text(job.summary).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            if job.state == .queued, let g = job.generation {
                Text(hint(g)).font(.caption2).foregroundStyle(.secondary)
            } else if job.state != .running {
                Text(job.state.label).font(.caption2).foregroundStyle(tint).lineLimit(2)
            } else if let r = model.runner.running, r.jobID == job.id {
                Text(r.stageLine).font(.caption2).foregroundStyle(Color.accentColor)
            }
        }
        .padding(.vertical, 3)
    }

    func hint(_ g: GenerationJob) -> String {
        let e = model.gate.estimate(g.settings)
        var s = CapabilityGate.duration(model.calibration.totalSeconds(e))
        if g.request.promptMode == .fast, model.queue.jobs.contains(where: { $0.id != job.id && $0.generation?.request.prompts == g.request.prompts }) {
            s += " · same text features, skips rewrite"
        }
        return s
    }

    var icon: String {
        switch job.state {
        case .queued: return "clock"
        case .running: return "play.circle.fill"
        case .paused: return "pause.circle"
        case .interrupted, .failed: return "exclamationmark.octagon"
        case .cancelled: return "xmark.circle"
        case .done: return "checkmark.circle"
        }
    }

    var tint: Color {
        switch job.state {
        case .running: return .accentColor
        case .interrupted, .failed: return .red
        case .done: return .green
        default: return .secondary
        }
    }
}
