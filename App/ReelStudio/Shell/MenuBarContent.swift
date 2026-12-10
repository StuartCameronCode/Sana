// SPDX-License-Identifier: Apache-2.0
// The menu-bar extra: progress of the current job, pause/cancel, queue count.

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct MenuBarLabel: View {
    let model: AppModel

    var body: some View {
        if let running = model.runner.running, let p = running.progressFraction {
            Label("\(Int(p * 100))%", systemImage: "film.stack.fill")
                .labelStyle(.titleAndIcon)
        } else {
            Image(systemName: "film.stack")
        }
    }
}

extension RunningState {
    /// Fraction of the whole job (from the ETA model), or nil before it started.
    var progressFraction: Double? {
        let f = eta.fraction()
        return f > 0 ? f : nil
    }
}

struct MenuBarContent: View {
    @Environment(AppModel.self) var model
    @Environment(\.openWindow) var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let running = model.runner.running, let job = model.queue.job(running.jobID) {
                Text(job.title).font(.headline).lineLimit(2)
                Text(job.summary).font(.caption).foregroundStyle(.secondary)
                HStack {
                    Text(running.stageLine).font(.callout)
                    Spacer()
                    if let m = running.memory {
                        Text(String(format: "%.1f GB", m.activeGB)).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
                ProgressView(value: running.progressFraction ?? 0)
                TimelineView(.periodic(from: .now, by: 1)) { ctx in
                    Text("About \(CapabilityGate.duration(running.eta.remaining(at: ctx.date)).replacingOccurrences(of: "≈ ", with: "")) left")
                        .font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Button(running.pauseRequested ? "Pausing…" : "Pause after step") { model.pauseCurrent() }
                        .disabled(running.pauseRequested || job.generation == nil || running.currentStage != .transformer)
                    Button("Cancel", role: .destructive) { model.cancelCurrent() }
                }
            } else {
                Text("Nothing generating").font(.headline)
                Text(model.queue.active.isEmpty ? "The queue is empty." : "\(model.queue.active.count) jobs waiting or paused.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            Divider()
            Text("\(model.queue.waitingCount) in the queue").font(.caption).foregroundStyle(.secondary)
            HStack {
                Button("Open Reel Studio") {
                    openWindow(id: "main")
                    NSApp.activate()
                }
                Spacer()
                Button("Quit") { NSApp.terminate(nil) }
            }
        }
        .padding(14)
        .frame(width: 300)
    }
}

extension RunningState {
    var stageLine: String {
        guard let stage = currentStage else { return convertMessage ?? "Starting…" }
        var line = QueueRunner.stageTitle(stage)
        if let p = progress {
            line += stage == .transformer ? " · step \(p.done) of \(p.total)" : " · \(p.done) of \(p.total)"
        }
        return line
    }
}
