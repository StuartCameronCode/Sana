// SPDX-License-Identifier: Apache-2.0
// The generation settings column: model, length, frame, seed, sound, the live time/memory estimate and Generate.
// Everything is gated by this Mac's tier and the models on disk (CapabilityGate).

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct GenerationInspector: View {
    @Environment(AppModel.self) var model
    @Environment(\.openSettings) var openSettings
    @State var rescaleFrom: Int?

    var body: some View {
        @Bindable var model = model
        let gate = model.gate
        let s = model.drafts.settings
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                section("Model") {
                    ForEach(ModelMode.allCases) { mode in
                        let a = gate.mode(mode, s)
                        if !(mode == .quality30 && !gate.tier.baseModelAllowed) {
                            ChoiceRow(
                                title: mode.label, subtitle: subtitle(mode), note: a.reason ?? a.note,
                                selected: s.mode == mode, enabled: a.enabled && s.audio
                            ) { model.drafts.settings.mode = mode }
                        }
                    }
                    if !s.audio {
                        Text("Video only uses the base model (Quality · 30 steps).").font(.caption).foregroundStyle(.secondary)
                    }
                }
                section("Length") {
                    HStack {
                        ForEach(GenerationSettings.lengths, id: \.self) { seconds in
                            let a = gate.length(seconds, s)
                            Button { setLength(seconds) } label: {
                                Text("\(seconds) s")
                                    .strikethrough(!a.enabled)
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(SegmentButtonStyle(selected: s.length == seconds))
                            .disabled(!a.enabled)
                            .help(a.reason ?? "")
                        }
                    }
                    if let reason = GenerationSettings.lengths.lazy.compactMap({ gate.length($0, s).reason }).first {
                        Text(reason).font(.caption).foregroundStyle(.secondary)
                    }
                    if let override = model.prefs.overrides.durationOverride {
                        Text("Advanced: clips are \(override) s long.").font(.caption).foregroundStyle(.orange)
                    }
                }
                section("Frame") {
                    ForEach(FramePreset.allCases) { f in
                        let a = gate.frame(f, s)
                        ChoiceRow(title: f.label, subtitle: f.sizeLabel, note: a.reason, selected: s.frame == f, enabled: a.enabled) {
                            model.drafts.settings.frame = f
                        }
                    }
                }
                section("Seed") {
                    HStack {
                        TextField("Seed", value: $model.drafts.settings.seed, format: .number.grouping(.never))
                            .textFieldStyle(.roundedBorder)
                            .monospacedDigit()
                        Button { model.drafts.settings.seed = UInt64.random(in: 0 ... 9_999_999) } label: {
                            Image(systemName: "dice")
                        }
                        .help("Random seed")
                    }
                }
                section("Sound") {
                    Toggle("Generate sound", isOn: Binding(get: { s.audio }, set: { model.drafts.settings.audio = $0 }))
                        .disabled(!gate.audioOff(s).enabled && s.audio)
                    let a = gate.audioOff(s)
                    Text(a.reason ?? (s.audio ? "Stereo 32 kHz sound and speech in sync with the picture." : (a.note ?? "")))
                        .font(.caption).foregroundStyle(.secondary)
                }
                EstimateCard()
                generateButton
            }
            .padding(16)
        }
        .onChange(of: gate.tier.id) { model.drafts.settings = model.gate.normalized(model.drafts.settings) }
        .onChange(of: s.frame) { model.drafts.settings = model.gate.normalized(model.drafts.settings) }
        .confirmationDialog("Rescale the cut times?", isPresented: Binding(get: { rescaleFrom != nil }, set: { if !$0 { rescaleFrom = nil } })) {
            Button("Rescale cuts to \(s.length) s") {
                model.drafts.structured.durationSeconds = rescaleFrom ?? s.length
                model.drafts.structured.retime(to: s.length)
                rescaleFrom = nil
            }
            Button("Keep cut times") {
                model.drafts.structured.durationSeconds = s.length
                rescaleFrom = nil
            }
        } message: {
            Text("The structured prompt has cuts timed for \(rescaleFrom ?? 0) s.")
        }
    }

    func setLength(_ seconds: Int) {
        let old = model.drafts.settings.length
        model.drafts.settings.length = seconds
        if model.drafts.structuredMode && model.drafts.structured.shots.count > 1 && old != seconds {
            rescaleFrom = old
        } else {
            model.drafts.structured.durationSeconds = seconds
        }
    }

    func subtitle(_ mode: ModelMode) -> String {
        switch mode {
        case .fast4: return "Few-step model · quickest"
        case .fast8: return "Few-step model · balanced"
        case .quality30: return "Base model with guidance, 58 passes"
        }
    }

    @ViewBuilder var generateButton: some View {
        let blocker = model.generateBlocker
        let needsModels = blocker?.contains("Settings › Models") == true
        VStack(alignment: .leading, spacing: 6) {
            if needsModels {
                Button { openSettings() } label: { Text("Set up models…").frame(maxWidth: .infinity) }
                    .controlSize(.large)
            } else {
                Button { model.generate() } label: {
                    Label(model.runner.isBusy ? "Add to queue" : "Generate clip", systemImage: "sparkles").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(blocker != nil)
                .keyboardShortcut(.return, modifiers: .command)
            }
            if let blocker { Text(blocker).font(.caption).foregroundStyle(needsModels ? .orange : .red) }
            if model.prefs.backend == .demo { Text("Demo backend: synthetic clips, no model runs.").font(.caption).foregroundStyle(.orange) }
        }
    }

    func section<Content: View>(_ title: String, @ViewBuilder _ content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(title.uppercased()).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            content()
        }
    }
}

struct ChoiceRow: View {
    let title: String
    let subtitle: String
    let note: String?
    let selected: Bool
    let enabled: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: selected ? "largecircle.fill.circle" : "circle")
                    .foregroundStyle(selected ? Color.accentColor : .secondary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title).font(.callout.weight(.medium)).strikethrough(!enabled)
                    Text(subtitle).font(.caption).foregroundStyle(.secondary)
                    if let note { Text(note).font(.caption).foregroundStyle(enabled ? Color.accentColor : .orange) }
                }
                Spacer(minLength: 0)
            }
            .padding(8)
            .contentShape(Rectangle())
            .background(selected ? Color.accentColor.opacity(0.10) : .clear, in: RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .opacity(enabled ? 1 : 0.6)
    }
}

struct SegmentButtonStyle: ButtonStyle {
    let selected: Bool
    @Environment(\.isEnabled) var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.callout.weight(selected ? .semibold : .regular))
            .padding(.vertical, 6)
            .foregroundStyle(selected ? Color.white : enabled ? .primary : .secondary)
            .background(selected ? Color.accentColor : Color.secondary.opacity(configuration.isPressed ? 0.25 : 0.12),
                        in: RoundedRectangle(cornerRadius: 7))
            .opacity(enabled ? 1 : 0.55)
    }
}

struct EstimateCard: View {
    @Environment(AppModel.self) var model

    var body: some View {
        let gate = model.gate
        let s = gate.normalized(model.drafts.settings)
        let e = gate.estimate(s)
        let seconds = model.calibration.totalSeconds(e)
        let limit = gate.limitGB(s)
        let peak = e.peakGB
        let ratio = peak / max(1, limit)
        let tint: Color = ratio > 1 ? .red : ratio > 0.85 ? .orange : .accentColor
        Card {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Estimated time").font(.caption).foregroundStyle(.secondary)
                    Text(CapabilityGate.duration(seconds)).font(.title2.weight(.semibold))
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 2) {
                    Text("Peak GPU memory").font(.caption).foregroundStyle(.secondary)
                    Text(String(format: "%.0f GB of %.0f GB", peak, limit)).font(.callout.monospacedDigit())
                }
            }
            ProgressView(value: min(1, ratio)).tint(tint)
            if ratio > 1 {
                Text(model.prefs.overrides.force ? "Over the memory budget (Force is on in Advanced)." : "Over this Mac's GPU memory budget.")
                    .font(.caption).foregroundStyle(.red)
            }
            Text("Estimates for this Mac. Stages load one at a time, so peak memory is the largest stage, not the sum.")
                .font(.caption2).foregroundStyle(.secondary)
        }
    }
}
