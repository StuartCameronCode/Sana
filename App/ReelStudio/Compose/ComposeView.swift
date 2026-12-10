// SPDX-License-Identifier: Apache-2.0
// Screen 1 — Compose: an idea with an optional on-device rewriter preview (or the structured editor), the recent
// clips, and the generation inspector.

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct ComposeScreen: View {
    @Environment(AppModel.self) var model
    @State var showInspector = true

    var body: some View {
        @Bindable var model = model
        Group {
            if model.drafts.structuredMode {
                StructuredEditorView()
            } else {
                IdeaEditor()
            }
        }
        .navigationTitle(model.drafts.structuredMode ? "Structured prompt" : "New clip")
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Mode", selection: Binding(get: { model.drafts.structuredMode }, set: { setStructured($0) })) {
                    Text("Idea").tag(false)
                    Text("Structured").tag(true)
                }
                .pickerStyle(.segmented)
                .frame(width: 200)
            }
            ToolbarItem {
                Button { showInspector.toggle() } label: { Label("Generation settings", systemImage: "sidebar.right") }
            }
        }
        .inspector(isPresented: $showInspector) {
            GenerationInspector()
                .inspectorColumnWidth(min: 280, ideal: 310, max: 380)
        }
    }

    func setStructured(_ on: Bool) {
        if on && !model.drafts.structuredMode {
            let empty = model.drafts.structured.shots.allSatisfy { $0.description.isEmpty && $0.lines.isEmpty }
            if empty, let text = model.currentPreview ?? (model.drafts.idea.isEmpty ? nil : model.drafts.idea) {
                model.drafts.structured = StructuredPrompt.parse(text, durationSeconds: model.drafts.settings.length)
            }
        }
        model.drafts.structuredMode = on
    }
}

struct IdeaEditor: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Describe the clip — picture and sound").font(.headline)
                    TextEditor(text: $model.drafts.idea)
                        .font(.title3)
                        .scrollContentBackground(.hidden)
                        .padding(10)
                        .frame(minHeight: 150)
                        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
                        .overlay(alignment: .topLeading) {
                            if model.drafts.idea.isEmpty {
                                Text("A lighthouse keeper lights the lamp as a storm rolls in; waves crash below and he mutters to himself.")
                                    .font(.title3).foregroundStyle(.tertiary).padding(15).allowsHitTesting(false)
                            }
                        }
                    HStack {
                        TokenMeter(count: model.tokens(model.meterPrompt))
                        Spacer()
                        Text("Autosaved").font(.caption).foregroundStyle(.tertiary)
                    }
                }
                RewritePanel()
                RecentStrip()
            }
            .padding(24)
            .frame(maxWidth: 900)
            .frame(maxWidth: .infinity)
        }
    }
}

struct RewritePanel: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        let available = model.rewriterAvailable || model.prefs.backend == .demo
        Card {
            HStack(alignment: .firstTextBaseline) {
                Toggle(isOn: $model.prefs.rewriterEnabled) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Expand with on-device rewriter").font(.headline)
                        Text("Qwen3-4B, 4-bit · about \(rewriteSeconds) s · turns an idea into the model's picture / sound / music format")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .toggleStyle(.switch)
                .disabled(!available)
                Spacer()
                if case .running(let started) = model.rewrite {
                    TimelineView(.periodic(from: started, by: 1)) { ctx in
                        Text("\(Int(ctx.date.timeIntervalSince(started))) s").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    ProgressView().controlSize(.small)
                } else {
                    Button(model.currentPreview == nil ? "Preview" : "Preview again") { model.requestRewritePreview() }
                        .disabled(!model.prefs.rewriterEnabled || !available || model.runner.isBusy || model.drafts.idea.isEmpty)
                }
            }
            if !available {
                Text("The rewriter isn't downloaded — Settings › Models.").font(.caption).foregroundStyle(.orange)
            } else if model.runner.isBusy && model.prefs.rewriterEnabled {
                Text("Preview is available when the queue is idle (the generator helper runs one model at a time). Without a preview, the job rewrites the idea itself.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if case .failed(let message) = model.rewrite {
                Text(message).font(.caption).foregroundStyle(.red)
            }
            if model.prefs.rewriterEnabled, let preview = model.currentPreview {
                Divider()
                HStack {
                    Text("Rewritten prompt — preview").font(.subheadline.weight(.semibold))
                    Spacer()
                    Button("Edit as structured ›") {
                        model.drafts.structured = StructuredPrompt.parse(preview, durationSeconds: model.drafts.settings.length)
                        model.drafts.structuredMode = true
                    }
                    .buttonStyle(.link)
                }
                PromptSections(prompt: preview)
                Text("Generate uses this text as shown (the rewrite stage is skipped).").font(.caption).foregroundStyle(.secondary)
            } else if model.prefs.rewriterEnabled && model.drafts.rewrittenPreview != nil {
                Text("The idea changed since the last preview.").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    var rewriteSeconds: Int {
        Int((model.calibration.factor(.rewrite) * 12).rounded())
    }
}

/// The three sections of a model prompt.
struct PromptSections: View {
    let prompt: String

    var body: some View {
        let fields = AVPrompt.parse(prompt) ?? [AVPrompt.fields[0]: prompt]
        VStack(alignment: .leading, spacing: 10) {
            section("Picture + synchronised sound", fields[AVPrompt.fields[0]])
            section("Soundscape", fields[AVPrompt.fields[1]])
            section("Music", fields[AVPrompt.fields[2]])
        }
        .textSelection(.enabled)
    }

    func section(_ title: String, _ value: String?) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            switch value?.trimmingCharacters(in: .whitespaces) {
            case nil, "":
                Text("—").foregroundStyle(.tertiary)
            case let v? where v.uppercased().hasPrefix("N/A"):
                Text(title == "Music" ? "N/A — no score" : "N/A — silence").foregroundStyle(.secondary).italic()
            case let v?:
                Text(v).font(.callout)
            }
        }
    }
}

struct TokenMeter: View {
    let count: Int?
    var limit = 1024

    var body: some View {
        HStack(spacing: 6) {
            if let count {
                Gauge(value: Double(min(count, limit)), in: 0 ... Double(limit)) { EmptyView() }
                    .gaugeStyle(.accessoryLinearCapacity)
                    .tint(count > limit ? .red : count > limit * 9 / 10 ? .orange : .accentColor)
                    .frame(width: 90)
                Text("\(count.formatted()) / \(limit.formatted()) tokens")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(count > limit ? .red : .secondary)
            } else {
                Text("— / \(limit.formatted()) tokens").font(.caption).foregroundStyle(.tertiary)
                    .help("Token counts need the text encoder's tokenizer (Settings › Models).")
            }
        }
    }
}

struct RecentStrip: View {
    @Environment(AppModel.self) var model

    var body: some View {
        let _ = model.library.revision
        let recent = Array(model.library.clips().prefix(3))
        if !recent.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("Recent").font(.headline)
                HStack(spacing: 14) {
                    ForEach(recent) { clip in
                        Button { model.openClip = clip.id } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                ThumbnailView(url: clip.videoURL, aspect: CGFloat(clip.width) / CGFloat(clip.height))
                                    .frame(height: 110)
                                    .clipShape(RoundedRectangle(cornerRadius: 8))
                                    .overlay(alignment: .bottomTrailing) {
                                        Text("\(clip.duration) s").font(.caption2.bold()).padding(4)
                                            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 4))
                                            .foregroundStyle(.white).padding(5)
                                    }
                                HStack {
                                    Text(clip.title).font(.caption).lineLimit(1)
                                    Spacer()
                                    Badge(clip.kindBadge)
                                }
                            }
                            .frame(width: 210)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }
}
