// SPDX-License-Identifier: Apache-2.0
// Settings: General · Models (this Mac, tiers, model files) · Output · Licences · Advanced.

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct SettingsView: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        TabView(selection: $model.settingsTab) {
            GeneralPane().tabItem { Label("General", systemImage: "gearshape") }.tag("general")
            ModelsPane().tabItem { Label("Models", systemImage: "cpu") }.tag("models")
            OutputPane().tabItem { Label("Output", systemImage: "film") }.tag("output")
            LicencesPane().tabItem { Label("Licences", systemImage: "doc.text") }.tag("licences")
            AdvancedPane().tabItem { Label("Advanced", systemImage: "slider.horizontal.3") }.tag("advanced")
        }
        .frame(width: 860, height: 640)
    }
}

struct GeneralPane: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        Form {
            Toggle("Show progress in the menu bar", isOn: $model.prefs.showMenuBarExtra)
            Toggle("Keep running when the window is closed", isOn: $model.prefs.keepRunningWhenClosed)
            Toggle("Notify when a clip is ready or a job stops", isOn: $model.prefs.notifications)
            Picker("Default model", selection: $model.prefs.defaultMode) {
                ForEach(ModelMode.allCases) { Text($0.label).tag($0) }
            }
            Toggle("Expand ideas with the on-device rewriter", isOn: $model.prefs.rewriterEnabled)
        }
        .formStyle(.grouped)
    }
}

struct ModelsPane: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        let gate = model.gate
        let tier = gate.tier
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .top, spacing: 16) {
                    Card("This Mac") {
                        Text("\(model.hardware.chipShort) · \(Int(model.hardware.memoryGB.rounded())) GB unified memory").font(.headline)
                        Text(String(format: "%.0f GB GPU budget (macOS default)", model.hardware.gpuBudgetGB)).font(.callout)
                        Text("Recommended: \(tier.defaultBits == 16 ? "bf16" : "\(tier.defaultBits)-bit") weights, \(tier.id == .gb32 ? "Fast 4 steps" : "Fast 8 steps"), up to \(tier.maxSecondsFull) s at 1344×768.")
                            .font(.callout).foregroundStyle(.secondary)
                        if tier.experimental { Badge("experimental tier", tint: .orange) }
                        Text("The budget can be raised with `sudo sysctl iogpu.wired_limit_mb=…` (not done by the app).").font(.caption).foregroundStyle(.secondary)
                    }
                    TierTable(current: tier.id)
                }
                ComponentTable(licenceSheet: $model.settingsLicence)
                HStack {
                    Text(String(format: "%.1f GB used in %@ · %.0f GB free", Double(model.componentStatus.reduce(0) { $0 + $1.bytes }) / 1e9,
                                model.prefs.storeRoot.path, ModelStore.freeDiskGB(at: model.prefs.storeRoot)))
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Change location…") { chooseStore() }
                    Button("Refresh") { model.refreshModels() }
                }
                Text("Weights are downloaded from Hugging Face on first use and converted on this Mac; the app never ships them. Downloads reuse the Hugging Face cache when the files are already there.")
                    .font(.caption).foregroundStyle(.secondary)
                Label(LicenceCatalogue.territoryWarning, systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
            }
            .padding(20)
        }
        .sheet(item: $model.settingsLicence) { LicenceSheet(licence: $0) }
        .onAppear { model.refreshModels() }
    }

    func chooseStore() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = model.prefs.storeRoot
        if panel.runModal() == .OK, let url = panel.url { model.prefs.storeRoot = url }
    }
}

extension LicenceID: @retroactive Identifiable {
    public var id: String { rawValue }
}

struct TierTable: View {
    let current: TierPreset.ID

    var body: some View {
        Card("What each memory size can run (768p)") {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 5) {
                GridRow {
                    Text("Memory"); Text("Weights"); Text("Longest clip"); Text("Quality")
                }
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(TierPreset.ID.allCases, id: \.self) { id in
                    let t = TierPreset.preset(id)
                    GridRow {
                        HStack(spacing: 4) {
                            Text(id == .gb96 ? "96 GB and up" : "\(id.rawValue) GB")
                            if t.experimental { Badge("experimental", tint: .orange) }
                        }
                        Text(t.defaultBits == 16 ? "bf16" : "\(t.defaultBits)-bit")
                        Text(t.maxSecondsFull == t.maxSecondsDraft ? "\(t.maxSecondsFull) s" : "\(t.maxSecondsFull) s (\(t.maxSecondsDraft) s at draft size)")
                        Text(t.baseModelAllowed ? (id == .gb48 ? "Slow" : "Yes") : "No")
                        if id == current { Text("← you").foregroundStyle(Color.accentColor) }
                    }
                    .font(.callout.weight(id == current ? .semibold : .regular))
                }
            }
        }
    }
}

struct ComponentTable: View {
    @Environment(AppModel.self) var model
    @Binding var licenceSheet: LicenceID?
    @State var bits: [ModelComponent: Int] = [:]

    var body: some View {
        Card("Model files") {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 10) {
                GridRow {
                    Text("Component"); Text("Variant"); Text("Size"); Text("Licence"); Text("Status")
                }
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(model.componentStatus, id: \.component) { status in
                    row(status)
                    Divider().gridCellColumns(5)
                }
            }
        }
    }

    @ViewBuilder
    func row(_ s: ComponentStatus) -> some View {
        let c = s.component
        GridRow(alignment: .center) {
            VStack(alignment: .leading, spacing: 1) {
                Text(ModelCatalogue.title(c)).font(.callout.weight(.medium))
                Text(ModelCatalogue.detail(c)).font(.caption).foregroundStyle(.secondary)
            }
            Group {
                if c == .ditFewstep || c == .ditBase {
                    Picker("Bits", selection: Binding(get: { bits[c] ?? model.gate.tier.defaultBits }, set: { bits[c] = $0 })) {
                        Text("4-bit").tag(4)
                        Text("8-bit").tag(8)
                        Text("bf16").tag(16)
                    }
                    .labelsHidden()
                    .frame(width: 90)
                } else {
                    Text(c == .rewriter ? "4-bit" : c == .textEncoder ? "bf16" : "—").font(.callout)
                }
            }
            Text(s.bytes > 0 ? String(format: "%.1f GB", Double(s.bytes) / 1e9) : String(format: "≈ %.1f GB", c.downloadGB))
                .font(.callout.monospacedDigit()).foregroundStyle(s.bytes > 0 ? .primary : .secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(ModelCatalogue.licenceLabel(s.licence)).font(.callout)
                if s.licence.needsAcceptance {
                    if s.licenceAccepted {
                        Text("accepted").font(.caption).foregroundStyle(.green)
                    } else {
                        Button("Accept…") { licenceSheet = s.licence }.controlSize(.small)
                    }
                }
            }
            statusCell(s)
        }
    }

    @ViewBuilder
    func statusCell(_ s: ComponentStatus) -> some View {
        let c = s.component
        let wanted = bits[c] ?? model.gate.tier.defaultBits
        let convertJob = model.queue.active.first { if case .convert(c, _) = $0.work { true } else { false } }
        if let d = model.downloads[c] {
            VStack(alignment: .leading, spacing: 2) {
                if let error = d.error {
                    Text(error).font(.caption).foregroundStyle(.red).lineLimit(3)
                    Button("Retry") { model.downloads[c] = nil; model.download(c) }.controlSize(.small)
                } else {
                    HStack {
                        ProgressView(value: d.fraction ?? 0).frame(width: 90)
                        Button { model.cancelDownload(c) } label: { Image(systemName: "xmark.circle") }.buttonStyle(.borderless)
                    }
                    Text(d.fraction.map { "Downloading \(Int($0 * 100)) % · \(d.message)" } ?? d.message).font(.caption).lineLimit(1)
                }
            }
        } else if let job = convertJob {
            let running = model.runner.running?.jobID == job.id ? model.runner.running : nil
            VStack(alignment: .leading, spacing: 2) {
                ProgressView(value: running?.convertFraction ?? 0).frame(width: 110)
                Text(running == nil ? job.state.label : "Converting \(Int((running?.convertFraction ?? 0) * 100)) %").font(.caption)
            }
        } else if model.isReady(s) && (c != .ditFewstep && c != .ditBase || readyBits(s, wanted)) {
            Label("Ready", systemImage: "checkmark.circle.fill").foregroundStyle(.green).font(.callout)
        } else if s.source == .missing {
            Button("Download") {
                if s.licence.needsAcceptance && !s.licenceAccepted { licenceSheet = s.licence } else { model.download(c) }
            }
        } else if c == .textEncoder || c == .rewriter {
            Label(s.source == .huggingFaceCache ? "Ready (HF cache)" : "Ready", systemImage: "checkmark.circle.fill").foregroundStyle(.green).font(.callout)
        } else if (c == .ditFewstep || c == .ditBase) && wanted == 16 {
            Label("Ready (bf16 checkpoint)", systemImage: "checkmark.circle.fill").foregroundStyle(.green).font(.callout)
        } else {
            VStack(alignment: .leading, spacing: 2) {
                Text(s.source == .huggingFaceCache ? "In HF cache" : "Downloaded").font(.caption).foregroundStyle(.secondary)
                Button("Convert") {
                    if s.licence.needsAcceptance && !s.licenceAccepted { licenceSheet = s.licence } else { model.convert(c, bits: wanted) }
                }
            }
        }
    }

    func readyBits(_ s: ComponentStatus, _ bits: Int) -> Bool {
        if bits == 16 { return s.source != .missing }
        return s.converted["\(s.component == .ditFewstep ? "fewstep" : "base")-\(bits)bit"] == true
    }
}

struct LicenceSheet: View {
    @Environment(AppModel.self) var model
    @Environment(\.dismiss) var dismiss
    let licence: LicenceID
    @State var text: String?
    @State var offline = false
    @State var ticked: Set<Int> = []

    var body: some View {
        let entry = LicenceCatalogue.entry(licence)
        VStack(alignment: .leading, spacing: 12) {
            Text(entry.title).font(.title2.weight(.semibold))
            Text("Licensor: \(entry.licensor)").font(.callout).foregroundStyle(.secondary)
            Text("Covers: \(entry.covers.joined(separator: ", "))").font(.callout)
            if let warning = entry.territoryWarning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(.white)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.orange, in: RoundedRectangle(cornerRadius: 8))
            }
            VStack(alignment: .leading, spacing: 3) {
                ForEach(entry.summary, id: \.self) { Text("• " + $0).font(.callout) }
                if let attribution = entry.attribution { Text("Attribution shown with clips: “\(attribution)”").font(.callout).foregroundStyle(.secondary) }
            }
            ScrollView {
                Group {
                    if let text {
                        Text(text).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    } else if offline {
                        Text("The full licence text couldn't be fetched (offline?). Read it in the browser before accepting.").font(.callout)
                    } else {
                        ProgressView("Fetching the full licence text…")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
            }
            .frame(minHeight: 180)
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
            Link("Open the licence in the browser", destination: URL(string: entry.url)!)
            ForEach(Array(entry.acknowledgements.enumerated()), id: \.offset) { i, ack in
                Toggle(ack, isOn: Binding(get: { ticked.contains(i) }, set: { if $0 { ticked.insert(i) } else { ticked.remove(i) } }))
                    .toggleStyle(.checkbox)
            }
            Text("This is a summary, not legal advice. Acceptance is recorded in licences.json in the model folder (shared with video25-cli).")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                if model.store.isAccepted(licence) {
                    Button("Withdraw acceptance", role: .destructive) { model.revoke(licence); dismiss() }
                }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Accept") {
                    model.accept(licence)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(ticked.count < entry.acknowledgements.count || model.store.isAccepted(licence))
            }
        }
        .padding(22)
        .frame(width: 640, height: 680)
        .task {
            do { text = try await model.store.fetchLicenceText(licence) } catch { offline = true }
        }
    }
}

struct OutputPane: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        Form {
            LabeledContent("Clip folder") {
                HStack {
                    Text(model.prefs.outputFolder.path).lineLimit(1).truncationMode(.middle)
                    Button("Choose…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true
                        panel.canChooseFiles = false
                        panel.canCreateDirectories = true
                        if panel.runModal() == .OK, let url = panel.url { model.prefs.outputFolder = url }
                    }
                }
            }
            Picker("Codec of new clips", selection: $model.prefs.defaultCodec) {
                Text("HEVC").tag(VideoCodec.hevc)
                Text("H.264").tag(VideoCodec.h264)
            }
            .onChange(of: model.prefs.defaultCodec) { model.drafts.settings.codec = model.prefs.defaultCodec }
            Toggle("Keep final latents next to each clip", isOn: $model.prefs.overrides.keepLatents)
            Text("Each clip is saved as NNNN_seedS.mp4 with its prompt (.txt) and a sidecar (.json) that the library is built from.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .formStyle(.grouped)
    }
}

struct LicencesPane: View {
    @Environment(AppModel.self) var model
    @State var sheet: LicenceID?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text(LicenceCatalogue.notAffiliated).font(.callout)
                Label(LicenceCatalogue.territoryWarning, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout).foregroundStyle(.orange)
                ForEach(LicenceCatalogue.models) { entry in
                    Card(entry.title) {
                        Text("Covers: \(entry.covers.joined(separator: ", "))").font(.callout)
                        ForEach(entry.summary, id: \.self) { Text("• " + $0).font(.caption) }
                        HStack {
                            if entry.needsAcceptance {
                                if let record = model.store.acceptedRecord(entry.id) {
                                    Text("Accepted \(record.acceptedAt.prefix(10))").font(.caption).foregroundStyle(.green)
                                } else {
                                    Text("Not accepted").font(.caption).foregroundStyle(.orange)
                                }
                                Button(model.store.isAccepted(entry.id) ? "View / withdraw…" : "Read and accept…") { sheet = entry.id }
                            } else {
                                Text("No acceptance needed").font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Link("Full text", destination: URL(string: entry.url)!)
                        }
                    }
                }
                Card("Software") {
                    ForEach(LicenceCatalogue.software) { s in
                        HStack {
                            Text(s.name).font(.callout)
                            Spacer()
                            Text(s.licence).font(.caption).foregroundStyle(.secondary)
                            Link("Source", destination: URL(string: s.url)!).font(.caption)
                        }
                    }
                    if let url = Bundle.main.url(forResource: "NOTICE", withExtension: nil), let notice = try? String(contentsOf: url, encoding: .utf8) {
                        DisclosureGroup("NOTICE") {
                            Text(notice).font(.system(.caption2, design: .monospaced)).textSelection(.enabled)
                        }
                    }
                }
            }
            .padding(20)
        }
        .sheet(item: $sheet) { LicenceSheet(licence: $0) }
    }
}

struct AdvancedPane: View {
    @Environment(AppModel.self) var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section("Memory tier") {
                Picker("Simulate tier", selection: $model.prefs.overrides.simulatedTier) {
                    Text("This Mac (\(TierPreset.detect(memoryGB: model.hardware.memoryGB).rawValue) GB)").tag(TierPreset.ID?.none)
                    ForEach(TierPreset.ID.allCases, id: \.self) { Text("\($0.rawValue) GB").tag(Optional($0)) }
                }
                Picker("Weight bits", selection: $model.prefs.overrides.bits) {
                    Text("Tier default").tag(Int?.none)
                    Text("4-bit").tag(Optional(4))
                    Text("8-bit").tag(Optional(8))
                    Text("bf16").tag(Optional(16))
                }
                TextField("Memory limit (GB)", value: $model.prefs.overrides.memoryLimitGB, format: .number)
                Toggle("Force (ignore the memory guard)", isOn: $model.prefs.overrides.force)
            }
            Section("Video decoder") {
                Picker("Spatial tiles", selection: $model.prefs.overrides.tiles) {
                    Text("Tier default").tag(Bool?.none)
                    Text("On").tag(Optional(true))
                    Text("Off").tag(Optional(false))
                }
                Picker("Chunk (latent frames)", selection: $model.prefs.overrides.vaeChunk) {
                    Text("Tier default").tag(Int?.none)
                    ForEach([2, 3, 4, 6], id: \.self) { Text("\($0)").tag(Optional($0)) }
                }
                Picker("Duration override", selection: $model.prefs.overrides.durationOverride) {
                    Text("Off").tag(Int?.none)
                    ForEach([1, 2, 3], id: \.self) { Text("\($0) s").tag(Optional($0)) }
                }
            }
            Section("Helper") {
                Button("Restart generator helper") { model.restartHelper() }
                    .disabled(model.runner.isBusy)
                #if DEBUG
                Toggle("Use demo backend (synthetic clips)", isOn: Binding(get: { model.prefs.backend == .demo }, set: { model.prefs.backend = $0 ? .demo : .real }))
                Button("Crash helper (test)") { model.client.crashForTesting("abort") }
                #endif
                LabeledContent("Build", value: AppModel.buildID)
                if let info = model.runner.helperInfo {
                    LabeledContent("Helper", value: "pid \(info.pid) · MLX \(info.mlxOK ? "OK" : "failed")")
                }
            }
        }
        .formStyle(.grouped)
    }
}

struct FirstRunView: View {
    @Environment(AppModel.self) var model
    @Environment(\.dismiss) var dismiss
    @Environment(\.openSettings) var openSettings
    @State var acknowledged = false

    var body: some View {
        let tier = model.gate.tier
        VStack(alignment: .leading, spacing: 14) {
            Text("Welcome to Reel Studio").font(.largeTitle.weight(.semibold))
            Text(LicenceCatalogue.notAffiliated).font(.callout).foregroundStyle(.secondary)
            Card("This Mac") {
                Text("\(model.hardware.chipShort) · \(Int(model.hardware.memoryGB.rounded())) GB — the \(tier.id.rawValue) GB tier\(tier.experimental ? " (experimental)" : "")")
                Text("\(tier.defaultBits == 16 ? "bf16" : "\(tier.defaultBits)-bit") weights, up to \(tier.maxSecondsFull) s at 1344×768\(tier.baseModelAllowed ? "" : "; Quality mode needs 36 GB or more").")
                    .font(.callout).foregroundStyle(.secondary)
            }
            Card("Model files") {
                ForEach(ModelCatalogue.required, id: \.self) { c in
                    let ready = model.status(c).map(model.isReady) ?? false
                    Label("\(ModelCatalogue.title(c)) — \(ModelCatalogue.licenceLabel(c.licence))", systemImage: ready ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(ready ? .green : .secondary)
                }
                Button("Open Settings › Models") { openSettings() }
            }
            VStack(alignment: .leading, spacing: 6) {
                Label(LicenceCatalogue.territoryWarning, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout.weight(.semibold)).foregroundStyle(.orange)
                Text("The sound decoder and the few-step model are under the MiniMax H3 Community Licence. Clips made with them carry the attribution “MiniMax H3”, and their outputs must not be used to train other AI models.")
                    .font(.callout)
                Toggle("I understand where these components may be used", isOn: $acknowledged).toggleStyle(.checkbox)
            }
            HStack {
                Spacer()
                Button("Continue") {
                    model.prefs.acknowledgedTerritoryNotice = true
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!acknowledged && !model.prefs.acknowledgedTerritoryNotice)
            }
        }
        .padding(26)
        .frame(width: 620)
        .onAppear { acknowledged = model.prefs.acknowledgedTerritoryNotice }
    }
}
