// SPDX-License-Identifier: Apache-2.0
// Main window: sidebar (create, library, collections, this Mac) and the detail screens.

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct MainView: View {
    @Environment(AppModel.self) var model
    @Environment(\.openSettings) var openSettings
    @Environment(\.openWindow) var openWindow

    var body: some View {
        @Bindable var model = model
        NavigationSplitView {
            SidebarView()
                .navigationSplitViewColumnWidth(min: 200, ideal: 220, max: 280)
        } detail: {
            detail
        }
        .overlay(alignment: .bottom) {
            if let toast = model.toast {
                Text(toast)
                    .font(.callout)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(.regularMaterial, in: Capsule())
                    .shadow(radius: 4, y: 2)
                    .padding(.bottom, 18)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.snappy, value: model.toast)
        .sheet(isPresented: $model.showFirstRun) { FirstRunView() }
        .sheet(isPresented: $model.menuBarPreview) { MenuBarContent().padding(.top, 4) }
        .onAppear {
            model.openSettingsAction = { openSettings() }
            model.openWindowAction = { openWindow(id: $0) }
        }
        .sheet(item: Binding(get: { model.exportClip.flatMap { model.library.clip($0) } }, set: { model.exportClip = $0?.id })) { clip in
            ExportSheet(clip: clip)
        }
    }

    @ViewBuilder var detail: some View {
        if let id = model.openClip, let clip = model.library.clip(id) {
            ResultView(clip: clip)
                .id(clip.id)
        } else {
            switch model.sidebar ?? .newClip {
            case .newClip: ComposeScreen()
            case .queue: GeneratingView()
            case let item: LibraryGrid(filter: item.filter ?? .all)
            }
        }
    }
}

struct SidebarView: View {
    @Environment(AppModel.self) var model
    @State var renaming: ClipCollection?
    @State var newName = ""

    var body: some View {
        @Bindable var model = model
        let _ = model.library.revision
        List(selection: $model.sidebar) {
            Section("Create") {
                Label("New clip", systemImage: "sparkles.rectangle.stack").tag(SidebarItem.newClip)
                Label("Queue", systemImage: "list.bullet.rectangle")
                    .badge(model.queue.waitingCount)
                    .tag(SidebarItem.queue)
            }
            Section("Library") {
                Label("All clips", systemImage: "film.stack").badge(model.library.clips().count).tag(SidebarItem.all)
                Label("Favourites", systemImage: "star").tag(SidebarItem.favourites)
                Label("With dialogue", systemImage: "text.bubble").tag(SidebarItem.dialogue)
            }
            Section("Collections") {
                ForEach(model.library.collections) { c in
                    Label(c.name, systemImage: "folder")
                        .tag(SidebarItem.collection(c.id))
                        .dropDestination(for: String.self) { ids, _ in
                            for id in ids.compactMap(UUID.init) { if let clip = model.library.clip(id) { model.library.add(clip, to: c) } }
                            return true
                        }
                        .contextMenu {
                            Button("Rename…") { newName = c.name; renaming = c }
                            Button("Delete Collection", role: .destructive) {
                                if model.sidebar == .collection(c.id) { model.sidebar = .all }
                                model.library.delete(c)
                            }
                        }
                }
                Button {
                    let c = model.library.addCollection("New collection")
                    newName = c.name
                    renaming = c
                } label: {
                    Label("New collection", systemImage: "plus")
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
            }
        }
        .safeAreaInset(edge: .bottom) { HardwareCard().padding(10) }
        .alert("Rename collection", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $newName)
            Button("Rename") { if let c = renaming { model.library.rename(c, to: newName) }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
    }
}

struct HardwareCard: View {
    @Environment(AppModel.self) var model
    @Environment(\.openSettings) var openSettings

    var body: some View {
        let tier = model.gate.tier
        Button { openSettings() } label: {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Image(systemName: "cpu").foregroundStyle(.secondary)
                    Text("\(model.hardware.chipShort) · \(Int(model.hardware.memoryGB.rounded())) GB").font(.callout.weight(.semibold))
                    if tier.experimental { Badge("experimental", tint: .orange) }
                }
                Text(String(format: "%.0f GB GPU budget · %@ weights", model.gate.limitGB(model.drafts.settings), tier.defaultBits == 16 ? "bf16" : "\(tier.defaultBits)-bit"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if model.prefs.overrides.simulatedTier != nil {
                    Text("Simulating the \(tier.id.rawValue) GB tier").font(.caption).foregroundStyle(.orange)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
        }
        .buttonStyle(.plain)
        .help("Settings › Models")
    }
}

extension HardwareInfo {
    /// "M4 Pro" from "Apple M4 Pro".
    var chipShort: String { chip.replacingOccurrences(of: "Apple ", with: "") }
}

struct Badge: View {
    let text: String
    let tint: Color
    init(_ text: String, tint: Color = .secondary) {
        self.text = text
        self.tint = tint
    }

    var body: some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .foregroundStyle(tint)
            .background(tint.opacity(0.14), in: Capsule())
    }
}

struct Card<Content: View>: View {
    let title: String?
    @ViewBuilder let content: Content
    init(_ title: String? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let title {
                Text(title.uppercased()).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            }
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
    }
}

struct AboutView: View {
    @Environment(\.openSettings) var openSettings

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "film.stack")
                .font(.system(size: 54, weight: .light))
                .foregroundStyle(.tint)
            Text("Reel Studio").font(.title.bold())
            Text("Version \(Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "") · build \(AppModel.buildID)")
                .font(.caption).foregroundStyle(.secondary)
            Text(LicenceCatalogue.notAffiliated)
                .multilineTextAlignment(.center)
                .font(.callout)
                .frame(maxWidth: 380)
            VStack(alignment: .leading, spacing: 4) {
                Text("Sound: MiniMax H3 audio VAE")
                Text("Video decoder: LTX-2 (Lightricks)")
                Text("Text: Qwen3-VL-4B · Rewriter: Qwen3-4B-Instruct")
                Text("Model: SANA-Video 2.5 (NVIDIA, Apache-2.0)")
            }
            .font(.callout)
            .foregroundStyle(.secondary)
            Text("Model weights are never bundled; they are downloaded from Hugging Face and converted on this Mac.")
                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            Button("Licences…") { openSettings() }
        }
        .padding(30)
        .frame(width: 460)
    }
}
