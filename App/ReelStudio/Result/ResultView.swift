// SPDX-License-Identifier: Apache-2.0
// Screen 4 — Result: player with captions from the prompt's dialogue, the stereo waveform with shot markers,
// details and attribution, variations, regenerate, and export.

import AVFoundation
import AVKit
import ReelStudioCore
import SanaPipeline
import SwiftUI

@MainActor @Observable
final class PlayerController {
    let player: AVPlayer
    var time: Double = 0
    var duration: Double = 0
    var playing = false
    @ObservationIgnored var observer: Any?

    init(url: URL) {
        player = AVPlayer(url: url)
        observer = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 30), queue: .main) { [weak self] t in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.time = t.seconds
                self.playing = self.player.rate != 0
            }
        }
        Task {
            if let d = try? await player.currentItem?.asset.load(.duration) { duration = d.seconds }
        }
    }

    func toggle() {
        if player.rate != 0 { player.pause() } else {
            if duration > 0 && time >= duration - 0.05 { seek(0) }
            player.play()
        }
        playing = player.rate != 0
    }

    func seek(_ t: Double) {
        let clamped = max(0, min(duration, t))
        time = clamped
        player.seek(to: CMTime(seconds: clamped, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func stop() {
        player.pause()
        if let observer { player.removeTimeObserver(observer) }
        observer = nil
    }
}

struct PlayerView: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> AVPlayerView {
        let v = AVPlayerView()
        v.controlsStyle = .none
        v.videoGravity = .resizeAspect
        v.player = player
        return v
    }

    func updateNSView(_ v: AVPlayerView, context: Context) {
        if v.player !== player { v.player = player }
    }
}

struct ResultView: View {
    @Environment(AppModel.self) var model
    let clip: ClipRecord
    @State var controller: PlayerController
    @State var captions = true
    @State var waveform: Waveform?
    @State var confirmDelete = false

    init(clip: ClipRecord) {
        self.clip = clip
        _controller = State(initialValue: PlayerController(url: clip.videoURL))
    }

    var cues: [Cue] { CaptionBuilder.cues(modelPrompt: clip.modelPrompt, duration: Double(clip.duration)) }
    var shotStarts: [Double] { CaptionBuilder.shotStarts(modelPrompt: clip.modelPrompt) }

    var body: some View {
        HStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if clip.fileExists {
                        player
                        transport
                        WaveformPanel(waveform: waveform, duration: Double(clip.duration), shotStarts: shotStarts, controller: controller, h3Free: clip.h3Free)
                    } else {
                        ContentUnavailableView("The clip file is missing", systemImage: "questionmark.folder",
                                               description: Text(clip.videoPath))
                    }
                    actions
                    Text("Clips stay on this Mac. Nothing is uploaded.").font(.caption).foregroundStyle(.secondary)
                }
                .padding(20)
            }
            .frame(maxWidth: .infinity)
            Divider()
            ClipDetails(clip: clip)
                .frame(width: 300)
        }
        .navigationTitle(clip.title)
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button { model.openClip = nil } label: { Label("Back", systemImage: "chevron.left") }
            }
            ToolbarItemGroup {
                Button { model.library.setFavourite(clip, !clip.favourite) } label: {
                    Label("Favourite", systemImage: clip.favourite ? "star.fill" : "star")
                }
                Button { model.exportClip = clip.id } label: { Label("Export…", systemImage: "square.and.arrow.up") }
                    .disabled(!clip.fileExists)
            }
        }
        .task(id: clip.id) {
            waveform = try? await Waveform.extract(from: clip.videoURL, buckets: 900)
        }
        .onDisappear { controller.stop() }
        .onKeyPress(.space) {
            controller.toggle()
            return .handled
        }
        .confirmationDialog("Move “\(clip.title)” to the Trash?", isPresented: $confirmDelete) {
            Button("Move to Trash", role: .destructive) {
                model.openClip = nil
                model.library.delete(clip, trashFiles: true)
            }
        } message: {
            Text("The MP4, its prompt and its sidecar are moved to the Trash.")
        }
    }

    var player: some View {
        ZStack(alignment: .bottom) {
            PlayerView(player: controller.player)
                .aspectRatio(CGFloat(clip.width) / CGFloat(clip.height), contentMode: .fit)
                .frame(maxHeight: 520)
                .background(.black)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .onTapGesture { controller.toggle() }
            if captions, let cue = CaptionBuilder.cue(at: controller.time, in: cues) {
                Text(cue.speaker.map { "\($0): “\(cue.text)”" } ?? cue.text)
                    .font(.title3.weight(.medium))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 12).padding(.vertical, 6)
                    .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
                    .padding(.bottom, 22)
            }
        }
        .frame(maxWidth: .infinity)
    }

    var transport: some View {
        HStack(spacing: 12) {
            Button { controller.toggle() } label: {
                Image(systemName: controller.playing ? "pause.fill" : "play.fill").frame(width: 22)
            }
            .keyboardShortcut(.space, modifiers: [])
            Text("\(Self.time(controller.time)) / \(Self.time(controller.duration > 0 ? controller.duration : Double(clip.duration)))")
                .font(.callout.monospacedDigit())
            Spacer()
            if !cues.isEmpty {
                Toggle(isOn: $captions) { Label("CC", systemImage: "captions.bubble") }
                    .toggleStyle(.button)
                    .help("Captions from prompt dialogue")
                Text("Captions from prompt dialogue").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    static func time(_ t: Double) -> String {
        let s = max(0, t)
        return String(format: "%d:%05.2f", Int(s) / 60, s.truncatingRemainder(dividingBy: 60))
    }

    var actions: some View {
        let gate = model.gate
        let quality = gate.mode(.quality30, clip.request.map(model.settings(from:)) ?? GenerationSettings())
        return HStack {
            Button { model.variations(of: clip) } label: { Label("4 variations", systemImage: "square.grid.2x2") }
                .help("New seeds, same prompt (text features are reused; no rewrite)")
            Button { model.rerunQuality(clip) } label: { Label("Quality re-run", systemImage: "wand.and.stars") }
                .disabled(!quality.enabled || clip.variant == "base")
                .help(quality.reason ?? "Re-run in Quality · 30 steps (base model)")
            Button { model.editAndRegenerate(clip) } label: { Label("Edit and regenerate", systemImage: "pencil") }
            Spacer()
            Button { model.reveal(clip.videoURL) } label: { Label("Finder", systemImage: "folder") }.help("Show in Finder")
            Menu {
                ForEach(model.library.collections) { c in Button(c.name) { model.library.add(clip, to: c) } }
                Divider()
                Button("New collection…") { model.library.add(clip, to: model.library.addCollection("New collection")) }
            } label: { Label("Collection", systemImage: "folder.badge.plus") }
                .fixedSize()
            Button(role: .destructive) { confirmDelete = true } label: { Label("Delete", systemImage: "trash") }
        }
        .labelStyle(.titleAndIcon)
    }
}

struct WaveformPanel: View {
    let waveform: Waveform?
    let duration: Double
    let shotStarts: [Double]
    let controller: PlayerController
    let h3Free: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            // Shot strip
            GeometryReader { geo in
                ForEach(Array(shotStarts.enumerated()), id: \.offset) { i, start in
                    let end = i + 1 < shotStarts.count ? shotStarts[i + 1] : duration
                    Text("Shot \(i + 1)").font(.caption2).padding(.horizontal, 4)
                        .frame(width: max(0, geo.size.width * (end - start) / max(duration, 0.01) - 2), height: 16, alignment: .leading)
                        .background(ShotTimeline.palette[i % ShotTimeline.palette.count].opacity(0.2), in: RoundedRectangle(cornerRadius: 4))
                        .offset(x: geo.size.width * start / max(duration, 0.01))
                }
            }
            .frame(height: 16)
            GeometryReader { geo in
                Canvas { ctx, size in
                    let playX = size.width * controller.time / max(duration, 0.01)
                    if let waveform {
                        let rows = waveform.channels.count
                        let rowH = size.height / CGFloat(max(1, rows))
                        for (c, channel) in waveform.channels.enumerated() {
                            let mid = rowH * (CGFloat(c) + 0.5)
                            let n = channel.count
                            for (i, v) in channel.enumerated() {
                                let x = size.width * CGFloat(i) / CGFloat(max(1, n))
                                let y0 = mid - CGFloat(v.max) * rowH * 0.48
                                let y1 = mid - CGFloat(v.min) * rowH * 0.48
                                let rect = CGRect(x: x, y: y0, width: max(1, size.width / CGFloat(n)), height: max(1, y1 - y0))
                                ctx.fill(Path(rect), with: .color(x < playX ? Color.accentColor : Color.secondary.opacity(0.55)))
                            }
                        }
                    } else if h3Free {
                        ctx.draw(Text("No audio (H3-free)").font(.caption).foregroundStyle(.secondary), at: CGPoint(x: size.width / 2, y: size.height / 2))
                    }
                    for start in shotStarts.dropFirst() {
                        let x = size.width * start / max(duration, 0.01)
                        ctx.stroke(Path { p in p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: size.height)) },
                                   with: .color(.orange), style: StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
                    }
                    ctx.stroke(Path { p in p.move(to: CGPoint(x: playX, y: 0)); p.addLine(to: CGPoint(x: playX, y: size.height)) },
                               with: .color(.primary), lineWidth: 1.5)
                }
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { g in
                    controller.seek(duration * Double(g.location.x / max(1, geo.size.width)))
                })
            }
            .frame(height: 110)
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
            HStack {
                Text(waveform.map { "L / R · \(Int($0.sampleRate / 1000)) kHz stereo" } ?? (h3Free ? "Video only" : "Reading audio…"))
                Spacer()
                Text(ResultView.time(controller.time)).monospacedDigit()
            }
            .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct ClipDetails: View {
    @Environment(AppModel.self) var model
    let clip: ClipRecord

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Details").font(.headline)
                row("Model", clip.modelLabel)
                row("Length", "\(clip.duration) s · 24 fps · \(clip.width)×\(clip.height)")
                row("Seed", "\(UInt64(bitPattern: clip.seed))")
                row("Took", "\(CapabilityGate.duration(clip.totalSeconds).replacingOccurrences(of: "≈ ", with: "")) on \(clip.device)")
                VStack(alignment: .leading, spacing: 2) {
                    Text("File").font(.caption).foregroundStyle(.secondary)
                    Button(clip.videoURL.lastPathComponent) { model.reveal(clip.videoURL) }.buttonStyle(.link)
                    Text(clip.videoURL.deletingLastPathComponent().path).font(.caption2).foregroundStyle(.secondary).textSelection(.enabled)
                }
                if !clip.stages.isEmpty {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Stages").font(.caption).foregroundStyle(.secondary)
                        ForEach(clip.stages, id: \.name) { s in
                            HStack {
                                Text(Stage(rawValue: s.name).map(QueueRunner.stageTitle) ?? s.name)
                                Spacer()
                                Text(String(format: "%.0f s · %.1f GB", s.seconds, s.peakGB)).monospacedDigit()
                            }
                            .font(.caption)
                        }
                    }
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("Credits").font(.caption).foregroundStyle(.secondary)
                    ForEach(clip.attribution, id: \.self) { Text($0).font(.caption) }
                    if !clip.h3Free {
                        Text(LicenceCatalogue.territoryShort).font(.caption2).foregroundStyle(.orange)
                    }
                    if clip.isDemo { Badge("demo backend", tint: .orange) }
                }
                DisclosureGroup("Prompt") {
                    Text(clip.modelPrompt).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                }
                if clip.idea != clip.modelPrompt && !clip.idea.isEmpty {
                    DisclosureGroup("Idea") { Text(clip.idea).font(.caption).textSelection(.enabled) }
                }
            }
            .padding(16)
        }
    }

    func row(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.callout).textSelection(.enabled)
        }
    }
}

struct ExportSheet: View {
    @Environment(AppModel.self) var model
    @Environment(\.dismiss) var dismiss
    let clip: ClipRecord
    @State var options = ExportOptions()
    @State var folder: URL = FileManager.default.urls(for: .desktopDirectory, in: .userDomainMask)[0]
    @State var stem = ""
    @State var progress: Double?
    @State var error: String?
    @State var task: Task<Void, Never>?
    @State var written: [URL] = []

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Export “\(clip.title)”").font(.title3.weight(.semibold))
            Form {
                Picker("Video", selection: $options.video) {
                    ForEach(ExportVideoFormat.allCases) { Text($0.label).tag($0) }
                }
                Picker("Audio", selection: $options.audio) {
                    ForEach(ExportAudioFormat.allCases) { Text($0.label).tag($0) }
                }
                .disabled(options.video == .prores422 || clip.h3Free)
                if options.video == .prores422 { Text("ProRes files carry linear PCM audio.").font(.caption).foregroundStyle(.secondary) }
                Toggle("WAV of the sound (separate file)", isOn: $options.wav).disabled(clip.h3Free)
                Toggle("Sidecar JSON (prompt, settings, attribution, licences)", isOn: $options.sidecar)
                Toggle("Captions (SRT) from the dialogue", isOn: $options.srt)
                    .disabled(CaptionBuilder.cues(modelPrompt: clip.modelPrompt, duration: Double(clip.duration)).isEmpty)
                TextField("File name", text: $stem)
                LabeledContent("Folder") {
                    HStack {
                        Text(folder.path).lineLimit(1).truncationMode(.middle)
                        Button("Choose…") { chooseFolder() }
                    }
                }
            }
            .formStyle(.grouped)
            if !clip.h3Free {
                Label(LicenceCatalogue.exportReminder, systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
            }
            Text("The “AI-generated” disclosure stays in the file's metadata.").font(.caption).foregroundStyle(.secondary)
            if let progress { ProgressView(value: progress) }
            if let error { Text(error).font(.caption).foregroundStyle(.red) }
            if !written.isEmpty {
                HStack {
                    Label("Exported \(written.count) files", systemImage: "checkmark.circle").foregroundStyle(.green)
                    Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting(written) }.buttonStyle(.link)
                }
            }
            HStack {
                Spacer()
                Button(progress == nil ? "Close" : "Cancel") {
                    task?.cancel()
                    if progress == nil { dismiss() }
                }
                .keyboardShortcut(.cancelAction)
                Button("Export") { export() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(progress != nil || stem.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 520)
        .onAppear {
            stem = clip.videoURL.deletingPathExtension().lastPathComponent
            options.video = model.prefs.defaultCodec == .h264 ? .h264 : .hevc
        }
    }

    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = folder
        if panel.runModal() == .OK, let url = panel.url { folder = url }
    }

    func export() {
        error = nil
        written = []
        progress = 0
        let cues = CaptionBuilder.cues(modelPrompt: clip.modelPrompt, duration: Double(clip.duration))
        let (video, sidecar, options, folder, stem) = (clip.videoURL, clip.sidecarURL, options, folder, stem)
        task = Task {
            do {
                written = try await Exporter.export(
                    video: video, sidecar: FileManager.default.fileExists(atPath: sidecar.path) ? sidecar : nil, cues: cues,
                    options: options, to: folder, stem: stem
                ) { p in Task { @MainActor in if progress != nil { progress = p } } }
            } catch is CancellationError {
                error = "Cancelled."
            } catch let e {
                error = (e as? SanaError)?.message ?? e.localizedDescription
            }
            progress = nil
        }
    }
}
