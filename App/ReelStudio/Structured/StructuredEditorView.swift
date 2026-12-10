// SPDX-License-Identifier: Apache-2.0
// Screen 2 — Structured prompt editor: shots on a timeline with draggable cuts, per-shot picture and dialogue,
// speakers, soundscape and music, and the exact prompt the model receives.

import ReelStudioCore
import SanaPipeline
import SwiftUI

struct StructuredEditorView: View {
    @Environment(AppModel.self) var model
    @State var selectedShot: UUID?

    var body: some View {
        @Bindable var model = model
        let doc = model.drafts.structured
        let index = doc.shots.firstIndex { $0.id == selectedShot } ?? 0
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Shots on a \(doc.durationSeconds)-second timeline").font(.headline)
                        Text("Cut times are written into the prompt as “At MM:SS.mmm”.").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    TokenMeter(count: model.tokens(model.meterPrompt))
                }
                ShotTimeline(doc: $model.drafts.structured, selected: Binding(get: { doc.shots[index].id }, set: { selectedShot = $0 }))
                HStack(alignment: .top, spacing: 18) {
                    VStack(alignment: .leading, spacing: 18) {
                        ShotEditor(doc: $model.drafts.structured, index: index)
                        DialogueList(doc: $model.drafts.structured, index: index)
                    }
                    .frame(maxWidth: .infinity)
                    VStack(alignment: .leading, spacing: 18) {
                        SpeakersPanel(doc: $model.drafts.structured)
                        SoundFields(doc: $model.drafts.structured)
                    }
                    .frame(width: 300)
                }
                let problems = doc.validate()
                if !problems.isEmpty {
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(problems, id: \.self) { Label($0, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange) }
                    }
                }
                Toggle("No burned-in subtitles", isOn: $model.drafts.structured.noBurnedInSubtitles)
                    .help("Adds the upstream instruction not to show spoken dialogue as on-screen text.")
                    .disabled(!doc.hasDialogue)
                DisclosureGroup("Show the prompt the model receives") {
                    Text(doc.serialize())
                        .font(.system(.callout, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
                }
            }
            .padding(24)
        }
        .onAppear {
            if model.drafts.structured.durationSeconds != model.drafts.settings.length && model.drafts.structured.shots.count <= 1 {
                model.drafts.structured.durationSeconds = model.drafts.settings.length
            }
        }
    }
}

struct ShotTimeline: View {
    @Binding var doc: StructuredPrompt
    @Binding var selected: UUID
    @State var dragStart: Int?
    static let palette: [Color] = [.blue, .teal, .indigo, .purple, .pink, .orange, .green]

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            GeometryReader { geo in
                let total = Double(max(1, doc.durationSeconds * 1000))
                let w = geo.size.width - 34
                ZStack(alignment: .topLeading) {
                    // Ruler
                    ForEach(0 ... doc.durationSeconds, id: \.self) { s in
                        let x = w * Double(s * 1000) / total
                        VStack(spacing: 1) {
                            Rectangle().fill(.secondary.opacity(0.5)).frame(width: 1, height: s % 5 == 0 ? 8 : 4)
                            if s % (doc.durationSeconds > 10 ? 5 : 1) == 0 {
                                Text(StructuredPrompt.shortTime(s * 1000)).font(.caption2.monospacedDigit()).foregroundStyle(.secondary).fixedSize()
                            }
                        }
                        .offset(x: x - 0.5)
                    }
                    // Shots
                    ForEach(Array(doc.shots.enumerated()), id: \.element.id) { i, shot in
                        let x0 = w * Double(shot.startMS) / total
                        let x1 = w * Double(doc.endMS(of: i)) / total
                        let tint = Self.palette[i % Self.palette.count]
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Shot \(i + 1) · \(StructuredPrompt.shortTime(shot.startMS))").font(.caption.weight(.semibold))
                            Text(shot.description.isEmpty ? "No description" : shot.description).font(.caption2).lineLimit(2)
                                .foregroundStyle(.secondary)
                        }
                        .padding(6)
                        .frame(width: max(8, x1 - x0 - 2), height: 54, alignment: .topLeading)
                        .background(tint.opacity(shot.id == selected ? 0.32 : 0.16), in: RoundedRectangle(cornerRadius: 7))
                        .overlay(RoundedRectangle(cornerRadius: 7).stroke(shot.id == selected ? tint : .clear, lineWidth: 2))
                        .clipped()
                        .offset(x: x0 + 1, y: 28)
                        .onTapGesture { selected = shot.id }
                        .contextMenu {
                            Button("Duplicate shot") { duplicate(i) }.disabled(doc.endMS(of: i) - shot.startMS < 1000)
                            Button("Delete shot", role: .destructive) { delete(i) }.disabled(doc.shots.count == 1)
                        }
                        // Dialogue lane
                        HStack(spacing: 3) {
                            ForEach(shot.lines) { line in
                                Text("\(line.speakerID) “\(line.text)”").font(.caption2).lineLimit(1)
                                    .padding(.horizontal, 5).padding(.vertical, 2)
                                    .background(tint.opacity(0.18), in: Capsule())
                            }
                        }
                        .frame(width: max(8, x1 - x0 - 2), alignment: .leading)
                        .clipped()
                        .offset(x: x0 + 1, y: 88)
                        // Cut handle before this shot
                        if i > 0 {
                            Capsule().fill(Color.primary.opacity(0.75)).frame(width: 5, height: 62)
                                .offset(x: x0 - 2.5, y: 24)
                                .contentShape(Rectangle().inset(by: -6))
                                .onHover { inside in if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() } }
                                .gesture(DragGesture(minimumDistance: 1).onChanged { g in
                                    if dragStart == nil { dragStart = shot.startMS }
                                    let ms = Double(dragStart!) + g.translation.width / w * total
                                    // Snap to 0.1 s (and so to whole frames at 24 fps every 0.5 s); moveCut keeps 0.5 s per shot.
                                    doc.moveCut(i, toMS: Int(ms))
                                }.onEnded { _ in dragStart = nil })
                                .help("Drag to move the cut")
                        }
                    }
                    Button { doc.addShot() } label: { Image(systemName: "plus").frame(width: 24, height: 54) }
                        .buttonStyle(.bordered)
                        .offset(x: w + 8, y: 28)
                        .help("Add a shot (splits the last one)")
                        .disabled(doc.endMS(of: doc.shots.count - 1) - (doc.shots.last?.startMS ?? 0) < 1000)
                }
            }
            .frame(height: 112)
        }
        .padding(12)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 12))
    }

    func duplicate(_ i: Int) {
        let end = doc.endMS(of: i)
        let mid = ((doc.shots[i].startMS + end) / 2 / 100) * 100
        var copy = doc.shots[i]
        copy.id = UUID()
        copy.startMS = mid
        copy.lines = copy.lines.map { var l = $0; l.id = UUID(); return l }
        doc.shots.insert(copy, at: i + 1)
    }

    func delete(_ i: Int) {
        guard doc.shots.count > 1 else { return }
        doc.shots.remove(at: i)
        doc.shots[0].startMS = 0
        selected = doc.shots[max(0, i - 1)].id
    }
}

struct ShotEditor: View {
    @Binding var doc: StructuredPrompt
    let index: Int

    var body: some View {
        Card("Shot \(index + 1) · picture and synchronised sound") {
            if index == 0 {
                HStack {
                    Text("Style").font(.callout)
                    TextField("e.g. Live-action, cinematic", text: $doc.style).textFieldStyle(.roundedBorder)
                    Menu("Presets") {
                        ForEach(["Live-action, cinematic", "Live-action, photorealistic", "3D CG animation", "Hand-drawn 2D animation", "Stop-motion"], id: \.self) { p in
                            Button(p) { doc.style = p }
                        }
                    }
                    .fixedSize()
                }
            } else {
                Text("Starts at \(StructuredPrompt.timestamp(doc.shots[index].startMS)) — “the camera cuts to …”")
                    .font(.caption).foregroundStyle(.secondary)
            }
            TextEditor(text: $doc.shots[index].description)
                .font(.body)
                .scrollContentBackground(.hidden)
                .frame(minHeight: 90)
                .padding(6)
                .background(.background, in: RoundedRectangle(cornerRadius: 8))
            Text("Describe what we see and hear in sync: framing, action, sounds that belong to the picture.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct DialogueList: View {
    @Binding var doc: StructuredPrompt
    let index: Int

    var body: some View {
        Card("Dialogue in shot \(index + 1)") {
            ForEach($doc.shots[index].lines) { $line in
                HStack(alignment: .top) {
                    Picker("Speaker", selection: $line.speakerID) {
                        ForEach(doc.speakers) { Text("\($0.id) · \($0.displayName)").tag($0.id) }
                        if doc.speaker(line.speakerID) == nil { Text(line.speakerID).tag(line.speakerID) }
                    }
                    .labelsHidden()
                    .frame(width: 140)
                    LanguageField(language: $line.language)
                    TextField("Words, spoken verbatim", text: $line.text, axis: .vertical)
                        .textFieldStyle(.roundedBorder)
                    Button(role: .destructive) {
                        doc.shots[index].lines.removeAll { $0.id == line.id }
                    } label: { Image(systemName: "minus.circle") }
                    .buttonStyle(.borderless)
                }
            }
            HStack {
                Button {
                    if doc.speakers.isEmpty { doc.speakers.append(Speaker(id: doc.nextSpeakerID)) }
                    let last = doc.shots[index].lines.last?.speakerID ?? doc.speakers[0].id
                    doc.shots[index].lines.append(DialogueLine(speakerID: last, text: ""))
                } label: { Label("Add a line", systemImage: "plus") }
                Spacer()
            }
            Text("Spoken words stay verbatim in their own language; the editor writes them as <d>[English] …</d>.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct LanguageField: View {
    @Binding var language: String

    var body: some View {
        Menu(language) {
            ForEach(StructuredPrompt.languages, id: \.self) { l in Button(l) { language = l } }
        }
        .frame(width: 110)
    }
}

struct SpeakersPanel: View {
    @Binding var doc: StructuredPrompt
    @State var refused: String?

    var body: some View {
        Card("Speakers") {
            ForEach($doc.speakers) { $speaker in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Badge(speaker.id, tint: .accentColor)
                        TextField("Name (e.g. The old keeper)", text: $speaker.name).textFieldStyle(.roundedBorder)
                        Button(role: .destructive) {
                            if !doc.removeSpeaker(speaker.id) { refused = "\(speaker.id) has lines; remove them first." }
                        } label: { Image(systemName: "trash") }
                        .buttonStyle(.borderless)
                    }
                    TextField("Voice (e.g. a low, gravelly voice)", text: $speaker.voice).textFieldStyle(.roundedBorder).font(.callout)
                }
            }
            Button { doc.speakers.append(Speaker(id: doc.nextSpeakerID)) } label: { Label("Add speaker", systemImage: "person.badge.plus") }
            if let refused { Text(refused).font(.caption).foregroundStyle(.orange) }
        }
    }
}

struct SoundFields: View {
    @Binding var doc: StructuredPrompt

    var body: some View {
        Card("Sound") {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Soundscape (whole clip)").font(.callout.weight(.medium))
                    Spacer()
                    Toggle("None (N/A)", isOn: $doc.soundscapeNA).toggleStyle(.checkbox).font(.caption)
                }
                TextField("Wind, rain on glass, distant thunder", text: $doc.soundscape, axis: .vertical)
                    .textFieldStyle(.roundedBorder)
                    .disabled(doc.soundscapeNA)
            }
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Music (score the characters can't hear)").font(.callout.weight(.medium))
                    Spacer()
                    Toggle("None (N/A)", isOn: $doc.musicNA).toggleStyle(.checkbox).font(.caption)
                }
                TextField("A slow solo cello", text: $doc.music, axis: .vertical)
                    .textFieldStyle(.roundedBorder)
                    .disabled(doc.musicNA)
            }
        }
    }
}
