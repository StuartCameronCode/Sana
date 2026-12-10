// SPDX-License-Identifier: Apache-2.0
// The clip library: a grid of clips (thumbnail at 1 s, title, length, badges) with search and collections.

import AVFoundation
import ReelStudioCore
import SanaPipeline
import SwiftUI

struct LibraryGrid: View {
    @Environment(AppModel.self) var model
    let filter: LibraryFilter
    @State var search = ""
    @State var newestFirst = true

    var title: String {
        switch filter {
        case .all: return "All clips"
        case .favourites: return "Favourites"
        case .dialogue: return "With dialogue"
        case .collection(let id): return model.library.collections.first { $0.id == id }?.name ?? "Collection"
        }
    }

    var body: some View {
        let _ = model.library.revision
        let clips = model.library.clips(filter, search: search)
        let sorted = newestFirst ? clips : clips.reversed()
        Group {
            if sorted.isEmpty {
                ContentUnavailableView {
                    Label(search.isEmpty ? "No clips yet" : "No matches", systemImage: "film.stack")
                } description: {
                    Text(search.isEmpty ? "Generated clips are saved to \(model.prefs.outputFolder.path) and listed here." : "Nothing matches “\(search)”.")
                } actions: {
                    if search.isEmpty { Button("New clip") { model.sidebar = .newClip } }
                }
            } else {
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 230, maximum: 320), spacing: 16)], spacing: 18) {
                        ForEach(sorted) { clip in
                            ClipCard(clip: clip)
                                .onTapGesture(count: 2) { model.openClip = clip.id }
                                .onTapGesture { model.openClip = clip.id }
                                .draggable(clip.id.uuidString)
                                .contextMenu { ClipMenu(clip: clip) }
                        }
                    }
                    .padding(20)
                }
            }
        }
        .navigationTitle(title)
        .searchable(text: $search, prompt: "Search prompts")
        .toolbar {
            Picker("Sort", selection: $newestFirst) {
                Text("Newest first").tag(true)
                Text("Oldest first").tag(false)
            }
            .pickerStyle(.menu)
            Button { model.library.rebuild(from: model.prefs.outputFolder) } label: { Label("Rebuild library", systemImage: "arrow.clockwise") }
                .help("Re-index the clip folder from the sidecar files")
        }
    }
}

struct ClipMenu: View {
    @Environment(AppModel.self) var model
    let clip: ClipRecord

    var body: some View {
        Button("Open") { model.openClip = clip.id }
        Button(clip.favourite ? "Remove from Favourites" : "Add to Favourites") { model.library.setFavourite(clip, !clip.favourite) }
        Menu("Add to collection") {
            ForEach(model.library.collections) { c in Button(c.name) { model.library.add(clip, to: c) } }
        }
        if case .collection(let id) = model.sidebar?.filter, let c = model.library.collections.first(where: { $0.id == id }) {
            Button("Remove from “\(c.name)”") { model.library.remove(clip, from: c) }
        }
        Divider()
        Button("Make 4 variations") { model.variations(of: clip) }
        Button("Edit prompt and regenerate") { model.editAndRegenerate(clip) }
        Button("Export…") { model.exportClip = clip.id }.disabled(!clip.fileExists)
        Button("Show in Finder") { model.reveal(clip.videoURL) }.disabled(!clip.fileExists)
        Divider()
        if clip.fileExists {
            Button("Move to Trash", role: .destructive) { model.library.delete(clip, trashFiles: true) }
        } else {
            Button("Remove from library", role: .destructive) { model.library.delete(clip, trashFiles: false) }
        }
    }
}

struct ClipCard: View {
    let clip: ClipRecord

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ZStack {
                if clip.fileExists {
                    ThumbnailView(url: clip.videoURL, aspect: CGFloat(clip.width) / CGFloat(clip.height))
                } else {
                    Rectangle().fill(.quaternary)
                    Label("File missing", systemImage: "questionmark.folder").font(.caption).foregroundStyle(.secondary)
                }
            }
            .frame(height: 150)
            .frame(maxWidth: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(alignment: .topTrailing) {
                if clip.favourite { Image(systemName: "star.fill").foregroundStyle(.yellow).padding(6).shadow(radius: 2) }
            }
            .overlay(alignment: .bottomTrailing) {
                Text("\(clip.duration) s").font(.caption2.bold()).padding(4)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 4))
                    .foregroundStyle(.white).padding(6)
            }
            Text(clip.title).font(.callout.weight(.medium)).lineLimit(1)
            HStack(spacing: 4) {
                Badge(clip.kindBadge)
                Badge(clip.variant == "base" ? "Quality" : "Fast \(clip.steps)")
                if clip.height > clip.width { Badge("9:16") }
                if clip.isDemo { Badge("demo", tint: .orange) }
                Spacer()
                Text(clip.createdAt.formatted(date: .abbreviated, time: .shortened)).font(.caption2).foregroundStyle(.secondary)
            }
        }
        .contentShape(Rectangle())
    }
}

/// A frame at 1 s, cached.
struct ThumbnailView: View {
    let url: URL
    let aspect: CGFloat
    @State var image: CGImage?

    var body: some View {
        Rectangle().fill(.black.opacity(0.85))
            .overlay {
                if let image {
                    Image(decorative: image, scale: 1).resizable().scaledToFill()
                } else {
                    ProgressView().controlSize(.small)
                }
            }
            .clipped()
            .task(id: url) { image = await Thumbnails.shared.image(for: url) }
    }
}

actor Thumbnails {
    static let shared = Thumbnails()
    var cache: [URL: CGImage] = [:]

    func image(for url: URL) async -> CGImage? {
        if let hit = cache[url] { return hit }
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 640, height: 640)
        guard let (image, _) = try? await generator.image(at: CMTime(seconds: 1, preferredTimescale: 600)) else { return nil }
        if cache.count > 300 { cache.removeAll() }
        cache[url] = image
        return image
    }
}
