// SPDX-License-Identifier: Apache-2.0
// Reel Studio (working title): a native Mac front end for SANA-Video 2.5 running locally with MLX.

import AppKit
import ReelStudioCore
import SwiftUI

@main
struct ReelStudioApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @State var model = AppModel.shared

    var body: some Scene {
        WindowGroup("Reel Studio", id: "main") {
            MainView()
                .environment(model)
                .frame(minWidth: 1080, minHeight: 700)
                .task { model.start() }
        }
        .defaultSize(width: 1360, height: 860)
        .commands { AppCommands(model: model) }

        Settings {
            SettingsView()
                .environment(model)
        }

        Window("About Reel Studio", id: "about") {
            AboutView()
                .environment(model)
        }
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar)

        // Only write when the value changes: an observable write always invalidates, and SwiftUI sets this binding while
        // it builds the scene list, which would loop.
        MenuBarExtra(isInserted: Binding(get: { model.prefs.showMenuBarExtra }, set: { on in
            if model.prefs.showMenuBarExtra != on { model.prefs.showMenuBarExtra = on }
        })) {
            MenuBarContent()
                .environment(model)
        } label: {
            MenuBarLabel(model: model)
        }
        .menuBarExtraStyle(.window)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        MainActor.assumeIsolated { !AppModel.shared.prefs.keepRunningWhenClosed }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            let model = AppModel.shared
            guard !AppModel.isTesting, let running = model.runner.running, let job = model.queue.job(running.jobID) else {
                return .terminateNow
            }
            let alert = NSAlert()
            alert.messageText = "Quit while “\(job.title)” is generating?"
            alert.informativeText = job.lastCheckpoint.map {
                "The job stops now. It can resume from step \($0.step) of \($0.total) next time."
            } ?? "The job stops now. It can resume from its last saved step next time."
            alert.addButton(withTitle: "Quit")
            alert.addButton(withTitle: "Keep Generating")
            return alert.runModal() == .alertFirstButtonReturn ? .terminateNow : .terminateCancel
        }
    }
}

struct AppCommands: Commands {
    let model: AppModel
    @Environment(\.openWindow) var openWindow

    var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Reel Studio") { openWindow(id: "about") }
        }
        CommandGroup(replacing: .newItem) {
            Button("New Clip") {
                model.drafts = Drafts()
                model.sidebar = .newClip
                openWindow(id: "main")
            }
            .keyboardShortcut("n")
        }
        CommandMenu("Clip") {
            Button("Generate") { model.generate() }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(model.generateBlocker != nil)
            Divider()
            Button("Pause After Step") { model.pauseCurrent() }
                .keyboardShortcut("p", modifiers: [.command, .shift])
                .disabled(model.runner.running == nil)
            Button("Cancel Current Job") { model.cancelCurrent() }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(model.runner.running == nil)
            Divider()
            Button("Export…") { model.exportClip = model.openClip }
                .keyboardShortcut("e")
                .disabled(model.openClip == nil)
            Divider()
            Button("Idea") {
                model.sidebar = .newClip
                model.drafts.structuredMode = false
            }
            .keyboardShortcut("1")
            Button("Structured") {
                if !model.drafts.structuredMode, model.drafts.structured.shots.allSatisfy({ $0.description.isEmpty && $0.lines.isEmpty }) {
                    model.drafts.structured = StructuredPrompt.parse(model.currentPreview ?? model.drafts.idea, durationSeconds: model.drafts.settings.length)
                }
                model.sidebar = .newClip
                model.drafts.structuredMode = true
            }
            .keyboardShortcut("2")
        }
    }
}
