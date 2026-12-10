// SPDX-License-Identifier: Apache-2.0
// Screenshot tour (launch with -ReelStudioSandbox <dir> -ReelStudioDemoBackend YES -ReelStudioTour YES, see
// scripts/screenshot-tour.sh): walks through the screens with demo data. For each screen it writes
// <dir>/tour/NN-name.ready with the window number, and waits for the script to capture that window and create
// NN-name.done. Only the app's own windows are captured.

import AppKit
import ReelStudioCore
import SanaPipeline

extension AppModel {
    func runTour(dir: URL) async {
        let fm = FileManager.default
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        var index = 0

        func wait(_ seconds: Double = 30, _ condition: () -> Bool) async {
            let end = Date().addingTimeInterval(seconds)
            while Date() < end && !condition() { try? await Task.sleep(for: .milliseconds(100)) }
        }
        func settle(_ seconds: Double = 1.2) async { try? await Task.sleep(for: .seconds(seconds)) }
        var mainWindow: NSWindow? { NSApp.windows.first { $0.isVisible && $0.frame.width >= 900 && !$0.isSheet && $0.title != "Settings" && !$0.title.hasPrefix("General") } }
        func capture(_ name: String, _ window: NSWindow?) async {
            guard let window else { return }
            index += 1
            let stem = String(format: "%02d-%@", index, name)
            window.makeKeyAndOrderFront(nil)
            NSApp.activate()
            await settle(0.3)
            try? "\(window.windowNumber)".write(to: dir.appendingPathComponent("\(stem).ready"), atomically: true, encoding: .utf8)
            await wait(20) { fm.fileExists(atPath: dir.appendingPathComponent("\(stem).done").path) }
        }

        await wait { mainWindow != nil }
        if let w = mainWindow {
            w.setFrame(NSRect(x: 80, y: 80, width: 1480, height: 920), display: true)
        }
        prefs.acknowledgedTerritoryNotice = true
        prefs.rewriterEnabled = true

        // 1. First run
        showFirstRun = true
        await settle()
        await capture("first-run", mainWindow?.attachedSheet)
        showFirstRun = false
        await settle(0.5)

        // 2. Compose with a rewriter preview
        sidebar = .newClip
        drafts = Drafts()
        drafts.idea = "An old lighthouse keeper lights the great lamp at dusk as a storm rolls in; waves crash on the rocks below and he mutters “Steady now.”"
        drafts.settings.mode = .fast4
        drafts.settings.seed = 42
        requestRewritePreview()
        await wait { currentPreview != nil }
        await settle()
        await capture("compose", mainWindow)

        // 3. Structured editor
        var doc = StructuredPrompt(style: "Live-action, photorealistic", durationSeconds: 10)
        doc.speakers = [Speaker(id: "S1", name: "The old keeper", voice: "a deep, rough voice")]
        doc.shots = [
            Shot(startMS: 0, description: "a wide shot frames a white stone lighthouse on a rocky cliff at dusk, storm clouds rolling in over the sea"),
            Shot(startMS: 4000, description: "a medium shot inside the lamp room as the keeper turns a brass crank beside the great lens",
                 lines: [DialogueLine(speakerID: "S1", text: "Steady now. Almost there.")]),
            Shot(startMS: 7500, description: "the lamp flares to life and its beam sweeps across the dark sea",
                 lines: [DialogueLine(speakerID: "S1", text: "There. Now the ships can see us.")]),
        ]
        doc.soundscape = "Waves crashing on the rocks, a strong sea wind and the creak of the brass crank."
        doc.musicNA = true
        drafts.structured = doc
        drafts.settings.length = 10
        drafts.settings.frame = .draft
        drafts.settings.mode = .fast8
        drafts.structuredMode = true
        await settle()
        await capture("structured", mainWindow)

        // 4. Generating
        generate()
        await wait(60) { (runner.running?.progress?.done ?? 0) >= 3 && runner.running?.currentStage == .transformer }
        await capture("generating", mainWindow)

        // 5. Menu-bar extra (its content, shown in a sheet for the capture)
        menuBarPreview = true
        await settle()
        await capture("menu-bar", mainWindow?.attachedSheet)
        menuBarPreview = false

        // 6. Result
        await wait(90) { queue.running == nil && runner.running == nil }
        await wait { openClip != nil || library.clips().first != nil }
        if openClip == nil { openClip = library.clips().first?.id }
        await settle(2.5)
        await capture("result", mainWindow)

        // 7. Export sheet
        exportClip = openClip
        await settle()
        await capture("export", mainWindow?.attachedSheet)
        exportClip = nil
        await settle(0.5)

        // 8. Library (with variations)
        if let clip = openClip.flatMap({ library.clip($0) }) { variations(of: clip, count: 2) }
        await wait(120) { queue.waitingCount == 0 }
        sidebar = .all
        await settle(2)
        await capture("library", mainWindow)

        // 9. Settings › Models and the MiniMax H3 licence sheet
        settingsTab = "models"
        openSettingsAction?()
        await settle(1.5)
        var settingsWindow: NSWindow? { NSApp.windows.first { $0.isVisible && $0 != mainWindow && !$0.isSheet && $0.frame.width >= 700 } }
        await capture("settings-models", settingsWindow)
        settingsLicence = .minimaxH3
        await settle(2)
        await capture("licence-sheet", settingsWindow?.attachedSheet)
        settingsLicence = nil
        await settle(0.5)
        settingsTab = "licences"
        await settle()
        await capture("settings-licences", settingsWindow)
        settingsTab = "advanced"
        await settle()
        await capture("settings-advanced", settingsWindow)

        // 10. About
        openWindowAction?("about")
        await settle()
        await capture("about", NSApp.windows.first { $0.isVisible && $0.title.contains("About") })

        try? "done".write(to: dir.appendingPathComponent("tour.finished"), atomically: true, encoding: .utf8)
        await settle(0.5)
        NSApp.terminate(nil)
    }
}
