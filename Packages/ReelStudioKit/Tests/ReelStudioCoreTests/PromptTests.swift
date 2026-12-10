import Foundation
import ReelStudioCore
import SanaPipeline
import Testing

/// The 15 s lighthouse demo prompt from the Sana repository (asset/samples/sana_video25_demo_15s.txt,
/// Copyright 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).
let lighthousePrompt = #"""
integrated_multimodal_description: [Shot 1] Live-action, photorealistic, a wide shot frames a white stone lighthouse on a rocky cliff at dusk, dark waves crashing against the rocks below and storm clouds rolling in over the sea. No one speaks, and the camera slowly pushes in toward the lighthouse. [Shot 2] At 00:05.000, the camera cuts to a medium shot inside the lamp room, where an old lighthouse keeper in his seventies with a thick white beard and a dark blue wool sweater turns a brass crank beside the great glass lens, and the old man with a deep, rough voice (S1) mutters: <d>[English] Steady now. Almost there.</d> [Shot 3] At 00:10.000, the shot cuts to a medium close-up of the keeper as the lamp flares to life and its bright beam sweeps out across the dark sea, the warm light passing over his face, and the old man (S1) smiles and says quietly: <d>[English] There. Now the ships can see us.</d> Do not display spoken dialogue as subtitles or captions anywhere in the video. Text naturally present within the scene is allowed. overall_soundscape: Waves crashing on the rocks, a strong sea wind howling around the tower, the creak and click of a brass crank and a low ship's horn far away. non_diegetic_music: N/A
"""#

@Suite struct StructuredPromptTests {
    func twoSpeakers() -> StructuredPrompt {
        var p = StructuredPrompt(style: "Live-action, cinematic", durationSeconds: 10)
        p.speakers = [Speaker(id: "S1", name: "The old keeper", voice: "a low, gravelly voice"), Speaker(id: "S2", name: "A young sailor", voice: "a bright voice")]
        p.shots = [
            Shot(startMS: 0, description: "a wide shot at dusk: a white lighthouse on black rocks"),
            Shot(startMS: 4500, description: "a close-up of the keeper by the lamp", lines: [
                DialogueLine(speakerID: "S1", text: "The light stays on tonight."),
                DialogueLine(speakerID: "S2", language: "Spanish", text: "¿Hasta el amanecer?"),
            ]),
            Shot(startMS: 7250, description: "the lamp turns on", lines: [DialogueLine(speakerID: "S1", text: "Until dawn. Always.")]),
        ]
        p.soundscape = "Howling wind and rain on glass."
        p.musicNA = true
        return p
    }

    @Test func serialisesTheUpstreamFormat() {
        let text = twoSpeakers().serialize()
        #expect(text.hasPrefix("integrated_multimodal_description: [Shot 1] Live-action, cinematic, a wide shot at dusk"))
        #expect(text.contains("[Shot 2] At 00:04.500, the camera cuts to a close-up of the keeper by the lamp. The old keeper with a low, gravelly voice (S1) says: <d>[English] The light stays on tonight.</d> A young sailor with a bright voice (S2) says: <d>[Spanish] ¿Hasta el amanecer?</d>"))
        // Later mentions don't repeat the voice.
        #expect(text.contains("[Shot 3] At 00:07.250, the camera cuts to the lamp turns on. The old keeper (S1) says: <d>[English] Until dawn. Always.</d>"))
        #expect(text.contains(StructuredPrompt.subtitleInstruction))
        #expect(text.contains("overall_soundscape: Howling wind and rain on glass."))
        #expect(text.hasSuffix("non_diegetic_music: N/A"))
    }

    @Test func roundTripsThroughParse() {
        let original = twoSpeakers()
        let text = original.serialize()
        let parsed = StructuredPrompt.parse(text, durationSeconds: 10)
        #expect(parsed.serialize() == text)
        #expect(parsed.shots.map(\.startMS) == [0, 4500, 7250])
        #expect(parsed.shots[1].lines.map(\.text) == ["The light stays on tonight.", "¿Hasta el amanecer?"])
        #expect(parsed.shots[1].lines.map(\.language) == ["English", "Spanish"])
        #expect(parsed.speakers == original.speakers)
        #expect(parsed.musicNA)
        #expect(parsed.noBurnedInSubtitles)
    }

    @Test func parsesTheUpstreamLighthousePrompt() {
        let p = StructuredPrompt.parse(lighthousePrompt, durationSeconds: 15)
        #expect(p.shots.map(\.startMS) == [0, 5000, 10000])
        #expect(p.speakers.map(\.id) == ["S1"])
        #expect(p.noBurnedInSubtitles)
        #expect(p.musicNA)
        #expect(p.soundscape.hasPrefix("Waves crashing"))
        // Dialogue in other forms stays in the text (nothing is lost) and still becomes captions.
        let cues = CaptionBuilder.cues(modelPrompt: lighthousePrompt, duration: 15)
        #expect(cues.map(\.text) == ["Steady now. Almost there.", "There. Now the ships can see us."])
        #expect(cues.map(\.speaker) == ["S1", "S1"])
        #expect(cues[0].start == 5 && cues[0].end == 10)
        #expect(cues[1].start == 10 && cues[1].end == 15)
        #expect(p.validate().isEmpty)
    }

    @Test func plainTextBecomesOneShot() {
        let p = StructuredPrompt.parse("A street drummer plays on buckets.", durationSeconds: 5)
        #expect(p.shots.count == 1)
        #expect(p.shots[0].description == "A street drummer plays on buckets.")
        #expect(p.serialize() == "integrated_multimodal_description: [Shot 1] A street drummer plays on buckets.")
    }

    @Test func timestamps() {
        #expect(StructuredPrompt.timestamp(5000) == "00:05.000")
        #expect(StructuredPrompt.timestamp(62345) == "01:02.345")
        #expect(StructuredPrompt.shortTime(5000) == "0:05")
        #expect(StructuredPrompt.shortTime(5300) == "0:05.3")
        let parsed = StructuredPrompt.shotChunks("[Shot 1] a [Shot 2] At 1:02.3, the shot cuts to b")
        #expect(parsed.map(\.start) == [0, 62300])
        #expect(parsed.map(\.text) == ["a", "b"])
    }

    @Test func validation() {
        var p = twoSpeakers()
        #expect(p.validate().isEmpty)
        p.shots[2].startMS = 4000
        #expect(p.validate().contains("Shot 3 must start after shot 2."))
        p = twoSpeakers()
        p.shots[2].startMS = 10000
        #expect(p.validate().contains { $0.contains("after the end") })
        p = twoSpeakers()
        p.shots[1].lines[0].speakerID = "S9"
        #expect(p.validate().contains { $0.contains("S9") })
        p = twoSpeakers()
        p.shots[1].lines[0].text = "say </d> this"
        #expect(p.validate().contains { $0.contains("<d>") })
        let removedS1 = p.removeSpeaker("S1")
        #expect(!removedS1)
        p.speakers.append(Speaker(id: "S3"))
        #expect(p.nextSpeakerID == "S4")
        let removedS3 = p.removeSpeaker("S3")
        #expect(removedS3)
        #expect(p.nextSpeakerID == "S3")
    }

    @Test func retimeAndCuts() {
        var p = twoSpeakers()
        p.retime(to: 5)
        #expect(p.shots.map(\.startMS) == [0, 2300, 3600])
        #expect(p.durationSeconds == 5)
        p.moveCut(1, toMS: 100)
        #expect(p.shots[1].startMS == 500)  // at least 0.5 s for shot 1
        p.moveCut(1, toMS: 2949)
        #expect(p.shots[1].startMS == 2900)
        p.moveCut(2, toMS: 4900)
        #expect(p.shots[2].startMS == 4500)
        var q = StructuredPrompt(durationSeconds: 10)
        q.addShot()
        #expect(q.shots.map(\.startMS) == [0, 5000])
    }

    @Test func soundNAAndEmptySections() {
        var p = StructuredPrompt(shots: [Shot(startMS: 0, description: "Silence in a library")], soundscapeNA: true, musicNA: false)
        let fields = p.fields
        #expect(fields[AVPrompt.fields[1]] == "N/A")
        #expect(fields[AVPrompt.fields[2]] == nil)
        p.music = "Solo cello"
        #expect(p.fields[AVPrompt.fields[2]] == "Solo cello")
        #expect(!p.serialize().contains(StructuredPrompt.subtitleInstruction))  // no dialogue
    }
}

@Suite struct CaptionTests {
    @Test func cuesShareTheShotByLength() {
        let prompt = "integrated_multimodal_description: [Shot 1] Calm sea. [Shot 2] At 00:02.000, the camera cuts to a deck. A (S1) says: <d>[English] Hi.</d> B (S2) says: <d>[English] Hello there, how are you doing today?</d>"
        let cues = CaptionBuilder.cues(modelPrompt: prompt, duration: 8)
        #expect(cues.count == 2)
        #expect(cues[0].start == 2)
        #expect(abs(cues[0].end - 3.2) < 1e-9)  // raised to the 1.2 s minimum
        #expect(abs(cues[1].end - 8) < 1e-9)
        #expect(cues.map(\.speaker) == ["S1", "S2"])
        #expect(CaptionBuilder.cue(at: 2.5, in: cues)?.text == "Hi.")
        #expect(CaptionBuilder.cue(at: 1, in: cues) == nil)
        #expect(CaptionBuilder.shotStarts(modelPrompt: prompt) == [0, 2])
    }

    @Test func srtFormat() {
        let cues = [Cue(start: 0.5, end: 2, speaker: "S1", language: "English", text: "One."),
                    Cue(start: 61.25, end: 3725.004, speaker: nil, language: "English", text: "Two.")]
        #expect(CaptionBuilder.srt(cues) == "1\n00:00:00,500 --> 00:00:02,000\nS1: One.\n\n2\n00:01:01,250 --> 01:02:05,004\nTwo.\n")
    }

    @Test func tooManyLinesShareEqually() {
        let prompt = "[Shot 1] X (S1) says: <d>[English] a</d> X (S1) says: <d>[English] bbbbbbbbbbbbbbbbbb</d> X (S1) says: <d>[English] c</d>"
        let cues = CaptionBuilder.cues(modelPrompt: prompt, duration: 3)
        #expect(cues.count == 3)
        #expect(cues.allSatisfy { abs(($0.end - $0.start) - 1) < 1e-9 })
    }
}
