# Phase 4: Reel Studio, the native macOS app

**Reel Studio** is a working title. It's a SwiftUI app for macOS 15+ that runs SANA-Video 2.5 on this Mac. A
separate XPC helper, `GenerationService`, does the generation; it's built on the Phase 3 packages. This is an
internal experiment. It is not affiliated with or endorsed by NVIDIA, MiniMax, Lightricks or Alibaba (Qwen).
Model weights are never bundled: they're downloaded from Hugging Face and converted on the user's Mac.

## Build, run, sign

The Xcode project is generated from `project.yml` with XcodeGen (`brew install xcodegen`). It isn't committed.

```sh
scripts/test.sh                      # SanaVideoMLX, SanaPipeline, ReelStudioKit tests + "no MLX in the app" check
scripts/test-app.sh                  # hosted tests: the app + its embedded helper (demo backend), incl. a helper crash
scripts/build-app.sh                 # Release → bin/Reel Studio.app, ad-hoc signed, codesign --verify, no-weights check
scripts/build-app.sh --debug         # Debug build
REEL_STUDIO_SIGN_IDENTITY="Developer ID Application: …" scripts/build-app.sh [--hardened]
scripts/build-dmg.sh                 # build-app.sh, then dist/Reel-Studio-<ver>-<sha>-arm64.dmg (+ .sha256), mounted and checked
scripts/build-dmg.sh --skip-build    # package the existing bin/Reel Studio.app
open "bin/Reel Studio.app"
scripts/gen-project.sh && open ReelStudio.xcodeproj    # to work in Xcode
scripts/screenshot-tour.sh <folder>  # screenshots of every screen with demo data (sandboxed, see below)
scripts/acceptance.sh <folder>       # real-weight acceptance scenarios through the helper (≈ 1 h)
```

- **Signing.** The default is ad hoc (`-`). Set `REEL_STUDIO_SIGN_IDENTITY` to sign with a Developer ID; the
  identity is never written into the repository. The helper is signed first, then the app. The hardened runtime
  is off unless you pass `--hardened`. There's no notarisation and no sandbox (internal use).
- **Sharing a build.** `scripts/build-dmg.sh` makes a compressed disk image with the app, an `Applications`
  shortcut to drag it onto, and `Read Me First.txt` (from `Packaging/dmg/`). The name carries the version,
  commit (`-dirty` when the tree has uncommitted changes) and `arm64` (Apple silicon only). It mounts the image
  and checks the app's signature and build ID, and writes a `.sha256` next to it (`shasum -c` checks it). The
  build is ad hoc and not notarised, so recipients get a Gatekeeper warning the first time; the read-me
  explains Privacy & Security › Open Anyway or `xattr -dr com.apple.quarantine`. With
  `REEL_STUDIO_SIGN_IDENTITY` set, the image is signed with that identity too. `dist/` is not committed.
- **Build ID.** `scripts/build-app.sh` stamps one `REEL_STUDIO_BUILD_ID` into the app and the helper. If the app
  meets a helper from another build in `hello`, it restarts that helper.
- **No weights.** `build-app.sh` fails if the bundle contains `*.safetensors`, `*.gguf` or `*.npz` files, or any
  non-executable file over 50 MB. The two executables are about 50 MB each because MLX is linked statically.
- **MLX in the helper.** The SwiftPM resource bundle `mlx-swift_Cmlx.bundle` (with `default.metallib`) is copied
  into `GenerationService.xpc/Contents/Resources`. The hosted test `helperRunsMLXInItsOwnProcess` checks that MLX
  runs there (`ServiceInfo.mlxOK`). `build-app.sh` also fails if the helper bundle has no metallib.
- **Launch arguments** (useful for demos):
  - `-ReelStudioDemoBackend YES`: the helper makes synthetic clips (gradients, tones, previews,
    checkpoints) instead of running the model. In Debug builds you can also switch this on under
    Advanced › Use demo backend.
  - `-ReelStudioSandbox <folder>`: the queue, library, drafts, preferences and clips live in that folder instead
    of the user's.

## Architecture

```
Reel Studio.app (SwiftUI, no MLX calls)                      GenerationService.xpc (MLX)
┌──────────────────────────────────────────┐   NSXPC, JSON   ┌───────────────────────────────────────┐
│ AppModel ─ JobQueue (queue.json)          │  envelopes v1   │ GenerationServer: one job at a time,  │
│    │       QueueRunner ── GenerationClient ├───────────────▶│   seq-numbered events, memory sample  │
│    │       LibraryIndex (SwiftData)       │◀───────────────┤   every second, pause/cancel/terminal │
│    │       Exporter, Waveform, Captions    │  ServiceEvent   │ RealBackend: SanaPipeline.Generator   │
│  Screens: Compose · Structured · Queue ·  │                 │   (checkpoints, previews, resume),    │
│  Result · Library · Settings · menu bar   │                 │   rewriter (kept 5 min), conversion   │
└──────────────────────────────────────────┘                 │ DemoBackend: synthetic, for UI/tests  │
                                                             └───────────────────────────────────────┘
```

- **Packages.** `Packages/ReelStudioKit` holds the app logic without SwiftUI, in three targets:
  - `ReelStudioCore`: settings and the capability gate, estimates and ETA, the structured prompt model with
    upstream serialisation, captions/SRT, the persisted job queue and its runner, the SwiftData library over
    sidecars, the exporter, waveforms, licence copy, paths and preferences.
  - `GenerationXPC`: the wire protocol and the client.
  - `GenerationServer`: the helper's job runner and its backends.
  - `ReelStudioCore` and `GenerationXPC` import no MLX modules; `scripts/test.sh` checks this.
- **Helper lifetime.** The app owns the queue and the helper keeps no state, so a crashed or killed helper loses
  only the running job. The job is marked "Stopped: … during Denoise at 24.6 GB — likely out of memory", the next
  job starts on a fresh helper, and **Resume from step k** continues from the last checkpoint.
- **Pause.** After a denoising step the helper writes `checkpoint.safetensors` + `checkpoint.json` (atomically)
  into the job's folder. Pause throws, so the helper's model memory is freed. Resume reloads the latents and
  skips the noise draws already used (`NoiseStream.skip`), so the result is bit-identical to an uninterrupted
  run: there are tests at every step for both samplers, and A4 checks it with real weights.
- **Latent preview.** Each denoising step sends one small RGB image per latent frame (latent resolution,
  ≤ 140 KB). The colours come from a 128→3 projection that is fitted to the decoded frames of the first clip and
  stored in the model folder (`preview_projection.json`, keyed by the video VAE manifest). Until then the preview
  uses principal components.
- **Cache hit.** When the text features of a prompt come from the cache, the generator emits `.cacheHit(.textEncoder)`
  and the stepper shows "cached".

## Screens

| Screen | Where | What |
| --- | --- | --- |
| Compose | `App/ReelStudio/Compose` | Idea text (autosaved). The on-device rewriter preview shows its three sections, and what you saw is what runs. Token meter, recent clips, and an inspector with model (Fast 4 / Fast 8 / Quality 30), length 5/10/15 s gated by tier, frame 16:9 / 9:16 / Draft, seed + dice, sound on/off, a live time and peak-memory estimate, and Generate. |
| Structured | `Structured/StructuredEditorView.swift` | A timeline with draggable cuts (0.1 s snap, ≥ 0.5 s per shot) and a dialogue lane. Each shot has text; shot 1 has a style. Speakers S1… with voices; verbatim dialogue lines `<d>[Lang] …</d>`; Soundscape and Music with N/A toggles; the no-burned-in-subtitles option; a token meter (≤ 1,024); and the exact model prompt. Changing the length offers to rescale the cuts. |
| Generating / Queue | `Generating/GeneratingView.swift` | Stage stepper (skipped / cached / done · s), the latent preview with frame scrubber and playback, time left with seconds per step, GPU memory and memory pressure, pause after step and cancel, stopped/failed states with Resume from step k or Retry with lower memory, and the queue (reorder, delete). |
| Result | `Result/ResultView.swift` | AVKit player with captions from the dialogue (CC), shot strip and stereo waveform with cut markers (click or drag to seek), details (model, length, seed, time taken, stages, file, credits, H3 territory line), 4 variations, Quality re-run, edit and regenerate, Finder, collections, favourite, delete. |
| Export | `Result/ResultView.swift` (`ExportSheet`) | HEVC / H.264 (`.mp4`, AAC 48 kHz) or ProRes 422 (`.mov`, LPCM), optional WAV, sidecar JSON with `attribution` and `licences`, and SRT. The AI-generated disclosure is kept in the metadata. Clips made with H3 components show a territory reminder. |
| Library | `Library/LibraryGrid.swift` | A grid with thumbnails, badges (dialogue / score / ambience, mode, 9:16, demo), search over prompts, sorting, favourites, collections (drag clips onto a collection) and a rebuild from sidecars. |
| Settings | `Settings/SettingsView.swift` | **General**; **Models**: this Mac, a tier table, the model files with variant, size, licence (accept/withdraw), and download (adopts the HF cache), convert (a queued helper job) and ready status, plus change location; **Output**; **Licences**; **Advanced**: simulate tier, bits, memory limit, Force, VAE tiles/chunk, duration override, restart helper, and demo backend / crash helper in Debug. |
| Menu bar, About, first run | `Shell/` | The menu-bar extra shows the current job, stage, progress, time left, memory, pause/cancel, the queue count, open and quit. About has the working title, credits and the not-affiliated statement. First run shows this Mac's tier, the required models and the MiniMax H3 territory notice, which must be acknowledged. |

Keyboard: ⌘N new clip · ⌘↩ generate · ⇧⌘P pause after step · ⌘. cancel · ⌘E export · ⌘1/⌘2 idea/structured ·
Space play/pause.

Screenshots made with the demo backend are in the task artefacts as `phase4_*.png`.

## Licences in the app

- **MiniMax H3** (audio VAE, and the few-step model, which was distilled with it as teacher). The territory
  warning (not licensed in or into the US, EU, UK or South Korea, including showing or sharing clips there)
  appears in:
  - the first-run sheet, which must be acknowledged;
  - the acceptance sheet, as an orange callout with two required checkboxes;
  - the Models footer;
  - the Licences pane;
  - the Result credits;
  - the export sheet.

  The attribution "MiniMax H3" appears in About, in Result ("Sound: MiniMax H3 audio VAE") and in the exported
  sidecar's `attribution`.
- **LTX-2 Community** (video VAE) is accepted the same way. **Apache-2.0** (base model, Qwen text encoder and
  rewriter) is a notice and needs no acceptance.
- Acceptances are stored in the model store's `licences.json`, which `video25-cli` also uses. The full H3 and
  LTX texts are fetched at runtime and cached (`ModelStore.fetchLicenceText`), never committed. The repository
  `NOTICE` is bundled and shown in the Licences pane.

## Tests

| Suite | Count | What |
| --- | --- | --- |
| `SanaVideoMLXTests` | 58 | Phase 3, plus bit-identical resume at every step (few-step and base), `NoiseStream.skip`, and the step hook |
| `SanaPipelineTests` | 51 | Phase 3, plus pause/resume end to end, a denoised checkpoint that skips the transformer, mismatch rejection, file stems, event round trips, the preview projector, readiness/licences, the token counter and the cache-hit event |
| `ReelStudioCoreTests` | 31 | The upstream 15 s lighthouse prompt (parse, captions), serialise/parse round trip, timestamps, validation, retime/cuts, captions/SRT, the gate matrix (32/48 GB, missing models), calibration/ETA, queue persistence + `.bak` recovery, resume/retry, the runner with an in-process fake helper (order, pause/resume, helper crash → stopped → resume, cancel, duplicate events), export in all three codecs + WAV/SRT/sidecar, waveform, library import/filters/collections, licences, preferences |
| `GenerationXPCTests` | 7 | Over a real `NSXPCConnection` (anonymous listener): envelopes, hello/build mismatch, ordered events, busy refusal, cancel, pause → resume, connection loss |
| `ReelStudioHostedTests` | 3 (+7 opt-in) | Inside the app against the embedded helper: MLX runs in the helper, a job, pause/resume, `abort()` in the helper → a new helper. `AcceptanceTests` are the real-weight scenarios below, opt-in. |

## Acceptance with real weights (M4 Pro, 48 GB, 8-bit few-step model)

Run with `scripts/acceptance.sh` on 9–10 Dec 2026 through the app's embedded helper (`AcceptanceTests`), using the
8-bit few-step model from the default store. **All eight automated scenarios passed** (A2–A5, A7–A10). A1 and A6 were not
run separately; see the table. Raw numbers: `acceptance.jsonl` in the output folder.

**Timing caveat.** During the run the Mac had about 21 GB of swap in use and a VM plus other apps open. The
transformer stage took 844 s for A2, against 362 s for the same request in Phase 3 (`video25-cli`, idle machine).
Seconds per step varied between runs (173–301 s at 1344×768, 8-bit), so the times below are pessimistic and the
"≈ 7 min" target from the plan was not reproduced here. Memory figures are unaffected.

| # | Scenario | Result |
| --- | --- | --- |
| A1 | Launch, hardware card, Models | Partly. The hardware card reads "M4 Pro · 48 GB · 8-bit weights" and the Models screen is in `phase4_settings-models.png`, but that was taken in the demo sandbox. The app hasn't been opened on the real store with its CLI licence record; the acceptance runs did load every model from that store through the helper. |
| A2 | Rewriter preview → Fast 4, 5 s, 16:9, seed 42 | ✔ The preview took 21 s (model prompt 1,499 chars, with all three sections). Clip done in 969 s (text 15.6 s, denoise 844 s, audio 19 s, video 91 s). Peak GPU memory 24.6 GB. 4 latent previews. ETA after step 2 was 352 s against 609 s actual (−42 %: **outside ±25 %**, see caveat). |
| A3 | Structured, 2 shots (cut 00:03.000), S1 line, Music N/A | ✔ The prompt has `[Shot 2] At 00:03.000, the camera cuts to`. The caption cue starts at 3 s and the shot starts are [0, 3]. Stereo waveform (2 channels). 1,159 s, peak 24.7 GB, ETA error +14 %. |
| A4 | Pause after step 2 → resume, compared with A2 | ✔ Paused at the step-3 checkpoint (pause takes effect after the running step). The helper's footprint went from 31.2 GB to 0.1 GB. Resume skipped the cached text features, and the **latents are byte-identical to A2's**. |
| A5 | `abort()` in the helper during denoise → resume | ✔ The app saw the interruption, and a new helper started (new pid). It resumed from the step-2 checkpoint and finished in 152 s (Draft size). |
| A6 | Close the window during generation | Not run as a separate scenario. The menu-bar extra shows stage, progress, time left and memory (`phase4_menu-bar.png`, demo backend). Jobs run in the helper and the app stays alive with no windows (unless "keep running when closed" is turned off). Closing the window mid-job is a manual check for Review. |
| A7 | Simulated 32 GB tier | ✔ The gate picks 4-bit + experimental, Quality is off, 15 s is off, and 10 s is allowed only at Draft size. 5 s Fast 4 in 611 s with peak **16.3 GB** (limit 21 GB). |
| A8 | 9:16, 1 s | ✔ 768×1344 portrait MP4 in 167 s, peak 21.2 GB, ETA error −4 %. |
| A9 | Export A3 to every format | ✔ HEVC `hvc1` + AAC 48 kHz (+ WAV), H.264 `avc1` + AAC 48 kHz, ProRes 422 `apcn` + LPCM 48 kHz. Each also has a sidecar JSON and SRT, and keeps the AI-generated disclosure comment. |
| A10 | Variation (seed 43) of A2 | ✔ The text encoder reported a **cache hit** ("cached", 0 s) and the rewrite was skipped. One variation run, as the plan allows (1,060 s). |

## Known gaps

- **ETA accuracy.** The plan wants ±25 % after step 2. Results were −42 % (A2), +14 % (A3), −35 % (A7), −4 % (A8)
  and +19 % (A10) on a machine that was swapping. Step 1 includes the model load, and later steps vary under
  memory pressure. The ETA could smooth over more steps and use calibration history; it should be measured
  again on an idle machine.
- **Times.** They have not been checked against the ≈ 7 min / ≈ 8 min targets on an idle machine (see the caveat
  above).
- **P2 items not done:**
  - an H3-free audio toggle (the base model isn't downloaded here);
  - a "Verify…" button for model files;
  - an HF token Keychain field (the token is read from the environment or the HF cache);
  - ETA calibration from history beyond the per-hardware estimate.
- **Collections drag and drop** works on the sidebar, but there is no multi-select drag.
- **Signing.** Builds are ad hoc only. Developer ID + hardened runtime (`--hardened`) is wired up but untested
  because there is no identity on this machine, and there is no notarisation.
- **Accessibility and localisation** were not reviewed: the app is English only, with no explicit VoiceOver labels.
- **Latent preview colours** come from principal components until the first decoded clip fits the projection.
  Early previews are therefore false-colour.
