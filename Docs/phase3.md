# Phase 3: Swift core (`SanaVideoMLX`, `SanaPipeline`, `video25-cli`)

Status of the MLX Swift port of the SANA-Video 2.5 Python MLX reference (`sana_mlx/`, Sana `fork/main` @ `d896290`).
Internal experiment. No weights, goldens or clips are in this repository.

## Build and test

SwiftPM on the command line cannot build MLX's Metal shaders, so everything goes through `xcodebuild`:

```sh
scripts/test.sh                 # unit + parity tests on the tiny fixtures, both packages (Debug)
scripts/test.sh SanaVideoMLX -only-testing:SanaVideoMLXTests/PythonMLXParityTests
scripts/build-cli.sh            # Release build → bin/video25-cli (+ the MLX metallib bundle)
scripts/test-real.sh            # real weights vs Python goldens (Release; see below)
```

`scripts/test.sh` runs suites serially (`-parallel-testing-enabled NO`): several AVAssetWriters and MLX graphs at
once starved the MP4 writer in tests. The app runs one generation at a time anyway.

## Layout

| Package | What |
| --- | --- |
| `Packages/SanaVideoMLX` (depends on mlx-swift only) | DiT vision + audio towers and joint model, samplers, audio VAE (BigVGAN), LTX video VAE (temporal chunks + spatial tiles), weight loading / quantization / conversion, Qwen3 text model with hidden-state taps, AV prompt format. |
| `Packages/SanaPipeline` | `Generator` (rewrite → text → denoise → audio → video + MP4; events, cancellation, one model in memory at a time), `MemoryGuard` + tier presets + estimator, text-feature cache, `MP4Writer` (AVAssetWriter), `ModelStore` + `HFDownloader`, `PromptRewriter` (mlx-swift-lm), tokenizers (swift-transformers), `video25-cli`. |

## Python → Swift map

| Python (`sana_mlx/`) | Swift |
| --- | --- |
| `layers.py` | `SanaVideoMLX/Layers/` (SDPA, norms, MLP, embeddings, RoPE) |
| `video2.py` | `DiT/Vision.swift` |
| `video25.py` | `DiT/SanaVideo25Model.swift` |
| `sampler.py` | `Sampling/Samplers.swift` |
| `weights.py`, `tools/mlx/convert_*` | `Weights/DiTWeights.swift`, `DiTConverter.swift`, `VAEConverters.swift` |
| `audio_vae.py` | `AudioVAE/AudioDecoder.swift` |
| `video_vae.py` | `VideoVAE/Decoder3d.swift`, `VideoDecoder.swift` (+ spatial tiles, Swift-only) |
| `text_encoder.py` | `Text/Qwen3TextModel.swift` (+ `SanaPipeline/Text/Tokenizers.swift`, `Cache/TextFeatureCache.swift`) |
| `prompt.py` | `Text/AVPrompt.swift`, `PromptConstants.swift`, `SanaPipeline/Text/PromptRewriter.swift` |
| `pipeline.py`, `media.py` | `SanaPipeline/Generator.swift`, `Media/MP4Writer.swift` |
| `hub.py` | `SanaPipeline/Models/ModelStore.swift`, `HFDownloader.swift` |
| `inference_sana_video25_mlx.py` | `video25-cli generate` |

## CLI

```sh
bin/video25-cli info                     # chip, memory, GPU budget, tier
bin/video25-cli estimate --duration 10   # per-stage time / peak memory, and whether it fits
bin/video25-cli models status            # sources (HF cache adopted), converted dirs, licence records
bin/video25-cli models accept            # record acceptance of the MiniMax H3 and LTX-2 licences (shows them first)
bin/video25-cli models download|convert|verify
bin/video25-cli rewrite --prompt "..."   # plain prompt → structured AV prompt (Qwen3-4B, MLX 4-bit)
bin/video25-cli generate --prompt "..." --prompt-mode fast --steps 4 --codec h264 --save-latents
bin/video25-cli bench --bits 8           # one transformer pass, random inputs
```

`generate` prints the estimate, then stage / step / chunk progress; Ctrl-C cancels (no partial MP4 is kept). Output:
`NNNN_seedS.mp4` (H.264 or HEVC, 32 kHz stereo AAC 192 kbit/s, "AI-generated" metadata comment), `.txt` (the model
prompt) and `.json` sidecar (request, per-stage seconds and peak GB, versions, device).

H3/LTX-licensed components (few-step DiT, audio VAE, video VAE) refuse to load without a licence record
(`models accept` or `generate --accept-licences`). `--no-audio` / `--h3-free` needs the base model.

## Test results

### Tiny fixtures (`scripts/test.sh`)

`SanaVideoMLX`: module I/O within 1e-5 of PyTorch, full forward within 1e-3, Swift vs Python MLX forward ≈ 2e-6;
noise bit-identical on the fixture shapes; sigma grids exact; sampler runs within 2e-4 of Python MLX (few-step 2e-5,
base with CFG 7e-5: rounding drift that compounds over steps, the single forward agrees to 2e-6); Python-quantized
directories load; converter round trips; audio VAE within 1e-4 of PyTorch; video VAE within 1e-4 of Diffusers,
chunk outputs and block sizes identical to Python; text taps within 1e-4; prompt constants verbatim.

`SanaPipeline`: tiny end-to-end (few-step and base/H3-free, rewrite stage, multi-prompt), pipeline latents equal a
direct sampler call, cancellation during denoising and during VAE (no MP4 left), feature cache, MP4 writer (both
codecs, interleaved AV, video-only, metadata), memory guard and tiers, downloader (resume, restart on 200 / ETag
change, checksum mismatch deletes, token only to huggingface.co), store (HF-cache adoption, licence refusal,
manifests).

### Real weights vs Python goldens (`scripts/test-real.sh`)

Goldens: `Tools/python/make_goldens.py` → `~/Models/sana-video25-mlx/goldens/swift-smoke-v1/` (few-step 8-bit,
4 steps, seed 42, 1 s at 384×672, demo prompt). Measured on the M4 Pro (48 GB):

| Check | Result | Plan target |
| --- | --- | --- |
| Token ids (3 prompts) | identical | identical |
| Text features | mask identical; tap 6 cosine ≥ 0.99998; tap 36 cosine 0.99964–0.99987 (rel RMS 1.6–2.7%) | 0.9999 / 1e-2 |
| Initial noise | max diff 3e-8 (1 ulp) | bit-identical |
| DiT one call | video cosine 0.99929 (rel RMS 3.8%); audio 0.99999 (0.5%) | — |
| DiT 4 steps | video cosine 0.98970 (rel RMS 14%); audio 0.99996 (1%) | 0.9999 / 1e-2 |
| Audio VAE on golden latents | SNR 238 dB | ≥ 60 dB |
| Video VAE on golden latents | identical (PSNR capped at 200 dB) | ≥ 45 dB |
| Spatial tiles 16/4 vs untiled (real latents) | 45.7 dB (8/2: 37.8 dB) | ≥ 40 dB |
| DiT 4 steps, 1 s 384×672 | Swift 22.2 s, Python 21.5 s | — |

**Why some plan targets are relaxed.** mlx-swift 0.33.1 bundles the same MLX core as the Python wheel (0.32.5) but
compiles its own Metal kernels, so some results differ by 1 ulp (the noise's `erfinv`). The bf16 model amplifies
any rounding flip, and the video tower much more than the audio tower. `Tools/python/noise_floor.py` measures Python
against itself after a 1e-6 relative input perturbation: one call video cosine 0.99943 (rel RMS 3.4%), audio 0.99999
(0.5%); 4 steps video cosine 0.990–0.992 (rel RMS 13–14%), audio 0.99994–0.99996 (~1%). Swift vs Python sits inside
that band, so the ≥ 0.9999 target (which assumed bit-identical kernels) is replaced by thresholds just outside the
measured floor (see `RealWeightSmokeTests.swift`). The VAEs, being float32/feed-forward, match exactly.

### Full-size end-to-end (M4 Pro, 48 GB)

`video25-cli generate --steps 4 --bits 8 --prompt-mode fast --seed 42 --codec h264 --save-latents` with the first
demo prompt, against the Python CLI with the same flags:

| Stage | Swift | Python |
| --- | --- | --- |
| Text encoder | 2.3 s, 8.2 GB | — |
| Transformer (4 steps, 8-bit) | 362.2 s, 24.6 GB | 374.5 s, 24.6 GB |
| Audio VAE | 2.3 s, 3.4 GB | 1.5 s, 3.4 GB |
| Video VAE (chunks 4/2/8) | 41.3 s, 7.2 GB | 41.2 s, 6.7 GB |
| **Total** | **408 s** | **438 s** (#2) |

Output: H.264 1344×768, 120 frames at 24 fps, 5.0 s of 32 kHz stereo AAC, the disclosure comment, `.txt` and JSON
sidecar. `Tools/python/compare_latents.py`: video latents cosine 0.9945 (rel RMS 10.5%), audio latents cosine 0.99997
(0.8%), decoded frames PSNR 31.4 dB between the two MP4s, waveform SNR 32.5 dB. Within the bf16 noise floor above;
frames 0/60/119 of both runs are visually indistinguishable.

### 32 GB tier and rewrite mode

`generate --tier 32 --steps 4 --prompt-mode rewrite --codec hevc` (4-bit, 21 GB limit, VAE chunks 2/2/8 with
spatial tiles): rewrite 3.9 s / 3.0 GB, transformer 354.9 s / 16.1 GB, audio VAE 1.4 s, video VAE 125.9 s / 3.1 GB,
486 s total; a correct 120-frame HEVC clip. Tiles cost ~3× decoder time for less than half the peak memory.

### Other measurements

| | Swift | Python (#2) |
| --- | --- | --- |
| Rewriter (Qwen3-4B 4-bit) | load 0.6 s, rewrite 4.1 s, peak 3.0 GB | ~3 GB |
| `bench` (8-bit, one pass, 5 s 1344×768) | 89.0 s, peak 23.6 GB | 89–123 s per pass |

### Bugs found by the real runs

- The MP4 writer stalled with HEVC near the end of a clip: all audio was written but the audio track was not marked
  finished, so AVAssetWriter's interleaving held back the last video frames. The track is now finished as soon as
  its last sample is written (and the writer throws after 30 s without progress instead of hanging).
- `bench` built random text features with the caption width instead of the text-feature width.

## Known gaps

- Swift and Python agree to the bf16 noise floor, not bit for bit (see above).
- The base (30-step) model is untested at full size: its checkpoint isn't downloaded (H3-free path tested on tiny
  models only, as in #2).
- No latent preview or `mx.compile` tuning (Phase 4 / later).

## Licences

Code: Apache-2.0 port of NVIDIA's Sana (see `NOTICE`); the Qwen3 text model is adapted from mlx-swift-lm (MIT).
Models (downloaded on the user's Mac, never bundled): MiniMax H3 Community Licence (few-step DiT, audio VAE),
LTX-2 Community Licence (video VAE), Apache-2.0 (base DiT, Qwen text encoder and rewriter).
