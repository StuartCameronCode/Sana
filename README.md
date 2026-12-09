# video25-mac (working title: Reel Studio)

Internal experiment: a native macOS app that runs SANA-Video 2.5 (text → 1344×768 video with synchronized
stereo audio) on Apple silicon with [MLX Swift](https://github.com/ml-explore/mlx-swift).

Status: Phase 3 (Swift core packages and `video25-cli`), see [Docs/phase3.md](Docs/phase3.md). Planned in
Agent Bob task #1 of the Sana project ("SANA-Video 2.5 on macOS/MLX: feasibility, app design, and MLX transformer
spike").

```sh
scripts/test.sh          # tests on tiny fixtures (xcodebuild; SwiftPM can't build MLX's Metal shaders)
scripts/build-cli.sh     # bin/video25-cli
bin/video25-cli --help
```

Layout:

- `Packages/SanaVideoMLX` — MLX Swift port of the SANA-Video 2.5 transformer, samplers, audio and video
  decoders and weight loading, ported from the parity-tested Python reference (`sana_mlx/` in the Sana repo).
- `Packages/SanaPipeline` — stage orchestration, memory management, model store (download, convert, quantize).
- `ReelStudio` — SwiftUI app; `GenerationService` — XPC helper that runs generation.

Model weights are never committed or bundled: they are downloaded from Hugging Face on the user's Mac and are
subject to their own licences (MiniMax H3 Community Licence, LTX-2 Community Licence, Apache-2.0 for Qwen).
"Reel Studio" is a placeholder name; the app must not imply endorsement by NVIDIA or the model authors.
