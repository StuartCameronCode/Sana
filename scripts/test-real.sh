#!/usr/bin/env bash
# Real-weight smoke tests against the Python goldens (Release). Needs ~/Models/sana-video25-mlx (fewstep-8bit,
# audio_vae, video_vae), the HF text encoder, and goldens from Tools/python/make_goldens.py.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export TEST_RUNNER_VIDEO25_REAL_WEIGHTS=1
[[ -n "${VIDEO25_GOLDENS:-}" ]] && export TEST_RUNNER_VIDEO25_GOLDENS="$VIDEO25_GOLDENS"
CONFIGURATION=Release "$ROOT/scripts/test.sh" SanaPipeline -only-testing:SanaPipelineTests/RealWeightSmokeTests "$@"
rc=$?
grep -E "^(noise|text prompt|DiT|audio VAE|video VAE|spatial tiles)" "$ROOT/.build/test-SanaPipeline.log" | grep -v "tap [1-4]:" || true
exit $rc
