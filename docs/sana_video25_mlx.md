# SANA-Video 2.5 on Apple silicon (MLX)

`sana_mlx/` is an [MLX](https://github.com/ml-explore/mlx) port of SANA-Video 2.5 for Macs with Apple silicon: the
joint video–audio transformer and its samplers (phase 1), plus the Qwen3-VL text encoder, the prompt rewriter, the
MiniMax-H3 audio decoder, the LTX-2.3 video decoder and an end-to-end command-line tool (phase 2). It turns a prompt
into an MP4 (1344×768, 24 fps H.264 with 32 kHz stereo AAC) without PyTorch, and serves as the parity-tested
reference for a native Swift implementation.

> **Status:** experimental, internal. Tested on an M4 Pro (48 GB) MacBook Pro with MLX 0.32.5.

## What is ported

| Part | PyTorch | MLX |
| --- | --- | --- |
| Vision tower (SANA-Video 2.0 14B: gated linear attention, softmax anchors, Attention Residuals, Wan 3-D RoPE) | `diffusion/model/nets/sana_video2*.py` | `sana_mlx/video2.py` |
| Audio transformer, AV cross-attention, few-step time-gap embedders | `diffusion/model/nets/sana_video25.py` | `sana_mlx/video25.py` |
| Base sampler (30 steps, CFG with rescale) and few-step sampler (8 or 4 steps) | `diffusion/scheduler/sana_video25_sampler.py` | `sana_mlx/sampler.py` |
| Shared layers (norms, RoPE, SDPA backends, embedders) | `diffusion/model/nets/sana_blocks.py`, `norms.py` | `sana_mlx/layers.py` |
| Checkpoint loading, quantization, MLX weight files | — | `sana_mlx/weights.py` |
| Text encoder: Qwen3-VL-4B language model, hidden states 6/12/18/24/30/36 | `diffusion/model/qwen/qwen3_vl_text.py` | `sana_mlx/text_encoder.py` (on `mlx-lm`'s `qwen3`) |
| Prompt formatting and rewriter (Qwen3-4B-Instruct-2507, 4-bit) | `diffusion/utils/av_prompt.py` | `sana_mlx/prompt.py` (on `mlx-lm`) |
| Audio VAE decoder (MiniMax-H3: BigVGAN with alias-free SnakeBeta) | `diffusion/model/audio_vae/` | `sana_mlx/audio_vae.py` |
| Video VAE decoder (LTX-2.3 Diffusers VAE) with chunked decoding | Diffusers `AutoencoderKLLTX2Video` | `sana_mlx/video_vae.py` |
| MP4 writing, staged pipeline, CLI | `inference_video_scripts/inference_sana_video25.py` | `sana_mlx/media.py`, `sana_mlx/pipeline.py`, `inference_video_scripts/inference_sana_video25_mlx.py` |

`sana_mlx` does not import PyTorch. The PyTorch model is used only to create test fixtures and reference outputs.

Differences from the PyTorch code:

- RoPE tables are computed in float64 with NumPy and applied in float32 (PyTorch uses complex float64).
- Noise comes from `mx.random`: runs are reproducible on MLX but do not reproduce CUDA random streams.
- The text keys/values of every cross-attention layer are computed once per prompt (`model.encode_text`) and reused
  at every sampling step.
- `layers.set_sdpa_mode("chunked")` splits the softmax attention over query chunks. At head dim 256 the fused path in
  MLX 0.32 materialises the full score matrix; chunking bounds that memory (see below).
- The text encoder encodes one prompt at a time without left padding (positions start at 0). Qwen's RoPE depends only
  on relative positions and padding is masked, so this equals the padded PyTorch call up to rounding (measured:
  3×10⁻⁶). With text only, Qwen3-VL's interleaved multimodal RoPE is exactly 1-D RoPE, so `mlx-lm`'s plain `qwen3`
  model runs it; the vision tower is not loaded.
- The video decoder decodes overlapping chunks of latent frames instead of the whole clip at once (see
  [Video decoding](#video-decoding)); the audio decoder runs in float32 as in PyTorch.
- The prompt rewriter is a 4-bit MLX build of the same model with greedy decoding; its wording can differ from CUDA.

## Setup

Use a separate environment: the main requirements target CUDA.

```bash
python -m venv .venv-mlx
.venv-mlx/bin/pip install -r requirements-mlx.txt
```

## Generate a clip (end to end)

```bash
# Once: download the text encoder, VAEs and rewriter, and convert the VAEs and the few-step DiT (8-bit).
python tools/mlx/fetch_phase2_weights.py                    # add --bits 8 4 for the 4-bit model too

# Few-step model, 4 steps, 5 s at 1344×768, prompt rewritten by Qwen3-4B (4-bit) first:
python inference_video_scripts/inference_sana_video25_mlx.py --fewstep --steps 4 \
    --prompt "A street drummer plays a fast rhythm on plastic buckets at a busy crossing"

# Structured prompts as given (no rewriter), 8-bit weights, latents saved for analysis:
python inference_video_scripts/inference_sana_video25_mlx.py --fewstep --steps 4 --bits 8 --prompt_mode fast \
    --txt_file asset/samples/sana_video25_demo.txt --save_latents

# 32 GB Mac (experimental): 4-bit weights under a 21 GB memory limit
python inference_video_scripts/inference_sana_video25_mlx.py --fewstep --steps 4 --bits 4 --memory_limit_gb 21 ...
```

The options mirror `inference_sana_video25.py` (`--fewstep`, `--steps`, `--duration`, `--prompt_mode`, `--rewriter`,
`--height`, `--width`, `--seed`, `--work_dir`), plus `--bits {16,8,4}` (16 = bf16 straight from the PyTorch checkpoint),
`--vae_chunk/--vae_context/--vae_blend`, `--memory_limit_gb`, `--save_latents` and `--no_audio` (below). Each clip
produces `NNNN_seedS.mp4`, the prompt the model saw (`.txt`) and a JSON sidecar with the settings, per-stage time and
peak memory, and versions. The MP4 carries an "AI-generated" comment in its metadata. Text features are cached in
`~/.cache/sana_mlx/text/` (`--no_text_cache` turns that off), so a new seed for the same prompt skips the encoder.

Stages run one after another, and each model is freed before the next loads: rewriter → text encoder → transformer
→ audio decoder → video decoder → MP4. `sana_mlx.pipeline.Video25Pipeline` is the Python API; its stage functions
and `components` factories are the shape the Swift port follows.

**Seeds do not reproduce CUDA outputs.** Noise comes from `mx.random`, so the same seed gives the same clip on MLX but
a different one from the PyTorch script. The rewriter's wording also differs (4-bit weights).

### H3-free mode (video only)

`--no_audio` (alias `--h3_free`) uses only weights outside the MiniMax H3 licence: the Apache-2.0 **base** model (30
steps with guidance; `--fewstep` is refused because the few-step model is distilled from MiniMax-H3), no audio
decoder, and a video-only MP4. The base model's audio stream is still denoised (it is part of the joint model) but
never decoded. The LTX-2 licence still applies to the video decoder. Get the base model with
`python tools/mlx/fetch_phase2_weights.py --base --no_fewstep` (34 GB download plus 18 GB converted).

### Video decoding

The LTX-2.3 decoder is non-causal: every 3-D convolution replicates the first and last frame in time. Decoding a 5 s
clip in one call (what the CUDA script does) needs 26.5 GB in MLX. `VideoDecoder.decode_iter` instead decodes chunks of
`--vae_chunk` latent frames (default 4), each with `--vae_context` extra latent frames on both sides (default 2) whose
output is dropped, and cross-fades `--vae_blend` pixel frames (default 8) at each join. Memory then no longer depends
on the clip length. The receptive field of the decoder is about 13 latent frames, so chunked output is close to, not
identical with, the one-call decode; see the measurements below. Inside each convolution the time axis is also
processed in slices (exact) to bound MLX's temporary buffers.

The decoder has no watermark or provenance feature. LTX-2's optional VideoSeal/AudioSeal marking lives in Lightricks'
`ltx-pipelines`, which neither the PyTorch nor the MLX SANA pipeline uses; nothing is added or removed.

## Convert a checkpoint

```bash
python tools/mlx/convert_sana_video25.py \
    --checkpoint hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5_fewstep.safetensors \
    --out ~/Models/sana-video25-mlx/fewstep-8bit --bits 8      # or --bits 4, or --bits 16 (bf16)
```

The converter streams the checkpoint one tensor at a time into ~2 GB shards, so it also runs on 32 GB Macs. Linear
layers inside the 80 transformer blocks are quantized (group size 64); embedders, final layers and norms stay in
bf16. Keep converted weights outside the repository.

## Run the transformer

```python
import mlx.core as mx
from sana_mlx import layers
from sana_mlx.sampler import FewStepSamplerConfig, initial_noise, sample_av_fewstep
from sana_mlx.weights import load_mlx

layers.set_sdpa_mode("chunked")
model = load_mlx("~/Models/sana-video25-mlx/fewstep-8bit")
text, mask = ...  # Qwen3-VL-4B hidden states (1, L, 15360) and mask (1, L); not ported yet
video, audio = initial_noise((1, 128, 16, 24, 42), (1, 200, 64), seed=0)  # 5 s at 1344×768
video, audio = sample_av_fewstep(model, video, audio, text, mask, fps=24, cfg=FewStepSamplerConfig(steps=4))
```

## Benchmark

`tools/mlx/benchmark_sana_video25.py` times one transformer pass and reports peak memory. Random weights give the same
speed and memory as real ones, so it needs no download:

```bash
python tools/mlx/benchmark_sana_video25.py --bits 8 --duration 5 --sdpa chunked            # full model
python tools/mlx/benchmark_sana_video25.py --bits 16 --layers 4                             # bf16 subset, extrapolated
python tools/mlx/benchmark_sana_video25.py --bits 4 --memory_limit_gb 21 --sdpa chunked    # 32 GB Mac budget
python tools/mlx/benchmark_sana_video25.py --model_dir ~/Models/sana-video25-mlx/fewstep-8bit
```

## Measured results (M4 Pro, 20-core GPU, 48 GB, 14" MacBook Pro, MLX 0.32.5)

All runs use 1344×768 at 24 FPS unless noted, a 512-token prompt, chunked SDPA and one transformer pass (video and
audio). Raw numbers: `mlx_benchmarks_m4pro.jsonl` in the task artefacts.

| Weights | Clip | Video tokens | Seconds per pass | Peak GPU memory | Weights in memory |
| --- | --- | ---: | ---: | ---: | ---: |
| 8-bit, full 40 layers | 5 s | 16,128 | 89–123 (5 passes; 118–140 fused) | 24.0 GB (30.6 GB fused) | 18.3 GB |
| 8-bit, full 40 layers | 10 s | 31,248 | 227 | 28.8 GB | 18.3 GB |
| 4-bit, full 40 layers, 21 GB limit (32 GB Mac) | 5 s | 16,128 | 86 | 15.6 GB | 10.0 GB |
| 4-bit, full 40 layers, 21 GB limit (32 GB Mac) | 10 s at 960×544 | 15,810 | 90 | 15.6 GB | 10.0 GB |
| bf16, 4 of 40 layers (extrapolated ×10) | 5 s | 16,128 | 78–81 | — | 33.8 GB (full model) |

- **Speed.** Pass time grows linearly with depth (8 layers 18.0 s, 16 layers 37.0 s, 8-bit). A pass costs about
  5×10¹⁴ FLOPs, so the port sustains about 4–5.5 TFLOP/s, roughly half to 60% of the GPU's peak. The spread between
  runs comes from heat on this laptop: short runs are faster than long ones by 10–30%. Quantized weights do not make
  passes faster at these token counts (matmuls are compute-bound): bf16 is about 5% faster than 8-bit and 4-bit is
  about as fast as 8-bit.
- **Planning estimate.** The plan assumed about 70 s per pass on the M4 Pro; the measurement is 1.3–1.75× slower.
- **Clip times (transformer only, 5 s at 1344×768, 8-bit):** few-step 4 steps ≈ 6–8 min, 8 steps ≈ 12–16 min; base
  sampler (58 passes with CFG) ≈ 1.5–2 h. Text encoding and VAE decoding come on top.
- **Attention.** At head dim 256 the fused MLX attention kernel materialises the score matrix: on four layers, peak
  memory is 15.1 GB fused and 8.5 GB chunked, at the same speed (7.8 s vs 8.1 s). Use chunked attention.
- **`mx.compile`** of the RoPE and modulation kernels made passes slower (9.0 s vs 7.8 s on four layers); it is off by
  default. Wiring memory (`mx.set_wired_limit`) made no consistent difference.
- **Conversion** of the 34 GB few-step checkpoint takes about 30 s and 2.3 GB of memory (8-bit: 18.3 GB on disk,
  4-bit: 10.0 GB).

### Accuracy with the real few-step checkpoint

`tools/mlx/check_real_weights.py` on a small latent (288 video tokens, 28 audio tokens), against PyTorch in float32.
Raw numbers: `mlx_real_weight_check.json` in the task artefacts.

| Check | Video | Audio |
| --- | --- | --- |
| Per-module parity, MLX float32 (9 modules: linear/softmax/cross attention, MLPs, audio attention, AV cross-attention) | max error ≤ 3×10⁻⁶ of the output scale | same |
| Full forward, bf16 weights | RMS error 1.0%, cosine 0.99995 | RMS error 2.5%, cosine 0.9997 |
| Full forward, 8-bit | RMS error 1.1%, cosine 0.99994 | RMS error 2.1%, cosine 0.9998 |
| Full forward, 4-bit | RMS error 6.6%, cosine 0.998 | RMS error 12.6%, cosine 0.992 |

The clean-latent estimate a few-step sampler keeps has 1.7% error with 8-bit weights and 10% with 4-bit. 8-bit is as
close to the float32 reference as bf16 is. 4-bit errors are much larger and must be judged on decoded clips before the
32 GB tier is more than experimental.

### Hardware tiers (transformer stage)

| Mac memory (default GPU budget) | Weights | Clips | Status |
| --- | --- | --- | --- |
| 32 GB (~21 GB) | 4-bit | 5 s at 1344×768, 10 s at 960×544 (15.6 GB peak) | **experimental**: fits, quality not yet judged on decoded clips |
| 48 GB (~40 GB) | 8-bit | 5 s and 10 s at 1344×768 (24.0 / 28.8 GB peak); 15 s not measured | supported |
| 64 GB or more | 8-bit or bf16 | up to 15 s; bf16 needs 34 GB for weights | not measured |

The text encoder (Qwen3-VL-4B, ~8 GB bf16) and the VAE decoders run before and after the transformer and are unloaded
in between; their memory is not in these figures.

## Tests

```bash
python -m pytest tests/mlx_port -q
```

The tests compare every ported module and the full forward of a tiny random-weight model (base and few-step) with
PyTorch outputs stored in `tests/mlx_port/fixtures/sana_video25_tiny.safetensors`, and check the sampler grids, CFG
rescale, quantization, weight conversion and save/load. They are skipped where MLX is not installed. To regenerate the
fixture (needs PyTorch on the CPU):

```bash
python tools/mlx/export_parity_fixtures.py
```

`tools/mlx/check_real_weights.py` repeats the comparison with a real checkpoint. Its PyTorch stage streams each
large layer's weights from disk, so the float32 reference needs only a few GB of memory.

Phase 2 adds `tests/mlx_port/fixtures/phase2_tiny.safetensors` (tiny Qwen3-VL text model from `transformers`, tiny
audio VAE from `diffusion/model/audio_vae`, tiny LTX-2 VAE from Diffusers; regenerate with
`python tools/mlx/export_phase2_fixtures.py`) and tests for the hidden-state taps, prefix removal and truncation,
weight-norm folding and the alias-free resampling, the video decoder (untiled, sliced convolutions, chunk
bookkeeping), MP4 writing, a tiny end-to-end pipeline (including H3-free mode), and that neither `sana_mlx` nor the
CLI imports `torch`. `test_prompt.py` checks that the prompt constants are identical to the PyTorch code's.

Real-weight checks (need CPU PyTorch, transformers and diffusers; outputs are JSON reports):

```bash
python tools/mlx/check_text_encoder.py --report text_encoder_check.json   # vs HF transformers fp32
python tools/mlx/check_audio_vae.py --report audio_vae_check.json         # vs the PyTorch MiniMax-H3 decoder
python tools/mlx/check_video_vae.py parity --report video_vae_parity.json # vs Diffusers, untiled
python tools/mlx/check_video_vae.py sweep --latents clip.latents.safetensors  # chunked vs one-call decode
python tools/mlx/quality_compare.py --runs bf16=out/bits16 8bit=out/bits8 4bit=out/bits4 --reference bf16 --out_dir q
```

## Licences

The MLX code is Apache-2.0 like the rest of this repository. The weights keep their own licences:

| Weights | Licence |
| --- | --- |
| SANA-Video 2.5 base model | Apache-2.0 |
| SANA-Video 2.5 few-step model (distilled with MiniMax-H3 as teacher), MiniMax-H3 audio VAE | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE): its territory excludes the EU, UK, South Korea and the US, including use or display of outputs there; outputs must not be used to improve other AI models |
| LTX-2.x video VAE | LTX-2 Community License (Lightricks): organisations with annual revenue of US$10M or more need a paid licence except for non-commercial research, testing and evaluation |
| Qwen3-VL-4B-Instruct | Apache-2.0 |

Converted or quantized weights are derivatives and carry the same terms: keep them on your own machine.
