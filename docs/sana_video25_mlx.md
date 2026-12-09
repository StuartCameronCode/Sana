# SANA-Video 2.5 on Apple silicon (MLX)

`sana_mlx/` is an [MLX](https://github.com/ml-explore/mlx) port of the SANA-Video 2.5 joint video–audio transformer
and its samplers, for Macs with Apple silicon. It is the first phase of a native macOS port: it proves that the
16.92B-parameter transformer runs on a Mac, measures how fast, and serves as the parity-tested reference for a Swift
implementation. The text encoder (Qwen3-VL-4B) and the two VAE decoders are not ported yet, so this phase does not
produce MP4 files.

> **Status:** experimental, internal. Tested on an M4 Pro (48 GB) MacBook Pro with MLX 0.32.5.

## What is ported

| Part | PyTorch | MLX |
| --- | --- | --- |
| Vision tower (SANA-Video 2.0 14B: gated linear attention, softmax anchors, Attention Residuals, Wan 3-D RoPE) | `diffusion/model/nets/sana_video2*.py` | `sana_mlx/video2.py` |
| Audio transformer, AV cross-attention, few-step time-gap embedders | `diffusion/model/nets/sana_video25.py` | `sana_mlx/video25.py` |
| Base sampler (30 steps, CFG with rescale) and few-step sampler (8 or 4 steps) | `diffusion/scheduler/sana_video25_sampler.py` | `sana_mlx/sampler.py` |
| Shared layers (norms, RoPE, SDPA backends, embedders) | `diffusion/model/nets/sana_blocks.py`, `norms.py` | `sana_mlx/layers.py` |
| Checkpoint loading, quantization, MLX weight files | — | `sana_mlx/weights.py` |

`sana_mlx` does not import PyTorch. The PyTorch model is used only to create test fixtures and reference outputs.

Differences from the PyTorch code:

- RoPE tables are computed in float64 with NumPy and applied in float32 (PyTorch uses complex float64).
- Noise comes from `mx.random`: runs are reproducible on MLX but do not reproduce CUDA random streams.
- The text keys/values of every cross-attention layer are computed once per prompt (`model.encode_text`) and reused
  at every sampling step.
- `layers.set_sdpa_mode("chunked")` splits the softmax attention over query chunks. At head dim 256 the fused path in
  MLX 0.32 materialises the full score matrix; chunking bounds that memory (see below).

## Setup

Use a separate environment: the main requirements target CUDA.

```bash
python -m venv .venv-mlx
.venv-mlx/bin/pip install -r requirements-mlx.txt
```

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

## Licences

The MLX code is Apache-2.0 like the rest of this repository. The weights keep their own licences:

| Weights | Licence |
| --- | --- |
| SANA-Video 2.5 base model | Apache-2.0 |
| SANA-Video 2.5 few-step model (distilled with MiniMax-H3 as teacher), MiniMax-H3 audio VAE | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE): its territory excludes the EU, UK, South Korea and the US, including use or display of outputs there; outputs must not be used to improve other AI models |
| LTX-2.x video VAE | LTX-2 Community License (Lightricks): organisations with annual revenue of US$10M or more need a paid licence except for non-commercial research, testing and evaluation |
| Qwen3-VL-4B-Instruct | Apache-2.0 |

Converted or quantized weights are derivatives and carry the same terms: keep them on your own machine.
