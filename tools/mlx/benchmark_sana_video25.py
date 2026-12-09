# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Measure the speed and memory of one SANA-Video 2.5 transformer pass in MLX.

Random weights give faithful speed and memory figures without downloading anything:

    # full 40-layer model, 8-bit, 1344×768, 5 s
    python tools/mlx/benchmark_sana_video25.py --bits 8 --duration 5
    # bf16 on a Mac that cannot hold all 34 GB: time 4 layers (one softmax anchor) and extrapolate to 40
    python tools/mlx/benchmark_sana_video25.py --bits 16 --layers 4
    # converted real weights
    python tools/mlx/benchmark_sana_video25.py --model_dir ~/Models/sana-video25-mlx/fewstep-8bit

Prints one JSON line per run (append it to a file with --json_out).
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlx.core as mx  # noqa: E402

from sana_mlx import layers  # noqa: E402
from sana_mlx.video25 import SanaVideo25Config, SanaVideo25Model  # noqa: E402
from sana_mlx.weights import load_mlx, quantize_model  # noqa: E402

FULL_DEPTH = 40


def device_info() -> dict:
    return mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()


def weight_bytes(model) -> tuple:
    """(bytes in transformer blocks, bytes elsewhere)."""
    from mlx.utils import tree_flatten

    block = other = 0
    for key, value in tree_flatten(model.parameters()):
        if ".blocks." in key:
            block += value.nbytes
        else:
            other += value.nbytes
    return block, other


def chip_name() -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return platform.processor() or "unknown"


def random_model(depth: int, bits: int, fewstep: bool, group_size: int = 64) -> SanaVideo25Model:
    cfg = SanaVideo25Config(fewstep=fewstep)
    cfg.vision.depth = cfg.audio.depth = depth
    model = SanaVideo25Model(cfg)
    model.set_dtype(mx.bfloat16)
    if bits < 16:
        quantize_model(model, bits=bits, group_size=group_size, eval_per_block=True)
    else:
        for block in list(model.video.blocks) + list(model.audio.blocks):
            mx.eval(block.parameters())
    mx.eval(model.parameters())
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", default=None, help="Converted MLX weights; default: random weights.")
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], default=8, help="Random weights only.")
    parser.add_argument("--layers", type=int, default=FULL_DEPTH, help="Random weights only: layer pairs to build.")
    parser.add_argument("--fewstep", action="store_true", help="Random weights only: add the time-gap embedders.")
    parser.add_argument("--duration", type=float, default=5)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--text_tokens", type=int, default=512)
    parser.add_argument("--sdpa", choices=["fused", "chunked"], default="chunked")
    parser.add_argument("--sdpa_chunk", type=int, default=2048)
    parser.add_argument("--compile", action="store_true", help="Fuse RoPE / modulation with mx.compile.")
    parser.add_argument("--no_layer_eval", action="store_true", help="Build one lazy graph for the whole pass.")
    parser.add_argument("--repeat", type=int, default=1, help="Timed passes after one warm-up pass.")
    parser.add_argument(
        "--memory_limit_gb", type=float, default=None, help="Simulate a smaller GPU budget (also wires it)."
    )
    parser.add_argument("--wired_gb", type=float, default=None, help="Wire this much GPU memory (mx.set_wired_limit).")
    parser.add_argument("--label", default="")
    parser.add_argument("--json_out", default=None)
    args = parser.parse_args()

    budget = device_info()["max_recommended_working_set_size"]
    wired = None
    if args.memory_limit_gb:
        limit = int(args.memory_limit_gb * 1024**3)
        mx.set_memory_limit(limit)
        wired = min(limit, budget)
    if args.wired_gb:
        wired = min(int(args.wired_gb * 1024**3), budget)
    if wired:
        mx.set_wired_limit(wired)
    layers.set_sdpa_mode(args.sdpa, args.sdpa_chunk)
    layers.set_compile(args.compile)

    start = time.time()
    if args.model_dir:
        model = load_mlx(os.path.expanduser(args.model_dir))
        mx.eval(model.parameters())
        meta = json.loads((Path(os.path.expanduser(args.model_dir)) / "config.json").read_text())
        bits = (meta.get("quantization") or {}).get("bits", 16)
        depth = model.config.vision.depth
    else:
        model = random_model(args.layers, args.bits, args.fewstep)
        bits, depth = args.bits, args.layers
    load_s = time.time() - start
    weights_gb = mx.get_active_memory() / 1e9
    block_bytes, other_bytes = weight_bytes(model)

    frames = int(args.duration * args.fps) // 8 + 1
    latent = (1, 128, frames, args.height // 32, args.width // 32)
    audio_tokens = int(args.duration * 40)
    tokens = math.prod(latent[2:])
    key = mx.random.key(0)
    k1, k2, k3 = mx.random.split(key, 3)
    video = mx.random.normal(latent, key=k1)
    audio = mx.random.normal((1, audio_tokens, 64), key=k2)
    text = mx.random.normal((1, args.text_tokens, 15360), key=k3).astype(mx.bfloat16)
    mask = mx.ones((1, args.text_tokens), dtype=mx.bool_)
    fps = mx.array([float(args.fps)])
    sigma_v, sigma_a = mx.array([0.9]), mx.array([0.8])
    extra = {}
    if model.fewstep:
        extra = dict(target_video_sigma=mx.zeros((1,)), target_audio_sigma=mx.zeros((1,)))
    encoded = model.encode_text(text, mask)
    rope = model.video.rope_tables(latent[2:])
    mx.eval(encoded, rope)
    del text

    def one_pass():
        out = model(
            video,
            audio,
            sigma_v,
            sigma_a,
            fps=fps,
            encoded_text=encoded,
            rope=rope,
            eval_each_layer=not args.no_layer_eval,
            **extra,
        )
        mx.eval(out)
        return out

    mx.reset_peak_memory()
    t0 = time.time()
    out = one_pass()
    warmup_s = time.time() - t0
    finite = bool(mx.all(mx.isfinite(out[0])).item())
    times = []
    for _ in range(args.repeat):
        t0 = time.time()
        one_pass()
        times.append(time.time() - t0)
    per_pass = min(times) if times else warmup_s
    peak_gb = mx.get_peak_memory() / 1e9
    scale = FULL_DEPTH / depth
    full_pass = per_pass * scale
    result = {
        "label": args.label,
        "chip": chip_name(),
        "memory_gb": round(device_info()["memory_size"] / 1e9, 1),
        "gpu_budget_gb": round(device_info()["max_recommended_working_set_size"] / 1e9, 1),
        "mlx": mx.__version__,
        "weights": "converted" if args.model_dir else "random",
        "bits": bits,
        "layers": depth,
        "fewstep": model.fewstep,
        "resolution": f"{args.width}x{args.height}",
        "duration_s": args.duration,
        "video_tokens": tokens,
        "audio_tokens": audio_tokens,
        "sdpa": args.sdpa,
        "compile": args.compile,
        "layer_eval": not args.no_layer_eval,
        "memory_limit_gb": args.memory_limit_gb,
        "wired_gb": round(wired / 1024**3, 1) if wired else None,
        "load_s": round(load_s, 1),
        "weights_gb": round(weights_gb, 2),
        "peak_gb": round(peak_gb, 2),
        "warmup_pass_s": round(warmup_s, 2),
        "pass_s": round(per_pass, 2),
        "finite_output": finite,
        "estimated_full_pass_s": round(full_pass, 1),
        "estimated_weights_gb_full_depth": round((other_bytes + block_bytes * scale) / 1e9, 2),
        "estimated_denoise_min": {
            "fewstep_4": round(4 * full_pass / 60, 1),
            "fewstep_8": round(8 * full_pass / 60, 1),
            "base_30_cfg": round(58 * full_pass / 60, 1),
        },
    }
    line = json.dumps(result)
    print(line)
    if args.json_out:
        with open(args.json_out, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
