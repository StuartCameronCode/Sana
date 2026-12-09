# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Real-weight checks of the MLX LTX-2.3 video decoder.

    # MLX vs PyTorch float32 (CPU, untiled) on a small latent
    python tools/mlx/check_video_vae.py parity --report video_vae_parity.json
    # Chunked vs untiled MLX decode: PSNR, peak memory and time for several (chunk, context, blend) settings
    python tools/mlx/check_video_vae.py sweep --latents run.latents.safetensors --report video_vae_sweep.json

``--latents`` takes a ``.safetensors`` file with a ``video`` latent (1, 128, T, H, W), as written by
``inference_sana_video25_mlx.py --save_latents``; without it, random latents of ``--shape`` are used.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def psnr(a, b):
    import numpy as np

    mse = float(((np.clip(a, -1, 1) - np.clip(b, -1, 1)) ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(4.0 / mse)  # signal range [-1, 1]


def load_latents(args):
    import mlx.core as mx

    if args.latents:
        return mx.load(args.latents)["video"].astype(mx.float32)
    return mx.random.normal(tuple(args.shape), key=mx.random.key(0))


def parity(args):
    import mlx.core as mx
    import numpy as np

    from sana_mlx.video_vae import VideoDecoder

    latents = load_latents(args)
    report = {"shape": list(latents.shape)}
    for name, folder, dtype in (("mlx_fp32", args.mlx_dir_fp32, mx.float32), ("mlx_bf16", args.mlx_dir, mx.bfloat16)):
        model = VideoDecoder.from_pretrained(folder)
        report[name] = np.array(model.decode(latents, dtype=dtype))[0]
        del model

    import torch
    from diffusers import AutoencoderKLLTX2Video

    vae = AutoencoderKLLTX2Video.from_pretrained(args.source, subfolder="vae", torch_dtype=torch.float32).eval()
    z = torch.from_numpy(np.array(latents))
    mean, std = vae.latents_mean.view(1, -1, 1, 1, 1), vae.latents_std.view(1, -1, 1, 1, 1)
    with torch.no_grad():
        ref = vae.decode(z * std / vae.config.scaling_factor + mean).sample[0].permute(1, 2, 3, 0).numpy()
    out = {"shape": report["shape"]}
    for name in ("mlx_fp32", "mlx_bf16"):
        ours = report[name]
        cosine = float((ours * ref).sum() / np.sqrt((ours**2).sum() * (ref**2).sum()))
        rel = float(np.sqrt(((ours - ref) ** 2).mean() / (ref**2).mean()))
        out[name] = {"psnr_db": psnr(ours, ref), "cosine": cosine, "relative_rms_error": rel}
    return out


def sweep(args):
    import mlx.core as mx
    import numpy as np

    from sana_mlx import video_vae
    from sana_mlx.video_vae import VideoDecoder

    video_vae.set_conv_budget(args.conv_budget_gb)
    model = VideoDecoder.from_pretrained(args.mlx_dir)
    latents = load_latents(args)
    rows = []

    def run(label, fn):
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.time()
        frames = fn()
        row = {"setting": label, "seconds": round(time.time() - start, 1),
               "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}  # fmt: skip
        print(json.dumps(row), flush=True)
        rows.append(row)
        return frames

    reference = None
    if not args.no_untiled:
        reference = run("untiled", lambda: np.array(model.decode(latents))[0])
    settings = (
        [tuple(int(v) for v in s.split(",")) for s in args.settings]
        if args.settings
        else list(itertools.product((2, 4), (1, 2), (0, 8)))
    )
    for chunk, context, blend in settings:
        frames = run(
            f"chunk={chunk},context={context},blend={blend}",
            lambda: np.concatenate(list(model.decode_iter(latents, chunk, context, blend))),
        )
        if reference is not None:
            rows[-1]["psnr_vs_untiled_db"] = round(psnr(frames, reference), 2)
            joins = [8 * s - 7 for s in range(chunk, latents.shape[2], chunk)]
            rows[-1]["psnr_at_joins_db"] = round(
                psnr(frames[[j for j in joins]], reference[[j for j in joins]]), 2
            ) if joins else None  # fmt: skip
            print(json.dumps(rows[-1]), flush=True)
    return {"shape": list(latents.shape), "conv_budget_gb": args.conv_budget_gb, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["parity", "sweep"])
    parser.add_argument("--mlx_dir", default="~/Models/sana-video25-mlx/video_vae")
    parser.add_argument("--mlx_dir_fp32", default="~/Models/sana-video25-mlx/video_vae_fp32")
    parser.add_argument("--source", default="Efficient-Large-Model/LTX-2.3-Diffusers")
    parser.add_argument("--latents", default=None)
    parser.add_argument("--shape", type=int, nargs=5, default=None)
    parser.add_argument("--settings", nargs="*", default=None, help="chunk,context,blend triples")
    parser.add_argument("--conv_budget_gb", type=float, default=0.75)
    parser.add_argument("--no_untiled", action="store_true")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    if args.shape is None:
        args.shape = [1, 128, 3, 6, 8] if args.mode == "parity" else [1, 128, 16, 24, 42]
    report = parity(args) if args.mode == "parity" else sweep(args)
    print(json.dumps(report, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
