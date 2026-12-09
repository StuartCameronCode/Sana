# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Real-weight check of the MLX audio decoder against the PyTorch MiniMax-H3 audio VAE (float32, CPU).

    python tools/mlx/check_audio_vae.py --seconds 2 --report audio_vae_check.json

Also times a stereo decode of ``--time_seconds`` of audio and reports peak memory. Needs CPU PyTorch + diffusers.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mlx_dir", default="~/Models/sana-video25-mlx/audio_vae")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--time_seconds", type=float, default=5.0)
    parser.add_argument("--latents", default=None, help="Optional .npy with normalized latents (T, 64) to decode.")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    import mlx.core as mx
    import numpy as np

    from sana_mlx.audio_vae import AudioDecoder

    mlx_model = AudioDecoder.from_pretrained(args.mlx_dir)
    rng = np.random.default_rng(0)
    frames = int(args.seconds * 40)
    latents = np.load(args.latents)[None] if args.latents else rng.standard_normal((1, frames, 64)).astype(np.float32)
    ours = np.array(mlx_model.decode(mx.array(latents)))

    import torch
    from export_parity_fixtures import torch_reference

    torch_reference()
    from diffusion.model.audio_vae import StereoAudioVAE

    ref_vae = StereoAudioVAE.from_pretrained("MiniMaxAI/MiniMax-H3")
    ref = ref_vae.decode(torch.from_numpy(latents)).numpy()
    del ref_vae
    error = ours - ref
    snr = 10 * np.log10((ref**2).mean() / max((error**2).mean(), 1e-30))
    report = {
        "frames": int(latents.shape[1]),
        "max_abs_error": float(np.abs(error).max()),
        "rms_error": float(np.sqrt((error**2).mean())),
        "snr_db": float(snr),
    }

    # Speed and memory for a full clip.
    z = mx.array(rng.standard_normal((1, int(args.time_seconds * 40), 64)).astype(np.float32))
    mx.eval(mlx_model.decode(z[:, :8]))
    mx.reset_peak_memory()
    start = time.time()
    mx.eval(mlx_model.decode(z))
    report.update(
        time_seconds=args.time_seconds,
        decode_s=round(time.time() - start, 2),
        peak_memory_gb=round(mx.get_peak_memory() / 1e9, 2),
    )
    print(json.dumps(report, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
