#!/usr/bin/env python3
"""Compare two runs' saved latents (and optionally their MP4s): Swift (video25-cli --save-latents) vs Python
(inference_sana_video25_mlx.py --save_latents).

    python Tools/python/compare_latents.py SWIFT.latents.safetensors PYTHON.latents.safetensors [--mp4 A.mp4 B.mp4]

Prints the final video/audio latent cosine and rel. RMS, the waveform SNR, and (with --mp4, needs ffmpeg or
imageio-ffmpeg) the PSNR between decoded frames. No hard thresholds: see Docs/phase3.md for the noise floor.
"""

import argparse
import subprocess

import numpy as np


def load(path):
    import mlx.core as mx

    return {k: np.array(v.astype(mx.float32)) for k, v in mx.load(path).items()}


def cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()) / np.sqrt((b**2).mean()))


def frames(path, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float64) / 255


def main():
    p = argparse.ArgumentParser()
    p.add_argument("swift")
    p.add_argument("python")
    p.add_argument("--mp4", nargs=2)
    p.add_argument("--size", default="1344x768")
    a = p.parse_args()
    s, q = load(a.swift), load(a.python)
    for k in ("video", "audio"):
        print(f"{k:8s} latents: cosine {cos(s[k], q[k]):.6f}, rel RMS {rel(s[k], q[k]):.3e}")
    if "waveform" in s and "waveform" in q:
        n = min(s["waveform"].shape[-1], q["waveform"].shape[-1])
        d = s["waveform"][..., :n] - q["waveform"][..., :n]
        print(f"waveform SNR {10 * np.log10((q['waveform'][..., :n] ** 2).sum() / (d**2).sum()):.1f} dB")
    if a.mp4:
        w, h = map(int, a.size.split("x"))
        fa, fb = frames(a.mp4[0], w, h), frames(a.mp4[1], w, h)
        n = min(len(fa), len(fb))
        mse = ((fa[:n] - fb[:n]) ** 2).mean()
        print(f"frames {len(fa)} vs {len(fb)}; PSNR {10 * np.log10(1 / mse):.1f} dB")


if __name__ == "__main__":
    main()
