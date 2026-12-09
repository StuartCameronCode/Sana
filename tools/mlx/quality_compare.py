# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Compare clips generated with different weight precisions (same prompts and seeds) against a reference run.

    python tools/mlx/quality_compare.py --runs bf16=out/bf16 8bit=out/8bit 4bit=out/4bit --reference bf16 \\
        --out_dir artefacts/quality --report artefacts/quality/metrics.json

Each run directory holds ``NNNN_seedS.mp4`` plus ``.latents.safetensors`` (``--save_latents``). Reports the
final-latent cosine, decoded-frame PSNR/SSIM (from the MP4s), and audio SNR, log-mel distance and loudness
(from the saved float waveforms), and writes contact sheets and spectrograms as PNG for visual inspection.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def read_frames(path):
    import av

    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def box(x, k=8):
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a, b):
    """Mean SSIM on luma with an 8x8 box window."""

    def luma(x):
        return x.astype(np.float64) @ np.array([0.299, 0.587, 0.114])

    x, y = luma(a), luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx_, my = box(x), box(y)
    vx, vy, cxy = box(x * x) - mx_**2, box(y * y) - my**2, box(x * y) - mx_ * my
    return float((((2 * mx_ * my + c1) * (2 * cxy + c2)) / ((mx_**2 + my**2 + c1) * (vx + vy + c2))).mean())


def log_mel(wave, sr=32000, n_fft=1024, hop=256, mels=80):
    window = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(wave, n_fft)[::hop] * window
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    hz = np.linspace(0, sr / 2, power.shape[-1])
    mel = 2595 * np.log10(1 + hz / 700)
    edges = np.linspace(mel[0], mel[-1], mels + 2)
    bank = np.maximum(0, np.minimum((mel[None] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                                    (edges[2:, None] - mel[None]) / (edges[2:, None] - edges[1:-1, None])))  # fmt: skip
    return np.log10(power @ bank.T + 1e-8)


def rms_db(wave):
    return float(20 * np.log10(np.sqrt((wave.astype(np.float64) ** 2).mean()) + 1e-12))


def cosine(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def contact_sheet(rows, labels, path, frames=6):
    from PIL import Image, ImageDraw

    picks = np.linspace(0, len(rows[0]) - 1, frames).astype(int)
    h, w = rows[0].shape[1] // 4, rows[0].shape[2] // 4
    sheet = Image.new("RGB", (w * frames + 90, h * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (clip, label) in enumerate(zip(rows, labels)):
        draw.text((4, r * h + h // 2), label, fill="black")
        for c, index in enumerate(picks):
            sheet.paste(Image.fromarray(clip[index]).resize((w, h)), (90 + c * w, r * h))
    sheet.save(path)


def spectrograms(waves, labels, path):
    from PIL import Image, ImageDraw

    images = []
    for wave in waves:
        spec = log_mel(wave.mean(0))[:, ::-1].T  # mels x time, low frequencies at the bottom
        spec = np.clip((spec - spec.max() + 8) / 8, 0, 1)
        images.append((spec * 255).astype(np.uint8))
    h, w = images[0].shape
    sheet = Image.new("L", (w + 90, (h + 4) * len(images)), 255)
    draw = ImageDraw.Draw(sheet)
    for r, (image, label) in enumerate(zip(images, labels)):
        sheet.paste(Image.fromarray(image), (90, r * (h + 4)))
        draw.text((4, r * (h + 4) + h // 2), label, fill=0)
    sheet = sheet.resize((sheet.width * 2, sheet.height * 2))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="label=directory")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    import mlx.core as mx

    runs = dict(r.split("=", 1) for r in args.runs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in Path(runs[args.reference]).glob("*.mp4"))
    report = []
    for name in names:
        data = {}
        for label, folder in runs.items():
            mp4 = Path(folder) / f"{name}.mp4"
            if not mp4.exists():
                continue
            latents = mx.load(str(Path(folder) / f"{name}.latents.safetensors"))
            sidecar = json.loads((Path(folder) / f"{name}.json").read_text())
            data[label] = {
                "frames": read_frames(mp4),
                "video": np.array(latents["video"].astype(mx.float32)),
                "audio": np.array(latents["audio"].astype(mx.float32)),
                "waveform": np.array(latents["waveform"]) if "waveform" in latents else None,
                "sidecar": sidecar,
            }
        ref = data[args.reference]
        for label, d in data.items():
            row = {"clip": name, "run": label, "total_s": d["sidecar"]["total_seconds"],
                   "stages": {s["name"]: [s["seconds"], s["peak_gb"]] for s in d["sidecar"]["stages"]}}  # fmt: skip
            if d["waveform"] is not None:
                row["audio_rms_dbfs"] = round(rms_db(d["waveform"]), 2)
            if label != args.reference:
                per_frame = [psnr(a, b) for a, b in zip(d["frames"], ref["frames"])]
                row.update(
                    video_latent_cosine=round(cosine(d["video"], ref["video"]), 4),
                    audio_latent_cosine=round(cosine(d["audio"], ref["audio"]), 4),
                    psnr_mean_db=round(float(np.mean(per_frame)), 2),
                    psnr_min_db=round(float(np.min(per_frame)), 2),
                    ssim_mean=round(float(np.mean([ssim(a, b) for a, b in zip(d["frames"][::8], ref["frames"][::8])])), 4),
                )  # fmt: skip
                if d["waveform"] is not None and ref["waveform"] is not None:
                    err = d["waveform"] - ref["waveform"]
                    row["audio_snr_db"] = round(
                        10 * np.log10((ref["waveform"] ** 2).mean() / max((err**2).mean(), 1e-20)), 2
                    )
                    row["log_mel_l1"] = round(float(np.abs(log_mel(d["waveform"].mean(0)) - log_mel(ref["waveform"].mean(0))).mean()), 3)  # fmt: skip
            report.append(row)
            print(json.dumps(row), flush=True)
        labels = list(data)
        contact_sheet([data[l]["frames"] for l in labels], labels, out_dir / f"{name}_frames.png")
        waves = [data[l]["waveform"] for l in labels if data[l]["waveform"] is not None]
        if waves:
            spectrograms(
                waves, [l for l in labels if data[l]["waveform"] is not None], out_dir / f"{name}_spectrogram.png"
            )
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
