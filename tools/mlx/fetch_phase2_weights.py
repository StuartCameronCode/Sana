# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Download and convert everything the MLX pipeline needs, checking free disk first.

    python tools/mlx/fetch_phase2_weights.py                 # text encoder, VAEs, rewriter, few-step 8-bit DiT
    python tools/mlx/fetch_phase2_weights.py --bits 4        # also/instead the 4-bit few-step DiT
    python tools/mlx/fetch_phase2_weights.py --base          # the Apache-2.0 base model (H3-free mode), 8-bit

Only the needed subfolders are downloaded (the MiniMax-H3 repo is large: only audio_vae/ is fetched). Downloads
stay in the Hugging Face cache; converted weights go to ~/Models/sana-video25-mlx/. Nothing is deleted.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

GB = 1e9
NEEDED = {  # approximate download sizes
    "text_encoder": 8.9,
    "video_vae": 1.5,
    "audio_vae": 0.6,
    "rewriter": 2.3,
    "checkpoint": 33.9,
}


def free_gb(path="~"):
    return shutil.disk_usage(os.path.expanduser(path)).free / GB


def require(gigabytes, what):
    if free_gb() < gigabytes:
        sys.exit(f"Not enough free disk for {what}: {free_gb():.0f} GB free, {gigabytes:.0f} GB needed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bits", type=int, nargs="*", default=[8], choices=[8, 4])
    parser.add_argument("--base", action="store_true", help="Base model (needs >= 60 GB free before download).")
    parser.add_argument("--no_fewstep", action="store_true")
    parser.add_argument("--no_rewriter", action="store_true")
    args = parser.parse_args()

    from convert_audio_vae import convert as convert_audio
    from convert_video_vae import convert as convert_video
    from huggingface_hub import snapshot_download

    from sana_mlx.pipeline import CHECKPOINTS, MODELS_ROOT
    from sana_mlx.prompt import MLX_REWRITERS
    from sana_mlx.weights import convert_checkpoint

    root = Path(os.path.expanduser(MODELS_ROOT))
    print(f"Free disk: {free_gb():.0f} GB")
    require(sum(NEEDED[k] for k in ("text_encoder", "video_vae", "audio_vae", "rewriter")) + 5, "the encoders")
    snapshot_download("Efficient-Large-Model/SANA-Video_2.5", allow_patterns=["text_encoder/*"])
    if not (root / "video_vae/config.json").exists():
        convert_video(out=str(root / "video_vae"))
    if not (root / "audio_vae/config.json").exists():
        convert_audio(out=str(root / "audio_vae"))
    if not args.no_rewriter:
        snapshot_download(MLX_REWRITERS["small"])

    variants = ([] if args.no_fewstep else ["fewstep"]) + (["base"] if args.base else [])
    for variant in variants:
        if variant == "base":
            require(60, "the base model")
        for bits in args.bits:
            out = root / f"{variant}-{bits}bit"
            if (out / "config.json").exists():
                continue
            require(NEEDED["checkpoint"] + 20, f"the {variant} checkpoint and its {bits}-bit conversion")
            convert_checkpoint(CHECKPOINTS[variant], str(out), bits=bits)
            print(f"Converted {variant} to {out}")
    print(f"Done. Free disk: {free_gb():.0f} GB")


if __name__ == "__main__":
    main()
