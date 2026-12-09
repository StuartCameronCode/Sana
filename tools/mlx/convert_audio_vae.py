# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Convert the MiniMax-H3 audio VAE decoder to MLX (weight norm folded, float32).

    python tools/mlx/convert_audio_vae.py --out ~/Models/sana-video25-mlx/audio_vae

The weights are under the MiniMax H3 Community License (territory excludes the US, EU, UK and South Korea);
the licence and notice files are copied next to the converted weights.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sana_mlx.audio_vae import DEFAULT_DIR, DEFAULT_SOURCE, convert_state, save  # noqa: E402


def convert(source: str = DEFAULT_SOURCE, out: str = DEFAULT_DIR) -> str:
    import mlx.core as mx
    import numpy as np
    from huggingface_hub import snapshot_download

    root = (
        Path(source)
        if Path(source).is_dir()
        else Path(snapshot_download(source, allow_patterns=["audio_vae/*", "LICENSE*", "NOTICE*"]))
    )
    folder = root / "audio_vae" if (root / "audio_vae").is_dir() else root
    config = json.loads((folder / "config.json").read_text())
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    state = {
        k: np.array(v.astype(mx.float32))
        for k, v in mx.load(str(folder / "diffusion_pytorch_model.safetensors")).items()
    }
    save(convert_state(state, config), config, out)
    out_dir = Path(out).expanduser()
    for notice in list(root.glob("LICENSE*")) + list(root.glob("NOTICE*")):
        shutil.copy(notice, out_dir / notice.name)
    print(f"Saved the audio decoder to {out_dir}")
    return str(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Hugging Face repo id or local folder.")
    parser.add_argument("--out", default=DEFAULT_DIR)
    args = parser.parse_args()
    convert(args.source, args.out)


if __name__ == "__main__":
    main()
