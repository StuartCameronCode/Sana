# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Convert the LTX-2.3 Diffusers video VAE decoder (used by SANA-Video 2.5) to MLX.

    python tools/mlx/convert_video_vae.py --out ~/Models/sana-video25-mlx/video_vae [--dtype float32]

The weights are LTX-2.x weights (LTX-2 Community License: free for non-commercial research and evaluation at
organisations with US$10M+ revenue). Keep the converted files on your own machine.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sana_mlx.video_vae import DEFAULT_DIR, DEFAULT_SOURCE, convert_state, save  # noqa: E402

NOTICE = (
    "Converted from Efficient-Large-Model/LTX-2.3-Diffusers (vae/), LTX-2.x weights by Lightricks under the "
    "LTX-2 Community License (https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). Modified: decoder "
    "weights only, convolution layout transposed for MLX, dtype changed.\n"
)


def convert(source: str = DEFAULT_SOURCE, out: str = DEFAULT_DIR, dtype: str = "bfloat16") -> str:
    import mlx.core as mx
    import numpy as np
    from huggingface_hub import snapshot_download

    root = Path(source) if Path(source).is_dir() else Path(snapshot_download(source, allow_patterns=["vae/*"]))
    folder = root / "vae" if (root / "vae").is_dir() else root
    config = {k: v for k, v in json.loads((folder / "config.json").read_text()).items() if not k.startswith("_")}
    state = {
        k: np.array(v.astype(mx.float32))
        for k, v in mx.load(str(folder / "diffusion_pytorch_model.safetensors")).items()
    }
    save(convert_state(state), config, out, dtype=getattr(mx, dtype))
    out_dir = Path(out).expanduser()
    (out_dir / "NOTICE.txt").write_text(NOTICE)
    print(f"Saved the video decoder to {out_dir}")
    return str(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--out", default=DEFAULT_DIR)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = parser.parse_args()
    convert(args.source, args.out, args.dtype)


if __name__ == "__main__":
    main()
