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

"""Convert a SANA-Video 2.5 PyTorch checkpoint to MLX (bf16, 8-bit or 4-bit).

    python tools/mlx/convert_sana_video25.py \\
        --checkpoint hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5_fewstep.safetensors \\
        --out ~/Models/sana-video25-mlx/fewstep-8bit --bits 8

The few-step model is detected from its keys. The few-step weights and the audio VAE are subject to the
MiniMax H3 Community License (see docs/sana_video25_mlx.md); keep converted weights on your own machine.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlx.core as mx  # noqa: E402

from sana_mlx.weights import convert_checkpoint  # noqa: E402

DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Local .safetensors or hf://<owner>/<repo>/<file>.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], default=8, help="16 = no quantization.")
    parser.add_argument("--group_size", type=int, default=64)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument("--shard_gb", type=float, default=2.0)
    args = parser.parse_args()
    start = time.time()
    meta = convert_checkpoint(
        args.checkpoint,
        os.path.expanduser(args.out),
        bits=args.bits,
        group_size=args.group_size,
        dtype=DTYPES[args.dtype],
        shard_bytes=int(args.shard_gb * 1024**3),
    )
    kind = "few-step" if meta["config"]["fewstep"] else "base"
    print(
        f"Converted the {kind} model to {args.out}: {len(meta['files'])} files, {meta['bytes'] / 1e9:.2f} GB, "
        f"{time.time() - start:.0f} s, peak memory {mx.get_peak_memory() / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
