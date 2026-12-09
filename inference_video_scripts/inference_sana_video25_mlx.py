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

"""Text to video with synchronized audio using SANA-Video 2.5 on Apple silicon (MLX, no PyTorch).

python inference_video_scripts/inference_sana_video25_mlx.py --fewstep --steps 4 --bits 8 \\
    --prompt "A street drummer plays a fast rhythm on plastic buckets at a busy crossing"

Mirrors inference_sana_video25.py. Weights download on first use; the DiT is converted to 8- or 4-bit MLX
weights under ~/Models/sana-video25-mlx/ (see docs/sana_video25_mlx.md). --no_audio is the "H3-free" mode:
the Apache-2.0 base model, no MiniMax-H3 audio VAE, and a video-only MP4.

The few-step model and the audio VAE are under the MiniMax H3 Community License: do not use or show the
generated clips in the US, EU, UK or South Korea, and do not use them to train other models.
"""

import argparse
import functools
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sana_mlx.pipeline import GenerationConfig, Video25Pipeline, estimate  # noqa: E402
from sana_mlx.prompt import MLX_REWRITERS  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--txt_file", default=None, help="One prompt per line.")
    parser.add_argument(
        "--prompt_mode",
        choices=["rewrite", "fast"],
        default="rewrite",
        help="rewrite: expand prompts into the structured audio-video format with an LLM; fast: use them as given.",
    )
    parser.add_argument(
        "--rewriter",
        default="small",
        help=f"Prompt rewriter: {', '.join(f'{k} ({v})' for k, v in MLX_REWRITERS.items())}, or an MLX model id.",
    )
    parser.add_argument("--fewstep", action="store_true", help="Few-step model (8 or 4 steps, no guidance).")
    parser.add_argument("--steps", type=int, default=None, help="Default 30, or 8 with --fewstep (8 or 4).")
    parser.add_argument("--bits", type=int, choices=[16, 8, 4], default=8, help="16 = bf16 (~40 GB at 5 s).")
    parser.add_argument("--model_dir", default=None, help="Converted MLX transformer directory.")
    parser.add_argument("--checkpoint", default=None, help="PyTorch .safetensors (hf:// or local) to load/convert.")
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--duration", type=int, default=5, help="Seconds.")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work_dir", default="output/sana_video25_mlx_samples")
    parser.add_argument("--text_encoder", default=GenerationConfig.text_encoder)
    parser.add_argument("--no_text_cache", action="store_true", help="Do not reuse text features from disk.")
    parser.add_argument("--audio_vae", default=GenerationConfig.audio_vae)
    parser.add_argument("--video_vae", default=GenerationConfig.video_vae)
    parser.add_argument("--vae_chunk", type=int, default=GenerationConfig.vae_chunk, help="Latent frames/chunk.")
    parser.add_argument("--vae_context", type=int, default=GenerationConfig.vae_context)
    parser.add_argument("--vae_blend", type=int, default=GenerationConfig.vae_blend, help="Pixel frames.")
    parser.add_argument("--no_audio", "--h3_free", dest="no_audio", action="store_true",
                        help="H3-free: base model, no MiniMax audio VAE, video-only MP4.")  # fmt: skip
    parser.add_argument("--sdpa", choices=["chunked", "fused"], default="chunked")
    parser.add_argument("--memory_limit_gb", type=float, default=None, help="e.g. 21 to emulate a 32 GB Mac.")
    parser.add_argument("--save_latents", action="store_true")
    args = parser.parse_args(argv)
    if not args.prompt and not args.txt_file:
        parser.error("give --prompt or --txt_file")
    return args


def make_config(args) -> GenerationConfig:
    return GenerationConfig(
        fewstep=args.fewstep,
        steps=args.steps,
        bits=args.bits,
        model_dir=args.model_dir,
        checkpoint=args.checkpoint,
        duration=args.duration,
        fps=args.fps,
        height=args.height,
        width=args.width,
        seed=args.seed,
        prompt_mode=args.prompt_mode,
        rewriter=args.rewriter,
        text_encoder=args.text_encoder,
        text_cache=not args.no_text_cache,
        audio_vae=args.audio_vae,
        video_vae=args.video_vae,
        vae_chunk=args.vae_chunk,
        vae_context=args.vae_context,
        vae_blend=args.vae_blend,
        no_audio=args.no_audio,
        sdpa=args.sdpa,
        memory_limit_gb=args.memory_limit_gb,
        save_latents=args.save_latents,
    )


def main(argv=None):
    args = parse_args(argv)
    prompts = [args.prompt] if args.prompt else [line.strip() for line in open(args.txt_file) if line.strip()]
    try:
        cfg = make_config(args)
    except ValueError as error:
        sys.exit(f"error: {error}")
    guess = estimate(cfg)
    print(
        f"{len(prompts)} clip(s), {cfg.variant} {cfg.num_steps} steps, {cfg.bits}-bit, {cfg.width}x{cfg.height}, "
        f"{cfg.duration} s: transformer ~{guess['transformer_minutes']} min per clip on an M4 Pro, "
        f"~{guess['transformer_peak_gb']} GB peak"
    )
    log = functools.partial(print, flush=True)
    paths = Video25Pipeline(cfg, log=log)(prompts, os.path.expanduser(args.work_dir))
    print("\n".join(paths))


if __name__ == "__main__":
    main()
