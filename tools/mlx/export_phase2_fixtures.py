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

"""Export PyTorch reference outputs of tiny Phase 2 components (text model, audio VAE decoder, LTX-2 video VAE
decoder) for the MLX parity tests. Needs CPU PyTorch, transformers>=4.57 and diffusers>=0.37.

    python tools/mlx/export_phase2_fixtures.py --out tests/mlx_port/fixtures/phase2_tiny.safetensors
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Small configurations; the MLX tests rebuild the same modules from the JSON stored in the fixture metadata.
TINY_TEXT = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    rms_norm_eps=1e-6,
    vocab_size=97,
    max_position_embeddings=512,
    rope_theta=5000000.0,
    tie_word_embeddings=True,
    rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True},
)
TINY_TEXT_LAYERS = (1, 2, 3)
TINY_AUDIO = dict(
    encoder_dim=4,
    encoder_rates=(2, 2, 5),
    latent_dim=16,
    latent_channels=4,
    num_attention_heads=2,
    decoder_dim=16,
    decoder_rates=(5, 2, 2),
    decoder_kernel_sizes=(9, 4, 4),
    resblock_kernel_sizes=(3, 7),
    resblock_dilation_sizes=((1, 3, 5), (1, 3, 5)),
    latents_mean=[0.1, -0.2, 0.3, 0.0],
    latents_std=[1.0, 0.5, 2.0, 1.5],
)
TINY_VIDEO = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=8,
    block_out_channels=(8, 8, 16, 16),
    decoder_block_out_channels=(8, 16, 16, 32),
    layers_per_block=(1, 1, 1, 1, 1),
    decoder_layers_per_block=(1, 1, 2, 1, 1),
    decoder_spatio_temporal_scaling=(True, True, True, True),
    decoder_inject_noise=(False, False, False, False, False),
    upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
    upsample_residual=(False, True, False, False),
    upsample_factor=(2, 2, 1, 2),
    patch_size=4,
    decoder_causal=False,
    decoder_spatial_padding_mode="zeros",
)


def text_fixture(torch, out):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    torch.manual_seed(0)
    model = Qwen3VLTextModel(Qwen3VLTextConfig(**TINY_TEXT)).eval()
    with torch.no_grad():
        for p in model.parameters():  # non-trivial norms
            if p.ndim == 1:
                p.add_(torch.randn_like(p) * 0.2)
    ids = torch.randint(0, TINY_TEXT["vocab_size"], (1, 12))
    with torch.no_grad():
        hidden = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    for k, v in model.state_dict().items():
        out[f"text.weight.model.language_model.{k}"] = v
    out["text.input_ids"] = ids[0].int()
    out["text.taps"] = torch.cat([hidden[i] for i in TINY_TEXT_LAYERS], -1)[0]


def audio_fixture(torch, out):
    from export_parity_fixtures import torch_reference

    torch_reference()  # registers the light-weight diffusion package stubs
    from diffusion.model.audio_vae.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

    torch.manual_seed(1)
    vae = AutoencoderKLMiniMaxH3Audio(**TINY_AUDIO).eval()
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith(("weight_g", "alpha", "beta", "bias")):
                p.copy_(torch.randn_like(p) * 0.3 + (1.0 if name.endswith("weight_g") else 0.0))
        latents = torch.randn(2, TINY_AUDIO["latent_channels"], 7)
        waveform = vae.decode(latents).sample
    for k, v in vae.state_dict().items():
        if k.startswith(("decoder.", "dec_in_proj.")):
            out[f"audio.weight.{k}"] = v
    out["audio.latents"] = latents
    out["audio.waveform"] = waveform


def video_fixture(torch, out):
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video

    torch.manual_seed(2)
    vae = AutoencoderKLLTX2Video(**TINY_VIDEO).eval()
    with torch.no_grad():
        vae.latents_mean.copy_(torch.randn(8) * 0.1)
        vae.latents_std.copy_(torch.rand(8) + 0.5)
        for frames, name in ((3, "short"), (5, "long")):
            z = torch.randn(1, TINY_VIDEO["latent_channels"], frames, 2, 2)
            out[f"video.latents_{name}"] = z
            out[f"video.decoded_{name}"] = vae.decode(z).sample
    for k, v in vae.state_dict().items():
        if k.startswith("decoder.") or k in ("latents_mean", "latents_std"):
            out[f"video.weight.{k}"] = v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(REPO / "tests/mlx_port/fixtures/phase2_tiny.safetensors"))
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file

    out = {}
    text_fixture(torch, out)
    audio_fixture(torch, out)
    video_fixture(torch, out)
    meta = {
        "text": json.dumps({"config": TINY_TEXT, "layers": TINY_TEXT_LAYERS}),
        "audio": json.dumps(TINY_AUDIO),
        "video": json.dumps(TINY_VIDEO),
    }
    save_file({k: v.detach().float().contiguous() for k, v in out.items()}, args.out, metadata=meta)
    print(f"Saved {len(out)} tensors to {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
