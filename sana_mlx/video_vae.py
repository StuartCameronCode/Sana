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

"""LTX-2.3 video VAE decoder in MLX (port of Diffusers ``AutoencoderKLLTX2Video``'s decoder).

SANA-Video 2.5 decodes its latents with the LTX-2.3 Diffusers VAE (``Efficient-Large-Model/LTX-2.3-Diffusers``,
``vae/``). Its decoder is non-causal: every 3-D convolution replicates the first and the last frame in time and
zero-pads in space. The CUDA script decodes a clip in one call; on a Mac that needs too much memory, so
``VideoDecoder.decode_iter`` decodes overlapping chunks of latent frames (each with ``context`` extra latent frames
on both sides, whose output is discarded) and cross-fades ``blend`` pixel frames at each join. Inside every
convolution the time axis is also processed in slices (exact; it bounds MLX's im2col buffers).

Layout is channels-last ``(B, T, H, W, C)``; Conv3d weights are ``(O, kt, kh, kw, I)``. Module and parameter names
follow Diffusers, so the converter only transposes convolution weights.

The decoder has no watermark or provenance mechanism (LTX-2's optional VideoSeal/AudioSeal marking lives in
Lightricks' ``ltx-pipelines`` and is not used by SANA-Video); nothing is added or removed here.
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DEFAULT_SOURCE = "Efficient-Large-Model/LTX-2.3-Diffusers"  # vae/ subfolder
DEFAULT_DIR = "~/Models/sana-video25-mlx/video_vae"

# Transient memory of one MLX conv3d is about 18x its output (im2col); slices are sized against this budget.
_CONV_BUDGET_BYTES = [int(0.75e9)]


def set_conv_budget(gigabytes: float) -> None:
    """Memory budget for the temporary buffers of one 3-D convolution (smaller = more slices, same result)."""
    _CONV_BUDGET_BYTES[0] = int(gigabytes * 1e9)


def rms_norm_channels(x: mx.array, eps: float = 1e-8) -> mx.array:
    """Diffusers ``PerChannelRMSNorm`` (no parameters); the fused kernel accumulates in float32."""
    return mx.fast.rms_norm(x, None, eps)


class CausalConv3d(nn.Module):
    """``LTX2VideoCausalConv3d`` with ``kernel_size`` 3: edge frames replicated in time, zeros in space."""

    def __init__(self, cin: int, cout: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, kernel, padding=0)
        self.kernel = kernel

    def __call__(self, x: mx.array, causal: bool = False) -> mx.array:
        k = self.kernel
        if causal:
            x = mx.concatenate([mx.repeat(x[:, :1], k - 1, axis=1), x], axis=1)
        elif k > 1:
            p = (k - 1) // 2
            x = mx.concatenate([mx.repeat(x[:, :1], p, axis=1), x, mx.repeat(x[:, -1:], p, axis=1)], axis=1)
        return sliced_conv3d(x, self.conv.weight, self.conv.bias, k // 2)


def sliced_conv3d(x: mx.array, weight: mx.array, bias: mx.array, spatial_padding: int = 0) -> mx.array:
    """3-D convolution, valid in time and zero-padded in space, computed in slices of output frames that are
    evaluated one at a time."""
    kt = weight.shape[1]
    frames = x.shape[1] - kt + 1
    _, _, h, w, _ = x.shape
    padding = (0, spatial_padding, spatial_padding)
    per_frame = 18 * h * w * max(weight.shape[0], weight.shape[-1]) * x.dtype.size
    step = max(1, _CONV_BUDGET_BYTES[0] // max(per_frame, 1))
    if step >= frames:
        return mx.conv3d(x, weight, padding=padding) + bias
    outputs = []
    for start in range(0, frames, step):
        out = mx.conv3d(x[:, start : start + step + kt - 1], weight, padding=padding) + bias
        mx.eval(out)
        outputs.append(out)
    return mx.concatenate(outputs, axis=1)


class ResnetBlock3d(nn.Module):
    def __init__(self, cin: int, cout: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        cout = cout or cin
        self.conv1 = CausalConv3d(cin, cout)
        self.conv2 = CausalConv3d(cout, cout)
        if cin != cout:
            self.norm3 = nn.LayerNorm(cin, eps=eps, affine=True, bias=True)
            self.conv_shortcut = nn.Conv3d(cin, cout, 1)

    def __call__(self, x: mx.array, causal: bool = False) -> mx.array:
        h = self.conv1(nn.silu(rms_norm_channels(x)), causal)
        h = self.conv2(nn.silu(rms_norm_channels(h)), causal)
        if "norm3" in self:
            x = self.conv_shortcut(self.norm3(x))
        return h + x


def depth_to_space(x: mx.array, stride: Sequence[int]) -> mx.array:
    """Channels (c, st, sh, sw) -> time/height/width, then drop the first ``st - 1`` frames (Diffusers order)."""
    b, t, h, w, c = x.shape
    st, sh, sw = stride
    x = x.reshape(b, t, h, w, c // (st * sh * sw), st, sh, sw)
    x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, t * st, h * sh, w * sw, -1)
    return x[:, st - 1 :]


class Upsampler3d(nn.Module):
    def __init__(self, cin: int, stride, residual: bool = False, upscale_factor: int = 1):
        super().__init__()
        self.stride, self.residual, self.upscale_factor = tuple(stride), residual, upscale_factor
        self.conv = CausalConv3d(cin, cin * math.prod(stride) // upscale_factor)

    def __call__(self, x: mx.array, causal: bool = False) -> mx.array:
        y = depth_to_space(self.conv(x, causal), self.stride)
        if self.residual:
            r = depth_to_space(x, self.stride)
            y = y + mx.tile(r, (1, 1, 1, 1, math.prod(self.stride) // self.upscale_factor))
        return y


class MidBlock3d(nn.Module):
    def __init__(self, channels: int, layers: int, eps: float):
        super().__init__()
        self.resnets = [ResnetBlock3d(channels, eps=eps) for _ in range(layers)]

    def __call__(self, x, causal=False):
        for resnet in self.resnets:
            x = resnet(x, causal)
        return x


class UpBlock3d(nn.Module):
    def __init__(self, cin, cout, layers, eps, scale, upsample_type, residual, upscale_factor):
        super().__init__()
        if cin != cout:
            self.conv_in = ResnetBlock3d(cin, cout, eps)
        if scale:
            stride = {"spatial": (1, 2, 2), "temporal": (2, 1, 1), "spatiotemporal": (2, 2, 2)}[upsample_type]
            self.upsamplers = [Upsampler3d(cout * upscale_factor, stride, residual, upscale_factor)]
        self.resnets = [ResnetBlock3d(cout, eps=eps) for _ in range(layers)]

    def __call__(self, x, causal=False, eval_layers=False):
        if "conv_in" in self:
            x = self.conv_in(x, causal)
        for upsampler in self.get("upsamplers", []):
            x = upsampler(x, causal)
        for resnet in self.resnets:
            if eval_layers:
                mx.eval(x)
            x = resnet(x, causal)
        return x


def _tuple(value, n):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,) * n


class Decoder3d(nn.Module):
    """``LTX2VideoDecoder3d`` without timestep conditioning or noise injection (the LTX-2.3 VAE uses neither)."""

    def __init__(self, config: dict):
        super().__init__()
        layers = tuple(config["decoder_layers_per_block"])
        n = len(layers)
        if any(_tuple(config.get("decoder_inject_noise", False), n)) or config.get("timestep_conditioning"):
            raise NotImplementedError("Noise injection and timestep conditioning are not ported.")
        if config.get("decoder_spatial_padding_mode", "zeros") != "zeros":
            raise NotImplementedError("Only zero spatial padding is ported.")
        channels = tuple(reversed(config["decoder_block_out_channels"]))
        scaling = tuple(reversed(_tuple(config.get("decoder_spatio_temporal_scaling", True), n - 1)))
        layers = tuple(reversed(layers))
        residual = tuple(reversed(_tuple(config.get("upsample_residual", True), n - 1)))
        factor = tuple(reversed(config.get("upsample_factor", (2,) * (n - 1))))
        upsample_type = config.get("upsample_type")
        if upsample_type is None and "decoder_upsample_type" in config:  # see diffusion/model/builder.py
            upsample_type = tuple(reversed(config["decoder_upsample_type"]))
        eps = config.get("resnet_norm_eps", 1e-6)
        self.patch_size, self.causal = config.get("patch_size", 4), bool(config.get("decoder_causal", False))
        if config.get("patch_size_t", 1) != 1:
            raise NotImplementedError("patch_size_t > 1 is not ported.")

        out = channels[0]
        self.conv_in = CausalConv3d(config["latent_channels"], out)
        self.mid_block = MidBlock3d(out, layers[0], eps)
        self.up_blocks = []
        for i in range(len(channels)):
            cin, out = out // factor[i], channels[i] // factor[i]
            self.up_blocks.append(
                UpBlock3d(cin, out, layers[i + 1], eps, scaling[i], upsample_type[i], residual[i], factor[i])
            )
        self.conv_out = CausalConv3d(out, config.get("out_channels", 3) * self.patch_size**2)

    def __call__(self, z: mx.array, eval_blocks: bool = False) -> mx.array:
        """Latents (B, T, H, W, C) -> pixels (B, 8(T-1)+1, 32H, 32W, 3) in about [-1, 1]."""
        causal = self.causal
        x = self.mid_block(self.conv_in(z, causal), causal)
        for block in self.up_blocks:
            if eval_blocks:
                mx.eval(x)
            x = block(x, causal, eval_layers=eval_blocks)
        if eval_blocks:
            mx.eval(x)
        x = self.conv_out(nn.silu(rms_norm_channels(x)), causal)
        b, t, h, w, _ = x.shape
        p = self.patch_size
        x = x.reshape(b, t, h, w, -1, p, p)  # channel = c * p * p + i * p + j; pixel (h * p + j, w * p + i)
        return x.transpose(0, 1, 2, 6, 3, 5, 4).reshape(b, t, h * p, w * p, -1)


def pixel_range(start: int, stop: int, ratio: int = 8):
    """Global pixel frames [lo, hi] produced from latent frames [start, stop) decoded as one window."""
    return ratio * start, ratio * (stop - 1)


class VideoDecoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        self.decoder = Decoder3d(config)
        c = config["latent_channels"]
        self.latents_mean = mx.zeros((c,))
        self.latents_std = mx.ones((c,))
        self.scaling_factor = config.get("scaling_factor", 1.0)
        self.temporal_ratio = config.get("temporal_compression_ratio", 8)

    def denormalize(self, latents: mx.array) -> mx.array:
        """SANA latents (B, C, T, H, W) -> VAE latents (B, T, H, W, C): ``z * std / scaling_factor + mean``."""
        z = latents.transpose(0, 2, 3, 4, 1).astype(mx.float32)
        return z * self.latents_std / self.scaling_factor + self.latents_mean

    def decode(self, latents: mx.array, dtype=mx.bfloat16) -> mx.array:
        """Untiled decode (the CUDA behaviour): (B, C, T, H, W) -> (B, F, H', W', 3) float32 in about [-1, 1]."""
        return self.decoder(self.denormalize(latents).astype(dtype), eval_blocks=True).astype(mx.float32)

    def decode_iter(
        self, latents: mx.array, chunk: int = 4, context: int = 2, blend: int = 8, dtype=mx.bfloat16
    ) -> Iterator[np.ndarray]:
        """Decode overlapping chunks of ``chunk`` latent frames, each with ``context`` latent frames of extra input
        on both sides, and cross-fade ``blend`` pixel frames at each join. Yields float32 pixel blocks
        (F_i, H', W', 3) that concatenate to the full ``8(T-1)+1`` frames."""
        z = self.denormalize(latents).astype(dtype)
        total, ratio = z.shape[1], self.temporal_ratio
        pending = None  # the previous chunk's last frames, held back to blend with this chunk's context frames
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            lo_ctx, hi_ctx = max(0, start - context), min(total, stop + context)
            window_lo, _ = pixel_range(lo_ctx, hi_ctx, ratio)
            own_lo = 0 if start == 0 else ratio * start - ratio + 1
            own_hi = ratio * (stop - 1)
            overlap = min(blend, own_lo - window_lo) if pending is not None else 0
            pixels = self.decoder(z[:, lo_ctx:hi_ctx], eval_blocks=True)[0].astype(mx.float32)
            frames = np.array(pixels[own_lo - overlap - window_lo : own_hi + 1 - window_lo])
            del pixels
            if pending is not None:
                m = min(overlap, len(pending))
                if len(pending) > m:
                    yield pending[: len(pending) - m]
                frames = frames[overlap - m :]
                if m:
                    weights = (np.arange(1, m + 1, dtype=np.float32) / (m + 1))[:, None, None, None]
                    frames[:m] = pending[len(pending) - m :] * (1 - weights) + frames[:m] * weights
            if stop == total:
                yield frames
                pending = None
            else:
                keep = min(blend, len(frames))
                if len(frames) > keep:
                    yield frames[: len(frames) - keep]
                pending = frames[len(frames) - keep :]
            mx.clear_cache()

    @classmethod
    def from_pretrained(cls, path: str = DEFAULT_DIR) -> "VideoDecoder":
        path = os.path.expanduser(path)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{path} not found; run tools/mlx/convert_video_vae.py first.")
        config = json.loads((Path(path) / "config.json").read_text())
        model = cls(config)
        model.load_weights(str(Path(path) / "model.safetensors"), strict=True)
        mx.eval(model.parameters())
        return model


def convert_state(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Diffusers VAE state dict -> MLX ``VideoDecoder`` weights (decoder and latent statistics only)."""
    out = {}
    for key, value in state.items():
        if not (key.startswith("decoder.") or key in ("latents_mean", "latents_std")):
            continue
        value = np.asarray(value, dtype=np.float32)
        if value.ndim == 5:  # Conv3d (O, I, kt, kh, kw) -> (O, kt, kh, kw, I)
            value = value.transpose(0, 2, 3, 4, 1)
        out[key] = value
    return out


def save(weights: Dict[str, np.ndarray], config: dict, out_dir: str, dtype=mx.bfloat16) -> None:
    """Save converted weights; convolution and norm weights in ``dtype``, latent statistics in float32."""
    out_dir = Path(os.path.expanduser(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: mx.array(v) if k.startswith("latents_") else mx.array(v).astype(dtype) for k, v in weights.items()}
    mx.save_safetensors(str(out_dir / "model.safetensors"), arrays)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
