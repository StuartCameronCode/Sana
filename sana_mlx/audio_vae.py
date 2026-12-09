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

"""MiniMax-H3 audio VAE decoder in MLX (port of ``diffusion/model/audio_vae``; decode path only).

Decoding is ``dec_in_proj`` (1x1 Conv1d) followed by a BigVGAN generator: transposed-convolution upsamplers, AMP
residual blocks with alias-free SnakeBeta activations (2x Kaiser-sinc up/down-sampling), and a final clamp. The
encoder and its causal-attention ``pre_block`` are not needed for generation and are not ported.

Layout is channels-last ``(B, L, C)``. Weight norm is folded at conversion (``convert_state``). The weights are
float32: the original model card notes that the stack degrades audibly in bfloat16.
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SAMPLE_RATE = 32000
HOP_LENGTH = 800
DEFAULT_SOURCE = "MiniMaxAI/MiniMax-H3"  # audio_vae/ subfolder
DEFAULT_DIR = "~/Models/sana-video25-mlx/audio_vae"


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> np.ndarray:
    """NumPy copy of the Kaiser-windowed sinc low-pass filter (the checkpoint stores the same values)."""
    half_size = kernel_size // 2
    attenuation = 2.285 * (half_size - 1) * math.pi * (4 * half_width) + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0
    window = np.kaiser(kernel_size, beta)
    if kernel_size % 2 == 0:
        time = np.arange(-half_size, half_size) + 0.5
    else:
        time = np.arange(kernel_size) - half_size
    filter_ = 2 * cutoff * window * np.sinc(2 * cutoff * time)
    return (filter_ / filter_.sum()).astype(np.float32)


def edge_pad(x: mx.array, left: int, right: int) -> mx.array:
    parts = [mx.repeat(x[:, :1], left, axis=1)] if left else []
    parts.append(x)
    if right:
        parts.append(mx.repeat(x[:, -1:], right, axis=1))
    return mx.concatenate(parts, axis=1) if len(parts) > 1 else x


class Conv1d(nn.Module):
    """Conv1d with PyTorch padding semantics; weight (O, K, I)."""

    def __init__(self, cin, cout, kernel, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.weight = mx.zeros((cout, kernel, cin))
        if bias:
            self.bias = mx.zeros((cout,))
        self.stride, self.padding, self.dilation = stride, padding, dilation

    def __call__(self, x):
        y = mx.conv1d(x, self.weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return y + self.bias if "bias" in self else y


class ConvTranspose1d(nn.Module):
    """ConvTranspose1d with PyTorch semantics; weight (O, K, I)."""

    def __init__(self, cin, cout, kernel, stride, padding):
        super().__init__()
        self.weight = mx.zeros((cout, kernel, cin))
        self.bias = mx.zeros((cout,))
        self.stride, self.padding = stride, padding

    def __call__(self, x):
        return mx.conv_transpose1d(x, self.weight, stride=self.stride, padding=self.padding) + self.bias


class SnakeBeta(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = mx.zeros((channels,))
        self.beta = mx.zeros((channels,))

    def __call__(self, x):
        alpha, beta = mx.exp(self.alpha), mx.exp(self.beta)
        return x + (1.0 / (beta + 1e-9)) * mx.square(mx.sin(alpha * x))


class UpSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.ratio, self.kernel_size = ratio, kernel_size
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * ratio + (kernel_size - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel_size - ratio + 1) // 2
        self.filter = mx.array(kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, kernel_size))

    def __call__(self, x):
        channels, length = x.shape[-1], x.shape[1]
        x = edge_pad(x, self.pad, self.pad)
        weight = mx.broadcast_to(self.filter[None, :, None], (channels, self.kernel_size, 1))
        y = self.ratio * mx.conv_transpose1d(x, weight, stride=self.ratio, groups=channels)
        return y[:, self.pad_left : y.shape[1] - self.pad_right]


class LowPassFilter1d(nn.Module):
    def __init__(self, cutoff, half_width, stride, kernel_size):
        super().__init__()
        even = kernel_size % 2 == 0
        self.pad_left, self.pad_right = kernel_size // 2 - int(even), kernel_size // 2
        self.stride, self.kernel_size = stride, kernel_size
        self.filter = mx.array(kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def __call__(self, x):
        channels = x.shape[-1]
        x = edge_pad(x, self.pad_left, self.pad_right)
        weight = mx.broadcast_to(self.filter[None, :, None], (channels, self.kernel_size, 1))
        return mx.conv1d(x, weight, stride=self.stride, groups=channels)


class DownSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.lowpass = LowPassFilter1d(0.5 / ratio, 0.6 / ratio, ratio, kernel_size)

    def __call__(self, x):
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.act = SnakeBeta(channels)
        self.upsample = UpSample1d()
        self.downsample = DownSample1d()

    def __call__(self, x):
        return self.downsample(self.act(self.upsample(x)))


class AMPBlock(nn.Module):
    def __init__(self, channels, kernel, dilations):
        super().__init__()
        self.convs1 = [Conv1d(channels, channels, kernel, dilation=d, padding=(kernel * d - d) // 2) for d in dilations]
        self.convs2 = [Conv1d(channels, channels, kernel, padding=(kernel - 1) // 2) for _ in dilations]
        self.activations = [Activation1d(channels) for _ in range(2 * len(dilations))]

    def __call__(self, x):
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, self.activations[::2], self.activations[1::2]):
            x = conv2(act2(conv1(act1(x)))) + x
        return x


class BigVGANDecoder(nn.Module):
    def __init__(self, in_channels, initial, rates, kernels, resblock_kernels, resblock_dilations):
        super().__init__()
        self.num_kernels = len(resblock_kernels)
        self.conv_pre = Conv1d(in_channels, initial, 7, padding=3)
        self.ups = [
            [ConvTranspose1d(initial // 2**i, initial // 2 ** (i + 1), k, r, (k - r) // 2)]
            for i, (r, k) in enumerate(zip(rates, kernels))
        ]
        self.resblocks = []
        for i in range(len(rates)):
            channels = initial // 2 ** (i + 1)
            for kernel, dilation in zip(resblock_kernels, resblock_dilations):
                self.resblocks.append(AMPBlock(channels, kernel, tuple(dilation)))
        self.activation_post = Activation1d(channels)
        self.conv_post = Conv1d(channels, 1, 7, padding=3, bias=False)

    def __call__(self, x, eval_stages: bool = False):
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up[0](x)
            blocks = self.resblocks[i * self.num_kernels : (i + 1) * self.num_kernels]
            residual = blocks[0](x)
            for block in blocks[1:]:
                residual = residual + block(x)
            x = residual / self.num_kernels
            if eval_stages:
                mx.eval(x)
        x = self.conv_post(self.activation_post(x))
        return mx.clip(x, -1.0, 1.0)


class AudioDecoder(nn.Module):
    """``dec_in_proj`` + BigVGAN; ``decode`` maps normalized stereo latents (B, T, 64) to waveforms (B, 2, T * hop)."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        latent_channels, latent_dim = config.get("latent_channels", 32), config.get("latent_dim", 2048)
        self.dec_in_proj = Conv1d(latent_channels, latent_dim, 1)
        self.decoder = BigVGANDecoder(
            latent_dim,
            config.get("decoder_dim", 1024),
            tuple(config.get("decoder_rates", (5, 5, 2, 2, 2, 2, 2))),
            tuple(config.get("decoder_kernel_sizes", (9, 9, 4, 4, 4, 4, 4))),
            tuple(config.get("resblock_kernel_sizes", (3, 7, 11))),
            tuple(tuple(d) for d in config.get("resblock_dilation_sizes", ((1, 3, 5),) * 3)),
        )
        self.latent_channels = latent_channels
        self.hop_length = math.prod(config.get("decoder_rates", (5, 5, 2, 2, 2, 2, 2)))
        self.sample_rate = config.get("sampling_rate", SAMPLE_RATE)
        self._mean = mx.array(config["latents_mean"], dtype=mx.float32)
        self._std = mx.array(config["latents_std"], dtype=mx.float32)

    def decode_mono(self, latents: mx.array) -> mx.array:
        """Denormalized mono latents (B, T, C) -> waveforms (B, T * hop)."""
        x = self.decoder(self.dec_in_proj(latents.astype(mx.float32)), eval_stages=True)
        return x[..., 0]

    def decode(self, latents: mx.array, num_samples: Optional[int] = None) -> mx.array:
        """Normalized stereo latents (B, T, 2 * C) -> waveform (B, 2, T * hop), like ``StereoAudioVAE.decode``."""
        b, t, _ = latents.shape
        c = self.latent_channels
        z = latents.astype(mx.float32).reshape(b, t, 2, c).transpose(0, 2, 1, 3).reshape(b * 2, t, c)
        z = z * self._std + self._mean
        waveform = self.decode_mono(z).reshape(b, 2, -1)
        return waveform[..., :num_samples] if num_samples is not None else waveform

    @classmethod
    def from_pretrained(cls, path: str = DEFAULT_DIR) -> "AudioDecoder":
        path = os.path.expanduser(path)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"{path} not found; run tools/mlx/convert_audio_vae.py first.")
        config = json.loads((Path(path) / "config.json").read_text())
        model = cls(config)
        model.load_weights(str(Path(path) / "model.safetensors"), strict=True)
        mx.eval(model.parameters())
        return model


def fold_weight_norm(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``torch.nn.utils.weight_norm`` with ``dim=0``: w = g * v / ||v||, the norm over every axis but the first."""
    norm = np.sqrt((v.astype(np.float64) ** 2).sum(axis=tuple(range(1, v.ndim)), keepdims=True))
    return (g.astype(np.float64) * v / norm).astype(np.float32)


def convert_state(state: Dict[str, np.ndarray], config: dict) -> Dict[str, np.ndarray]:
    """PyTorch decoder state dict (``decoder.*``, ``dec_in_proj.*``) -> MLX ``AudioDecoder`` weights."""
    out = {}
    transposed = {f"decoder.ups.{i}.0." for i in range(len(config.get("decoder_rates", (5, 5, 2, 2, 2, 2, 2))))}
    for key, value in state.items():
        if not key.startswith(("decoder.", "dec_in_proj.")):
            continue
        value = np.asarray(value, dtype=np.float32)
        if key.endswith("weight_v"):
            continue
        if key.endswith("weight_g"):
            base = key[: -len("weight_g")]
            value, key = fold_weight_norm(value, np.asarray(state[base + "weight_v"], np.float32)), base + "weight"
        if key.endswith(".filter"):
            out[key] = value.reshape(-1)
        elif key.endswith(".weight") and value.ndim == 3:
            prefix = key[: -len("weight")]
            # Conv1d (O, I, K) -> (O, K, I); ConvTranspose1d (I, O, K) -> (O, K, I).
            out[key] = value.transpose(1, 2, 0) if prefix in transposed else value.transpose(0, 2, 1)
        else:
            out[key] = value
    return out


def save(weights: Dict[str, np.ndarray], config: dict, out_dir: str) -> None:
    out_dir = Path(os.path.expanduser(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "model.safetensors"), {k: mx.array(v) for k, v in weights.items()})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
