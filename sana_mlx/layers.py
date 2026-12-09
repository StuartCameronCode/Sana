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

"""Building blocks shared by the MLX port of SANA-Video 2.5.

Parameter names follow the PyTorch modules, so a PyTorch state dict loads with almost no remapping
(see ``sana_mlx.weights``). ``nn.Sequential`` stacks are plain lists here, which keeps their ``.0`` / ``.2`` keys.
"""

import math
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# ----------------------------------------------------------------------------- attention backend

# Chunked by default: at head dim 256 (the anchor layers) MLX 0.32 materialises the full score matrix, so the
# fused call costs several GB more at full resolution for the same speed (docs/sana_video25_mlx.md).
_SDPA = {"mode": "chunked", "chunk": 2048}


def set_sdpa_mode(mode: str = "chunked", chunk: int = 2048) -> None:
    """``fused``: one ``mx.fast.scaled_dot_product_attention`` call. ``chunked``: split the queries into chunks
    of ``chunk`` tokens, which bounds memory if the fused kernel is unavailable for a head size and MLX falls
    back to materialising the attention scores. Sequences of at most ``chunk`` queries always use one call."""
    if mode not in ("fused", "chunked"):
        raise ValueError(f"Unknown SDPA mode {mode!r}.")
    _SDPA.update(mode=mode, chunk=int(chunk))


def get_sdpa_mode() -> dict:
    return dict(_SDPA)


def sdpa(q: mx.array, k: mx.array, v: mx.array, mask: Optional[mx.array] = None) -> mx.array:
    """Scaled dot-product attention on ``(B, heads, N, D)`` tensors with the default ``1 / sqrt(D)`` scale.

    ``mask`` is additive (same dtype as ``q``) or boolean (``True`` = attend), broadcastable to
    ``(B, heads, Nq, Nk)``.
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    chunk = _SDPA["chunk"]
    if _SDPA["mode"] == "fused" or q.shape[2] <= chunk:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    outputs = []
    for start in range(0, q.shape[2], chunk):
        part_mask = mask
        if mask is not None and mask.shape[-2] != 1:
            part_mask = mask[..., start : start + chunk, :]
        part = mx.fast.scaled_dot_product_attention(q[:, :, start : start + chunk], k, v, scale=scale, mask=part_mask)
        mx.eval(part)  # keeps one chunk of scores alive at a time
        outputs.append(part)
    return mx.concatenate(outputs, axis=2)


# ----------------------------------------------------------------------------- norms and activations


def rms_normalize(x: mx.array, eps: float, axis: int = -1) -> mx.array:
    """Parameter-free RMS normalisation computed in float32, returned in ``x``'s dtype."""
    x32 = x.astype(mx.float32)
    return (x32 * mx.rsqrt(mx.mean(x32 * x32, axis=axis, keepdims=True) + eps)).astype(x.dtype)


def torch_default_eps(dtype) -> float:
    """``torch.nn.RMSNorm(eps=None)`` uses the machine epsilon of its input dtype."""
    return {mx.float32: 1.1920928955078125e-07, mx.float16: 0.0009765625, mx.bfloat16: 0.0078125}[dtype]


class SanaRMSNorm(nn.Module):
    """``diffusion.model.norms.RMSNorm``: weight × RMS-normalised input (computed in float32) over ``norm_dim``."""

    def __init__(self, dim: int, eps: float = 1e-6, norm_dim: int = -1):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps
        self.norm_dim = norm_dim

    def __call__(self, x: mx.array) -> mx.array:
        if self.norm_dim == -1:
            return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)
        shape = [1] * x.ndim
        shape[self.norm_dim] = -1
        x32 = x.astype(mx.float32)
        normed = x32 * mx.rsqrt(mx.mean(x32 * x32, axis=self.norm_dim, keepdims=True) + self.eps)
        return (self.weight.reshape(shape).astype(mx.float32) * normed).astype(x.dtype)


class TorchRMSNorm(nn.Module):
    """``torch.nn.RMSNorm(dim)`` with ``eps=None``: the epsilon follows the input dtype."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), torch_default_eps(x.dtype))


def layer_norm(x: mx.array, eps: float) -> mx.array:
    """LayerNorm without affine parameters."""
    return mx.fast.layer_norm(x, None, None, eps)


def gelu_tanh(x: mx.array) -> mx.array:
    return nn.gelu_approx(x)


def _t2i_modulate(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    return x * (1 + scale) + shift


def t2i_modulate(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    return _COMPILED["t2i_modulate"](x, shift, scale) if _COMPILE["on"] else _t2i_modulate(x, shift, scale)


class Mlp(nn.Module):
    """timm ``Mlp``: fc1 → GELU(tanh) → fc2."""

    def __init__(self, in_features: int, hidden_features: int, out_features: Optional[int] = None, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.fc2 = nn.Linear(hidden_features, out_features or in_features, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(gelu_tanh(self.fc1(x)))


class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, hidden_features, bias=bias)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=bias)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


# ----------------------------------------------------------------------------- timestep embeddings


def sinusoidal_embedding(t: mx.array, dim: int, max_period: float = 10000.0) -> mx.array:
    """``TimestepEmbedder.timestep_embedding``: [cos, sin] of ``t × exp(-log(max_period) k / half)``."""
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / half)
    args = t.astype(mx.float32)[:, None] * freqs[None]
    embedding = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        embedding = mx.concatenate([embedding, mx.zeros_like(embedding[:, :1])], axis=-1)
    return embedding


def time_features(sigma: mx.array) -> mx.array:
    """Audio-tower noise-level features: 64 frequencies of ``sigma × 1000`` (not truncated)."""
    frequencies = mx.exp(-math.log(10000.0) * mx.arange(64, dtype=mx.float32) / 64)
    angles = sigma.astype(mx.float32)[:, None] * 1000.0 * frequencies[None]
    return mx.concatenate([mx.cos(angles), mx.sin(angles)], axis=-1)


class TimestepEmbedder(nn.Module):
    """``sana_blocks.TimestepEmbedder``: 256-d sinusoid → Linear → SiLU → Linear (keys ``mlp.0`` / ``mlp.2``)."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = [nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)]

    def __call__(self, t: mx.array) -> mx.array:
        x = sinusoidal_embedding(t, self.frequency_embedding_size).astype(self.mlp[0].weight.dtype)
        for layer in self.mlp:
            x = layer(x)
        return x


def run_sequential(layers: Sequence[nn.Module], x: mx.array) -> mx.array:
    for layer in layers:
        x = layer(x)
    return x


# ----------------------------------------------------------------------------- rotary embeddings


def wan_rope_tables(head_dim: int, thw: Sequence[int], theta: float = 10000.0, max_seq_len: int = 1024):
    """cos/sin tables ``(N, head_dim / 2)`` of the Wan 3-D RoPE used by SANA-Video 2.0.

    Angles are computed in float64 on the CPU, like the PyTorch reference, and stored as float32 (MLX has no
    float64 on the GPU). Frequency split per head: t = D/2 - 2·⌊D/6⌋, h = w = ⌊D/6⌋ complex frequencies.
    """
    f, h, w = (int(v) for v in thw)
    if max(f, h, w) > max_seq_len:
        raise ValueError(f"RoPE supports at most {max_seq_len} positions per axis, got {thw}.")
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim

    def freqs(dim):
        return 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64)[: dim // 2] / dim))

    ft, fh, fw = freqs(t_dim), freqs(h_dim), freqs(w_dim)
    angles_t = np.arange(f, dtype=np.float64)[:, None] * ft[None]
    angles_h = np.arange(h, dtype=np.float64)[:, None] * fh[None]
    angles_w = np.arange(w, dtype=np.float64)[:, None] * fw[None]
    angles = np.concatenate(
        [
            np.broadcast_to(angles_t[:, None, None], (f, h, w, ft.size)),
            np.broadcast_to(angles_h[None, :, None], (f, h, w, fh.size)),
            np.broadcast_to(angles_w[None, None, :], (f, h, w, fw.size)),
        ],
        axis=-1,
    ).reshape(f * h * w, -1)
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    return _COMPILED["apply_rope"](x, cos, sin) if _COMPILE["on"] else _apply_rope(x, cos, sin)


def _apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate interleaved (even, odd) channel pairs of ``x`` ``(..., N, D)`` by tables ``(N, D/2)`` broadcast over
    the leading axes. Computed in float32 and returned in ``x``'s dtype."""
    shape = x.shape
    pairs = x.astype(mx.float32).reshape(*shape[:-1], shape[-1] // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    rotated = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1)
    return rotated.reshape(shape).astype(x.dtype)


def time_rope(x: mx.array, seconds: mx.array, theta: float, time_scale: float) -> mx.array:
    """Rotate ``x`` ``(B, heads, N, D)`` by timestamps ``seconds`` ``(B, N)`` (``sana_video25.time_rope``)."""
    d = x.shape[-1]
    inv = theta ** (-mx.arange(0, d, 2, dtype=mx.float32) / d)
    phase = seconds.astype(mx.float32)[:, None, :, None] * time_scale * inv
    cos, sin = mx.cos(phase).astype(x.dtype), mx.sin(phase).astype(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1).reshape(x.shape)


# ----------------------------------------------------------------------------- optional mx.compile fusion

_COMPILE = {"on": False}
_COMPILED = {"apply_rope": mx.compile(_apply_rope), "t2i_modulate": mx.compile(_t2i_modulate)}


def set_compile(enabled: bool = True) -> None:
    """Fuse the elementwise RoPE and adaLN modulation kernels with ``mx.compile`` (benchmark switch)."""
    _COMPILE["on"] = bool(enabled)
