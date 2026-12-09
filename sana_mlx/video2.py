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

"""MLX port of the SANA-Video 2.0 vision tower as used by SANA-Video 2.5.

Mirrors ``diffusion/model/nets/sana_video2.py``, ``sana_video2_blocks.py`` and the parts of ``sana_blocks.py``
they use, for inference only (no dropout, drop-path or gradient checkpointing).
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from sana_mlx.layers import (
    Mlp,
    SanaRMSNorm,
    SwiGLU,
    TimestepEmbedder,
    apply_rope,
    layer_norm,
    rms_normalize,
    sdpa,
    t2i_modulate,
    wan_rope_tables,
)


def get_softmax_layer_indices(depth: int, softmax_ratio: float = 0.25) -> List[int]:
    """Dense-attention anchor layers, spread uniformly (``sana_video2.get_softmax_layer_indices``)."""
    anchor_count = max(1, int(depth * softmax_ratio))
    step = depth / anchor_count
    return [int((index + 1) * step) - 1 for index in range(anchor_count)]


@dataclass
class VisionConfig:
    depth: int = 40
    hidden_size: int = 4096
    num_heads: int = 32
    in_channels: int = 128
    caption_channels: int = 4096
    linear_head_dim: int = 128
    softmax_head_dim: int = 256
    mlp_ratio: float = 4.0
    softmax_ratio: float = 0.25
    attn_res_block_size: int = 8
    text_channels: int = 15360
    text_group_channels: int = 2560
    norm_eps: float = 1e-5
    fp32_linear_attention: bool = True


class GatedLinearAttention(nn.Module):
    """Bidirectional gated linear attention (non-anchor layers).

    PyTorch works channel-first, ``(B, heads, dim, tokens)``: ``out = (v kᵀ) q``. This port uses the equivalent
    token-first form ``out = q (vᵀ k)ᵀ`` on ``(B, heads, tokens, dim)``. Sums over tokens run in float32.
    """

    def __init__(self, dim: int, head_dim: int, norm_eps: float = 1e-5, fp32: bool = True):
        super().__init__()
        self.heads, self.head_dim, self.fp32 = dim // head_dim, head_dim, fp32
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.k_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.beta_proj = nn.Linear(dim, self.heads)
        self.output_gate = nn.Linear(dim, dim)
        self.o_norm = SanaRMSNorm(head_dim, eps=norm_eps)

    def __call__(self, x: mx.array, rope=None) -> mx.array:
        b, n, c = x.shape
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        dtype = q.dtype
        q = self.q_norm(q).reshape(b, n, self.heads, self.head_dim)
        k = self.k_norm(k).reshape(b, n, self.heads, self.head_dim)
        v = v.reshape(b, n, self.heads, self.head_dim)
        if rope is not None:
            q, k = apply_rope(q.transpose(0, 2, 1, 3), *rope), apply_rope(k.transpose(0, 2, 1, 3), *rope)
        else:
            q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        beta = mx.sigmoid(self.beta_proj(x)).transpose(0, 2, 1)[..., None]  # (B, heads, N, 1)
        k = k * beta
        if self.fp32:
            q, k, v = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
        key_value = v.transpose(0, 1, 3, 2) @ k  # (B, heads, dim, dim)
        out = (q @ key_value.transpose(0, 1, 3, 2)).astype(dtype)  # (B, heads, N, dim)
        out = self.o_norm(out)  # PyTorch's o_norm normalises the dim axis (-2 there, -1 here)
        out = out.transpose(0, 2, 1, 3).reshape(b, n, c)
        return self.proj(out * mx.sigmoid(self.output_gate(x)))


class GatedSoftmaxAttention(nn.Module):
    """Dense anchor attention with 3-D RoPE and a learned output gate."""

    def __init__(self, dim: int, head_dim: int, norm_eps: float = 1e-5):
        super().__init__()
        self.heads, self.head_dim = dim // head_dim, head_dim
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.k_norm = SanaRMSNorm(dim, eps=norm_eps)
        self.output_gate = nn.Linear(dim, dim)

    def __call__(self, x: mx.array, rope=None) -> mx.array:
        b, n, c = x.shape
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        q = self.q_norm(q).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_norm(k).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        out = sdpa(q, k, v).transpose(0, 2, 1, 3).reshape(b, n, c)
        return self.proj(out * mx.sigmoid(self.output_gate(x)))


class MultiHeadCrossAttention(nn.Module):
    """Text cross-attention with RMS-normalised q/k and an additive padding mask ``(1 - mask) · -10000``."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, 2 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.q_norm = SanaRMSNorm(d_model, eps=1e-6)
        self.k_norm = SanaRMSNorm(d_model, eps=1e-6)

    def key_value(self, cond: mx.array):
        """Project the text once; the result can be reused for every denoising step."""
        b, c = cond.shape[0], cond.shape[-1]
        k, v = mx.split(self.kv_linear(cond.reshape(b, -1, c)), 2, axis=-1)
        k = self.k_norm(k).reshape(b, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(self, x: mx.array, cond: mx.array, mask: Optional[mx.array] = None, kv=None) -> mx.array:
        b, n, c = x.shape
        q = self.q_norm(self.q_linear(x)).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k, v = kv if kv is not None else self.key_value(cond)
        additive = None
        if mask is not None:
            additive = ((1 - mask.astype(q.dtype)) * -10000.0)[:, None, None, :]
        out = sdpa(q, k, v, additive).transpose(0, 2, 1, 3).reshape(b, n, c)
        return self.proj(out)


class SanaVideo2Block(nn.Module):
    """One hybrid-attention layer, called as two sublayers (attention + text, then MLP) by Attention Residuals."""

    def __init__(self, cfg: VisionConfig, attention: str):
        super().__init__()
        d = cfg.hidden_size
        if attention == "linear":
            self.attn = GatedLinearAttention(d, cfg.linear_head_dim, cfg.norm_eps, cfg.fp32_linear_attention)
        else:
            self.attn = GatedSoftmaxAttention(d, cfg.softmax_head_dim, cfg.norm_eps)
        self.cross_attn = MultiHeadCrossAttention(d, cfg.num_heads)
        self.mlp = SwiGLU(d, int(d * cfg.mlp_ratio), d)
        self.scale_shift_table = mx.zeros((6, d))

    def _modulation(self, t0: mx.array):
        modulation = self.scale_shift_table[None] + t0.reshape(t0.shape[0], 6, -1)
        return [modulation[:, i : i + 1] for i in range(6)]

    def attn_sublayer(self, hidden, y, t0, mask=None, rope=None, text_kv=None):
        shift, scale, gate, _, _, _ = self._modulation(t0)
        attn_delta = gate * self.attn(t2i_modulate(layer_norm(hidden, 1e-6), shift, scale), rope)
        return attn_delta + self.cross_attn(hidden + attn_delta, y, mask, kv=text_kv)

    def mlp_sublayer(self, hidden, t0):
        _, _, _, shift, scale, gate = self._modulation(t0)
        return gate * self.mlp(t2i_modulate(layer_norm(hidden, 1e-6), shift, scale))


class BlockAttentionResidual(nn.Module):
    """Softmax over depth of RMS-normalised block outputs (keys), with a learned query per sublayer."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn_proj = nn.Linear(hidden_size, 1, bias=False)
        self.mlp_proj = nn.Linear(hidden_size, 1, bias=False)
        self.final_proj = nn.Linear(hidden_size, 1, bias=False)

    @staticmethod
    def attend(projection: nn.Linear, sources: Sequence[mx.array], partial: Optional[mx.array] = None) -> mx.array:
        sources = list(sources) + ([partial] if partial is not None else [])
        if len(sources) == 1:
            return sources[0]
        query = projection.weight.reshape(-1).astype(mx.float32)
        logits = mx.stack([rms_normalize(s, 1e-6).astype(mx.float32) @ query for s in sources])  # (n, B, T)
        weights = mx.softmax(logits, axis=0)
        out = weights[0][..., None] * sources[0].astype(mx.float32)
        for weight, source in zip(weights[1:], sources[1:]):
            out = out + weight[..., None] * source.astype(mx.float32)
        return out.astype(sources[0].dtype)


class T2IFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, out_channels)
        self.scale_shift_table = mx.zeros((2, hidden_size))

    def __call__(self, x: mx.array, t: mx.array) -> mx.array:
        modulation = self.scale_shift_table[None] + t[:, None]
        shift, scale = modulation[:, 0:1], modulation[:, 1:2]
        return self.linear(t2i_modulate(layer_norm(x, 1e-6), shift, scale))


class TextProjection(nn.Module):
    """Per-layer RMS normalisation of the concatenated Qwen3-VL hidden states, then a projection."""

    def __init__(self, in_channels: int, out_channels: int, group_channels: int, eps: float = 1e-6):
        super().__init__()
        self.group_channels, self.eps = group_channels, eps
        self.scale = math.sqrt(out_channels / in_channels)
        self.projection = nn.Linear(in_channels, out_channels, bias=False)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        grouped = x.reshape(*x.shape[:-1], -1, self.group_channels)
        grouped = rms_normalize(grouped, self.eps)
        x = self.projection(grouped.reshape(x.shape) * self.scale)
        return x * mask[..., None].astype(x.dtype)


class PatchEmbed(nn.Module):
    """``PatchEmbedMS3D`` with patch and kernel size (1, 1, 1): a per-voxel linear map (PyTorch Conv3d)."""

    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_channels, embed_dim)

    def __call__(self, x: mx.array) -> mx.array:  # (B, C, T, H, W) -> (B, T·H·W, D)
        b, c = x.shape[:2]
        return self.proj(x.reshape(b, c, -1).transpose(0, 2, 1))


class CaptionEmbedder(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int):
        super().__init__()
        self.y_proj = Mlp(in_channels, hidden_size, hidden_size)


class SanaVideo25Vision(nn.Module):
    """SANA-Video 2.0 tower conditioned on multi-layer Qwen3-VL features (``SanaVideo25Vision``)."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.config = cfg
        d = cfg.hidden_size
        self.hidden_size, self.depth = d, cfg.depth
        self.attn_res_block_size = cfg.attn_res_block_size
        self.x_embedder = PatchEmbed(cfg.in_channels, d)
        self.t_embedder = TimestepEmbedder(d)
        self.t_block = [nn.SiLU(), nn.Linear(d, 6 * d)]
        self.y_embedder = CaptionEmbedder(cfg.caption_channels, d)
        self.attention_y_norm = SanaRMSNorm(d, eps=cfg.norm_eps)
        self.text_conditioning_projection = TextProjection(cfg.text_channels, d, cfg.text_group_channels)
        anchors = set(get_softmax_layer_indices(cfg.depth, cfg.softmax_ratio))
        self.block_attention_types = ["softmax" if i in anchors else "linear" for i in range(cfg.depth)]
        self.blocks = [SanaVideo2Block(cfg, kind) for kind in self.block_attention_types]
        self.final_layer = T2IFinalLayer(d, cfg.in_channels)
        self.attn_res = BlockAttentionResidual(d)
        self.delta_embedder = None  # set by enable_fewstep

    def rope_tables(self, thw):
        return {
            "linear": wan_rope_tables(self.config.linear_head_dim, thw),
            "softmax": wan_rope_tables(self.config.softmax_head_dim, thw),
        }

    def prepare_condition(self, text: mx.array, mask: mx.array):
        """Text features (B, L, 15360) and boolean mask (B, L) -> conditioning tokens (B, L, D) and the mask."""
        dtype = self.x_embedder.proj.weight.dtype
        y = self.text_conditioning_projection(text.astype(dtype), mask)
        y = self.attention_y_norm(self.y_embedder.y_proj(y))
        return y, mask

    def unpatchify(self, x: mx.array, thw) -> mx.array:
        f, h, w = thw
        return x.reshape(x.shape[0], f, h, w, -1).transpose(0, 4, 1, 2, 3)
