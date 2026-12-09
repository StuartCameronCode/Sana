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

"""MLX port of the SANA-Video 2.5 joint video-audio transformer (``diffusion/model/nets/sana_video25.py``).

A 14.3B SANA-Video 2.0 vision tower and a 2.6B audio transformer run layer by layer; in every layer AV
Cross-Attention lets each stream read the other, with rotary phases from each token's time in seconds.
"""

import copy
from dataclasses import asdict, dataclass, field
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from sana_mlx.layers import (
    Mlp,
    TimestepEmbedder,
    TorchRMSNorm,
    layer_norm,
    run_sequential,
    sdpa,
    time_features,
    time_rope,
)
from sana_mlx.video2 import SanaVideo25Vision, VisionConfig


@dataclass
class AudioTransformerConfig:
    latent_channels: int = 64  # stereo: two 32-channel audio VAE latents per token
    hidden_size: int = 1408
    depth: int = 40
    num_heads: int = 22
    video_hidden_size: int = 4096
    text_channels: int = 15360
    mlp_ratio: float = 4.0
    rope_theta: float = 10000.0
    rope_time_scale: float = 40.0
    tokens_per_second: float = 40.0


@dataclass
class SanaVideo25Config:
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioTransformerConfig = field(default_factory=AudioTransformerConfig)
    temporal_stride: int = 8
    fewstep: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SanaVideo25Config":
        return cls(
            vision=VisionConfig(**data.get("vision", {})),
            audio=AudioTransformerConfig(**data.get("audio", {})),
            temporal_stride=data.get("temporal_stride", 8),
            fewstep=data.get("fewstep", False),
        )


def tiny_config(fewstep: bool = False) -> SanaVideo25Config:
    """The tiny configuration of ``tests/test_sana_video25.py`` (and of the parity fixtures)."""
    vision = VisionConfig(
        depth=4,
        hidden_size=128,
        num_heads=2,
        in_channels=8,
        caption_channels=128,
        linear_head_dim=64,
        softmax_head_dim=128,
        attn_res_block_size=2,
        text_channels=64,
        text_group_channels=32,
    )
    audio = AudioTransformerConfig(hidden_size=64, depth=4, num_heads=2, video_hidden_size=128, text_channels=64)
    return SanaVideo25Config(vision=vision, audio=audio, fewstep=fewstep)


def video_token_seconds(thw, fps: mx.array, temporal_stride: int) -> mx.array:
    """Centres of causal-VAE latent frames in seconds: frame zero, then ``stride·k - (stride - 1) / 2``."""
    frames = mx.arange(thw[0], dtype=mx.float32)
    centers = mx.where(frames == 0, frames, frames * temporal_stride - (temporal_stride - 1) / 2)
    seconds = centers[None] / fps.astype(mx.float32)[:, None]
    return mx.repeat(seconds, thw[1] * thw[2], axis=1)


class GatedAttention(nn.Module):
    """Attention with RMS-normalised heads, a per-head output gate (2·sigmoid) and optional time RoPE."""

    def __init__(self, query_width, context_width, inner, heads, theta=10000.0, time_scale=40.0):
        super().__init__()
        self.heads, self.head_dim = heads, inner // heads
        self.theta, self.time_scale = theta, time_scale
        self.q = nn.Linear(query_width, inner, bias=False)
        self.k = nn.Linear(context_width, inner, bias=False)
        self.v = nn.Linear(context_width, inner, bias=False)
        self.out = nn.Linear(inner, query_width, bias=False)
        self.q_norm, self.k_norm = TorchRMSNorm(self.head_dim), TorchRMSNorm(self.head_dim)
        self.head_gate = nn.Linear(query_width, heads)

    def _split(self, value: mx.array) -> mx.array:
        b, n, _ = value.shape
        return value.reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)

    def __call__(self, x, context, key_mask=None, query_seconds=None, key_seconds=None):
        q = self.q_norm(self._split(self.q(x)))
        k = self.k_norm(self._split(self.k(context)))
        v = self._split(self.v(context))
        if query_seconds is not None:
            q = time_rope(q, query_seconds, self.theta, self.time_scale)
            k = time_rope(k, key_seconds, self.theta, self.time_scale)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        z = sdpa(q, k, v, mask)
        gate = (2 * mx.sigmoid(self.head_gate(x))).transpose(0, 2, 1)[..., None]
        b, _, n, _ = z.shape
        return self.out((z * gate).transpose(0, 2, 1, 3).reshape(b, n, -1))


class AVCrossAttention(nn.Module):
    """Bidirectional audio ↔ video cross-attention; modulation rows: key scale/shift, query scale/shift, gate."""

    def __init__(self, audio_width, video_width, heads, theta=10000.0, time_scale=40.0):
        super().__init__()
        self.audio_table = mx.zeros((5, audio_width))
        self.video_table = mx.zeros((5, video_width))
        self.to_audio = GatedAttention(audio_width, video_width, audio_width, heads, theta, time_scale)
        self.to_video = GatedAttention(video_width, audio_width, audio_width, heads, theta, time_scale)

    def __call__(self, audio, video, audio_mod, video_mod, audio_seconds, video_seconds):
        am, vm = audio_mod + self.audio_table[None], video_mod + self.video_table[None]
        an, vn = layer_norm(audio, 1e-5), layer_norm(video, 1e-5)
        audio_query = an * (1 + am[:, 2, None]) + am[:, 3, None]
        video_key = vn * (1 + vm[:, 2, None]) + vm[:, 3, None]
        video_query = vn * (1 + vm[:, 0, None]) + vm[:, 1, None]
        audio_key = an * (1 + am[:, 0, None]) + am[:, 1, None]
        audio_update = self.to_audio(audio_query, video_key, None, audio_seconds, video_seconds)
        video_update = self.to_video(video_query, audio_key, None, video_seconds, audio_seconds)
        return am[:, 4, None] * audio_update, vm[:, 4, None] * video_update


class AudioBlock(nn.Module):
    """One audio layer; it runs together with the vision layer of the same depth."""

    def __init__(self, cfg: AudioTransformerConfig):
        super().__init__()
        d = cfg.hidden_size
        self.scale_shift_table = mx.zeros((9, d))  # (shift, scale, gate) × (attn, cross_attn, mlp)
        self.attn = GatedAttention(d, d, d, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale)
        self.cross_attn = GatedAttention(d, d, d, cfg.num_heads)
        self.av_cross_attn = AVCrossAttention(
            d, cfg.video_hidden_size, cfg.num_heads, cfg.rope_theta, cfg.rope_time_scale
        )
        self.mlp = Mlp(d, int(d * cfg.mlp_ratio), bias=False)

    def __call__(self, a, modulation, text, text_mask, audio_seconds, video_seconds, video_attn):
        """``video_attn(h_plus_delta=None)`` runs the paired vision attention sublayer and returns
        ``(h, delta)``; returns the vision delta (with its AV update) and the new audio stream."""
        audio_mod, av_audio_mod, av_video_mod = modulation
        ssg = (audio_mod + self.scale_shift_table[None]).reshape(a.shape[0], 3, 3, -1)

        def modulate(value, index):
            return layer_norm(value, 1e-5) * (1 + ssg[:, index, 1, None]) + ssg[:, index, 0, None]

        def residual(value, delta, index):
            return value + ssg[:, index, 2, None] * delta

        x = modulate(a, 0)
        a = residual(a, self.attn(x, x, None, audio_seconds, audio_seconds), 0)
        a = residual(a, self.cross_attn(modulate(a, 1), text, text_mask), 1)
        h, delta = video_attn()
        audio_update, video_update = self.av_cross_attn(
            a, h + delta, av_audio_mod, av_video_mod, audio_seconds, video_seconds
        )
        delta = delta + video_update
        a = a + audio_update
        a = residual(a, self.mlp(modulate(a, 2)), 2)
        return delta, a


class AudioTransformer(nn.Module):
    def __init__(self, cfg: AudioTransformerConfig):
        super().__init__()
        self.config = cfg
        d, v = cfg.hidden_size, cfg.video_hidden_size
        self.x_embedder = nn.Linear(cfg.latent_channels, d)
        self.y_norm = TorchRMSNorm(cfg.text_channels)
        self.y_proj = nn.Linear(cfg.text_channels, d, bias=False)
        self.t_embedder = [nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d)]
        self.video_t_embedder = [nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d)]
        self.t_block = nn.Linear(d, 9 * d)
        self.av_audio_affine, self.av_video_affine = nn.Linear(d, 4 * d), nn.Linear(d, 4 * v)
        self.av_audio_gate, self.av_video_gate = nn.Linear(d, d), nn.Linear(d, v)
        self.blocks = [AudioBlock(cfg) for _ in range(cfg.depth)]
        self.proj_out = nn.Linear(d, cfg.latent_channels)
        self.t_delta_embedder = None
        self.video_t_delta_embedder = None

    def modulation(self, audio_sigma, video_sigma, dtype, audio_gap=None, video_gap=None):
        d, v = self.config.hidden_size, self.config.video_hidden_size
        ta = run_sequential(self.t_embedder, time_features(audio_sigma).astype(dtype))
        tv = run_sequential(self.video_t_embedder, time_features(video_sigma).astype(dtype))
        if self.t_delta_embedder is not None:
            ta = ta + run_sequential(self.t_delta_embedder, time_features(audio_gap).astype(dtype))
            tv = tv + run_sequential(self.video_t_delta_embedder, time_features(video_gap).astype(dtype))
        ta, tv = nn.silu(ta), nn.silu(tv)
        b = ta.shape[0]
        audio_mod = self.t_block(ta).reshape(b, 9, d)
        av_audio = mx.concatenate([self.av_audio_affine(ta).reshape(b, 4, d), self.av_audio_gate(tv)[:, None]], 1)
        av_video = mx.concatenate([self.av_video_affine(tv).reshape(b, 4, v), self.av_video_gate(ta)[:, None]], 1)
        return audio_mod, av_audio, av_video


class SanaVideo25Model(nn.Module):
    """Joint video-audio flow model. Both streams predict ``noise - clean``."""

    def __init__(self, cfg: Optional[SanaVideo25Config] = None):
        super().__init__()
        cfg = cfg or SanaVideo25Config()
        if cfg.audio.depth != cfg.vision.depth or cfg.audio.video_hidden_size != cfg.vision.hidden_size:
            raise ValueError("Every audio layer pairs with one vision layer of the same width.")
        self.config = cfg
        self.video = SanaVideo25Vision(cfg.vision)
        self.audio = AudioTransformer(cfg.audio)
        self.temporal_stride = cfg.temporal_stride
        if cfg.fewstep:
            enable_fewstep(self)

    @property
    def fewstep(self) -> bool:
        return self.video.delta_embedder is not None

    def audio_seconds(self, batch: int, tokens: int) -> mx.array:
        rate = self.audio.config.tokens_per_second
        seconds = (mx.arange(tokens, dtype=mx.float32) + 0.5) / rate
        return mx.broadcast_to(seconds[None], (batch, tokens))

    def encode_text(self, text: mx.array, text_mask: mx.array) -> dict:
        """Everything that depends only on the prompt: reuse it across denoising steps."""
        v, s = self.video, self.audio
        text_mask = text_mask.astype(mx.bool_)
        y, y_mask = v.prepare_condition(text, text_mask)
        dtype = s.x_embedder.weight.dtype
        audio_text = s.y_proj(s.y_norm(mx.where(text_mask[..., None], text, 0).astype(dtype)))
        text_kv = [block.cross_attn.key_value(y) for block in v.blocks]
        return {"y": y, "y_mask": y_mask, "audio_text": audio_text, "text_mask": text_mask, "text_kv": text_kv}

    def __call__(
        self,
        video,
        audio,
        video_sigma,
        audio_sigma,
        text=None,
        text_mask=None,
        fps=None,
        target_video_sigma=None,
        target_audio_sigma=None,
        encoded_text: Optional[dict] = None,
        rope=None,
        eval_each_layer: bool = False,
    ):
        """video (B, C, T, H, W); audio (B, N, 64); sigmas (B,); text (B, L, 15360) with mask (B, L); fps (B,).

        ``encoded_text`` (from ``encode_text``) and ``rope`` (from ``video.rope_tables``) may be passed to skip
        recomputing them. ``eval_each_layer`` evaluates after every layer pair, which keeps the lazy graph (and
        peak memory) small for large inputs. Returns float32 ``(video_out, audio_out)``.
        """
        if self.fewstep != (target_video_sigma is not None and target_audio_sigma is not None):
            raise ValueError("Target sigmas are required by the few-step model and only accepted by it.")
        v, s = self.video, self.audio
        dtype = v.x_embedder.proj.weight.dtype
        batch = video.shape[0]
        thw = tuple(video.shape[2:])
        enc = encoded_text if encoded_text is not None else self.encode_text(text, text_mask)
        rope = rope if rope is not None else v.rope_tables(thw)

        x = v.x_embedder(video.astype(dtype))
        timestep = mx.floor(video_sigma.astype(mx.float32) * 1000)  # PyTorch: (sigma * 1000).long().float()
        t = v.t_embedder(timestep)
        if self.fewstep:
            gap = (video_sigma.astype(mx.float32) - target_video_sigma.astype(mx.float32)) * 1000
            t = t + v.delta_embedder(gap).astype(t.dtype)
        t0 = run_sequential(v.t_block, t)

        a = s.x_embedder(audio.astype(s.x_embedder.weight.dtype))
        gaps = (audio_sigma - target_audio_sigma, video_sigma - target_video_sigma) if self.fewstep else (None, None)
        modulation = s.modulation(audio_sigma, video_sigma, a.dtype, *gaps)
        audio_seconds = self.audio_seconds(batch, audio.shape[1])
        video_seconds = video_token_seconds(thw, fps, self.temporal_stride)

        sources, partial = [x], None
        for index, (block, audio_block) in enumerate(zip(v.blocks, s.blocks)):
            layer_rope = rope[v.block_attention_types[index]]

            def video_attn(block=block, layer_rope=layer_rope, index=index):
                h = v.attn_res.attend(v.attn_res.attn_proj, sources, partial)
                delta = block.attn_sublayer(h, enc["y"], t0, enc["y_mask"], layer_rope, enc["text_kv"][index])
                return h, delta

            delta, a = audio_block(
                a, modulation, enc["audio_text"], enc["text_mask"], audio_seconds, video_seconds, video_attn
            )
            h = v.attn_res.attend(v.attn_res.mlp_proj, sources, delta if partial is None else partial + delta)
            mlp = block.mlp_sublayer(h, t0)
            partial = delta + mlp if partial is None else partial + delta + mlp
            if (index + 1) % v.attn_res_block_size == 0 or index == len(v.blocks) - 1:
                sources.append(partial)
                partial = None
            if eval_each_layer:
                mx.eval(sources, partial, a) if partial is not None else mx.eval(sources, a)

        x = v.attn_res.attend(v.attn_res.final_proj, sources)
        video_out = v.unpatchify(v.final_layer(x, t), thw)
        audio_out = s.proj_out(layer_norm(a, 1e-5))
        return video_out.astype(mx.float32), audio_out.astype(mx.float32)


def enable_fewstep(model: SanaVideo25Model) -> None:
    """Add the time-gap embedders of the few-step model (copies of the timestep embedders whose output layer is
    zero, so the model is unchanged until the few-step weights are loaded)."""
    if model.video.delta_embedder is not None:
        return
    video_delta = copy.deepcopy(model.video.t_embedder)
    video_delta.mlp[2].weight = mx.zeros_like(video_delta.mlp[2].weight)
    video_delta.mlp[2].bias = mx.zeros_like(video_delta.mlp[2].bias)
    model.video.delta_embedder = video_delta
    for source, name in (("t_embedder", "t_delta_embedder"), ("video_t_embedder", "video_t_delta_embedder")):
        layers = copy.deepcopy(getattr(model.audio, source))
        layers[2].weight = mx.zeros_like(layers[2].weight)
        layers[2].bias = mx.zeros_like(layers[2].bias)
        setattr(model.audio, name, layers)
    model.config.fewstep = True


__all__ = [
    "AudioTransformerConfig",
    "SanaVideo25Config",
    "SanaVideo25Model",
    "TimestepEmbedder",
    "enable_fewstep",
    "tiny_config",
    "video_token_seconds",
]
