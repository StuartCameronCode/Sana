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

"""Joint video-audio samplers for SANA-Video 2.5 (MLX port of ``diffusion/scheduler/sana_video25_sampler.py``).

Flow convention: ``x_sigma = (1 - sigma) * x0 + sigma * noise``; the model predicts ``noise - x0``. Noise comes
from ``mx.random`` keys derived from the seed: runs are reproducible within MLX but do not reproduce the
PyTorch/CUDA random streams.
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional

import mlx.core as mx
import numpy as np


@dataclass
class AVSamplerConfig:
    steps: int = 30
    video_shift: float = 12.0
    audio_shift: float = 3.0
    video_cfg_high_noise: float = 3.0  # video CFG while video sigma > cfg_threshold
    video_cfg: float = 6.0
    cfg_threshold: float = 0.85
    audio_cfg: float = 7.0
    video_cfg_interval: tuple = (0.5, 1.0)  # CFG = 1 outside these sigma ranges
    audio_cfg_interval: tuple = (0.3, 1.0)
    video_cfg_rescale: float = 0.7
    eta: float = 0.6


@dataclass
class FewStepSamplerConfig:
    steps: int = 8  # 8 or 4
    audio_shift: float = 2.0
    shift_tokens: tuple = (4290, 41400)
    shift_range: tuple = (3.0, 22.141101)
    shift_max: float = 18.0


# The few-step model was distilled on exactly these video noise levels (4 steps = every other point of 8).
FEWSTEP_VIDEO_SIGMAS = {
    8: (0.9998332262, 0.9765623182, 0.9471688271, 0.9088703563, 0.8568977118, 0.7823363063, 0.6663702130, 0.4612543286),
    4: (0.9998332262, 0.9471688271, 0.8568977118, 0.6663702130),
}


def shift_sigma(sigma: np.ndarray, shift: float) -> np.ndarray:
    """Flow shift on a float64 NumPy grid (schedules are computed on the CPU, like PyTorch does)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    return np.where(sigma == 1, 1.0, shift * sigma / (1 + (shift - 1) * sigma))


def base_sigmas(cfg: AVSamplerConfig):
    """Video and audio sigmas of the base sampler: one shared clock, separate flow shifts (float32, like PyTorch)."""
    clock = np.linspace(1, 0, cfg.steps + 1, dtype=np.float32).astype(np.float64)
    return (
        shift_sigma(clock, cfg.video_shift).astype(np.float32),
        shift_sigma(clock, cfg.audio_shift).astype(np.float32),
    )


def fewstep_video_shift(tokens: int, cfg: FewStepSamplerConfig) -> float:
    (lo, hi), (a, b) = cfg.shift_tokens, cfg.shift_range
    ratio = min(1.0, max(0.0, (tokens - lo) / (hi - lo)))
    return min(math.exp(math.log(a) + (math.log(b) - math.log(a)) * ratio), cfg.shift_max)


def fewstep_sigmas(tokens: int, cfg: FewStepSamplerConfig):
    """Video sigmas of the distilled grid (plus 0) and the audio sigmas that follow them on the shared clock."""
    if cfg.steps not in FEWSTEP_VIDEO_SIGMAS:
        raise ValueError(f"The few-step model supports {sorted(FEWSTEP_VIDEO_SIGMAS)} steps.")
    video_shift = fewstep_video_shift(tokens, cfg)
    video = np.array(FEWSTEP_VIDEO_SIGMAS[cfg.steps] + (0.0,), dtype=np.float64)
    audio = shift_sigma(shift_sigma(video, 1.0 / video_shift), cfg.audio_shift)
    return video.astype(np.float32), audio.astype(np.float32)


def initial_noise(video_shape, audio_shape, seed: int):
    """Independent, reproducible noise for both streams."""
    video_seed = int(seed) % 2**64
    audio_seed = (video_seed + 0x9E3779B97F4A7C15) % 2**64
    video = mx.random.normal(video_shape, key=mx.random.key(video_seed % 2**63))
    audio = mx.random.normal(audio_shape, key=mx.random.key(audio_seed % 2**63))
    return video, audio


def rescale_cfg(cond: mx.array, guided: mx.array, phi: float) -> mx.array:
    """CFG rescale with the unbiased standard deviation (``torch.std``'s default)."""
    axes = tuple(range(1, cond.ndim))
    ratio = mx.std(cond, axis=axes, keepdims=True, ddof=1) / mx.maximum(
        mx.std(guided, axis=axes, keepdims=True, ddof=1), 1e-8
    )
    return phi * (guided * ratio) + (1 - phi) * guided


class _NoiseStream:
    def __init__(self, seed: int):
        self.key = mx.random.key(int(seed) + 7919)

    def normal(self, shape):
        self.key, sub = mx.random.split(self.key)
        return mx.random.normal(shape, key=sub)


ProgressFn = Optional[Callable[[int, int], None]]


def sample_av(
    model,
    video,
    audio,
    text,
    text_mask,
    null_text,
    null_mask,
    fps,
    cfg: AVSamplerConfig = AVSamplerConfig(),
    seed: int = 0,
    progress: ProgressFn = None,
    **model_kwargs,
):
    """Denoise ``video`` (B, C, T, H, W) and ``audio`` (B, N, C) from pure noise with the base model."""
    batch = audio.shape[0]
    video_sigmas, audio_sigmas = base_sigmas(cfg)
    noise = _NoiseStream(seed)
    null_text = mx.broadcast_to(null_text, text.shape)
    null_mask = mx.broadcast_to(null_mask, text_mask.shape)
    fps = mx.full((batch,), float(fps))
    cond_text = model.encode_text(text, text_mask)
    uncond_text = model.encode_text(null_text, null_mask)
    rope = model.video.rope_tables(tuple(video.shape[2:]))

    def in_range(sigma, interval):
        return interval[0] <= sigma <= interval[1]

    def step(x, velocity, s0, s1):
        x0, eps = x - s0 * velocity, x + (1 - s0) * velocity
        if s1 > 0:
            eps = math.sqrt(1 - cfg.eta**2) * eps + cfg.eta * noise.normal(x.shape)
        return (1 - s1) * x0 + s1 * eps

    video, audio = video.astype(mx.float32), audio.astype(mx.float32)
    for i in range(cfg.steps):
        sv, sa = float(video_sigmas[i]), float(audio_sigmas[i])
        wv = cfg.video_cfg_high_noise if sv > cfg.cfg_threshold else cfg.video_cfg
        wv = wv if in_range(sv, cfg.video_cfg_interval) else 1.0
        wa = cfg.audio_cfg if in_range(sa, cfg.audio_cfg_interval) else 1.0
        sigma_v, sigma_a = mx.full((batch,), sv), mx.full((batch,), sa)
        v, a = model(video, audio, sigma_v, sigma_a, fps=fps, encoded_text=cond_text, rope=rope, **model_kwargs)
        if wv != 1 or wa != 1:
            mx.eval(v, a)
            v_uncond, a_uncond = model(
                video, audio, sigma_v, sigma_a, fps=fps, encoded_text=uncond_text, rope=rope, **model_kwargs
            )
            if wv != 1:
                v = rescale_cfg(v, v_uncond + wv * (v - v_uncond), cfg.video_cfg_rescale)
            if wa != 1:
                a = a_uncond + wa * (a - a_uncond)
        video = step(video, v, sv, float(video_sigmas[i + 1]))
        audio = step(audio, a, sa, float(audio_sigmas[i + 1]))
        mx.eval(video, audio)
        if progress:
            progress(i + 1, cfg.steps)
    return video, audio


def sample_av_fewstep(
    model,
    video,
    audio,
    text,
    text_mask,
    fps,
    cfg: FewStepSamplerConfig = FewStepSamplerConfig(),
    seed: int = 0,
    progress: ProgressFn = None,
    **model_kwargs,
):
    """Few-step sampling without guidance: predict the clean latents, re-noise to the next sigma, repeat."""
    batch = audio.shape[0]
    video_sigmas, audio_sigmas = fewstep_sigmas(math.prod(video.shape[2:]), cfg)
    noise = _NoiseStream(seed)
    fps = mx.full((batch,), float(fps))
    zero = mx.zeros((batch,))
    encoded = model.encode_text(text, text_mask)
    rope = model.video.rope_tables(tuple(video.shape[2:]))
    video, audio = video.astype(mx.float32), audio.astype(mx.float32)
    for i in range(cfg.steps):
        sv, sa = float(video_sigmas[i]), float(audio_sigmas[i])
        v, a = model(
            video,
            audio,
            mx.full((batch,), sv),
            mx.full((batch,), sa),
            fps=fps,
            target_video_sigma=zero,
            target_audio_sigma=zero,
            encoded_text=encoded,
            rope=rope,
            **model_kwargs,
        )
        video, audio = video - sv * v, audio - sa * a
        if i < cfg.steps - 1:
            nv, na = float(video_sigmas[i + 1]), float(audio_sigmas[i + 1])
            video = (1 - nv) * video + nv * noise.normal(video.shape)
            audio = (1 - na) * audio + na * noise.normal(audio.shape)
        mx.eval(video, audio)
        if progress:
            progress(i + 1, cfg.steps)
    return video, audio
