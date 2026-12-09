# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import numpy as np
import pytest
from mlx_port.helpers import assert_close

from sana_mlx import sampler


def test_base_sigma_grids(fixture_tensors):
    video, audio = sampler.base_sigmas(sampler.AVSamplerConfig())
    np.testing.assert_allclose(video, np.array(fixture_tensors["sampler.base.video_sigmas"]), atol=1e-6)
    np.testing.assert_allclose(audio, np.array(fixture_tensors["sampler.base.audio_sigmas"]), atol=1e-6)


@pytest.mark.parametrize("steps", [8, 4])
@pytest.mark.parametrize("tokens", [16 * 24 * 42, 31 * 24 * 42, 46 * 24 * 42, 2000])
def test_fewstep_grids(fixture_tensors, steps, tokens):
    cfg = sampler.FewStepSamplerConfig(steps=steps)
    prefix = f"sampler.fewstep{steps}.tokens{tokens}"
    shift = sampler.fewstep_video_shift(tokens, cfg)
    assert shift == pytest.approx(float(fixture_tensors[f"{prefix}.video_shift"][0]), rel=1e-6)
    video, audio = sampler.fewstep_sigmas(tokens, cfg)
    np.testing.assert_allclose(video[:-1], sampler.FEWSTEP_VIDEO_SIGMAS[steps], atol=1e-7)
    np.testing.assert_allclose(audio, np.array(fixture_tensors[f"{prefix}.audio_sigmas"]), atol=1e-6)


def test_fewstep_rejects_other_step_counts():
    with pytest.raises(ValueError):
        sampler.fewstep_sigmas(1000, sampler.FewStepSamplerConfig(steps=6))


def test_rescale_cfg_uses_unbiased_std(fixture_tensors):
    out = sampler.rescale_cfg(fixture_tensors["sampler.rescale.cond"], fixture_tensors["sampler.rescale.guided"], 0.7)
    assert_close(out, fixture_tensors["sampler.rescale.out"], 1e-5)


def test_initial_noise_is_reproducible():
    a = sampler.initial_noise((1, 8, 2, 3, 4), (1, 5, 64), seed=42)
    b = sampler.initial_noise((1, 8, 2, 3, 4), (1, 5, 64), seed=42)
    c = sampler.initial_noise((1, 8, 2, 3, 4), (1, 5, 64), seed=43)
    assert all(mx.array_equal(x, y) for x, y in zip(a, b))
    assert not mx.array_equal(a[0], c[0])
    assert not mx.allclose(a[0].reshape(-1)[:64], a[1].reshape(-1)[:64])


def test_tiny_sampling_runs_and_is_deterministic(tiny_models, inputs):
    text, mask = inputs["text"], inputs["text_mask"]
    shapes = ((1, 8, 3, 4, 6), (1, 12, 64))
    runs = []
    for _ in range(2):
        video, audio = sampler.initial_noise(*shapes, seed=7)
        runs.append(
            sampler.sample_av_fewstep(
                tiny_models["fewstep"], video, audio, text, mask, 24, sampler.FewStepSamplerConfig(steps=4), seed=7
            )
        )
    assert all(mx.array_equal(x, y) for x, y in zip(*runs))
    assert all(bool(mx.all(mx.isfinite(x))) for x in runs[0])

    calls = []
    video, audio = sampler.initial_noise(*shapes, seed=7)
    null_text, null_mask = mx.zeros_like(text), mx.zeros_like(mask)
    out = sampler.sample_av(
        tiny_models["base"],
        video,
        audio,
        text,
        mask,
        null_text,
        null_mask,
        24,
        sampler.AVSamplerConfig(steps=3),
        seed=7,
        progress=lambda i, n: calls.append((i, n)),
    )
    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert out[0].shape == shapes[0] and out[1].shape == shapes[1]
    assert all(bool(mx.all(mx.isfinite(x))) for x in out)
