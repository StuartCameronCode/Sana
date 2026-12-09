# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import numpy as np
import pytest
from mlx_port.helpers import assert_close, load_phase2, prefixed

from sana_mlx import video_vae
from sana_mlx.video_vae import VideoDecoder, convert_state


@pytest.fixture(scope="module")
def tiny():
    tensors, meta = load_phase2()
    model = VideoDecoder(meta["video"])
    state = {k: np.array(v) for k, v in prefixed(tensors, "video.weight.").items()}
    model.load_weights([(k, mx.array(v)) for k, v in convert_state(state).items()], strict=True)
    return model, tensors


def normalized(model, tensors, name):
    """Fixture latents are raw VAE latents; SANA latents are normalized with the VAE's statistics."""
    z = tensors[f"video.latents_{name}"]
    shape = (1, -1, 1, 1, 1)
    return (z - model.latents_mean.reshape(shape)) * model.scaling_factor / model.latents_std.reshape(shape)


def reference(tensors, name):
    return tensors[f"video.decoded_{name}"].transpose(0, 2, 3, 4, 1)  # (B, C, F, H, W) -> (B, F, H, W, C)


@pytest.mark.parametrize("name", ["short", "long"])
def test_untiled_matches_diffusers(tiny, name):
    model, tensors = tiny
    out = model.decode(normalized(model, tensors, name), dtype=mx.float32)
    assert out.shape == reference(tensors, name).shape
    assert_close(out, reference(tensors, name), rel=1e-4)


def test_sliced_convolutions_are_exact(tiny):
    model, tensors = tiny
    full = model.decode(normalized(model, tensors, "long"), dtype=mx.float32)
    video_vae.set_conv_budget(1e-9)  # one output frame per slice
    try:
        sliced = model.decode(normalized(model, tensors, "long"), dtype=mx.float32)
    finally:
        video_vae.set_conv_budget(0.75)
    assert_close(sliced, full, rel=1e-6)


@pytest.mark.parametrize("chunk,context,blend", [(1, 1, 0), (2, 1, 4), (2, 2, 8), (3, 1, 8), (5, 0, 0)])
def test_chunked_decode_frame_count(tiny, chunk, context, blend):
    model, tensors = tiny
    latents = normalized(model, tensors, "long")
    blocks = list(model.decode_iter(latents, chunk=chunk, context=context, blend=blend, dtype=mx.float32))
    frames = np.concatenate(blocks)
    assert frames.shape == reference(tensors, "long").shape[1:]  # 8 (T - 1) + 1 frames
    assert np.isfinite(frames).all()


@pytest.mark.parametrize("chunk,blend", [(1, 0), (1, 8), (2, 4), (3, 8)])
def test_chunk_bookkeeping_is_exact_with_full_context(tiny, chunk, blend):
    """With context >= T every window is the whole clip, so frame selection and blending must reproduce the
    untiled decode exactly: this checks frame order, offsets and blend weights."""
    model, tensors = tiny
    latents = normalized(model, tensors, "long")
    full = np.array(model.decode(latents, dtype=mx.float32))[0]
    blocks = model.decode_iter(latents, chunk=chunk, context=latents.shape[2], blend=blend, dtype=mx.float32)
    np.testing.assert_allclose(np.concatenate(list(blocks)), full, atol=1e-5)
