# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import numpy as np
import pytest
from mlx_port.helpers import assert_close, load_phase2, prefixed

from sana_mlx.audio_vae import AudioDecoder, convert_state, fold_weight_norm, kaiser_sinc_filter1d


@pytest.fixture(scope="module")
def tiny():
    tensors, meta = load_phase2()
    config = meta["audio"]
    state = {k: np.array(v) for k, v in prefixed(tensors, "audio.weight.").items()}
    model = AudioDecoder(config)
    model.load_weights([(k, mx.array(v)) for k, v in convert_state(state, config).items()], strict=True)
    return model, tensors, state


def test_kaiser_filter_matches_checkpoint_buffer(tiny):
    _, _, state = tiny
    buffers = [v for k, v in state.items() if k.endswith("upsample.filter")]
    assert buffers
    np.testing.assert_allclose(kaiser_sinc_filter1d(0.25, 0.3, 12), buffers[0].reshape(-1), atol=1e-7)


def test_fold_weight_norm():
    v = np.random.default_rng(0).normal(size=(3, 4, 5)).astype(np.float32)
    g = np.array([1.0, 2.0, 3.0], np.float32).reshape(3, 1, 1)
    w = fold_weight_norm(g, v)
    np.testing.assert_allclose(np.linalg.norm(w.reshape(3, -1), axis=1), [1, 2, 3], rtol=1e-6)


def test_decoder_matches_pytorch(tiny):
    model, tensors, _ = tiny
    latents = tensors["audio.latents"].transpose(0, 2, 1)  # (B, C, T) -> (B, T, C)
    out = model.decoder(model.dec_in_proj(latents))[..., 0]
    assert_close(out, tensors["audio.waveform"][:, 0], rel=1e-4)


def test_stereo_packing(tiny):
    model, tensors, _ = tiny
    c = model.latent_channels
    mono = tensors["audio.latents"].transpose(0, 2, 1)  # two mono items, denormalized
    normalized = (mono - model._mean) / model._std
    stereo = mx.concatenate([normalized[0:1], normalized[1:2]], axis=-1)  # (1, T, 2C): [left, right]
    assert stereo.shape[-1] == 2 * c
    waveform = model.decode(stereo, num_samples=50)
    assert waveform.shape == (1, 2, 50)
    assert_close(waveform[0], tensors["audio.waveform"][:, 0, :50], rel=1e-4)
