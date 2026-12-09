# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import numpy as np
import pytest
from mlx_port.helpers import assert_close

from sana_mlx import layers
from sana_mlx.video2 import get_softmax_layer_indices


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_wan_rope_matches_complex_reference(head_dim):
    """Tables equal the complex float64 RoPE of sana_blocks.WanRotaryPosEmbed, applied to interleaved pairs."""
    thw = (3, 5, 7)
    cos, sin = layers.wan_rope_tables(head_dim, thw)
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim

    def freqs(dim, n):
        return np.outer(np.arange(n), 1.0 / (10000.0 ** (np.arange(0, dim, 2)[: dim // 2] / dim)))

    f, h, w = thw
    ft, fh, fw = freqs(t_dim, f), freqs(h_dim, h), freqs(w_dim, w)
    angles = np.concatenate(
        [
            np.broadcast_to(ft[:, None, None], (f, h, w, ft.shape[1])),
            np.broadcast_to(fh[None, :, None], (f, h, w, fh.shape[1])),
            np.broadcast_to(fw[None, None, :], (f, h, w, fw.shape[1])),
        ],
        -1,
    ).reshape(f * h * w, -1)
    x = np.random.default_rng(0).standard_normal((2, f * h * w, head_dim)).astype(np.float32)
    ref = (x[..., 0::2] + 1j * x[..., 1::2]) * np.exp(1j * angles)
    ref = np.stack([ref.real, ref.imag], -1).reshape(x.shape)
    out = layers.apply_rope(mx.array(x), cos, sin)
    np.testing.assert_allclose(np.array(out), ref, atol=1e-5)


def test_chunked_sdpa_matches_fused():
    rng = np.random.default_rng(1)
    q, k, v = (mx.array(rng.standard_normal((1, 2, 100, 256)).astype(np.float32)) for _ in range(3))
    mask = mx.array((rng.random((1, 1, 1, 100)) > 0.2) * 0.0 - (rng.random((1, 1, 1, 100)) <= 0.2) * 1e4, mx.float32)
    previous = layers.get_sdpa_mode()
    try:
        layers.set_sdpa_mode("fused")
        fused = layers.sdpa(q, k, v, mask)
        layers.set_sdpa_mode("chunked", chunk=32)
        chunked = layers.sdpa(q, k, v, mask)
    finally:
        layers.set_sdpa_mode(**previous)
    assert_close(chunked, fused, 1e-5)


def test_sana_rms_norm_axis_minus_two():
    x = mx.random.normal((2, 3, 8, 5))
    norm = layers.SanaRMSNorm(8, eps=1e-5, norm_dim=-2)
    norm.weight = mx.arange(8, dtype=mx.float32) / 4
    ref = np.array(x) / np.sqrt((np.array(x) ** 2).mean(-2, keepdims=True) + 1e-5) * (np.arange(8) / 4)[:, None]
    np.testing.assert_allclose(np.array(norm(x)), ref, rtol=1e-5, atol=1e-5)


def test_torch_default_eps():
    assert layers.torch_default_eps(mx.float32) == np.finfo(np.float32).eps
    assert layers.torch_default_eps(mx.bfloat16) == 2.0**-7


def test_softmax_anchor_layers():
    assert get_softmax_layer_indices(40) == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    assert get_softmax_layer_indices(4) == [3]
