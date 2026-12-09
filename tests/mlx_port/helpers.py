# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the MLX port tests."""

from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "sana_video25_tiny.safetensors"


def prefixed(tensors, prefix):
    return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}


def assert_close(out, ref, rel=1e-4):
    """Max absolute error relative to the reference's largest magnitude (robust to near-zero entries)."""
    import mlx.core as mx

    assert out.shape == ref.shape, (out.shape, ref.shape)
    error = float(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max())
    scale = max(float(mx.abs(ref).max()), 1e-6)
    assert error / scale < rel, f"relative error {error / scale:.2e} >= {rel:.0e} (abs {error:.3e}, scale {scale:.3e})"


PHASE2_FIXTURE = Path(__file__).parent / "fixtures" / "phase2_tiny.safetensors"


def load_phase2():
    """(tensors, metadata) of the Phase 2 tiny fixture (text model, audio and video VAE decoders)."""
    import json

    import mlx.core as mx

    tensors, metadata = mx.load(str(PHASE2_FIXTURE), return_metadata=True)
    return tensors, {k: json.loads(v) for k, v in metadata.items()}
