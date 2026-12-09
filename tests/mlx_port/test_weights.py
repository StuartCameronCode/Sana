# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_port.helpers import assert_close, prefixed

from sana_mlx import weights
from sana_mlx.video25 import SanaVideo25Model, tiny_config


def test_remap_conv3d_and_ignored_keys():
    key, value = weights.remap_key("video.x_embedder.proj.weight", mx.zeros((16, 8, 1, 1, 1)))
    assert key == "video.x_embedder.proj.weight" and value.shape == (16, 8)
    assert weights.remap_key("video.pos_embed", mx.zeros((1, 4, 16))) is None
    assert weights.remap_key("video.y_embedder.y_embedding", mx.zeros((4, 16))) is None


def test_check_keys_reports_mismatches(fixture_tensors):
    model = SanaVideo25Model(tiny_config())
    state = weights.convert_state(prefixed(fixture_tensors, "base.weight."))
    weights.check_keys(model, state)
    broken = dict(state)
    broken.pop("audio.proj_out.weight")
    broken["audio.extra"] = mx.zeros((1,))
    with pytest.raises(ValueError, match="missing.*unexpected"):
        weights.check_keys(model, broken)


def test_quantize_predicate_only_touches_blocks():
    model = SanaVideo25Model(tiny_config())
    weights.quantize_model(model, bits=8, group_size=32)
    quantized = {k for k, v in tree_flatten(model.parameters()) if k.endswith(".scales")}
    assert quantized and all(k.startswith(("video.blocks.", "audio.blocks.")) for k in quantized)
    assert "video.blocks.0.mlp.gate_proj.scales" in quantized
    assert not any("head_gate" in k or "beta_proj" in k for k in quantized)  # too few outputs (heads)
    assert isinstance(model.video.final_layer.linear, nn.Linear)


@pytest.mark.parametrize("bits", [16, 8])
def test_save_and_load_round_trip(tmp_path, tiny_models, inputs, bits):
    import copy

    model = copy.deepcopy(tiny_models["fewstep"])
    if bits < 16:
        weights.quantize_model(model, bits=bits, group_size=32)
    weights.save_mlx(model, str(tmp_path), model.config, bits, group_size=32)
    loaded = weights.load_mlx(str(tmp_path))
    assert loaded.fewstep
    zero = mx.zeros((1,))
    args = (inputs["video"], inputs["audio"], inputs["video_sigma"], inputs["audio_sigma"], inputs["text"])
    kwargs = dict(text_mask=inputs["text_mask"], fps=inputs["fps"], target_video_sigma=zero, target_audio_sigma=zero)
    for a, b in zip(loaded(*args, **kwargs), model(*args, **kwargs)):
        assert_close(a, b, 1e-6)


def test_load_mlx_expands_home(tmp_path, monkeypatch, tiny_models):
    model = tiny_models["base"]
    weights.save_mlx(model, str(tmp_path / "converted"), model.config, None)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert not weights.load_mlx("~/converted").fewstep


def test_quantization_error_is_small(tiny_models, module_io):
    """Per-layer error of a quantized SwiGLU on the fixture activations (the full tiny model with random weights
    amplifies errors too much to be a useful bound; real-weight figures are in docs/sana_video25_mlx.md)."""
    import copy

    io = module_io("base", "video.blocks.0.mlp")
    ref = tiny_models["base"].video.blocks[0].mlp(io["arg0"])
    errors = {}
    for bits in (8, 4):
        mlp = copy.deepcopy(tiny_models["base"].video.blocks[0].mlp)
        nn.quantize(mlp, group_size=32, bits=bits)
        out = mlp(io["arg0"])
        errors[bits] = float(mx.sqrt(mx.mean((out - ref) ** 2) / mx.mean(ref**2)))
    assert errors[8] < 0.01
    assert errors[8] < errors[4] < 0.2


@pytest.mark.parametrize("bits", [16, 4])
def test_convert_checkpoint_streams_shards(tmp_path, fixture_tensors, tiny_models, inputs, bits):
    """A PyTorch-layout file (with a Conv3d patch embedder and a stale buffer) converts into loadable shards."""
    state = prefixed(fixture_tensors, "base.weight.")
    state.update(prefixed(fixture_tensors, "fewstep.weight."))
    state = {k: v.astype(mx.float32) for k, v in state.items()}
    state["video.x_embedder.proj.weight"] = state["video.x_embedder.proj.weight"].reshape(128, 8, 1, 1, 1)
    state["video.pos_embed"] = mx.zeros((1, 4, 128))
    source = tmp_path / "torch.safetensors"
    mx.save_safetensors(str(source), state)
    out = tmp_path / "mlx"
    meta = weights.convert_checkpoint(
        str(source),
        str(out),
        bits=bits,
        group_size=32,
        dtype=mx.float32,
        shard_bytes=200_000,
        config=tiny_config(),
        log=lambda *_: None,
    )
    assert meta["config"]["fewstep"] and len(meta["files"]) > 1
    loaded = weights.load_mlx(str(out))
    zero = mx.zeros((1,))
    args = (inputs["video"], inputs["audio"], inputs["video_sigma"], inputs["audio_sigma"], inputs["text"])
    kwargs = dict(text_mask=inputs["text_mask"], fps=inputs["fps"], target_video_sigma=zero, target_audio_sigma=zero)
    out_loaded = loaded(*args, **kwargs)
    ref = tiny_models["fewstep"](*args, **kwargs)
    assert_close(out_loaded[1], ref[1], 1e-5 if bits == 16 else 1.0)
    if bits == 16:
        assert_close(out_loaded[0], ref[0], 1e-5)
