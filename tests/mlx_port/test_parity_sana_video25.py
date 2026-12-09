# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""MLX vs PyTorch parity on the tiny model (fixtures from tools/mlx/export_parity_fixtures.py), float32."""

import mlx.core as mx
import pytest
from mlx_port.helpers import assert_close

THW = (3, 4, 6)


def test_gated_linear_attention(tiny_models, module_io):
    model, io = tiny_models["base"], module_io("base", "video.blocks.0.attn")
    assert model.video.block_attention_types[0] == "linear"
    rope = model.video.rope_tables(THW)["linear"]
    assert_close(model.video.blocks[0].attn(io["arg0"], rope), io["out0"], 1e-5)


def test_gated_softmax_attention(tiny_models, module_io):
    model, io = tiny_models["base"], module_io("base", "video.blocks.3.attn")
    assert model.video.block_attention_types[3] == "softmax"
    rope = model.video.rope_tables(THW)["softmax"]
    assert_close(model.video.blocks[3].attn(io["arg0"], rope), io["out0"], 1e-5)


def test_text_cross_attention(tiny_models, module_io):
    model, io = tiny_models["base"], module_io("base", "video.blocks.0.cross_attn")
    assert_close(model.video.blocks[0].cross_attn(io["arg0"], io["arg1"], io["kw.mask"]), io["out0"], 1e-5)


def test_swiglu_and_audio_mlp(tiny_models, module_io):
    model = tiny_models["base"]
    io = module_io("base", "video.blocks.0.mlp")
    assert_close(model.video.blocks[0].mlp(io["arg0"]), io["out0"], 1e-5)
    io = module_io("base", "audio.blocks.0.mlp")
    assert_close(model.audio.blocks[0].mlp(io["arg0"]), io["out0"], 1e-5)


def test_audio_self_and_text_attention(tiny_models, module_io):
    model = tiny_models["base"]
    io = module_io("base", "audio.blocks.0.attn")
    out = model.audio.blocks[0].attn(io["arg0"], io["arg1"], None, io["arg3"], io["arg4"])
    assert_close(out, io["out0"], 1e-5)
    io = module_io("base", "audio.blocks.0.cross_attn")
    assert_close(
        model.audio.blocks[0].cross_attn(io["arg0"], io["arg1"], io["arg2"].astype(mx.bool_)), io["out0"], 1e-5
    )


def test_av_cross_attention(tiny_models, module_io):
    model, io = tiny_models["base"], module_io("base", "audio.blocks.0.av_cross_attn")
    audio_update, video_update = model.audio.blocks[0].av_cross_attn(*[io[f"arg{i}"] for i in range(6)])
    assert_close(audio_update, io["out0"], 1e-5)
    assert_close(video_update, io["out1"], 1e-5)


@pytest.mark.parametrize("variant", ["base", "fewstep"])
def test_full_forward(tiny_models, inputs, fixture_tensors, variant):
    model = tiny_models[variant]
    kwargs = {}
    if variant == "fewstep":
        kwargs = dict(target_video_sigma=inputs["target_video_sigma"], target_audio_sigma=inputs["target_audio_sigma"])
    video, audio = model(
        inputs["video"],
        inputs["audio"],
        inputs["video_sigma"],
        inputs["audio_sigma"],
        inputs["text"],
        inputs["text_mask"],
        inputs["fps"],
        **kwargs,
    )
    # Random weights blow activations up to ~1e3, so float32 rounding accumulates to ~1e-4 of the output scale.
    assert_close(video, fixture_tensors[f"{variant}.output.video"], 1e-3)
    assert_close(audio, fixture_tensors[f"{variant}.output.audio"], 1e-3)


def test_encoded_text_and_layerwise_eval_match(tiny_models, inputs):
    model = tiny_models["base"]
    args = (inputs["video"], inputs["audio"], inputs["video_sigma"], inputs["audio_sigma"])
    ref = model(*args, inputs["text"], inputs["text_mask"], inputs["fps"])
    encoded = model.encode_text(inputs["text"], inputs["text_mask"])
    out = model(*args, fps=inputs["fps"], encoded_text=encoded, eval_each_layer=True)
    for a, b in zip(out, ref):
        assert_close(a, b, 1e-6)


def test_fewstep_requires_target_sigmas(tiny_models, inputs):
    args = (inputs["video"], inputs["audio"], inputs["video_sigma"], inputs["audio_sigma"])
    with pytest.raises(ValueError):
        tiny_models["fewstep"](*args, inputs["text"], inputs["text_mask"], inputs["fps"])
    with pytest.raises(ValueError):
        tiny_models["base"](
            *args, inputs["text"], inputs["text_mask"], inputs["fps"], inputs["video_sigma"], inputs["audio_sigma"]
        )
