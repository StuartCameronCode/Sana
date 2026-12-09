# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import pytest
from mlx_port.helpers import assert_close, load_phase2, prefixed

from sana_mlx.text_encoder import TEMPLATE, TextEncoder, model_args, remap_weights


@pytest.fixture(scope="module")
def tiny():
    from mlx_lm.models.qwen3 import Qwen3Model

    tensors, meta = load_phase2()
    config, layers = meta["text"]["config"], meta["text"]["layers"]
    model = Qwen3Model(model_args(config))
    weights = remap_weights(prefixed(tensors, "text.weight."))
    model.load_weights(list(weights.items()), strict=True)
    return TextEncoder(model, None, layers=layers, max_length=16), tensors


def test_remap_drops_vision_and_head():
    weights = {"model.language_model.norm.weight": 1, "model.visual.blocks.0.x": 2, "lm_head.weight": 3}
    assert remap_weights(weights) == {"norm.weight": 1}


def test_mrope_reduces_to_default_rope():
    config = dict(
        hidden_size=8, num_hidden_layers=1, intermediate_size=8, num_attention_heads=1, rms_norm_eps=1e-6,
        vocab_size=4, num_key_value_heads=1, max_position_embeddings=8, head_dim=8, tie_word_embeddings=True,
        rope_theta=5e6, rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )  # fmt: skip
    assert model_args(config).rope_theta == 5e6
    with pytest.raises(ValueError):
        model_args({**config, "rope_scaling": {"rope_type": "yarn"}})


def test_hidden_state_taps_match_transformers(tiny):
    encoder, tensors = tiny
    taps = encoder.hidden_states(tensors["text.input_ids"].astype(mx.int32).tolist())
    assert_close(taps[0], tensors["text.taps"], rel=1e-4)


class FakeTokenizer:
    """Character-level tokenizer: one id per character, enough for the prefix/truncation bookkeeping."""

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return type("T", (), {"input_ids": [ord(c) % 97 for c in text]})()


def test_prefix_removal_padding_and_truncation(tiny):
    encoder, _ = tiny
    encoder = TextEncoder(encoder.model, FakeTokenizer(), layers=encoder.layers, max_length=64)
    assert encoder.prefix_length == len(TEMPLATE.split("{}")[0])
    features, mask = encoder("hi")
    suffix = len(TEMPLATE.split("{}")[1])
    assert features.shape == (1, 64, 3 * 64) and int(mask.sum()) == 2 + suffix
    assert float(mx.abs(features[0, 2 + suffix :]).max()) == 0.0
    # The prompt's features equal the full sequence's hidden states with the prefix sliced off.
    full = encoder.hidden_states(encoder.tokenize(TEMPLATE.format("hi")))[0, encoder.prefix_length :]
    assert_close(features[0, : 2 + suffix], full)
    # Long prompts are cut to max_length tokens after the prefix.
    features, mask = encoder("x" * 100)
    assert bool(mask.all()) and encoder.num_tokens("x" * 100) == 100 + suffix
