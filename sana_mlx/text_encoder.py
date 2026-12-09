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

"""Qwen3-VL-4B text features for SANA-Video 2.5 in MLX (port of ``diffusion/model/qwen/qwen3_vl_text.py``).

Only the language model of Qwen3-VL runs, through ``mlx_lm``'s ``qwen3`` model. With text-only input the
interleaved multimodal RoPE has equal temporal/height/width positions, which is exactly 1-D RoPE with the same
frequencies, so ``rope_scaling`` is dropped. The features are the concatenated hidden states
``hidden_states[6, 12, 18, 24, 30, 36]`` of Hugging Face (index 0 = embeddings, index k = output of layer k - 1,
index 36 = after the final norm).

Differences from the PyTorch encoder: prompts are encoded one at a time without left padding (positions start at 0).
RoPE attention scores depend only on relative positions and padding is masked out, so the result is the same up to
rounding.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

import mlx.core as mx

TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
DEFAULT_PATH = "hf://Efficient-Large-Model/SANA-Video_2.5/text_encoder"
DEFAULT_LAYERS = (6, 12, 18, 24, 30, 36)
PREFIX = "model.language_model."


def model_args(text_config: dict):
    from mlx_lm.models.qwen3 import ModelArgs

    keys = (
        "hidden_size num_hidden_layers intermediate_size num_attention_heads rms_norm_eps vocab_size "
        "num_key_value_heads max_position_embeddings head_dim tie_word_embeddings"
    ).split()
    rope = text_config.get("rope_scaling") or text_config.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"Unsupported RoPE scaling {rope}")
    theta = text_config.get("rope_theta") or rope.get("rope_theta")
    return ModelArgs(model_type="qwen3", rope_theta=theta, **{k: text_config[k] for k in keys})


def remap_weights(weights: dict) -> dict:
    """Hugging Face Qwen3-VL keys -> mlx-lm ``Qwen3Model`` keys; the vision tower and lm_head are dropped."""
    return {k[len(PREFIX) :]: v for k, v in weights.items() if k.startswith(PREFIX)}


class TextEncoder:
    def __init__(self, model, tokenizer, layers: Sequence[int] = DEFAULT_LAYERS, max_length: int = 1024, name=""):
        self.model, self.tokenizer = model, tokenizer
        self.layers, self.max_length, self.name = tuple(layers), max_length, name
        self.prefix_length = len(self.tokenize(TEMPLATE.split("{}")[0])) if tokenizer is not None else 0

    @classmethod
    def from_pretrained(cls, path: str = DEFAULT_PATH, dtype=mx.bfloat16, **kwargs) -> "TextEncoder":
        from mlx_lm.models.qwen3 import Qwen3Model
        from transformers import AutoTokenizer

        from sana_mlx.hub import resolve_dir

        folder = resolve_dir(path)
        config = json.loads((Path(folder) / "config.json").read_text())
        model = Qwen3Model(model_args(config.get("text_config", config)))
        weights = {}
        for file in sorted(Path(folder).glob("*.safetensors")):
            weights.update(remap_weights(mx.load(str(file))))
        weights = {k: v.astype(dtype) for k, v in weights.items()}
        model.load_weights(list(weights.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())
        return cls(model, AutoTokenizer.from_pretrained(folder), name=str(path), **kwargs)

    def tokenize(self, text: str):
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def num_tokens(self, prompt: str) -> int:
        return len(self.tokenize(TEMPLATE.format(prompt))) - self.prefix_length

    def token_ids(self, prompt: str):
        """Template, tokenize and truncate like the PyTorch encoder (``max_length + prefix`` tokens)."""
        return self.tokenize(TEMPLATE.format(prompt))[: self.max_length + self.prefix_length]

    def hidden_states(self, ids) -> mx.array:
        """Concatenated taps (1, n, hidden * len(layers)) for token ids (n,)."""
        model = self.model
        h = model.embed_tokens(mx.array(ids)[None])
        mask = "causal" if h.shape[1] > 1 else None
        taps = {0: h} if 0 in self.layers else {}
        last = len(model.layers)
        for index, layer in enumerate(model.layers, start=1):
            h = layer(h, mask, None)
            if index in self.layers and index != last:
                taps[index] = h
        if last in self.layers:
            taps[last] = model.norm(h)
        return mx.concatenate([taps[i] for i in self.layers], axis=-1)

    def __call__(self, prompt: str) -> Tuple[mx.array, mx.array]:
        """Features (1, max_length, hidden * len(layers)) and a boolean mask (1, max_length)."""
        hidden = self.hidden_states(self.token_ids(prompt))[:, self.prefix_length :]
        n = hidden.shape[1]
        features = mx.concatenate([hidden, mx.zeros((1, self.max_length - n, hidden.shape[-1]), hidden.dtype)], 1)
        mask = mx.arange(self.max_length)[None] < n
        mx.eval(features, mask)
        return features, mask


class FeatureCache:
    """Text features on disk, keyed by encoder and prompt."""

    def __init__(self, root: Optional[str] = None):
        self.root = Path(os.path.expanduser(root or "~/.cache/sana_mlx/text"))

    def path(self, encoder_name: str, prompt: str) -> Path:
        digest = hashlib.sha256(f"{encoder_name}\0{prompt}".encode()).hexdigest()[:32]
        return self.root / f"{digest}.safetensors"

    def get(self, encoder_name: str, prompt: str):
        path = self.path(encoder_name, prompt)
        if not path.exists():
            return None
        data = mx.load(str(path))
        return data["features"], data["mask"].astype(mx.bool_)

    def put(self, encoder_name: str, prompt: str, features, mask) -> None:
        path = self.path(encoder_name, prompt)
        path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(path), {"features": features, "mask": mask.astype(mx.uint8)})
