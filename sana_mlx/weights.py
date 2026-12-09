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

"""Load PyTorch SANA-Video 2.5 checkpoints into the MLX model, quantize, and save MLX-native weights.

MLX parameter names equal the PyTorch ones except ``video.x_embedder.proj.weight``, a Conv3d with a
(1, 1, 1) kernel in PyTorch and a Linear here.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from sana_mlx.video25 import SanaVideo25Config, SanaVideo25Model

# Buffers that SanaVideo25Vision deletes; older checkpoints may still carry them.
IGNORED_KEYS = re.compile(r"^video\.(pos_embed|y_embedder\.y_embedding)$")
FEWSTEP_KEYS = re.compile(r"^(video\.delta_embedder\.|audio\.(t_delta_embedder|video_t_delta_embedder)\.)")
# Linear layers that may be quantized: the projections inside the transformer blocks.
QUANTIZABLE = re.compile(r"^(video|audio)\.blocks\.\d+\.")
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"  # single file; large conversions write model-00001-of-0000N.safetensors shards


def remap_key(key: str, value: mx.array):
    """PyTorch key/value -> MLX key/value, or None to drop it."""
    if IGNORED_KEYS.match(key):
        return None
    if key == "video.x_embedder.proj.weight" and value.ndim == 5:
        value = value.reshape(value.shape[0], value.shape[1])
    return key, value


def resolve_path(path: str) -> str:
    """A local path, or ``hf://<owner>/<repo>/<file>`` downloaded through the Hugging Face cache."""
    if not path.startswith("hf://"):
        return path
    from huggingface_hub import hf_hub_download

    owner, repo, *rest = path[len("hf://") :].split("/")
    return hf_hub_download(f"{owner}/{repo}", "/".join(rest))


def load_torch_state(path: str) -> Dict[str, mx.array]:
    """Read a PyTorch-layout ``.safetensors`` state dict (bf16 included) lazily with ``mx.load``."""
    path = resolve_path(path)
    if not path.endswith(".safetensors"):
        raise ValueError("Only .safetensors checkpoints are supported (convert .pth files with PyTorch first).")
    return mx.load(path)


def convert_state(state: Dict[str, mx.array], dtype=None) -> Dict[str, mx.array]:
    out = {}
    for key, value in state.items():
        mapped = remap_key(key, value)
        if mapped is None:
            continue
        key, value = mapped
        out[key] = value.astype(dtype) if dtype is not None and mx.issubdtype(value.dtype, mx.floating) else value
    return out


def check_keys(model: nn.Module, state: Dict[str, mx.array]) -> None:
    expected = {k: v.shape for k, v in tree_flatten(model.parameters())}
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    wrong = sorted(k for k in set(expected) & set(state) if tuple(expected[k]) != tuple(state[k].shape))
    if missing or unexpected or wrong:
        details = []
        for name, keys in (("missing", missing), ("unexpected", unexpected), ("wrong shape", wrong)):
            if keys:
                details.append(f"{len(keys)} {name}: {', '.join(keys[:8])}{' …' if len(keys) > 8 else ''}")
        raise ValueError("Weights do not match the model: " + "; ".join(details))


def quantize_predicate(group_size: int = 64):
    def predicate(path: str, module: nn.Module) -> bool:
        return (
            isinstance(module, nn.Linear)
            and QUANTIZABLE.match(path) is not None
            and module.weight.shape[-1] % group_size == 0
            and module.weight.shape[0] >= 8
        )

    return predicate


def quantize_model(model: nn.Module, bits: int, group_size: int = 64, eval_per_block: bool = True) -> None:
    """Quantize the block projections in place. With ``eval_per_block``, each block is evaluated right after
    quantization, so the full-precision weights of only one block need to exist at a time (useful for random or
    lazily loaded weights)."""
    predicate = quantize_predicate(group_size)
    if not eval_per_block:
        nn.quantize(model, group_size=group_size, bits=bits, class_predicate=predicate)
        return
    for tower in (model.video, model.audio):
        prefix = "video" if tower is model.video else "audio"
        for index, block in enumerate(tower.blocks):
            nn.quantize(
                block,
                group_size=group_size,
                bits=bits,
                class_predicate=lambda path, module: predicate(f"{prefix}.blocks.{index}.{path}", module),
            )
            mx.eval(block.parameters())


def build_model(config: SanaVideo25Config, bits: Optional[int] = None, group_size: int = 64) -> SanaVideo25Model:
    model = SanaVideo25Model(config)
    if bits and bits < 16:
        nn.quantize(model, group_size=group_size, bits=bits, class_predicate=quantize_predicate(group_size))
    return model


def save_mlx(
    model: nn.Module,
    out_dir: str,
    config: SanaVideo25Config,
    bits: Optional[int],
    group_size: int = 64,
    extra: Optional[dict] = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / WEIGHTS_FILE), weights, metadata={"format": "mlx"})
    meta = {"model": "SanaVideo25", "config": config.to_dict(), "quantization": None}
    if bits and bits < 16:
        meta["quantization"] = {"bits": bits, "group_size": group_size}
    meta.update(extra or {})
    (out / CONFIG_FILE).write_text(json.dumps(meta, indent=2))


def load_mlx(model_dir: str, dtype=None) -> SanaVideo25Model:
    """Load a directory written by ``save_mlx`` / ``tools/mlx/convert_sana_video25.py``."""
    meta = json.loads((Path(model_dir) / CONFIG_FILE).read_text())
    config = SanaVideo25Config.from_dict(meta["config"])
    quant = meta.get("quantization") or {}
    model = build_model(config, quant.get("bits"), quant.get("group_size", 64))
    weights = load_weight_files(model_dir)
    if dtype is not None:  # cast full-precision weights; quantization scales/biases keep their dtype
        weights = {
            k: v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) and not k.endswith((".scales", ".biases")) else v
            for k, v in weights.items()
        }
    check_keys(model, weights)
    model.load_weights(list(weights.items()), strict=True)
    return model


def weight_files(model_dir: str):
    files = sorted(Path(model_dir).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No model*.safetensors in {model_dir}")
    return files


def load_weight_files(model_dir: str) -> Dict[str, mx.array]:
    weights = {}
    for path in weight_files(model_dir):
        weights.update(mx.load(str(path)))
    return weights


def linear_paths(model: nn.Module) -> set:
    """Module paths of every ``nn.Linear`` in the model (no parameter is evaluated)."""
    return {path for path, module in model.named_modules() if isinstance(module, nn.Linear)}


def convert_checkpoint(
    checkpoint: str,
    out_dir: str,
    bits: int = 8,
    group_size: int = 64,
    dtype=mx.bfloat16,
    shard_bytes: int = 2 * 1024**3,
    config: Optional[SanaVideo25Config] = None,
    log=print,
) -> dict:
    """Convert a PyTorch checkpoint to an MLX directory, tensor by tensor, writing ~``shard_bytes`` shards.

    Peak memory stays around one shard plus one tensor, so the 34 GB checkpoints convert on a 32 GB Mac.
    Linear layers inside the transformer blocks are quantized to ``bits`` (8 or 4); everything else, and all
    weights when ``bits`` is 16, is stored in ``dtype``.
    """
    state = convert_state(load_torch_state(checkpoint))  # lazy: a tensor is read from disk when evaluated
    config = config or SanaVideo25Config()
    config.fewstep = any(FEWSTEP_KEYS.match(k) for k in state)
    model = SanaVideo25Model(config)  # lazy parameters: used for names and shapes only
    check_keys(model, state)
    predicate = quantize_predicate(group_size)
    modules = dict(model.named_modules())
    quantized_paths = {p for p in linear_paths(model) if bits < 16 and predicate(p, modules[p])}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("model*.safetensors"):
        old.unlink()
    shards, current, current_bytes, total_bytes = [], {}, 0, 0

    def flush():
        nonlocal current, current_bytes
        if current:
            name = f"model-{len(shards) + 1:05d}.safetensors"
            mx.save_safetensors(str(out / name), current, metadata={"format": "mlx"})
            shards.append(name)
            log(f"  wrote {name} ({current_bytes / 1e9:.2f} GB)")
            current, current_bytes = {}, 0

    for key in sorted(state):
        value = state.pop(key)  # drop the reference so converted tensors are freed after their shard is written
        module_path = key.rsplit(".", 1)[0]
        if key.endswith(".weight") and module_path in quantized_paths:
            wq, scales, biases = mx.quantize(value.astype(dtype), group_size=group_size, bits=bits)
            items = {key: wq, f"{module_path}.scales": scales, f"{module_path}.biases": biases}
        else:
            items = {key: value.astype(dtype) if mx.issubdtype(value.dtype, mx.floating) else value}
        mx.eval(list(items.values()))
        for item_key, item in items.items():
            current[item_key] = item
            current_bytes += item.nbytes
            total_bytes += item.nbytes
        if current_bytes >= shard_bytes:
            flush()
    flush()
    # Shard names carry the total count once it is known.
    final = []
    for index, name in enumerate(shards, 1):
        target = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        (out / name).rename(out / target)
        final.append(target)
    meta = {
        "model": "SanaVideo25",
        "config": config.to_dict(),
        "quantization": {"bits": bits, "group_size": group_size} if bits < 16 else None,
        "dtype": str(dtype),
        "source": checkpoint,
        "files": final,
        "bytes": total_bytes,
    }
    (out / CONFIG_FILE).write_text(json.dumps(meta, indent=2))
    return meta


def load_torch_checkpoint(path: str, config: Optional[SanaVideo25Config] = None, dtype=mx.bfloat16) -> SanaVideo25Model:
    """Build the model for a PyTorch checkpoint (few-step detected from its keys) and load it strictly."""
    state = convert_state(load_torch_state(path), dtype)
    config = config or SanaVideo25Config()
    config.fewstep = any(FEWSTEP_KEYS.match(k) for k in state)
    model = SanaVideo25Model(config)
    check_keys(model, state)
    model.load_weights(list(state.items()), strict=True)
    return model


def iter_block_state(state: Dict[str, mx.array], prefix: str) -> Iterable:
    return ((k[len(prefix) :], v) for k, v in state.items() if k.startswith(prefix))


def file_size_gb(path: str) -> float:
    return os.path.getsize(path) / 1e9


__all__ = [
    "build_model",
    "check_keys",
    "convert_state",
    "load_mlx",
    "load_torch_checkpoint",
    "load_torch_state",
    "quantize_model",
    "quantize_predicate",
    "remap_key",
    "save_mlx",
    "tree_unflatten",
]
