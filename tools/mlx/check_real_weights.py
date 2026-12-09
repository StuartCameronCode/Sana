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

"""Check the MLX port against the PyTorch model with a real SANA-Video 2.5 checkpoint.

Stage 1 (``--stage torch``, needs torch, ~4 GB of memory) runs the PyTorch model in float32 on the CPU for a small
latent. The full model would need 68 GB in float32, so it is built with empty weights and every large layer's weights
are streamed from the checkpoint just before the layer runs and dropped afterwards. It records the final outputs and
the inputs/outputs of selected modules.

Stage 2 (``--stage mlx``, torch-free) runs the MLX model on the same inputs: float32 per-module parity on the real
weights, then the full forward with bf16 weights and with converted 8-/4-bit weights, each against the float32
reference.

    python tools/mlx/check_real_weights.py --stage torch --checkpoint <fewstep.safetensors> --work /tmp/sv25check
    python tools/mlx/check_real_weights.py --stage mlx --checkpoint <fewstep.safetensors> --work /tmp/sv25check \\
        --mlx_dirs ~/Models/sana-video25-mlx/fewstep-8bit ~/Models/sana-video25-mlx/fewstep-4bit
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MODULES = (
    "video.blocks.0.attn",
    "video.blocks.3.attn",
    "video.blocks.0.cross_attn",
    "video.blocks.0.mlp",
    "video.blocks.39.mlp",
    "audio.blocks.0.attn",
    "audio.blocks.0.cross_attn",
    "audio.blocks.0.av_cross_attn",
    "audio.blocks.0.mlp",
)
THW = (3, 8, 12)  # latent frames, height, width: 288 video tokens
AUDIO_TOKENS = 28  # 17 frames at 24 fps ≈ 0.71 s × 40 tokens/s
TEXT_TOKENS, TEXT_VALID = 64, 50
EAGER_LIMIT = 4_000_000  # modules with fewer parameters stay loaded; larger leaf modules are streamed


def make_inputs(fewstep: bool, seed: int = 0):
    import numpy as np

    rng = np.random.default_rng(seed)
    video_sigma = 0.9471688271 if fewstep else 0.9
    values = {
        "video": rng.standard_normal((1, 128) + THW).astype(np.float32),
        "audio": rng.standard_normal((1, AUDIO_TOKENS, 64)).astype(np.float32),
        "text": rng.standard_normal((1, TEXT_TOKENS, 15360)).astype(np.float32),
        "text_mask": (np.arange(TEXT_TOKENS) < TEXT_VALID)[None].astype(np.uint8),
        "video_sigma": np.array([video_sigma], np.float32),
        "audio_sigma": np.array([0.8], np.float32),
        "fps": np.array([24.0], np.float32),
    }
    if fewstep:
        values["target_video_sigma"] = np.zeros(1, np.float32)
        values["target_audio_sigma"] = np.zeros(1, np.float32)
    return values


# --------------------------------------------------------------------------------------------------- stage 1: torch


def run_torch(checkpoint: str, work: Path):
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from safetensors.numpy import save_file

    from tools.mlx.export_parity_fixtures import torch_reference

    sv, _ = torch_reference()
    handle = safe_open(checkpoint, "pt")
    keys = set(handle.keys())
    fewstep = any(k.startswith("video.delta_embedder.") for k in keys)
    with init_empty_weights(include_buffers=False):
        model = sv.SanaVideo25()
        if fewstep:
            sv.enable_fewstep(model)
    model.video.set_cross_attention_xformers(False)
    model.eval()

    def materialise(module, prefix, recurse):
        for name, param in list(module.named_parameters(recurse=recurse)):
            owner_path, _, leaf = name.rpartition(".")
            owner = module.get_submodule(owner_path) if owner_path else module
            key = f"{prefix}.{name}" if prefix else name
            value = handle.get_tensor(key).float()
            if key == "video.x_embedder.proj.weight":
                value = value.reshape(param.shape)
            owner._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)

    def release(module):
        for leaf, param in list(module._parameters.items()):
            if param is not None:
                module._parameters[leaf] = torch.nn.Parameter(torch.empty(param.shape, device="meta"), False)

    streamed = 0
    for name, module in model.named_modules():
        direct = sum(p.numel() for p in module.parameters(recurse=False))
        if not direct:
            continue
        has_param_children = any(sum(p.numel() for p in c.parameters()) for c in module.children())
        if has_param_children or direct <= EAGER_LIMIT:
            materialise(module, name, recurse=False)
        else:
            module.register_forward_pre_hook(lambda m, args, name=name: materialise(m, name, recurse=False))
            module.register_forward_hook(lambda m, args, out: release(m))
            streamed += 1
    print(f"PyTorch reference: few-step={fewstep}, {streamed} streamed layers")

    inputs = make_inputs(fewstep)
    torch_inputs = {k: torch.from_numpy(v) for k, v in inputs.items()}
    torch_inputs["text_mask"] = torch_inputs["text_mask"].bool()
    tensors = {f"input.{k}": v for k, v in inputs.items()}
    captured = set()

    def add(key, value):
        if isinstance(value, torch.Tensor) and not value.is_complex() and value.device.type != "meta":
            tensors[key] = value.detach().float().contiguous().numpy() if value.is_floating_point() else value.numpy()

    for name in MODULES:

        def hook(module, args, kwargs, output, name=name):
            if name in captured:
                return
            captured.add(name)
            for i, value in enumerate(args):
                add(f"module.{name}.arg{i}", value)
            for key, value in kwargs.items():
                add(f"module.{name}.kw.{key}", value)
            for i, value in enumerate(output if isinstance(output, tuple) else (output,)):
                add(f"module.{name}.out{i}", value)

        model.get_submodule(name).register_forward_hook(hook, with_kwargs=True)

    start = time.time()
    with torch.no_grad():
        video, audio = model(**torch_inputs)
    add("output.video", video)
    add("output.audio", audio)
    work.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(work / "torch_reference.safetensors"))
    print(f"PyTorch float32 forward: {time.time() - start:.0f} s; saved {len(tensors)} tensors to {work}")


# ----------------------------------------------------------------------------------------------------- stage 2: MLX


def run_mlx(checkpoint: str, work: Path, mlx_dirs, report_path):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from sana_mlx.video25 import SanaVideo25Config, SanaVideo25Model
    from sana_mlx.weights import FEWSTEP_KEYS, load_mlx, load_torch_checkpoint, load_torch_state, remap_key

    ref = mx.load(str(work / "torch_reference.safetensors"))
    report = {"checkpoint": checkpoint, "latent_thw": THW, "audio_tokens": AUDIO_TOKENS, "modules": {}, "full": {}}

    def rel(out, target):
        out, target = out.astype(mx.float32), target.astype(mx.float32)
        max_rel = float(mx.abs(out - target).max() / mx.maximum(mx.abs(target).max(), 1e-12))
        rms_rel = float(mx.sqrt(mx.mean((out - target) ** 2) / mx.maximum(mx.mean(target**2), 1e-24)))
        cos = float(mx.sum(out * target) / mx.sqrt(mx.sum(out**2) * mx.sum(target**2)))
        return {"max_rel": max_rel, "rms_rel": rms_rel, "cosine": cos}

    def io(name):
        prefix = f"module.{name}."
        return {k[len(prefix) :]: v for k, v in ref.items() if k.startswith(prefix)}

    state = load_torch_state(checkpoint)
    fewstep = any(FEWSTEP_KEYS.match(k) for k in state)
    config = SanaVideo25Config(fewstep=fewstep)
    skeleton = SanaVideo25Model(config)  # lazy zeros; only the modules under test get weights

    def module_with_weights(name, dtype=mx.float32):
        module = skeleton.get_submodule(name) if hasattr(skeleton, "get_submodule") else eval_path(skeleton, name)
        params = []
        for key, _ in tree_flatten(module.parameters()):
            mapped = remap_key(f"{name}.{key}", state[f"{name}.{key}"])
            params.append((key, mapped[1].astype(dtype)))
        module.load_weights(params, strict=True)
        return module

    rope = skeleton.video.rope_tables(THW)

    def call(module, name, quantized=False):
        d = io(name)
        if name.startswith("video") and name.endswith(".attn"):
            kind = "softmax" if name == "video.blocks.3.attn" else "linear"
            return (module(d["arg0"], rope[kind]),)
        if name == "video.blocks.0.cross_attn":
            return (module(d["arg0"], d["arg1"], d["kw.mask"].astype(mx.bool_)),)
        if name.endswith(".mlp"):
            return (module(d["arg0"]),)
        if name == "audio.blocks.0.attn":
            return (module(d["arg0"], d["arg1"], None, d["arg3"], d["arg4"]),)
        if name == "audio.blocks.0.cross_attn":
            return (module(d["arg0"], d["arg1"], d["arg2"].astype(mx.bool_)),)
        if name == "audio.blocks.0.av_cross_attn":
            return tuple(module(*[d[f"arg{i}"] for i in range(6)]))
        raise KeyError(name)

    print("Per-module parity on real weights (float32 MLX vs float32 PyTorch, inputs captured from the reference):")
    for name in MODULES:
        module = module_with_weights(name)
        outs = call(module, name)
        results = {}
        for bits in (32, 8, 4):
            if bits < 32:
                import copy

                quantized = copy.deepcopy(module)
                nn.quantize(
                    quantized,
                    group_size=64,
                    bits=bits,
                    class_predicate=lambda p, m: isinstance(m, nn.Linear)
                    and m.weight.shape[-1] % 64 == 0
                    and m.weight.shape[0] >= 8,
                )
                outs_q = call(quantized, name)
            else:
                outs_q = outs
            results[f"{bits}bit" if bits < 32 else "fp32"] = [rel(o, io(name)[f"out{i}"]) for i, o in enumerate(outs_q)]
        report["modules"][name] = results
        fp, q8, q4 = (results[k][0] for k in ("fp32", "8bit", "4bit"))
        print(
            f"  {name:32s} fp32 max_rel {fp['max_rel']:.1e}   8-bit rms_rel {q8['rms_rel']:.1e}   "
            f"4-bit rms_rel {q4['rms_rel']:.1e}"
        )
    del skeleton
    gc.collect()

    args_in = {k[len("input.") :]: v for k, v in ref.items() if k.startswith("input.")}
    args_in["text_mask"] = args_in["text_mask"].astype(mx.bool_)

    def full(model, label):
        start = time.time()
        video, audio = model(
            args_in["video"],
            args_in["audio"],
            args_in["video_sigma"],
            args_in["audio_sigma"],
            args_in["text"].astype(mx.bfloat16),
            args_in["text_mask"],
            args_in["fps"],
            args_in.get("target_video_sigma"),
            args_in.get("target_audio_sigma"),
            eval_each_layer=True,
        )
        mx.eval(video, audio)
        result = {
            "video": rel(video, ref["output.video"]),
            "audio": rel(audio, ref["output.audio"]),
            "seconds": round(time.time() - start, 1),
            "peak_gb": round(mx.get_peak_memory() / 1e9, 1),
        }
        # The model predicts noise - x0; the clean-latent estimate is what a few-step sampler keeps.
        sv = float(args_in["video_sigma"][0])
        x0, x0_ref = args_in["video"] - sv * video, args_in["video"] - sv * ref["output.video"]
        result["video_x0"] = rel(x0, x0_ref)
        report["full"][label] = result
        print(
            f"  {label:10s} video rms_rel {result['video']['rms_rel']:.2e} cos {result['video']['cosine']:.5f} | "
            f"x0 rms_rel {result['video_x0']['rms_rel']:.2e} | audio rms_rel {result['audio']['rms_rel']:.2e} "
            f"cos {result['audio']['cosine']:.5f}"
        )

    print("Full forward vs the float32 PyTorch reference:")
    mx.reset_peak_memory()
    model = load_torch_checkpoint(checkpoint, dtype=mx.bfloat16)
    full(model, "bf16")
    del model
    gc.collect()
    mx.clear_cache()
    for directory in mlx_dirs:
        mx.reset_peak_memory()
        model = load_mlx(os.path.expanduser(directory))
        meta = json.loads((Path(os.path.expanduser(directory)) / "config.json").read_text())
        bits = (meta.get("quantization") or {}).get("bits", 16)
        full(model, f"{bits}bit")
        del model
        gc.collect()
        mx.clear_cache()
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2))
        print(f"Report written to {report_path}")


def eval_path(module, path):
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["torch", "mlx"], required=True)
    parser.add_argument("--checkpoint", required=True, help="PyTorch .safetensors (hf://… allowed).")
    parser.add_argument("--work", required=True, help="Folder for the reference tensors.")
    parser.add_argument("--mlx_dirs", nargs="*", default=[], help="Converted MLX folders to check (stage mlx).")
    parser.add_argument("--report", default=None, help="Write a JSON report (stage mlx).")
    args = parser.parse_args()
    from sana_mlx.weights import resolve_path

    checkpoint = resolve_path(args.checkpoint)
    if args.stage == "torch":
        run_torch(checkpoint, Path(args.work))
    else:
        run_mlx(checkpoint, Path(args.work), args.mlx_dirs, args.report)


if __name__ == "__main__":
    main()
