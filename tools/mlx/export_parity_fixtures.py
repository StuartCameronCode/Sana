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

"""Export PyTorch reference outputs of a tiny SANA-Video 2.5 model for the MLX parity tests.

Needs only CPU PyTorch, timm==0.6.13, einops, importlib_metadata and safetensors: the repository's package
``__init__`` files (which import Triton, xFormers, mmcv, ...) are bypassed by ``torch_reference()``.

    python tools/mlx/export_parity_fixtures.py --out tests/mlx_port/fixtures/sana_video25_tiny.safetensors
"""

import argparse
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def torch_reference():
    """Import the PyTorch SANA-Video 2.5 modules without running the heavy package ``__init__`` files."""
    os.environ.setdefault("DISABLE_XFORMERS", "1")

    def package(name, path):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
        return module

    for name, path in (
        ("diffusion", REPO / "diffusion"),
        ("diffusion.model", REPO / "diffusion/model"),
        ("diffusion.model.nets", REPO / "diffusion/model/nets"),
        ("diffusion.utils", REPO / "diffusion/utils"),
        ("diffusion.scheduler", REPO / "diffusion/scheduler"),
    ):
        package(name, path)

    class Registry:
        def register_module(self, *args, **kwargs):
            return (lambda fn: fn) if not args or not callable(args[0]) else args[0]

    builder = types.ModuleType("diffusion.model.builder")
    builder.MODELS = Registry()
    sys.modules["diffusion.model.builder"] = builder
    dist_utils = types.ModuleType("diffusion.utils.dist_utils")
    dist_utils.get_rank = lambda: 1  # silences the model's constructor log line
    sys.modules["diffusion.utils.dist_utils"] = dist_utils
    logger = types.ModuleType("diffusion.utils.logger")
    logger.get_root_logger = lambda *a, **k: types.SimpleNamespace(info=print)
    sys.modules["diffusion.utils.logger"] = logger
    if "transformers" not in sys.modules:
        try:
            import transformers  # noqa: F401
        except ImportError:
            stub = types.ModuleType("transformers")
            stub.AutoModelForCausalLM = None
            sys.modules["transformers"] = stub

    from diffusion.model.nets import sana_video25
    from diffusion.scheduler import sana_video25_sampler

    return sana_video25, sana_video25_sampler


TINY_VISION = dict(
    text_channels=64,
    text_group_channels=32,
    depth=4,
    hidden_size=128,
    num_heads=2,
    in_channels=8,
    caption_channels=128,
    linear_head_dim=64,
    softmax_head_dim=128,
    attn_res_block_size=2,
)
TINY_AUDIO = dict(hidden_size=64, depth=4, num_heads=2, video_hidden_size=128, text_channels=64)


def build_tiny(sv, fewstep=False, seed=0):
    """Tiny model with every parameter random (zero-initialised tables, gates and AttnRes projections would hide
    bugs). Values are rounded to float16 so the fixture can store them in half the space without changing them.
    The few-step model shares the base weights and adds random time-gap embedders."""
    import torch

    torch.manual_seed(seed)
    video = sv.SanaVideo25Vision(**TINY_VISION)
    video.set_cross_attention_xformers(False)
    model = sv.SanaVideo25Model(video, sv.AudioTransformerConfig(**TINY_AUDIO))

    def randomise(parameters, generator):
        with torch.no_grad():
            for _, parameter in sorted(parameters):
                parameter.copy_((torch.randn(parameter.shape, generator=generator) * 0.2).half().float())

    randomise(model.named_parameters(), torch.Generator().manual_seed(seed + 1))
    if fewstep:
        before = set(model.state_dict())
        sv.enable_fewstep(model)
        added = [(k, p) for k, p in model.named_parameters() if k not in before]
        randomise(added, torch.Generator().manual_seed(seed + 2))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO / "tests/mlx_port/fixtures/sana_video25_tiny.safetensors"))
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file

    sv, sampler = torch_reference()
    torch.set_grad_enabled(False)
    tensors = {}

    def add(prefix, value):
        if isinstance(value, torch.Tensor) and not value.is_complex():
            tensors[prefix] = (
                value.detach().float().clone().contiguous() if value.is_floating_point() else value.clone().contiguous()
            )

    generator = torch.Generator().manual_seed(123)
    t, h, w, n_audio, n_text = 3, 4, 6, 12, 10
    inputs = {
        "video": torch.randn(1, 8, t, h, w, generator=generator),
        "audio": torch.randn(1, n_audio, 64, generator=generator),
        "text": torch.randn(1, n_text, 64, generator=generator),
        "text_mask": torch.tensor([[1] * 7 + [0] * 3], dtype=torch.bool),
        "video_sigma": torch.tensor([0.7342]),
        "audio_sigma": torch.tensor([0.4119]),
        "target_video_sigma": torch.tensor([0.2]),
        "target_audio_sigma": torch.tensor([0.1]),
        "fps": torch.tensor([24.0]),
    }
    for key, value in inputs.items():
        add(f"input.{key}", value)

    for variant, fewstep in (("base", False), ("fewstep", True)):
        model = build_tiny(sv, fewstep=fewstep)
        for key, value in model.state_dict().items():
            if variant == "base" or f"base.weight.{key}" not in tensors:
                tensors[f"{variant}.weight.{key}"] = value.detach().half().clone().contiguous()
        captured = {}
        hooks = []
        for name in (
            "video.blocks.0.attn",  # gated linear attention
            "video.blocks.3.attn",  # gated softmax attention (the anchor layer)
            "video.blocks.0.cross_attn",
            "audio.blocks.0.attn",
            "audio.blocks.0.cross_attn",
            "audio.blocks.0.av_cross_attn",
            "audio.blocks.0.mlp",
            "video.blocks.0.mlp",
        ):

            def hook(module, hook_args, hook_kwargs, output, name=name):
                if name in captured:  # keep the first call only
                    return
                captured[name] = True
                for i, value in enumerate(hook_args):
                    add(f"{variant}.module.{name}.arg{i}", value)
                for key, value in hook_kwargs.items():
                    add(f"{variant}.module.{name}.kw.{key}", value)
                outputs = output if isinstance(output, tuple) else (output,)
                for i, value in enumerate(outputs):
                    add(f"{variant}.module.{name}.out{i}", value)

            hooks.append(model.get_submodule(name).register_forward_hook(hook, with_kwargs=True))
        kwargs = {k: inputs[k] for k in ("video", "audio", "video_sigma", "audio_sigma", "text", "text_mask", "fps")}
        if fewstep:
            kwargs.update(
                target_video_sigma=inputs["target_video_sigma"], target_audio_sigma=inputs["target_audio_sigma"]
            )
        video_out, audio_out = model(**kwargs)
        for hook_handle in hooks:
            hook_handle.remove()
        add(f"{variant}.output.video", video_out)
        add(f"{variant}.output.audio", audio_out)

    # Deterministic sampler pieces.
    cfg = sampler.AVSamplerConfig()
    clock = torch.linspace(1, 0, cfg.steps + 1)
    add("sampler.base.video_sigmas", sampler.shift_sigma(clock, cfg.video_shift))
    add("sampler.base.audio_sigmas", sampler.shift_sigma(clock, cfg.audio_shift))
    few = sampler.FewStepSamplerConfig()
    for steps in (8, 4):
        for tokens in (16 * 24 * 42, 31 * 24 * 42, 46 * 24 * 42, 2000):
            shift = sampler.fewstep_video_shift(tokens, few)
            video_sigmas = torch.tensor(sampler.FEWSTEP_VIDEO_SIGMAS[steps] + (0.0,), dtype=torch.float64)
            audio_sigmas = sampler.shift_sigma(sampler.shift_sigma(video_sigmas, 1.0 / shift), few.audio_shift)
            add(f"sampler.fewstep{steps}.tokens{tokens}.video_shift", torch.tensor([shift], dtype=torch.float64))
            add(f"sampler.fewstep{steps}.tokens{tokens}.audio_sigmas", audio_sigmas)
    cond, guided = torch.randn(1, 8, 3, 4, 6, generator=generator), torch.randn(1, 8, 3, 4, 6, generator=generator)
    add("sampler.rescale.cond", cond)
    add("sampler.rescale.guided", guided)
    add("sampler.rescale.out", sampler.rescale_cfg(cond, guided, 0.7))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: (v.float() if v.dtype == torch.float64 else v) for k, v in tensors.items()}
    tensors = {k: (v.to(torch.uint8) if v.dtype == torch.bool else v) for k, v in tensors.items()}
    save_file(tensors, args.out, metadata={"source": "tools/mlx/export_parity_fixtures.py", "torch": torch.__version__})
    print(f"Saved {len(tensors)} tensors to {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
