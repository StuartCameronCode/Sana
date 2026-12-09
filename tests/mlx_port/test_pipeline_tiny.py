# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""End-to-end smoke test of the MLX pipeline and CLI wiring with tiny random-weight components."""

import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx_port.helpers import load_phase2, prefixed

from sana_mlx.pipeline import Clip, GenerationConfig, Video25Pipeline

REPO = Path(__file__).resolve().parents[2]


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return type("T", (), {"input_ids": [ord(c) % 97 for c in text]})()


@pytest.fixture(scope="module")
def components(tiny_models):
    from mlx_lm.models.qwen3 import Qwen3Model

    from sana_mlx.audio_vae import AudioDecoder
    from sana_mlx.text_encoder import TextEncoder, model_args, remap_weights
    from sana_mlx.video_vae import VideoDecoder
    from sana_mlx.video_vae import convert_state as convert_video

    tensors, meta = load_phase2()
    text_model = Qwen3Model(model_args(meta["text"]["config"]))
    text_model.load_weights(list(remap_weights(prefixed(tensors, "text.weight.")).items()))
    video = VideoDecoder(meta["video"])
    state = {k: np.array(v) for k, v in prefixed(tensors, "video.weight.").items()}
    video.load_weights([(k, mx.array(v)) for k, v in convert_video(state).items()])
    audio_config = {**meta["audio"], "latent_channels": 32, "latents_mean": [0.0] * 32, "latents_std": [1.0] * 32}
    loaded = []

    def track(name, value):
        loaded.append(name)
        return value

    return loaded, {
        # The tiny DiT reads 64-channel text features: one 64-wide tap of the tiny text model.
        "text_encoder": lambda cfg: track("text", TextEncoder(text_model, CharTokenizer(), layers=(3,), max_length=48)),
        "transformer": lambda cfg: track("transformer", tiny_models["fewstep" if cfg.fewstep else "base"]),
        "audio_vae": lambda cfg: track("audio", AudioDecoder(audio_config)),
        "video_vae": lambda cfg: track("video", video),
    }


def tiny_config(**kwargs):
    defaults = dict(duration=1, fps=8, height=64, width=64, latent_channels=8, prompt_mode="fast", text_cache=False)
    return GenerationConfig(**{**defaults, **kwargs})


def test_fewstep_end_to_end(tmp_path, components):
    av = pytest.importorskip("av")
    loaded, factories = components
    loaded.clear()
    pipeline = Video25Pipeline(tiny_config(fewstep=True, steps=4), components=factories, log=lambda *a: None)
    (path,) = pipeline(["A cat plays the piano."], str(tmp_path))
    assert loaded == ["text", "transformer", "audio", "video"]
    with av.open(path) as container:
        assert container.streams.audio[0].channels == 2
        assert sum(1 for _ in container.decode(video=0)) == 8  # duration * fps; the closing frame is dropped
    sidecar = json.loads(Path(path).with_suffix(".json").read_text())
    assert [s["name"] for s in sidecar["stages"]] == ["text_encoder", "transformer", "audio_vae", "video_vae"]
    assert sidecar["model_prompt"] == "integrated_multimodal_description: A cat plays the piano."
    assert Path(path).with_suffix(".txt").read_text().strip() == sidecar["model_prompt"]


def test_h3_free_never_loads_the_audio_vae(tmp_path, components):
    av = pytest.importorskip("av")
    loaded, factories = components
    loaded.clear()
    cfg = tiny_config(fewstep=False, steps=2, no_audio=True)
    (path,) = Video25Pipeline(cfg, components=factories, log=lambda *a: None)(["A cat."], str(tmp_path))
    assert "audio" not in loaded
    with av.open(path) as container:
        assert not container.streams.audio
    with pytest.raises(ValueError):
        tiny_config(fewstep=True, no_audio=True)


def test_transformer_must_match_fewstep_flag(tmp_path, components):
    _, factories = components
    wrong = {
        **factories,
        "transformer": lambda cfg: factories["transformer"](GenerationConfig(fewstep=not cfg.fewstep)),
    }
    pipeline = Video25Pipeline(tiny_config(fewstep=True, steps=4), components=wrong, log=lambda *a: None)
    with pytest.raises(ValueError, match="base model"):
        pipeline(["A cat."], str(tmp_path))


def test_text_cache_is_keyed_by_max_length(tmp_path, components, monkeypatch):
    from sana_mlx import text_encoder

    _, factories = components
    monkeypatch.setattr(text_encoder.FeatureCache, "__init__", lambda self, root=None: setattr(self, "root", tmp_path))
    lengths = []
    for max_length in (48, 40):
        encoder_factory = factories["text_encoder"]

        def factory(cfg, encoder_factory=encoder_factory, max_length=max_length):
            encoder = encoder_factory(cfg)
            encoder.max_length = max_length
            return encoder

        pipeline = Video25Pipeline(
            tiny_config(text_cache=True, text_max_length=max_length),
            components={**factories, "text_encoder": factory},
            log=lambda *a: None,
        )
        clips = [Clip("A cat.", model_prompt="A cat.")]
        pipeline.encode_text(clips)
        lengths.append(clips[0].text.shape[1])
    assert lengths == [48, 40]


def test_sana_mlx_and_cli_do_not_import_torch():
    code = (
        "import sys, importlib, pkgutil, sana_mlx\n"
        "for m in pkgutil.iter_modules(sana_mlx.__path__): importlib.import_module('sana_mlx.' + m.name)\n"
        "sys.argv = ['x', '--help']\n"
        "import runpy\n"
        "try: runpy.run_path('inference_video_scripts/inference_sana_video25_mlx.py', run_name='__main__')\n"
        "except SystemExit: pass\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
