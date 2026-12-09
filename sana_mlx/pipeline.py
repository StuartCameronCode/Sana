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

"""Text to video with audio for SANA-Video 2.5 in MLX, one stage at a time.

Stages (each loads its model, runs, and frees it before the next, as ``inference_sana_video25.py`` does):
rewrite (optional) -> text features -> joint denoising -> audio decode -> video decode (chunked) -> MP4.
Every stage records its wall time and peak memory; the totals go into a JSON sidecar next to each MP4.
"""

import dataclasses
import gc
import os
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from sana_mlx.prompt import MLX_REWRITERS, format_av_prompt

CHECKPOINTS = {
    "fewstep": "hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5_fewstep.safetensors",
    "base": "hf://Efficient-Large-Model/SANA-Video_2.5/checkpoints/SANA_Video_2.5.safetensors",
}
MODELS_ROOT = "~/Models/sana-video25-mlx"


@dataclass
class GenerationConfig:
    fewstep: bool = True
    steps: Optional[int] = None  # default: 8 for the few-step model, 30 for the base model
    bits: int = 8  # 16 (bf16, read from the PyTorch checkpoint), 8 or 4
    model_dir: Optional[str] = None  # converted DiT; default MODELS_ROOT/{fewstep|base}-{bits}bit
    checkpoint: Optional[str] = None  # PyTorch checkpoint for --bits 16 or for converting a missing model_dir
    duration: int = 5
    fps: int = 24
    height: int = 768
    width: int = 1344
    seed: int = 42
    prompt_mode: str = "rewrite"  # rewrite | fast
    rewriter: str = "small"
    text_encoder: str = "hf://Efficient-Large-Model/SANA-Video_2.5/text_encoder"
    text_max_length: int = 1024
    text_cache: bool = True
    audio_vae: str = f"{MODELS_ROOT}/audio_vae"
    video_vae: str = f"{MODELS_ROOT}/video_vae"
    vae_chunk: int = 4
    vae_context: int = 2
    vae_blend: int = 8
    no_audio: bool = False  # H3-free: base model only, the MiniMax audio VAE is never loaded
    sdpa: str = "chunked"
    memory_limit_gb: Optional[float] = None
    save_latents: bool = False
    latent_channels: int = 128
    audio_channels: int = 64

    def __post_init__(self):
        if self.no_audio and self.fewstep:
            raise ValueError("--no_audio (H3-free) needs the base model: the few-step model is MiniMax-H3 derived.")
        if self.bits not in (16, 8, 4):
            raise ValueError("bits must be 16, 8 or 4")

    @property
    def variant(self) -> str:
        return "fewstep" if self.fewstep else "base"

    @property
    def num_steps(self) -> int:
        return self.steps or (8 if self.fewstep else 30)

    @property
    def latent_shape(self) -> Tuple[int, ...]:
        return (1, self.latent_channels, self.duration * self.fps // 8 + 1, self.height // 32, self.width // 32)

    @property
    def audio_shape(self) -> Tuple[int, ...]:
        return (1, self.duration * 40, self.audio_channels)

    def resolved_model_dir(self) -> str:
        return os.path.expanduser(self.model_dir or f"{MODELS_ROOT}/{self.variant}-{self.bits}bit")


@dataclass
class StageRecord:
    name: str
    seconds: float
    peak_gb: float


@dataclass
class Clip:
    prompt: str  # as given
    model_prompt: str = ""  # after rewriting / formatting
    text: Optional[mx.array] = None
    mask: Optional[mx.array] = None
    video: Optional[mx.array] = None
    audio: Optional[mx.array] = None
    waveform: Optional[np.ndarray] = None
    num_tokens: int = 0


def free():
    gc.collect()
    mx.clear_cache()


class Video25Pipeline:
    """``components`` may override how a stage's model is built: ``text_encoder``, ``transformer``,
    ``audio_vae`` and ``video_vae`` map to functions of the config (used by the tests with tiny models)."""

    def __init__(
        self,
        cfg: GenerationConfig,
        progress: Optional[Callable[[str, int, int], None]] = None,
        log=print,
        components: Optional[Dict[str, Callable]] = None,
    ):
        self.cfg, self.progress, self.log = cfg, progress, log
        self.components = {
            "text_encoder": self.load_text_encoder,
            "transformer": self.load_transformer,
            "audio_vae": self.load_audio_vae,
            "video_vae": self.load_video_vae,
            **(components or {}),
        }
        self.stages: List[StageRecord] = []
        from sana_mlx import layers

        layers.set_sdpa_mode(cfg.sdpa)
        if cfg.memory_limit_gb:
            mx.set_memory_limit(int(cfg.memory_limit_gb * 1e9))

    @contextmanager
    def stage(self, name: str):
        free()
        mx.reset_peak_memory()
        start = time.time()
        self.log(f"[{name}] ...")
        yield
        mx.synchronize()
        record = StageRecord(name, round(time.time() - start, 1), round(mx.get_peak_memory() / 1e9, 2))
        self.stages.append(record)
        self.log(f"[{name}] {record.seconds:.1f} s, peak {record.peak_gb:.2f} GB")
        free()

    # 1. Prompts
    def rewrite(self, clips: List[Clip]) -> None:
        if self.cfg.prompt_mode == "fast":
            for clip in clips:
                clip.model_prompt = format_av_prompt(clip.prompt)
            return
        from sana_mlx.prompt import PromptRewriter

        with self.stage("rewrite"):
            rewriter = PromptRewriter(MLX_REWRITERS.get(self.cfg.rewriter, self.cfg.rewriter))
            for clip, rewritten in zip(clips, rewriter([c.prompt for c in clips], duration=self.cfg.duration)):
                clip.model_prompt = rewritten
            del rewriter

    # 2. Text features
    def encode_text(self, clips: List[Clip]):
        from sana_mlx.text_encoder import FeatureCache

        cfg, cache = self.cfg, FeatureCache() if self.cfg.text_cache else None
        key = f"{cfg.text_encoder}|max_length={cfg.text_max_length}"  # cached features are padded to max_length
        prompts = [c.model_prompt for c in clips] + ([""] if not cfg.fewstep else [])
        found = {p: cache.get(key, p) for p in prompts} if cache else {}
        with self.stage("text_encoder"):
            encoder = None
            for prompt in prompts:
                if found.get(prompt) is None:
                    encoder = encoder or self.components["text_encoder"](cfg)
                    found[prompt] = encoder(prompt)
                    if cache:
                        cache.put(key, prompt, *found[prompt])
                if encoder is not None:
                    for clip in clips:
                        if clip.model_prompt == prompt:
                            clip.num_tokens = encoder.num_tokens(prompt)
                            if clip.num_tokens > cfg.text_max_length:
                                self.log(f"Warning: prompt is truncated to {cfg.text_max_length} tokens: {prompt[:80]}")
            del encoder
        for clip in clips:
            clip.text, clip.mask = found[clip.model_prompt]
            clip.num_tokens = clip.num_tokens or int(clip.mask.sum())
        return found.get("") if not cfg.fewstep else None

    @staticmethod
    def load_text_encoder(cfg: GenerationConfig):
        from sana_mlx.text_encoder import TextEncoder

        return TextEncoder.from_pretrained(cfg.text_encoder, max_length=cfg.text_max_length)

    @staticmethod
    def load_audio_vae(cfg: GenerationConfig):
        from sana_mlx.audio_vae import AudioDecoder

        return AudioDecoder.from_pretrained(cfg.audio_vae)

    @staticmethod
    def load_video_vae(cfg: GenerationConfig):
        from sana_mlx.video_vae import VideoDecoder

        return VideoDecoder.from_pretrained(cfg.video_vae)

    # 3. Denoising
    def load_transformer(self, cfg: GenerationConfig):
        from sana_mlx.weights import convert_checkpoint, load_mlx, load_torch_checkpoint

        checkpoint = cfg.checkpoint or CHECKPOINTS[cfg.variant]
        if cfg.bits == 16:
            return load_torch_checkpoint(checkpoint, dtype=mx.bfloat16)
        model_dir = cfg.resolved_model_dir()
        if not os.path.exists(os.path.join(model_dir, "config.json")):
            self.log(f"Converting {checkpoint} to {model_dir} ({cfg.bits}-bit)")
            convert_checkpoint(checkpoint, model_dir, bits=cfg.bits, log=self.log)
        return load_mlx(model_dir)

    def denoise(self, clips: List[Clip], null) -> None:
        from sana_mlx.sampler import AVSamplerConfig, FewStepSamplerConfig, initial_noise, sample_av, sample_av_fewstep

        cfg = self.cfg
        with self.stage("transformer"):
            model = self.components["transformer"](cfg)
            if getattr(model, "fewstep", cfg.fewstep) != cfg.fewstep:
                kind = "few-step" if model.fewstep else "base"
                raise ValueError(f"The loaded transformer is the {kind} model; check --fewstep and --model_dir.")
            mx.eval(model.parameters())
            for index, clip in enumerate(clips):

                def progress(step, total, index=index):
                    self.log(f"  clip {index + 1}/{len(clips)}: step {step}/{total}")
                    if self.progress:
                        self.progress("transformer", step, total)

                video, audio = initial_noise(cfg.latent_shape, cfg.audio_shape, cfg.seed)
                if cfg.fewstep:
                    clip.video, clip.audio = sample_av_fewstep(
                        model, video, audio, clip.text, clip.mask, cfg.fps,
                        FewStepSamplerConfig(steps=cfg.num_steps), cfg.seed, progress, eval_each_layer=True,
                    )  # fmt: skip
                else:
                    clip.video, clip.audio = sample_av(
                        model, video, audio, clip.text, clip.mask, null[0], null[1], cfg.fps,
                        AVSamplerConfig(steps=cfg.num_steps), cfg.seed, progress, eval_each_layer=True,
                    )  # fmt: skip
                mx.eval(clip.video, clip.audio)
            del model

    # 4. Audio
    def decode_audio(self, clips: List[Clip]) -> None:
        if self.cfg.no_audio:
            return
        with self.stage("audio_vae"):
            decoder = self.components["audio_vae"](self.cfg)
            for clip in clips:
                waveform = decoder.decode(clip.audio, self.cfg.duration * decoder.sample_rate)[0]
                clip.waveform = np.array(waveform)
            del decoder

    # 5 + 6. Video and MP4
    def decode_and_save(self, clips: List[Clip], work_dir: str) -> List[str]:
        from sana_mlx.media import latents_to_uint8, save_av_clip, save_sidecar

        cfg, paths = self.cfg, []
        os.makedirs(work_dir, exist_ok=True)
        with self.stage("video_vae"):
            decoder = self.components["video_vae"](cfg)
            for index, clip in enumerate(clips):
                name = os.path.join(work_dir, f"{index:04d}_seed{cfg.seed}")
                total = cfg.duration * cfg.fps  # the decoder returns duration * fps + 1 frames; drop the last one

                def frames(clip=clip, total=total):
                    emitted = 0
                    for block in decoder.decode_iter(clip.video, cfg.vae_chunk, cfg.vae_context, cfg.vae_blend):
                        block = block[: max(0, total - emitted)]
                        emitted += len(block)
                        if len(block):
                            yield latents_to_uint8(block)

                save_av_clip(f"{name}.mp4", frames(), clip.waveform, cfg.fps)
                with open(f"{name}.txt", "w") as f:
                    f.write(clip.model_prompt + "\n")
                if cfg.save_latents:
                    arrays = {"video": clip.video, "audio": clip.audio}
                    if clip.waveform is not None:
                        arrays["waveform"] = mx.array(clip.waveform)
                    mx.save_safetensors(f"{name}.latents.safetensors", arrays)
                paths.append(name)
            del decoder
        for name, clip in zip(paths, clips):
            save_sidecar(f"{name}.json", self.sidecar(clip))
            self.log(f"Saved {name}.mp4")
        return [f"{p}.mp4" for p in paths]

    def sidecar(self, clip: Clip) -> Dict:
        import mlx_lm

        cfg = dataclasses.asdict(self.cfg)
        return {
            "prompt": clip.prompt,
            "model_prompt": clip.model_prompt,
            "text_tokens": clip.num_tokens,
            "config": cfg,
            "model": f"SANA-Video 2.5 {self.cfg.variant}, {self.cfg.bits}-bit",
            "h3_free": self.cfg.no_audio,
            "stages": [dataclasses.asdict(s) for s in self.stages],
            "total_seconds": round(sum(s.seconds for s in self.stages), 1),
            "versions": {"mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "python": platform.python_version()},
            "device": mx.device_info() if hasattr(mx, "device_info") else str(mx.default_device()),
            "note": "Seeds do not reproduce CUDA outputs (MLX random numbers).",
        }

    def __call__(self, prompts: List[str], work_dir: str) -> List[str]:
        clips = [Clip(prompt) for prompt in prompts]
        self.rewrite(clips)
        null = self.encode_text(clips)
        self.denoise(clips, null)
        self.decode_audio(clips)
        return self.decode_and_save(clips, work_dir)


def estimate(cfg: GenerationConfig) -> Dict[str, float]:
    """Rough transformer time and memory from the Phase 1 M4 Pro measurements (5 s 1344x768: ~100 s per pass)."""
    tokens = np.prod(cfg.latent_shape[2:])
    seconds_per_pass = 100.0 * (tokens / 16128) * (1 + 0.15 * max(0, tokens / 16128 - 1))
    passes = cfg.num_steps if cfg.fewstep else 2 * cfg.num_steps - 2
    weights = {16: 34.0, 8: 18.3, 4: 10.0}[cfg.bits]
    return {
        "transformer_minutes": round(passes * seconds_per_pass / 60, 1),
        "transformer_peak_gb": round(weights + 5.7 * tokens / 16128, 1),
    }
