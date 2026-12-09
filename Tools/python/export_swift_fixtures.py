#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write Packages/SanaVideoMLX/Tests/SanaVideoMLXTests/Fixtures/swift_extra.safetensors with the Python MLX port.

Expectations that only the Python *MLX* port can give (bit-identical noise, sampler runs, chunked VAE decoding,
quantized forward, text-feature bookkeeping, prompt constants). Uses the tiny random weights of the two committed
fixtures; no real model weights are involved.

    python Tools/python/export_swift_fixtures.py --sana <path to a Sana checkout or `git archive fork/main` extract>
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "Packages/SanaVideoMLX/Tests/SanaVideoMLXTests/Fixtures"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sana", required=True, help="Sana checkout containing sana_mlx/ and tests/mlx_port/")
    parser.add_argument("--out", default=str(FIXTURES / "swift_extra.safetensors"))
    args = parser.parse_args()
    sys.path.insert(0, args.sana)
    sys.path.insert(0, str(Path(args.sana) / "tests"))

    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten

    from sana_mlx import prompt, sampler
    from sana_mlx.audio_vae import AudioDecoder
    from sana_mlx.audio_vae import convert_state as audio_convert
    from sana_mlx.layers import wan_rope_tables
    from sana_mlx.text_encoder import TEMPLATE, TextEncoder, model_args, remap_weights
    from sana_mlx.video25 import SanaVideo25Model, tiny_config
    from sana_mlx.video_vae import VideoDecoder
    from sana_mlx.video_vae import convert_state as video_convert
    from sana_mlx.weights import check_keys, convert_state, quantize_predicate

    out, meta = {}, {}
    tiny = mx.load(str(FIXTURES / "sana_video25_tiny.safetensors"))
    phase2, phase2_meta = mx.load(str(FIXTURES / "phase2_tiny.safetensors"), return_metadata=True)
    phase2_meta = {k: json.loads(v) for k, v in phase2_meta.items()}

    def prefixed(tensors, prefix):
        return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}

    # --- noise
    v, a = sampler.initial_noise((1, 8, 3, 4, 6), (1, 12, 64), 42)
    out["noise.seed42.video"], out["noise.seed42.audio"] = v, a
    big = (1 << 64) - 5
    v, a = sampler.initial_noise((2, 3), (4,), big)
    out["noise.seedbig.video"], out["noise.seedbig.audio"] = v, a
    meta["noise_seedbig"] = str(big)
    stream = sampler._NoiseStream(42)
    for i in range(3):
        out[f"noise.stream42.{i}"] = stream.normal((2, 5))

    # --- tiny models
    models = {}
    for variant in ("base", "fewstep"):
        state = prefixed(tiny, "base.weight.")
        if variant == "fewstep":
            state.update(prefixed(tiny, "fewstep.weight."))
        state = convert_state(state, mx.float32)
        model = SanaVideo25Model(tiny_config(fewstep=variant == "fewstep"))
        check_keys(model, state)
        model.load_weights(list(state.items()), strict=True)
        models[variant] = model
    inputs = prefixed(tiny, "input.")
    text, mask = inputs["text"], inputs["text_mask"].astype(mx.bool_)

    for variant, model in models.items():
        kw = {}
        if variant == "fewstep":
            kw = dict(target_video_sigma=inputs["target_video_sigma"], target_audio_sigma=inputs["target_audio_sigma"])
        fwd = model(inputs["video"], inputs["audio"], inputs["video_sigma"], inputs["audio_sigma"], text, mask,
                    inputs["fps"], **kw)  # fmt: skip
        out[f"forward.{variant}.video"], out[f"forward.{variant}.audio"] = fwd

    shapes = ((1, 8, 3, 4, 6), (1, 12, 64))
    video, audio = sampler.initial_noise(*shapes, seed=7)
    fv, fa = sampler.sample_av_fewstep(models["fewstep"], video, audio, text, mask, 24,
                                       sampler.FewStepSamplerConfig(steps=4), seed=7)  # fmt: skip
    out["sample.fewstep4.video"], out["sample.fewstep4.audio"] = fv, fa
    video, audio = sampler.initial_noise(*shapes, seed=7)
    bv, ba = sampler.sample_av(models["base"], video, audio, text, mask, mx.zeros_like(text), mx.zeros_like(mask),
                               24, sampler.AVSamplerConfig(steps=3), seed=7)  # fmt: skip
    out["sample.base3.video"], out["sample.base3.audio"] = bv, ba

    # Quantized forward (8-bit, group 32) and the Python-written parameters for the cross-compatibility test.
    q = SanaVideo25Model(tiny_config(fewstep=False))
    q.load_weights(list(convert_state(prefixed(tiny, "base.weight."), mx.float32).items()), strict=True)
    nn.quantize(q, group_size=32, bits=8, class_predicate=quantize_predicate(32))
    for k, value in tree_flatten(q.parameters()):
        out[f"pyq8.weight.{k}"] = value
    meta["pyq8_config"] = {"model": "SanaVideo25", "config": tiny_config().to_dict(),
                           "quantization": {"bits": 8, "group_size": 32}}  # fmt: skip
    qv, qa = q(inputs["video"], inputs["audio"], inputs["video_sigma"], inputs["audio_sigma"], text, mask, inputs["fps"])
    out["pyq8.output.video"], out["pyq8.output.audio"] = qv, qa

    # --- RoPE tables
    for d in (64, 128):
        cos, sin = wan_rope_tables(d, (3, 5, 7))
        out[f"rope.{d}.cos"], out[f"rope.{d}.sin"] = cos, sin

    # --- video VAE: chunked decoding of the long latents
    vae = VideoDecoder(phase2_meta["video"])
    vae.load_weights([(k, mx.array(v)) for k, v in video_convert({k: np.array(v) for k, v in prefixed(phase2, "video.weight.").items()}).items()], strict=True)  # noqa: E501
    z = phase2["video.latents_long"]
    shape = (1, -1, 1, 1, 1)
    latents = (z - vae.latents_mean.reshape(shape)) * vae.scaling_factor / vae.latents_std.reshape(shape)
    out["vae.latents_long_normalized"] = latents
    for chunk, context, blend in ((1, 1, 0), (2, 1, 4), (2, 2, 8), (3, 1, 8)):
        blocks = list(vae.decode_iter(latents, chunk=chunk, context=context, blend=blend, dtype=mx.float32))
        out[f"vae.chunked.{chunk}_{context}_{blend}"] = mx.array(np.concatenate(blocks)[:, 24:40, 24:40])  # crop: size
        meta[f"vae_blocks_{chunk}_{context}_{blend}"] = [int(b.shape[0]) for b in blocks]
    out["vae.untiled_long"] = vae.decode(latents, dtype=mx.float32)[0, :, 24:40, 24:40]

    # --- audio VAE stereo decode
    audio_config = phase2_meta["audio"]
    adec = AudioDecoder(audio_config)
    adec.load_weights([(k, mx.array(v)) for k, v in audio_convert({k: np.array(v) for k, v in prefixed(phase2, "audio.weight.").items()}, audio_config).items()], strict=True)  # noqa: E501
    mono = phase2["audio.latents"].transpose(0, 2, 1)
    normalized = (mono - adec._mean) / adec._std
    stereo = mx.concatenate([normalized[0:1], normalized[1:2]], axis=-1)
    out["audio.stereo_latents"] = stereo
    out["audio.stereo_waveform"] = adec.decode(stereo, num_samples=130)

    # --- text features with the character-level fake tokenizer
    from mlx_lm.models.qwen3 import Qwen3Model

    text_meta = phase2_meta["text"]
    qwen = Qwen3Model(model_args(text_meta["config"]))
    qwen.load_weights(list(remap_weights(prefixed(phase2, "text.weight.")).items()), strict=True)

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return type("T", (), {"input_ids": [ord(c) % 97 for c in text]})()

    encoder = TextEncoder(qwen, FakeTokenizer(), layers=text_meta["layers"], max_length=64)
    for name, p in (("hi", "hi"), ("long", "x" * 100)):
        features, fmask = encoder(p)
        out[f"text.{name}.features"], out[f"text.{name}.mask"] = features, fmask.astype(mx.uint8)
    meta["text_prefix_length"] = encoder.prefix_length
    meta["text_num_tokens_long"] = encoder.num_tokens("x" * 100)

    # --- prompt constants and parse/format cases
    cases = [
        "a cat",
        "  a cat on a mat  ",
        "integrated_multimodal_description: A. overall_soundscape: B. non_diegetic_music: C.",
        "integrated_multimodal_description:A\n\noverall_soundscape :  B\nnon_diegetic_music: N/A",
        "overall_soundscape: B integrated_multimodal_description: A",
        "notintegrated_multimodal_description: A",
        "integrated_multimodal_description: A integrated_multimodal_description: B",
        "x integrated_multimodal_description: A\tnon_diegetic_music: C",
        "integrated_multimodal_description: [Shot 1] Live-action. (S1) says: <d>[English] Hi.</d>",
        "",
    ]
    meta["prompt"] = {
        "FIELDS": list(prompt.FIELDS),
        "TEMPLATE": TEMPLATE,
        "REWRITE_SYSTEM_PROMPT": prompt.REWRITE_SYSTEM_PROMPT,
        "EXAMPLE_USER": prompt._EXAMPLE_USER,
        "EXAMPLE_ASSISTANT": prompt._EXAMPLE_ASSISTANT,
        "user_message_5": prompt.PromptRewriter.messages(None, " a dog ", 5)[-1]["content"],
        "user_message_2_5": prompt.PromptRewriter.messages(None, "a dog", 2.5)[-1]["content"],
        "cases": [{"text": c, "parsed": prompt.parse_av_prompt(c), "formatted": prompt.format_av_prompt(c) if c.strip() or True else None} for c in cases],  # noqa: E501
    }

    import mlx_lm

    meta["versions"] = {"mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "numpy": np.__version__}
    mx.eval(list(out.values()))
    mx.save_safetensors(args.out, out, metadata={k: json.dumps(v) for k, v in meta.items()})
    print(f"wrote {args.out}: {len(out)} tensors, {Path(args.out).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
