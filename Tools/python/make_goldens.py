#!/usr/bin/env python3
"""Real-weight goldens for the Swift smoke tests (Packages/SanaVideoMLX RealWeightSmokeTests), from the Python MLX port.

    python Tools/python/make_goldens.py --sana <sana-ref> [--out ~/Models/sana-video25-mlx/goldens/swift-smoke-v1]

Writes text.safetensors (token ids + features for 3 prompts), fwd0.safetensors (one model call), dit.safetensors (few-step 8-bit, 4 steps, seed 42,
1 s at 384x672: initial noise and final latents), audio.safetensors and video.safetensors (decoded from the final
latents) and manifest.json. Model outputs under the model licences: keep them outside the repository.
"""

import argparse
import json
import math
import os
import platform
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sana", required=True, help="Folder holding the extracted sana_mlx reference")
    p.add_argument("--out", default="~/Models/sana-video25-mlx/goldens/swift-smoke-v1")
    p.add_argument("--models", default="~/Models/sana-video25-mlx")
    p.add_argument("--text-encoder", required=True, help="text_encoder folder (HF snapshot)")
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.sana))
    import mlx.core as mx
    import numpy as np

    from sana_mlx.audio_vae import AudioDecoder
    from sana_mlx.sampler import FewStepSamplerConfig, fewstep_sigmas, initial_noise, sample_av_fewstep
    from sana_mlx.text_encoder import TextEncoder
    from sana_mlx.video_vae import VideoDecoder
    from sana_mlx.weights import load_mlx

    out = os.path.expanduser(a.out)
    models = os.path.expanduser(a.models)
    os.makedirs(out, exist_ok=True)
    demo = open(os.path.join(a.sana, "asset_demo_prompt.txt")).read().strip()
    prompts = [demo, "A cat plays a grand piano in a sunlit room.", ""]
    times = {}

    t = time.time()
    enc = TextEncoder.from_pretrained(a.text_encoder)
    text = {}
    for i, prompt in enumerate(prompts):
        f, m = enc(prompt)
        text[f"ids.{i}"] = mx.array(enc.token_ids(prompt), dtype=mx.int32)
        text[f"features.{i}"] = f
        text[f"mask.{i}"] = m.astype(mx.uint8)
    mx.save_safetensors(os.path.join(out, "text.safetensors"), text, {"prompts": json.dumps(prompts)})
    times["text"] = time.time() - t
    del enc
    mx.clear_cache()

    t = time.time()
    model = load_mlx(os.path.join(models, "fewstep-8bit"))
    shape, ashape, seed, steps = (1, 128, 4, 12, 21), (1, 40, 64), 42, 4
    video, audio = initial_noise(shape, ashape, seed)
    # One model call at the first sigma (localises differences before the sampler compounds them).
    vs, as_ = fewstep_sigmas(math.prod(shape[2:]), FewStepSamplerConfig(steps=steps))
    zero = mx.zeros((1,))
    v0, a0 = model(
        video, audio, mx.full((1,), float(vs[0])), mx.full((1,), float(as_[0])), fps=mx.full((1,), 24.0),
        target_video_sigma=zero, target_audio_sigma=zero, encoded_text=model.encode_text(text["features.0"], text["mask.0"].astype(mx.bool_)),
        eval_each_layer=True,
    )
    mx.save_safetensors(os.path.join(out, "fwd0.safetensors"), {"video": v0, "audio": a0})
    fv, fa = sample_av_fewstep(
        model, video, audio, text["features.0"], text["mask.0"].astype(mx.bool_), 24, FewStepSamplerConfig(steps=steps),
        seed, eval_each_layer=True,
    )
    mx.eval(fv, fa)
    mx.save_safetensors(
        os.path.join(out, "dit.safetensors"),
        {"noise.video": video, "noise.audio": audio, "final.video": fv, "final.audio": fa},
        {"seed": str(seed), "steps": str(steps), "fps": "24", "prompt_index": "0"},
    )
    times["dit"] = time.time() - t
    del model
    mx.clear_cache()

    t = time.time()
    adec = AudioDecoder.from_pretrained(os.path.join(models, "audio_vae"))
    wave = adec.decode(fa, 32000)
    mx.eval(wave)
    mx.save_safetensors(os.path.join(out, "audio.safetensors"), {"waveform": wave})
    del adec
    times["audio"] = time.time() - t

    t = time.time()
    vdec = VideoDecoder.from_pretrained(os.path.join(models, "video_vae"))
    frames = mx.array(np.concatenate([np.asarray(b) for b in vdec.decode_iter(fv)], axis=0))
    mx.eval(frames)
    mx.save_safetensors(os.path.join(out, "video.safetensors"), {"frames": frames})
    times["video"] = time.time() - t

    import mlx_lm

    manifest = {
        "versions": {"mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "python": platform.python_version()},
        "settings": {"variant": "fewstep", "bits": 8, "steps": steps, "seed": seed, "fps": 24, "latent_shape": shape,
                     "audio_shape": ashape, "vae": "decode_iter defaults"},
        "prompts": prompts,
        "seconds": times,
    }
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
