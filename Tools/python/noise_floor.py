#!/usr/bin/env python3
"""Noise floor of the bf16 few-step model: Python vs itself with a tiny relative input perturbation.

    python Tools/python/noise_floor.py --sana <sana-ref> [--goldens ~/Models/sana-video25-mlx/goldens/swift-smoke-v1]

Prints cosine / rel. RMS of the perturbed run against the goldens for one model call and for the 4-step run. Swift vs
Python should sit inside this band (RealWeightSmokeTests' thresholds are set from it).
"""

import argparse
import math
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sana", required=True)
    p.add_argument("--goldens", default="~/Models/sana-video25-mlx/goldens/swift-smoke-v1")
    p.add_argument("--models", default="~/Models/sana-video25-mlx")
    p.add_argument("--eps", type=float, default=1e-6)
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.sana))
    import mlx.core as mx

    from sana_mlx.sampler import FewStepSamplerConfig, fewstep_sigmas, sample_av_fewstep
    from sana_mlx.weights import load_mlx

    G = os.path.expanduser(a.goldens)
    g, t, ref = (mx.load(os.path.join(G, f)) for f in ("dit.safetensors", "text.safetensors", "fwd0.safetensors"))
    model = load_mlx(os.path.join(os.path.expanduser(a.models), "fewstep-8bit"))
    mask = t["mask.0"].astype(mx.bool_)

    def cos(x, y):
        x, y = x.reshape(-1), y.reshape(-1)
        return ((x * y).sum() / mx.sqrt((x * x).sum() * (y * y).sum())).item()

    def rel(x, y):
        return (mx.sqrt(((x - y) ** 2).mean()) / mx.sqrt((y * y).mean())).item()

    shape = g["noise.video"].shape
    vs, as_ = fewstep_sigmas(math.prod(shape[2:]), FewStepSamplerConfig(steps=4))
    zero = mx.zeros((1,))
    for k in (5, 6):
        noise = g["noise.video"] * (1 + a.eps * mx.random.normal(shape, key=mx.random.key(k)))
        v, au = model(noise, g["noise.audio"], mx.full((1,), float(vs[0])), mx.full((1,), float(as_[0])),
                      fps=mx.full((1,), 24.0), target_video_sigma=zero, target_audio_sigma=zero,
                      encoded_text=model.encode_text(t["features.0"], mask), eval_each_layer=True)
        print(f"one pass  (perturbation {k}): video cos {cos(v, ref['video']):.6f} rel {rel(v, ref['video']):.2e}; "
              f"audio cos {cos(au, ref['audio']):.6f} rel {rel(au, ref['audio']):.2e}")
        v, au = sample_av_fewstep(model, noise, g["noise.audio"], t["features.0"], mask, 24, FewStepSamplerConfig(steps=4),
                                  42, eval_each_layer=True)
        print(f"4 steps   (perturbation {k}): video cos {cos(v, g['final.video']):.6f} rel {rel(v, g['final.video']):.2e}; "
              f"audio cos {cos(au, g['final.audio']):.6f} rel {rel(au, g['final.audio']):.2e}")


if __name__ == "__main__":
    main()
