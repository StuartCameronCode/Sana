# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Golden test of the MLX Qwen3-VL text encoder against Hugging Face transformers (float32, CPU).

    python tools/mlx/check_text_encoder.py --report text_encoder_check.json

For every prompt it compares, per tap (hidden_states 6, 12, ..., 36) and on the masked features:
- HF padded: the PyTorch encoder's own call (left padding to 1024 + prefix), as the CUDA pipeline runs it,
- HF unpadded: batch 1, positions from 0 (what the MLX port does),
- MLX float32 and MLX bfloat16.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
REPO = Path(__file__).resolve().parents[2]


def prompts():
    demo = [line.strip() for line in open(REPO / "asset/samples/sana_video25_demo.txt") if line.strip()]
    long = " ".join(["A slow pan across a crowded night market with lanterns, steam and chatter."] * 90)
    return ["", "A cyberpunk cat with a neon sign that says 'Sana'."] + demo + [long]


def compare(a, b, mask):
    import numpy as np

    a, b = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if a.size == 0:
        return {"tokens": 0}
    rel = float(np.sqrt(((a - b) ** 2).mean() / max((b**2).mean(), 1e-30)))
    cos = float((a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum()))
    return {"relative_rms_error": rel, "cosine": cos}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text_encoder", default="hf://Efficient-Large-Model/SANA-Video_2.5/text_encoder")
    parser.add_argument("--report", default=None)
    parser.add_argument("--skip_padded", action="store_true", help="Skip the slow 1024-token padded HF run.")
    args = parser.parse_args()

    import mlx.core as mx
    import numpy as np

    from sana_mlx.text_encoder import TextEncoder

    texts = prompts()
    results = {"prompts": [t[:60] for t in texts]}
    mlx_out = {}
    for name, dtype in (("mlx_fp32", mx.float32), ("mlx_bf16", mx.bfloat16)):
        encoder = TextEncoder.from_pretrained(args.text_encoder, dtype=dtype)
        mlx_out[name] = [tuple(np.array(x.astype(mx.float32)) for x in encoder(t)) for t in texts]
        ids = [encoder.token_ids(t) for t in texts]
        prefix = encoder.prefix_length
        del encoder
        mx.clear_cache()

    import torch
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    from sana_mlx.hub import resolve_dir

    folder = resolve_dir(args.text_encoder)
    full = Qwen3VLForConditionalGeneration.from_pretrained(folder, torch_dtype=torch.float32)
    lm = full.model.language_model.eval()
    layers = (6, 12, 18, 24, 30, 36)

    def hf_unpadded(token_ids):
        with torch.no_grad():
            hidden = lm(input_ids=torch.tensor([token_ids]), output_hidden_states=True, use_cache=False).hidden_states
        h = torch.cat([hidden[i] for i in layers], -1)[0, prefix:].numpy()
        out = np.zeros((1024, h.shape[-1]), np.float32)
        out[: len(h)] = h
        mask = np.zeros(1024, bool)
        mask[: len(h)] = True
        return out, mask

    hf_ref = [hf_unpadded(i) for i in ids]
    rows = []
    for index, text in enumerate(texts):
        ref, ref_mask = hf_ref[index]
        row = {"prompt": text[:60], "tokens": int(ref_mask.sum())}
        for name in mlx_out:
            feats, mask = mlx_out[name][index]
            assert np.array_equal(mask[0], ref_mask), f"mask mismatch for {name}"
            row[name] = compare(feats[0], ref, ref_mask)
            row[name]["per_tap_cosine"] = [
                compare(feats[0][:, i * 2560 : (i + 1) * 2560], ref[:, i * 2560 : (i + 1) * 2560], ref_mask).get(
                    "cosine"
                )
                for i in range(len(layers))
            ]
        rows.append(row)
        print(json.dumps(row), flush=True)

    if not args.skip_padded:
        # The CUDA pipeline's exact call: Qwen3VLTextEncoder-style left padding to max_length + prefix.
        tokenizer = AutoTokenizer.from_pretrained(folder)
        tokenizer.padding_side = "left"
        from sana_mlx.text_encoder import TEMPLATE

        for index in (1, 2):
            tokens = tokenizer(
                [TEMPLATE.format(texts[index])], max_length=1024 + prefix, padding="max_length", truncation=True,
                add_special_tokens=False, return_tensors="pt",
            )  # fmt: skip
            with torch.no_grad():
                hidden = lm(
                    input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, output_hidden_states=True,
                    use_cache=False,
                ).hidden_states  # fmt: skip
            h = torch.cat([hidden[i] for i in layers], -1)[0]
            valid = h[tokens.attention_mask[0].bool()][prefix:].numpy()
            ref, ref_mask = hf_ref[index]
            padded = np.zeros_like(ref)
            padded[: len(valid)] = valid
            rows[index]["hf_padded_vs_unpadded"] = compare(padded, ref, ref_mask)
            print(json.dumps(rows[index]["hf_padded_vs_unpadded"]), flush=True)
    results["rows"] = rows
    if args.report:
        Path(args.report).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
