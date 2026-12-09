# Test fixtures

Random tiny weights and their reference outputs. No model weights, no model licences involved.

| File | Bytes | sha256 | Source |
| --- | --- | --- | --- |
| `sana_video25_tiny.safetensors` | 5,412,238 | `f6bea7a3a551df0bd7ebd3b58739201e868231a3637124bbd74de5374e8b85c0` | Copied byte-for-byte from the Python port (`tests/mlx_port/fixtures/`, Sana `fork/main` @ `d896290`). PyTorch-layout tiny DiT weights (base + few-step), inputs and PyTorch outputs. |
| `phase2_tiny.safetensors` | 4,181,380 | `7bc850fb7f2fd84e062d2705c8d5287e05e1bd3cf3383ad4fb82fcc79adddd0f` | Same source. Tiny audio VAE (weight-norm), LTX video VAE and Qwen3 text model weights with PyTorch / Diffusers / transformers outputs. |
| `swift_extra.safetensors` | 4,495,199 | `d6b34c2c66026bd4ff46b036057004d0f3fc0dd3e3129b8bf2039f3a1d97711d` | `Tools/python/export_swift_fixtures.py --sana <ref>` with the Python MLX port (mlx 0.32.5): noise, forward passes, sampler runs, q8 weights, RoPE tables, chunked VAE outputs, prompt constants and parse cases. |

Regenerate `swift_extra` only together with a reference change; the Swift tests read it unchanged.
