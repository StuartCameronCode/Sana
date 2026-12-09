# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""sana_mlx.prompt must stay identical to the PyTorch prompt code, which cannot be imported without torch."""

import ast
from pathlib import Path

import pytest

from sana_mlx import prompt, text_encoder

REPO = Path(__file__).resolve().parents[2]


def literal_assignments(path):
    """Module- and class-level constant assignments of a source file, evaluated without importing it."""
    values = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return values


def function_sources(path, names):
    tree = ast.parse(path.read_text())
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}


AV_PROMPT = REPO / "diffusion/utils/av_prompt.py"


@pytest.mark.parametrize("name", ["FIELDS", "REWRITE_SYSTEM_PROMPT", "_EXAMPLE_USER", "_EXAMPLE_ASSISTANT"])
def test_constants_match_pytorch(name):
    assert literal_assignments(AV_PROMPT)[name] == getattr(prompt, name)


def test_functions_match_pytorch():
    names = ["parse_av_prompt", "format_av_prompt"]
    assert function_sources(AV_PROMPT, names) == function_sources(REPO / "sana_mlx/prompt.py", names)


def test_text_encoder_template_matches_pytorch():
    torch_values = literal_assignments(REPO / "diffusion/model/qwen/qwen3_vl_text.py")
    assert torch_values["template"] == text_encoder.TEMPLATE


def test_parse_and_format():
    structured = "integrated_multimodal_description: A cat.\n\noverall_soundscape: Rain.\n\nnon_diegetic_music: N/A"
    assert prompt.parse_av_prompt(structured) == {
        "integrated_multimodal_description": "A cat.",
        "overall_soundscape": "Rain.",
        "non_diegetic_music": "N/A",
    }
    assert prompt.parse_av_prompt("A plain prompt") is None
    assert prompt.format_av_prompt("A plain prompt") == "integrated_multimodal_description: A plain prompt"
    assert prompt.format_av_prompt(structured) == structured


def test_rewriter_messages_and_passthrough():
    rewriter = prompt.PromptRewriter.__new__(prompt.PromptRewriter)  # no model needed for these paths
    messages = rewriter.messages(" a dog barks ", 5)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "Duration: 5 seconds. Idea: a dog barks"
    structured = "integrated_multimodal_description: A cat."
    assert rewriter([structured], duration=5) == [structured]
