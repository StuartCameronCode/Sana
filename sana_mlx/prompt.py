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

"""Structured audio-video prompts and the MLX prompt rewriter (torch-free).

The constants and the parse/format functions are verbatim copies of ``diffusion/utils/av_prompt.py`` (which
imports torch); ``tests/mlx_port/test_prompt.py`` checks that they stay identical. The rewriter runs Qwen3-4B-
Instruct-2507 through ``mlx-lm`` with the same system prompt, example and greedy decoding.
"""

import re
from typing import Dict, List, Optional, Union

FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
_FIELD = re.compile(r"(?:^|(?<=\s))(" + "|".join(FIELDS) + r")\s*:\s*")
# MLX builds of diffusion.utils.av_prompt.REWRITERS (4-bit, Apache-2.0 like the originals).
MLX_REWRITERS = {
    "small": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "large": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
}


def parse_av_prompt(text: str) -> Optional[Dict[str, str]]:
    """Return the sections of a structured prompt, or None when ``text`` is plain text."""
    matches = list(_FIELD.finditer(text))
    if not matches or matches[0].group(1) != FIELDS[0]:
        return None
    fields = {}
    for match, following in zip(matches, matches[1:] + [None]):
        fields.setdefault(match.group(1), text[match.end() : following.start() if following else None].strip())
    return fields


def format_av_prompt(prompt: Union[str, Dict[str, str]]) -> str:
    """Serialize a prompt into the model's prompt format. Plain text becomes the description section."""
    fields = prompt if isinstance(prompt, dict) else parse_av_prompt(prompt) or {FIELDS[0]: prompt.strip()}
    return "\n\n".join(f"{key}: {fields[key].strip()}" for key in FIELDS if fields.get(key))


REWRITE_SYSTEM_PROMPT = """You turn a user's idea into a prompt for a text-to-audio-video generator. Reply with exactly three labeled sections and nothing else:

integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ...

integrated_multimodal_description
- Write one paragraph in English that follows the timeline of the clip. Begin with "[Shot 1]", then the visual style (for example "Live-action, cinematic," or "3D CG animation,") and the shot size and framing.
- Describe the subjects concretely (age, build, hair, clothing, colors), the setting, the lighting, every action in the order it happens, and how the camera moves (static, slow push in, pan left, tracking shot, handheld, and so on).
- Use a single shot unless the idea needs several. Each later shot starts with "[Shot N] At MM:SS.mmm, the camera cuts to", using increasing times inside the clip duration.
- Give every character who speaks or sings a stable ID such as (S1) or (S2) at first mention, with a short description of the voice. Put the spoken words inside <d>[Language] ...</d>, for example: The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d>
- Add speech or singing only when the user asks for it. Keep the user's spoken words, lyrics and on-screen text verbatim and in their original language; put on-screen text in double quotes.
- Mention sounds made by visible events, such as a door slamming or a guitar being played on screen.

overall_soundscape
- One to four English sentences about ambient sound, physical action sounds and non-verbal human sounds (wind, traffic, footsteps, breathing, laughter). Do not repeat dialogue. Write N/A only if the user asks for complete silence.

non_diegetic_music
- One to three English sentences describing background score that the characters cannot hear: instruments, tempo, rhythm and changes in loudness. Write N/A if there should be no score.

Keep the user's intent, add vivid but plausible details, and make the action fit the requested duration."""

_EXAMPLE_USER = "Duration: 5 seconds. Idea: a street musician plays violin in the rain"
_EXAMPLE_ASSISTANT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot at night frames a young "
    "street musician with short curly black hair and a soaked grey wool coat, standing under a flickering neon sign "
    "on a narrow cobblestone street. Rain streaks through the warm pink light as she rests a dark wooden violin "
    "under her chin and draws the bow in long, slow strokes, the instrument producing a clear, mournful melody. The "
    "camera slowly pushes in toward her face while droplets bounce off the violin's varnished body and a passer-by "
    "with a black umbrella pauses behind her.\n"
    "overall_soundscape: Steady rain patters on the cobblestones and drips from a metal awning, with the soft hiss of "
    "a car passing through puddles in the distance.\n"
    "non_diegetic_music: N/A"
)



class PromptRewriter:
    """Rewrite short user prompts into the structured audio-video prompt format with a Qwen LLM (mlx-lm)."""

    def __init__(self, model_path: str = MLX_REWRITERS["small"]):
        from mlx_lm import load

        self.model, self.tokenizer = load(MLX_REWRITERS.get(model_path, model_path))

    def messages(self, prompt: str, duration: float) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": _EXAMPLE_USER},
            {"role": "assistant", "content": _EXAMPLE_ASSISTANT},
            {"role": "user", "content": f"Duration: {duration:g} seconds. Idea: {prompt.strip()}"},
        ]

    def __call__(self, prompts: List[str], duration: float, max_new_tokens: int = 1024) -> List[str]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        results = []
        for prompt in prompts:
            if parse_av_prompt(prompt) is not None:  # Already structured.
                results.append(format_av_prompt(prompt))
                continue
            text = self.tokenizer.apply_chat_template(
                self.messages(prompt, duration), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            answer = generate(
                self.model, self.tokenizer, text, max_tokens=max_new_tokens, sampler=make_sampler(temp=0.0)
            )
            fields = parse_av_prompt(answer.strip())
            results.append(format_av_prompt(fields if fields and fields.get(FIELDS[0]) else prompt))
        return results
