// Copyright 2026 NVIDIA CORPORATION & AFFILIATES (original Python implementation, Apache-2.0)
// Swift port for video25-mac. SPDX-License-Identifier: Apache-2.0
//
// Verbatim copies of sana_mlx/prompt.py and sana_mlx/text_encoder.py constants (generated; checked by
// PromptTests against the Python values in swift_extra.safetensors).

public enum PromptConstants {
    /// Qwen3-VL chat template of the text encoder; the prompt replaces `{}`.
    public static let template = #"""
    <|im_start|>system
    Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>
    <|im_start|>user
    {}<|im_end|>
    <|im_start|>assistant
    
    """#

    public static let rewriteSystemPrompt = #"""
    You turn a user's idea into a prompt for a text-to-audio-video generator. Reply with exactly three labeled sections and nothing else:
    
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
    
    Keep the user's intent, add vivid but plausible details, and make the action fit the requested duration.
    """#

    public static let exampleUser = #"""
    Duration: 5 seconds. Idea: a street musician plays violin in the rain
    """#

    public static let exampleAssistant = #"""
    integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot at night frames a young street musician with short curly black hair and a soaked grey wool coat, standing under a flickering neon sign on a narrow cobblestone street. Rain streaks through the warm pink light as she rests a dark wooden violin under her chin and draws the bow in long, slow strokes, the instrument producing a clear, mournful melody. The camera slowly pushes in toward her face while droplets bounce off the violin's varnished body and a passer-by with a black umbrella pauses behind her.
    overall_soundscape: Steady rain patters on the cobblestones and drips from a metal awning, with the soft hiss of a car passing through puddles in the distance.
    non_diegetic_music: N/A
    """#
}
