# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sana_mlx.media import DISCLOSURE, latents_to_uint8, save_av_clip

av = pytest.importorskip("av")


def probe(path):
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0] if container.streams.audio else None
        frames = sum(1 for _ in container.decode(video=0))
        return container.metadata, video, audio, frames


def test_latents_to_uint8():
    assert latents_to_uint8(np.array([-2.0, -1.0, 0.0, 1.0, 3.0])).tolist() == [0, 0, 127, 255, 255]


def test_av_clip(tmp_path):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (24, 64, 96, 3), dtype=np.uint8)
    waveform = rng.uniform(-0.5, 0.5, (2, 32000)).astype(np.float32)
    path = tmp_path / "clip.mp4"
    assert save_av_clip(path, (frames[i : i + 8] for i in range(0, 24, 8)), waveform, fps=24) == 24
    metadata, video, audio, count = probe(path)
    assert count == 24 and (video.width, video.height) == (96, 64)
    assert audio.rate == 32000 and audio.channels == 2
    assert metadata.get("comment") == DISCLOSURE


def test_video_only_clip(tmp_path):
    path = tmp_path / "clip.mp4"
    save_av_clip(path, np.zeros((5, 32, 32, 3), np.uint8), None, fps=24)
    _, _, audio, count = probe(path)
    assert audio is None and count == 5
