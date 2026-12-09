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

"""MP4 writing (PyAV) with the settings of ``diffusion.data.datasets.video.sana_av_data.save_av_clip``."""

import json
from fractions import Fraction
from typing import Iterable, Optional

import numpy as np

DISCLOSURE = "AI-generated with SANA-Video 2.5 (MLX)"


def latents_to_uint8(frames: np.ndarray) -> np.ndarray:
    """Decoder output in [-1, 1] -> uint8, as the CUDA script does it ((x + 1) / 2, clamp, * 255, truncate)."""
    return (np.clip((np.asarray(frames, dtype=np.float32) + 1) / 2, 0, 1) * 255).astype(np.uint8)


def save_av_clip(
    path,
    frames: Iterable[np.ndarray],
    waveform: Optional[np.ndarray],
    fps: int,
    sample_rate: int = 32000,
    width: Optional[int] = None,
    height: Optional[int] = None,
    comment: str = DISCLOSURE,
):
    """Write uint8 frames (T, H, W, 3), or an iterable of (t, H, W, 3) blocks, and an optional stereo waveform
    (2, S) in [-1, 1] to an H.264 (crf 18, yuv420p) / AAC MP4. ``waveform=None`` writes a video-only file."""
    import av

    rate = Fraction(fps).limit_denominator(1000)
    blocks = [frames] if isinstance(frames, np.ndarray) else frames
    with av.open(str(path), "w") as container:
        container.metadata["comment"] = comment
        video_stream = container.add_stream("libx264", rate=rate)
        video_stream.pix_fmt, video_stream.options = "yuv420p", {"crf": "18"}
        sized = False
        index = 0
        if waveform is not None:
            audio_stream = container.add_stream("aac", rate=sample_rate)
            audio_stream.layout = "stereo"
        for block in blocks:
            block = np.asarray(block)
            if block.ndim == 3:
                block = block[None]
            if not sized:
                video_stream.width, video_stream.height = width or block.shape[2], height or block.shape[1]
                sized = True
            for image in block:
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
                frame.pts, frame.time_base = index, 1 / rate
                container.mux(video_stream.encode(frame))
                index += 1
        container.mux(video_stream.encode(None))
        if waveform is not None:
            waveform = np.asarray(waveform, dtype=np.float32).clip(-1, 1)
            for start in range(0, waveform.shape[1], 1024):
                frame = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(waveform[:, start : start + 1024]), format="fltp", layout="stereo"
                )
                frame.pts, frame.time_base, frame.sample_rate = (start, Fraction(1, sample_rate), sample_rate)
                container.mux(audio_stream.encode(frame))
            container.mux(audio_stream.encode(None))
    return index


def save_sidecar(path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")
