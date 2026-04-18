from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    timestamp_sec: float
    frame_index: int
    frame: np.ndarray


def load_video(path: str) -> cv2.VideoCapture:
    video_path = Path(path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    return cap


def load_stream(source: Union[str, int]) -> cv2.VideoCapture:
    """Open a live video stream.

    Accepts an integer webcam index, an RTSP/HTTP URL, or the literal strings
    "0", "1", ... (used for webcams when passed from a CLI).
    """
    resolved: Union[str, int]
    if isinstance(source, int):
        resolved = source
    elif isinstance(source, str) and source.isdigit():
        resolved = int(source)
    else:
        resolved = source

    cap = cv2.VideoCapture(resolved)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open live stream: {source}")
    return cap


def get_frames(
    cap: cv2.VideoCapture,
    stride: int = 1,
    live: bool = False,
    max_frames: Optional[int] = None,
) -> Iterator[FramePacket]:
    """Yield sampled frames from a VideoCapture.

    - For recorded video (`live=False`), timestamps come from the file's FPS
      and frame index, so they line up with the source video timeline.
    - For live streams (`live=True`), timestamps come from wall-clock elapsed
      time since the first frame, which is what you want for real-time
      monitoring where dropped frames would otherwise desync the timeline.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = fps if fps > 0 else 30.0
    frame_index = 0
    emitted = 0
    start_wall = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            if live:
                # Transient read failures on live streams — brief backoff then retry.
                time.sleep(0.05)
                continue
            break
        if frame_index % stride == 0:
            if live:
                timestamp_sec = time.monotonic() - start_wall
            else:
                timestamp_sec = frame_index / fps
            yield FramePacket(
                timestamp_sec=timestamp_sec,
                frame_index=frame_index,
                frame=frame,
            )
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                return
        frame_index += 1


def format_hhmmss(timestamp_sec: float) -> str:
    total = max(0, int(timestamp_sec))
    hours = total // 3600
    minutes = (total % 3600) // 60
    seconds = total % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def resize_for_inference(frame: np.ndarray, max_width: Optional[int] = None) -> np.ndarray:
    if not max_width or frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    new_size = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
