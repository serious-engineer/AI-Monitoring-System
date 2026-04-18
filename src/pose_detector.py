from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path
from typing import Optional, Tuple
import urllib.request

import cv2
import numpy as np

try:
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks.python.core import base_options as base_options_module
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, PoseLandmark
except Exception:  # pragma: no cover - optional runtime dependency issues
    Image = None  # type: ignore[assignment]
    ImageFormat = None  # type: ignore[assignment]
    base_options_module = None  # type: ignore[assignment]
    PoseLandmarker = None  # type: ignore[assignment]
    PoseLandmarkerOptions = None  # type: ignore[assignment]
    PoseLandmark = None  # type: ignore[assignment]

# Newer pip wheels ship MediaPipe Tasks only (no `mediapipe.solutions`).
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

Point = Tuple[float, float]


@dataclass(frozen=True)
class PoseState:
    label: str
    left_wrist: Optional[Point] = None
    right_wrist: Optional[Point] = None
    nose: Optional[Point] = None
    shoulder_center: Optional[Point] = None
    hip_center: Optional[Point] = None
    torso_angle_deg: float = 90.0  # 90 = upright, 0 = fully horizontal
    bbox_aspect_ratio: float = 0.5  # width / height of pose bbox
    visibility: float = 0.0


def _default_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "models" / "pose_landmarker_lite.task"


def ensure_pose_model(model_path: Optional[Path] = None) -> Path:
    """Download the Pose Landmarker task file once if missing."""
    path = model_path or _default_model_path()
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(POSE_MODEL_URL, path)  # noqa: S310 - fixed official URL
    return path


class PoseDetector:
    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[Path] = None,
    ) -> None:
        self._landmarker = None
        self._enabled = all(
            x is not None
            for x in (
                Image,
                ImageFormat,
                base_options_module,
                PoseLandmarker,
                PoseLandmarkerOptions,
            )
        )
        if self._enabled:
            task_path = ensure_pose_model(model_path)
            options = PoseLandmarkerOptions(  # type: ignore[union-attr]
                base_options=base_options_module.BaseOptions(model_asset_path=str(task_path)),  # type: ignore[union-attr]
                min_pose_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = PoseLandmarker.create_from_options(options)  # type: ignore[union-attr]

    def detect_pose_state(self, frame: np.ndarray) -> PoseState:
        if not self._enabled or self._landmarker is None or Image is None or ImageFormat is None:
            return PoseState(label="unknown")
        if PoseLandmark is None:
            return PoseState(label="unknown")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.pose_landmarks:
            return PoseState(label="unknown")

        lm = result.pose_landmarks[0]
        h, w = frame.shape[:2]

        def get_point(idx: int) -> Point:
            point = lm[idx]
            return (float(point.x) * w, float(point.y) * h)

        left_hip = get_point(PoseLandmark.LEFT_HIP.value)
        right_hip = get_point(PoseLandmark.RIGHT_HIP.value)
        left_shoulder = get_point(PoseLandmark.LEFT_SHOULDER.value)
        right_shoulder = get_point(PoseLandmark.RIGHT_SHOULDER.value)
        left_knee = get_point(PoseLandmark.LEFT_KNEE.value)
        right_knee = get_point(PoseLandmark.RIGHT_KNEE.value)

        shoulder_center = ((left_shoulder[0] + right_shoulder[0]) / 2.0, (left_shoulder[1] + right_shoulder[1]) / 2.0)
        hip_center = ((left_hip[0] + right_hip[0]) / 2.0, (left_hip[1] + right_hip[1]) / 2.0)

        hip_y = hip_center[1]
        shoulder_y = shoulder_center[1]
        knee_y = (left_knee[1] + right_knee[1]) / 2
        torso_height = abs(hip_y - shoulder_y)
        leg_extension = max(1.0, abs(knee_y - hip_y))
        ratio = torso_height / leg_extension

        # Torso angle from vertical: 90deg upright, 0deg horizontal.
        dx = shoulder_center[0] - hip_center[0]
        dy = shoulder_center[1] - hip_center[1]
        torso_angle_deg = 90.0 - abs(degrees(atan2(dx, -dy)))
        torso_angle_deg = max(0.0, min(90.0, torso_angle_deg))

        xs = [left_hip[0], right_hip[0], left_shoulder[0], right_shoulder[0], left_knee[0], right_knee[0]]
        ys = [left_hip[1], right_hip[1], left_shoulder[1], right_shoulder[1], left_knee[1], right_knee[1]]
        pose_w = max(xs) - min(xs)
        pose_h = max(ys) - min(ys)
        bbox_aspect_ratio = pose_w / max(1.0, pose_h)

        if torso_angle_deg < 35.0 or bbox_aspect_ratio > 1.2:
            label = "lying"
        elif ratio > 1.15:
            label = "sitting"
        elif ratio > 0.75:
            label = "standing"
        else:
            label = "moving"

        left_wrist = get_point(PoseLandmark.LEFT_WRIST.value)
        right_wrist = get_point(PoseLandmark.RIGHT_WRIST.value)
        nose = get_point(PoseLandmark.NOSE.value)
        lw = lm[PoseLandmark.LEFT_WRIST.value]
        rw = lm[PoseLandmark.RIGHT_WRIST.value]
        ns = lm[PoseLandmark.NOSE.value]
        vis = (
            float(lw.visibility or 0.0)
            + float(rw.visibility or 0.0)
            + float(ns.visibility or 0.0)
        ) / 3.0
        return PoseState(
            label=label,
            left_wrist=left_wrist,
            right_wrist=right_wrist,
            nose=nose,
            shoulder_center=shoulder_center,
            hip_center=hip_center,
            torso_angle_deg=torso_angle_deg,
            bbox_aspect_ratio=bbox_aspect_ratio,
            visibility=vis,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()


def detect_pose(frame: np.ndarray, detector: PoseDetector) -> str:
    return detector.detect_pose_state(frame).label
