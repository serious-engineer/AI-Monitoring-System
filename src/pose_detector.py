from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception:  # pragma: no cover - optional runtime dependency issues
    mp = None


Point = Tuple[float, float]


@dataclass(frozen=True)
class PoseState:
    label: str
    left_wrist: Optional[Point] = None
    right_wrist: Optional[Point] = None
    nose: Optional[Point] = None
    visibility: float = 0.0


class PoseDetector:
    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._enabled = mp is not None
        self._pose = None
        if self._enabled:
            self._pose = mp.solutions.pose.Pose(
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def detect_pose_state(self, frame: np.ndarray) -> PoseState:
        if not self._enabled or self._pose is None:
            return PoseState(label="unknown")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return PoseState(label="unknown")

        h, w = frame.shape[:2]
        lm = result.pose_landmarks.landmark
        pose_landmarks = mp.solutions.pose.PoseLandmark

        def get_point(idx: int) -> Point:
            point = lm[idx]
            return (point.x * w, point.y * h)

        left_hip = get_point(pose_landmarks.LEFT_HIP.value)
        right_hip = get_point(pose_landmarks.RIGHT_HIP.value)
        left_shoulder = get_point(pose_landmarks.LEFT_SHOULDER.value)
        right_shoulder = get_point(pose_landmarks.RIGHT_SHOULDER.value)
        left_knee = get_point(pose_landmarks.LEFT_KNEE.value)
        right_knee = get_point(pose_landmarks.RIGHT_KNEE.value)

        hip_y = (left_hip[1] + right_hip[1]) / 2
        shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
        knee_y = (left_knee[1] + right_knee[1]) / 2
        torso_height = abs(hip_y - shoulder_y)
        leg_extension = max(1.0, abs(knee_y - hip_y))
        ratio = torso_height / leg_extension

        if ratio > 1.15:
            label = "sitting"
        elif ratio > 0.75:
            label = "standing"
        else:
            label = "moving"

        left_wrist = get_point(pose_landmarks.LEFT_WRIST.value)
        right_wrist = get_point(pose_landmarks.RIGHT_WRIST.value)
        nose = get_point(pose_landmarks.NOSE.value)
        visibility = float(
            (
                lm[pose_landmarks.LEFT_WRIST.value].visibility
                + lm[pose_landmarks.RIGHT_WRIST.value].visibility
                + lm[pose_landmarks.NOSE.value].visibility
            )
            / 3.0
        )
        return PoseState(
            label=label,
            left_wrist=left_wrist,
            right_wrist=right_wrist,
            nose=nose,
            visibility=visibility,
        )

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()


def detect_pose(frame: np.ndarray, detector: PoseDetector) -> str:
    return detector.detect_pose_state(frame).label

