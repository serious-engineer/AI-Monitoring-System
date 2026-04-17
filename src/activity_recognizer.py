from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import dist
from typing import Deque, Dict, List, Optional, Tuple

from src.object_detector import DetectedObject
from src.pose_detector import PoseState


@dataclass
class ActivitySnapshot:
    timestamp_sec: float
    activity: str
    person_center: Optional[Tuple[float, float]]


def _get_primary_object(objects: List[DetectedObject], target: str) -> Optional[DetectedObject]:
    candidates = [obj for obj in objects if obj.object == target]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.confidence)


def _nearest_distance(point: Optional[Tuple[float, float]], objects: List[DetectedObject]) -> float:
    if point is None or not objects:
        return float("inf")
    return min(dist(point, obj.center) for obj in objects)


def _is_near_wrist(pose: PoseState, objects: List[DetectedObject], threshold_px: float) -> bool:
    if not objects:
        return False
    left = _nearest_distance(pose.left_wrist, objects)
    right = _nearest_distance(pose.right_wrist, objects)
    return min(left, right) <= threshold_px


class ActivityRecognizer:
    def __init__(
        self,
        pacing_window: int = 90,
        inactivity_threshold_sec: float = 60.0,
        drink_threshold_px: float = 85.0,
    ) -> None:
        self.pacing_window = pacing_window
        self.inactivity_threshold_sec = inactivity_threshold_sec
        self.drink_threshold_px = drink_threshold_px
        self.history: Deque[ActivitySnapshot] = deque(maxlen=max(120, pacing_window))
        self.last_movement_timestamp: Optional[float] = None
        self.last_center: Optional[Tuple[float, float]] = None
        self.drink_streak = 0

    def recognize_activity(
        self,
        objects: List[DetectedObject],
        pose: PoseState,
        timestamp_sec: float,
    ) -> str:
        person = _get_primary_object(objects, "person")
        tv = _get_primary_object(objects, "tv")
        drink_objects = [
            obj for obj in objects if obj.object in {"bottle", "cup", "wine glass", "glass"}
        ]
        center = person.center if person else None

        moved = False
        if center and self.last_center:
            moved = dist(center, self.last_center) > 18.0
        if moved:
            self.last_movement_timestamp = timestamp_sec
        elif self.last_movement_timestamp is None:
            self.last_movement_timestamp = timestamp_sec
        self.last_center = center

        activity = "walking"
        if person and tv and pose.label == "sitting":
            tv_distance = dist(person.center, tv.center)
            if tv_distance < 260:
                activity = "watching_tv"

        if person and _is_near_wrist(pose, drink_objects, self.drink_threshold_px):
            self.drink_streak += 1
            if self.drink_streak >= 3:
                activity = "drinking_water"
        else:
            self.drink_streak = 0

        if self._is_pacing(center):
            activity = "pacing"

        if not moved and self.last_movement_timestamp is not None:
            idle_for = timestamp_sec - self.last_movement_timestamp
            if idle_for >= self.inactivity_threshold_sec:
                activity = "inactivity"

        self.history.append(
            ActivitySnapshot(
                timestamp_sec=timestamp_sec,
                activity=activity,
                person_center=center,
            )
        )
        return activity

    def _is_pacing(self, current_center: Optional[Tuple[float, float]]) -> bool:
        if current_center is None:
            return False
        if len(self.history) < self.pacing_window:
            return False

        recent = list(self.history)[-self.pacing_window :]
        centers = [item.person_center for item in recent if item.person_center is not None]
        if len(centers) < 12:
            return False

        directions = []
        for idx in range(1, len(centers)):
            delta_x = centers[idx][0] - centers[idx - 1][0]
            if abs(delta_x) > 12:
                directions.append(1 if delta_x > 0 else -1)
        if len(directions) < 8:
            return False

        turns = 0
        for idx in range(1, len(directions)):
            if directions[idx] != directions[idx - 1]:
                turns += 1
        return turns >= 6


def recognize_activity(
    objects: List[DetectedObject],
    pose: PoseState,
    history: Dict[str, object],
) -> str:
    recognizer: ActivityRecognizer = history["recognizer"]  # type: ignore[assignment]
    timestamp_sec = float(history["timestamp_sec"])
    return recognizer.recognize_activity(objects=objects, pose=pose, timestamp_sec=timestamp_sec)

