from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import dist
from typing import Deque, Dict, List, Optional, Tuple

from src.config import MonitorConfig
from src.object_detector import DetectedObject
from src.pose_detector import PoseState


# Activity labels the recognizer can emit. "unknown" is used when the person
# is not visible; downstream code treats it as low-signal.
UNKNOWN = "unknown"
STANDING = "standing"
SITTING = "sitting"
WALKING = "walking"
WATCHING_TV = "watching_tv"
DRINKING_WATER = "drinking_water"
PACING = "pacing"
INACTIVITY = "inactivity"
FALL = "fall"


@dataclass
class ActivitySnapshot:
    timestamp_sec: float
    activity: str
    person_center: Optional[Tuple[float, float]]
    person_height: float
    hip_y: Optional[float]


def _get_primary_object(objects: List[DetectedObject], target: str) -> Optional[DetectedObject]:
    candidates = [obj for obj in objects if obj.object == target]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.confidence)


def _nearest_distance(point: Optional[Tuple[float, float]], objects: List[DetectedObject]) -> float:
    if point is None or not objects:
        return float("inf")
    return min(dist(point, obj.center) for obj in objects)


class ActivityRecognizer:
    """Rule-based activity recognizer with temporal smoothing and fall detection.

    Raw per-frame labels are passed through a majority-vote window so that brief
    detection glitches (e.g. one frame of pacing inside a walking segment) do
    not produce the event-flicker we saw in earlier runs.
    """

    def __init__(self, config: Optional[MonitorConfig] = None) -> None:
        self.cfg = config or MonitorConfig()
        self.history: Deque[ActivitySnapshot] = deque(
            maxlen=max(180, self.cfg.pacing_window, self.cfg.smoothing_window)
        )
        self.raw_history: Deque[str] = deque(maxlen=self.cfg.smoothing_window)
        self.last_movement_timestamp: Optional[float] = None
        self.last_center: Optional[Tuple[float, float]] = None
        self.drink_streak = 0
        self.fall_flag_until: float = 0.0  # hold FALL label for post-fall idle window
        self.last_seen_timestamp: Optional[float] = None

    # ------------------------------------------------------------------ public

    def recognize_activity(
        self,
        objects: List[DetectedObject],
        pose: PoseState,
        timestamp_sec: float,
    ) -> str:
        raw_label = self._raw_label(objects, pose, timestamp_sec)
        self.raw_history.append(raw_label)
        smoothed = self._smooth(raw_label)
        self._record(smoothed, objects, pose, timestamp_sec)
        return smoothed

    # ------------------------------------------------------------------ raw

    def _raw_label(
        self,
        objects: List[DetectedObject],
        pose: PoseState,
        timestamp_sec: float,
    ) -> str:
        person = _get_primary_object(objects, "person")

        # Without a person we cannot say anything useful. Returning UNKNOWN
        # avoids the old bug where the default label was "walking" even when
        # the frame was empty.
        if person is None:
            return UNKNOWN

        person_height = max(1.0, person.bbox[3])
        person_width = max(1.0, person.bbox[2])
        center = person.center

        moved = False
        if self.last_center is not None:
            movement_threshold = self.cfg.movement_ratio * person_height
            moved = dist(center, self.last_center) > movement_threshold
        if moved:
            self.last_movement_timestamp = timestamp_sec
        elif self.last_movement_timestamp is None:
            self.last_movement_timestamp = timestamp_sec
        self.last_center = center

        # --- Fall detection ---------------------------------------------------
        if self._is_falling(person, pose, timestamp_sec):
            self.fall_flag_until = timestamp_sec + self.cfg.fall_post_idle_sec
        if timestamp_sec <= self.fall_flag_until:
            return FALL

        # --- Drinking (object near face OR near wrist with corroborating head) -
        drink_objects = [
            obj for obj in objects if obj.object in {"bottle", "cup", "wine glass", "glass"}
        ]
        if drink_objects and self._is_drinking(pose, drink_objects, person_height):
            self.drink_streak += 1
            if self.drink_streak >= self.cfg.drink_min_frames:
                return DRINKING_WATER
        else:
            self.drink_streak = max(0, self.drink_streak - 1)

        # --- Watching TV ------------------------------------------------------
        tv = _get_primary_object(objects, "tv") or _get_primary_object(objects, "laptop")
        if tv is not None and pose.label == "sitting":
            tv_distance = dist(center, tv.center)
            if tv_distance < self.cfg.tv_distance_ratio * person_height:
                return WATCHING_TV

        # --- Pacing -----------------------------------------------------------
        if self._is_pacing(center, person_height):
            return PACING

        # --- Inactivity (only when seated/lying and still for a long time) ----
        if (
            not moved
            and self.last_movement_timestamp is not None
            and pose.label in {"sitting", "lying", "unknown"}
        ):
            idle_for = timestamp_sec - self.last_movement_timestamp
            needs_seated = self.cfg.inactivity_requires_seated
            if idle_for >= self.cfg.inactivity_threshold_sec and (
                not needs_seated or pose.label in {"sitting", "lying"}
            ):
                return INACTIVITY

        # --- Default: map pose to posture label -------------------------------
        if pose.label == "sitting":
            return SITTING
        if pose.label == "standing":
            return STANDING
        if pose.label == "lying":
            # Lying but not flagged as fall; treat as sitting-like rest.
            return SITTING
        if moved:
            return WALKING
        return STANDING

    # ------------------------------------------------------------------ helpers

    def _is_drinking(
        self,
        pose: PoseState,
        drink_objects: List[DetectedObject],
        person_height: float,
    ) -> bool:
        face_ratio = self.cfg.drink_face_ratio
        wrist_ratio = self.cfg.drink_wrist_ratio

        nose_dist = _nearest_distance(pose.nose, drink_objects)
        if nose_dist <= face_ratio * person_height:
            return True

        # Wrist + face co-involvement: object near wrist AND wrist raised toward head.
        left_d = _nearest_distance(pose.left_wrist, drink_objects)
        right_d = _nearest_distance(pose.right_wrist, drink_objects)
        nearest_wrist = min(left_d, right_d)
        if nearest_wrist <= wrist_ratio * person_height and pose.nose is not None:
            # Wrist within a reasonable distance of the face/head area.
            wrists = [p for p in (pose.left_wrist, pose.right_wrist) if p is not None]
            if wrists:
                wrist_to_nose = min(dist(w, pose.nose) for w in wrists)
                if wrist_to_nose <= 0.9 * person_height:
                    return True
        return False

    def _is_falling(
        self,
        person: DetectedObject,
        pose: PoseState,
        timestamp_sec: float,
    ) -> bool:
        bbox_w = max(1.0, person.bbox[2])
        bbox_h = max(1.0, person.bbox[3])
        bbox_aspect = bbox_w / bbox_h

        horizontal_body = bbox_aspect > self.cfg.fall_aspect_ratio
        horizontal_torso = pose.torso_angle_deg < 40.0 and pose.visibility > 0.3
        pose_is_lying = pose.label == "lying"

        if not (horizontal_body or horizontal_torso or pose_is_lying):
            return False

        # Check for a recent rapid drop in hip/person-center y to separate
        # "walked into frame already on the floor" from "just fell".
        window = self.cfg.fall_drop_window_sec
        recent = [
            snap for snap in self.history if timestamp_sec - snap.timestamp_sec <= window
        ]
        if recent:
            prior_y_values = [snap.hip_y for snap in recent if snap.hip_y is not None]
            if prior_y_values:
                earliest_y = prior_y_values[0]
                current_y = pose.hip_center[1] if pose.hip_center else person.center[1]
                frame_drop_ratio = (current_y - earliest_y) / max(1.0, bbox_h * 2.5)
                if frame_drop_ratio >= self.cfg.fall_vertical_drop_ratio:
                    return True
                # Strong pose + aspect signal alone is enough.
                if horizontal_body and pose_is_lying:
                    return True
                return False

        # Not enough history yet; rely on strong signals.
        return horizontal_body and (pose_is_lying or horizontal_torso)

    def _is_pacing(
        self,
        current_center: Optional[Tuple[float, float]],
        person_height: float,
    ) -> bool:
        if current_center is None:
            return False
        if len(self.history) < self.cfg.pacing_window:
            return False

        recent = list(self.history)[-self.cfg.pacing_window:]
        centers = [item.person_center for item in recent if item.person_center is not None]
        if len(centers) < 12:
            return False

        dx_threshold = self.cfg.pacing_min_dx_ratio * person_height
        directions: List[int] = []
        for idx in range(1, len(centers)):
            delta_x = centers[idx][0] - centers[idx - 1][0]
            if abs(delta_x) > dx_threshold:
                directions.append(1 if delta_x > 0 else -1)
        if len(directions) < 8:
            return False

        turns = 0
        for idx in range(1, len(directions)):
            if directions[idx] != directions[idx - 1]:
                turns += 1
        return turns >= self.cfg.pacing_min_turns

    def _smooth(self, raw_label: str) -> str:
        # Falls must not be smoothed away — they're safety-critical.
        if FALL in self.raw_history:
            return FALL
        if len(self.raw_history) < self.cfg.smoothing_window:
            return raw_label
        counts = Counter(self.raw_history)
        label, _ = counts.most_common(1)[0]
        return label

    def _record(
        self,
        smoothed: str,
        objects: List[DetectedObject],
        pose: PoseState,
        timestamp_sec: float,
    ) -> None:
        person = _get_primary_object(objects, "person")
        center = person.center if person else None
        height = person.bbox[3] if person else 0.0
        hip_y = pose.hip_center[1] if pose.hip_center else (center[1] if center else None)
        self.history.append(
            ActivitySnapshot(
                timestamp_sec=timestamp_sec,
                activity=smoothed,
                person_center=center,
                person_height=height,
                hip_y=hip_y,
            )
        )
        self.last_seen_timestamp = timestamp_sec


def recognize_activity(
    objects: List[DetectedObject],
    pose: PoseState,
    history: Dict[str, object],
) -> str:
    recognizer: ActivityRecognizer = history["recognizer"]  # type: ignore[assignment]
    timestamp_sec = float(history["timestamp_sec"])
    return recognizer.recognize_activity(objects=objects, pose=pose, timestamp_sec=timestamp_sec)
