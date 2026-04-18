from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional
import json


@dataclass
class MonitorConfig:
    # Video / streaming
    stride: int = 3
    max_width: int = 960
    live_source: Optional[str] = None
    live_snapshot_interval_sec: float = 30.0

    # Models
    yolo_model: str = "yolov8n.pt"
    yolo_conf_threshold: float = 0.30

    # Activity recognition thresholds (normalized where possible)
    # Distances are expressed as fractions of the person's bbox height, so the
    # system stays stable across cameras and resolutions.
    drink_wrist_ratio: float = 0.35
    drink_face_ratio: float = 0.55
    drink_min_frames: int = 3

    tv_distance_ratio: float = 1.6
    movement_ratio: float = 0.03

    # Smoothing window (in sampled frames) for majority-vote activity label.
    smoothing_window: int = 7

    # Inactivity detection
    inactivity_threshold_sec: float = 120.0
    inactivity_requires_seated: bool = True

    # Pacing detection
    pacing_window: int = 90
    pacing_min_turns: int = 6
    pacing_min_dx_ratio: float = 0.04

    # Fall detection
    fall_aspect_ratio: float = 1.0  # bbox width/height ratio > 1 suggests horizontal
    fall_vertical_drop_ratio: float = 0.25  # fraction of frame height dropped
    fall_drop_window_sec: float = 2.0
    fall_post_idle_sec: float = 5.0

    # Alerting
    alert_inactivity_sec: int = 120
    alert_pacing_sec: int = 20
    hydration_check_enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MonitorConfig":
        known = {f: v for f, v in data.items() if f in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def load(cls, path: Optional[str]) -> "MonitorConfig":
        if not path:
            return cls()
        file_path = Path(path)
        if not file_path.exists():
            return cls()
        raw = file_path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return cls()
        return cls.from_dict(data)
