from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional runtime dependency issues
    YOLO = None


@dataclass(frozen=True)
class DetectedObject:
    object: str
    bbox: Tuple[float, float, float, float]
    confidence: float

    @property
    def center(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


class ObjectDetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.25) -> None:
        self.conf_threshold = conf_threshold
        self._model_name = model_name
        self._model = YOLO(model_name) if YOLO is not None else None

    def detect_objects(self, frame: np.ndarray) -> List[DetectedObject]:
        if self._model is None:
            return []

        result = self._model.predict(frame, conf=self.conf_threshold, verbose=False)[0]
        names: Sequence[str] = result.names
        detections: List[DetectedObject] = []
        for box in result.boxes:
            cls_idx = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                DetectedObject(
                    object=names[cls_idx],
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                    confidence=conf,
                )
            )
        return detections


def detect_objects(frame: np.ndarray, detector: ObjectDetector) -> List[DetectedObject]:
    return detector.detect_objects(frame)

