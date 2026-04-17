from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List
import json

from src.video_processor import format_hhmmss


@dataclass(frozen=True)
class ActivityTick:
    timestamp_sec: float
    activity: str


@dataclass(frozen=True)
class Event:
    start: str
    end: str
    activity: str
    duration: int


def build_events(activity_stream: Iterable[ActivityTick]) -> List[Event]:
    events: List[Event] = []
    ticks = list(activity_stream)
    if not ticks:
        return events

    current_activity = ticks[0].activity
    start_sec = ticks[0].timestamp_sec
    end_sec = ticks[0].timestamp_sec

    for tick in ticks[1:]:
        if tick.activity == current_activity:
            end_sec = tick.timestamp_sec
            continue
        duration = max(1, int(end_sec - start_sec))
        events.append(
            Event(
                start=format_hhmmss(start_sec),
                end=format_hhmmss(end_sec),
                activity=current_activity,
                duration=duration,
            )
        )
        current_activity = tick.activity
        start_sec = tick.timestamp_sec
        end_sec = tick.timestamp_sec

    duration = max(1, int(end_sec - start_sec))
    events.append(
        Event(
            start=format_hhmmss(start_sec),
            end=format_hhmmss(end_sec),
            activity=current_activity,
            duration=duration,
        )
    )
    return events


def save_events(events: List[Event], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(event) for event in events]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

