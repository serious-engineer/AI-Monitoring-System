from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List

from src.event_builder import Event
from src.gemma_client import answer_question


def load_events(path: str) -> List[Event]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    events: List[Event] = []
    for item in payload:
        events.append(
            Event(
                start=str(item.get("start", "00:00:00")),
                end=str(item.get("end", "00:00:00")),
                activity=str(item.get("activity", "unknown")),
                duration=int(item.get("duration", 0)),
            )
        )
    return events


def build_event_context(events: List[Event]) -> str:
    if not events:
        return "No events available."
    return json.dumps([asdict(event) for event in events], indent=2)


def ask_activity_question(
    events: List[Event],
    question: str,
    history: List[Dict[str, str]] | None = None,
) -> str:
    return answer_question(events=events, user_query=question, history=history)

