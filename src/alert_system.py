from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from src.event_builder import Event


def generate_alerts(gemma_output: Dict[str, str], events: List[Event]) -> List[str]:
    alerts: List[str] = []

    risk = str(gemma_output.get("risk", "none")).lower()
    if risk not in {"none", "", "low"}:
        recommendation = gemma_output.get("recommendation", "").strip()
        status = gemma_output.get("status", "abnormal").strip() or "abnormal"
        if recommendation:
            alerts.append(f"[ALERT] Gemma flagged {status} behavior: {recommendation}")
        else:
            alerts.append(f"[ALERT] Gemma flagged {status} behavior with risk={risk}.")

    inactivity_events = [event for event in events if event.activity == "inactivity" and event.duration >= 60]
    for event in inactivity_events:
        alerts.append(
            f"[ALERT] Extended inactivity detected from {event.start} to {event.end} ({event.duration}s)."
        )

    pacing_events = [event for event in events if event.activity == "pacing" and event.duration >= 20]
    for event in pacing_events:
        alerts.append(f"[ALERT] Possible agitation detected (pacing from {event.start} to {event.end}).")

    has_drinking = any(event.activity == "drinking_water" for event in events)
    if not has_drinking:
        alerts.append("[ALERT] No drinking_water activity detected in this session; monitor hydration.")

    if not alerts:
        alerts.append("[INFO] No alerts generated for this session.")
    return alerts


def save_alerts(alerts: List[str], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(alerts) + "\n", encoding="utf-8")

