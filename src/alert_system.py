from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional
import json

from src.config import MonitorConfig
from src.event_builder import Event


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


SEVERITY_TAG = {
    Severity.INFO: "[INFO]",
    Severity.WARNING: "[WARN]",
    Severity.CRITICAL: "[CRITICAL]",
}


@dataclass(frozen=True)
class Alert:
    severity: str
    category: str
    message: str
    start: Optional[str] = None
    end: Optional[str] = None
    duration: Optional[int] = None

    def formatted(self) -> str:
        tag = SEVERITY_TAG.get(Severity(self.severity), "[INFO]")
        window = ""
        if self.start and self.end:
            window = f" ({self.start}–{self.end}"
            if self.duration is not None:
                window += f", {self.duration}s"
            window += ")"
        return f"{tag} [{self.category}] {self.message}{window}"


def generate_alerts(
    gemma_output: Dict[str, str],
    events: List[Event],
    config: Optional[MonitorConfig] = None,
) -> List[Alert]:
    cfg = config or MonitorConfig()
    alerts: List[Alert] = []

    # Falls: most critical safety event. Any fall event fires a CRITICAL alert.
    for event in events:
        if event.activity == "fall":
            alerts.append(
                Alert(
                    severity=Severity.CRITICAL.value,
                    category="fall",
                    message="Possible fall detected. Check on the patient immediately.",
                    start=event.start,
                    end=event.end,
                    duration=event.duration,
                )
            )

    # Gemma-flagged abnormal behavior.
    risk = str(gemma_output.get("risk", "none")).lower()
    if risk in {"moderate", "medium"}:
        gemma_severity = Severity.WARNING
    elif risk in {"high", "severe", "critical"}:
        gemma_severity = Severity.CRITICAL
    else:
        gemma_severity = None

    if gemma_severity is not None:
        recommendation = str(gemma_output.get("recommendation", "")).strip()
        status = str(gemma_output.get("status", "abnormal")).strip() or "abnormal"
        message = f"Gemma flagged {status} behavior"
        if recommendation:
            message += f": {recommendation}"
        alerts.append(
            Alert(
                severity=gemma_severity.value,
                category="ai_review",
                message=message,
            )
        )

    # Sustained inactivity.
    for event in events:
        if event.activity == "inactivity" and event.duration >= cfg.alert_inactivity_sec:
            severity = (
                Severity.CRITICAL.value
                if event.duration >= 2 * cfg.alert_inactivity_sec
                else Severity.WARNING.value
            )
            alerts.append(
                Alert(
                    severity=severity,
                    category="inactivity",
                    message="Extended inactivity detected — consider welfare check.",
                    start=event.start,
                    end=event.end,
                    duration=event.duration,
                )
            )

    # Pacing (possible agitation).
    for event in events:
        if event.activity == "pacing" and event.duration >= cfg.alert_pacing_sec:
            alerts.append(
                Alert(
                    severity=Severity.WARNING.value,
                    category="agitation",
                    message="Repeated pacing detected — possible agitation or wandering.",
                    start=event.start,
                    end=event.end,
                    duration=event.duration,
                )
            )

    # Hydration check.
    if cfg.hydration_check_enabled:
        has_drinking = any(event.activity == "drinking_water" for event in events)
        if not has_drinking and events:
            alerts.append(
                Alert(
                    severity=Severity.INFO.value,
                    category="hydration",
                    message="No drinking activity observed this session — monitor hydration.",
                )
            )

    if not alerts:
        alerts.append(
            Alert(
                severity=Severity.INFO.value,
                category="session",
                message="No alerts generated for this session.",
            )
        )

    alerts.sort(key=_severity_rank)
    return alerts


def _severity_rank(alert: Alert) -> int:
    order = {
        Severity.CRITICAL.value: 0,
        Severity.WARNING.value: 1,
        Severity.INFO.value: 2,
    }
    return order.get(alert.severity, 3)


def save_alerts(alerts: List[Alert], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(alert.formatted() for alert in alerts) + "\n",
        encoding="utf-8",
    )
    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps([asdict(alert) for alert in alerts], indent=2),
        encoding="utf-8",
    )
