from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import os
from typing import Any, Dict, Iterable, List, Optional

import requests

from src.event_builder import Event


ANALYSIS_PROMPT_TEMPLATE = """You are a healthcare monitoring assistant for an elderly / dementia patient.

Session summary:
{summary}

Patient activity log (chronological):
{events}

Rules:
- If a "fall" event is present, risk MUST be "high" and status MUST be "abnormal".
- If total inactivity exceeds 10 minutes and the patient appears still, risk should be at least "moderate".
- If there are repeated pacing episodes, flag possible agitation or wandering.
- If no drinking_water events were observed, mention hydration in the recommendation.
- Be concise. Do not invent events that are not in the log.

Return STRICT JSON with keys:
{{
  "status": "normal" | "abnormal",
  "risk": "none" | "low" | "moderate" | "high",
  "recommendation": "one concrete action the caregiver should consider"
}}
"""

QNA_PROMPT_TEMPLATE = """You are a dementia care assistant answering questions about a monitoring session.
Answer ONLY using the provided session summary and activity log.
If the answer is not supported by the data, say you do not know.

Session summary:
{summary}

Patient activity log:
{events}

Question:
{question}
"""


def summarize_events(events: Iterable[Event]) -> str:
    return json.dumps([asdict(event) for event in events], indent=2)


def build_summary(events: List[Event]) -> Dict[str, Any]:
    """Produce structured summary stats the model can reason over directly."""
    totals: Counter = Counter()
    durations: Counter = Counter()
    for event in events:
        totals[event.activity] += 1
        durations[event.activity] += event.duration

    fall_events = [asdict(e) for e in events if e.activity == "fall"]
    longest_inactivity = max(
        (e.duration for e in events if e.activity == "inactivity"),
        default=0,
    )
    pacing_episodes = sum(1 for e in events if e.activity == "pacing")
    drinking_episodes = sum(1 for e in events if e.activity == "drinking_water")
    total_duration = sum(e.duration for e in events)

    return {
        "total_events": len(events),
        "total_duration_sec": total_duration,
        "activity_counts": dict(totals),
        "activity_durations_sec": dict(durations),
        "fall_events": fall_events,
        "longest_inactivity_sec": longest_inactivity,
        "pacing_episodes": pacing_episodes,
        "drinking_episodes": drinking_episodes,
    }


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default


def _extract_json(text: str) -> Dict[str, str]:
    raw = text.strip()
    if "```" in raw:
        raw = raw.replace("```json", "").replace("```", "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "status": "unknown",
            "risk": "unknown",
            "recommendation": "Unable to parse model response. Review events manually.",
        }
    return {
        "status": str(parsed.get("status", "unknown")),
        "risk": str(parsed.get("risk", "unknown")),
        "recommendation": str(parsed.get("recommendation", "")),
    }


def _offline_analysis(summary: Dict[str, Any]) -> Dict[str, str]:
    fall_events = summary.get("fall_events") or []
    if fall_events:
        return {
            "status": "abnormal",
            "risk": "high",
            "recommendation": "Fall detected — contact caregiver or emergency services immediately.",
        }
    longest_inactivity = int(summary.get("longest_inactivity_sec") or 0)
    pacing_episodes = int(summary.get("pacing_episodes") or 0)
    drinking_episodes = int(summary.get("drinking_episodes") or 0)

    if longest_inactivity >= 600:
        return {
            "status": "abnormal",
            "risk": "moderate",
            "recommendation": "Extended inactivity observed. Verify the patient is responsive.",
        }
    if pacing_episodes >= 2:
        return {
            "status": "abnormal",
            "risk": "moderate",
            "recommendation": "Repeated pacing episodes — monitor for agitation or wandering.",
        }
    if drinking_episodes == 0:
        return {
            "status": "normal",
            "risk": "low",
            "recommendation": "No drinking detected. Prompt the patient to drink water.",
        }
    return {
        "status": "normal",
        "risk": "none",
        "recommendation": "Continue routine monitoring.",
    }


def analyze_events(events: List[Event]) -> Dict[str, str]:
    summary = build_summary(events)
    if _env("GEMMA_OFFLINE", "0") == "1":
        return _offline_analysis(summary)

    base_url = _env("GEMMA_BASE_URL", "http://localhost:11434")
    model = _env("GEMMA_MODEL", "gemma2:2b")
    prompt = ANALYSIS_PROMPT_TEMPLATE.format(
        summary=json.dumps(summary, indent=2),
        events=summarize_events(events),
    )

    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
        body = response.json()
        return _extract_json(str(body.get("response", "")))
    except Exception:
        return _offline_analysis(summary)


def answer_question(events: List[Event], user_query: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    summary = build_summary(events)
    events_text = summarize_events(events)
    summary_text = json.dumps(summary, indent=2)

    if _env("GEMMA_OFFLINE", "0") == "1":
        lowered = user_query.lower()
        if "fall" in lowered:
            if summary.get("fall_events"):
                return "Yes — a fall event was detected in this session."
            return "No fall events were detected in this session."
        if "drink" in lowered or "hydrat" in lowered:
            if summary.get("drinking_episodes"):
                return f"Detected {summary['drinking_episodes']} drinking episode(s)."
            return "No drinking activity was detected in the available event log."
        if "inactiv" in lowered:
            return f"Longest continuous inactivity: {summary.get('longest_inactivity_sec', 0)} seconds."
        return "Offline mode is enabled. Please review outputs/events.json for detailed activity."

    base_url = _env("GEMMA_BASE_URL", "http://localhost:11434")
    model = _env("GEMMA_MODEL", "gemma2:2b")

    history_text = ""
    if history:
        trimmed = history[-6:]
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}" for item in trimmed
        )

    prompt = QNA_PROMPT_TEMPLATE.format(
        summary=summary_text,
        events=events_text,
        question=user_query,
    )
    if history_text:
        prompt = f"{prompt}\n\nConversation context:\n{history_text}"

    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
        body = response.json()
        text = str(body.get("response", "")).strip()
        return text or "I do not know from the provided activity log."
    except Exception:
        return "Unable to reach local Gemma endpoint. Start local model server or enable GEMMA_OFFLINE=1."
