from __future__ import annotations

from dataclasses import asdict
import json
import os
from typing import Dict, Iterable, List, Optional

import requests

from src.event_builder import Event


ANALYSIS_PROMPT_TEMPLATE = """You are a healthcare monitoring assistant.

Patient activity log:
{events}

Analyze:
- normal vs abnormal
- risks
- recommendations

Return strict JSON with keys:
{{
  "status": "...",
  "risk": "...",
  "recommendation": "..."
}}
"""

QNA_PROMPT_TEMPLATE = """You are a dementia care assistant.
Answer ONLY using the provided activity log.
If the answer is not present in the log, say you do not know.

Patient activity:
{events}

Question:
{question}
"""


def summarize_events(events: Iterable[Event]) -> str:
    return json.dumps([asdict(event) for event in events], indent=2)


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


def _offline_analysis(events_text: str) -> Dict[str, str]:
    if "pacing" in events_text or "inactivity" in events_text:
        return {
            "status": "abnormal",
            "risk": "moderate",
            "recommendation": "Monitor closely and consider caregiver follow-up.",
        }
    return {
        "status": "normal",
        "risk": "none",
        "recommendation": "Continue routine monitoring.",
    }


def analyze_events(events: List[Event]) -> Dict[str, str]:
    events_text = summarize_events(events)
    if _env("GEMMA_OFFLINE", "0") == "1":
        return _offline_analysis(events_text)

    base_url = _env("GEMMA_BASE_URL", "http://localhost:11434")
    model = _env("GEMMA_MODEL", "gemma2:2b")
    prompt = ANALYSIS_PROMPT_TEMPLATE.format(events=events_text)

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
        return _offline_analysis(events_text)


def answer_question(events: List[Event], user_query: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    events_text = summarize_events(events)
    if _env("GEMMA_OFFLINE", "0") == "1":
        if "drink" in user_query.lower() and "drinking_water" not in events_text:
            return "No drinking activity was detected in the available event log."
        return "Offline mode is enabled. Please review outputs/events.json for detailed activity."

    base_url = _env("GEMMA_BASE_URL", "http://localhost:11434")
    model = _env("GEMMA_MODEL", "gemma2:2b")

    history_text = ""
    if history:
        trimmed = history[-6:]
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}" for item in trimmed
        )

    prompt = QNA_PROMPT_TEMPLATE.format(events=events_text, question=user_query)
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

