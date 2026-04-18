from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import streamlit as st

from src.chat_interface import ask_activity_question, load_events
from src.main import run_pipeline


SEVERITY_COLORS = {
    "critical": "#c0392b",
    "warning": "#e67e22",
    "info": "#2980b9",
}

ACTIVITY_COLORS = {
    "fall": "#c0392b",
    "inactivity": "#7f8c8d",
    "pacing": "#e67e22",
    "walking": "#3498db",
    "standing": "#1abc9c",
    "sitting": "#16a085",
    "watching_tv": "#9b59b6",
    "drinking_water": "#2ecc71",
    "unknown": "#bdc3c7",
}


def _hhmmss_to_sec(value: str) -> int:
    try:
        hh, mm, ss = value.split(":")
        return int(hh) * 3600 + int(mm) * 60 + int(ss)
    except Exception:
        return 0


def render_timeline(events: List) -> None:
    if not events:
        return
    total = max(1, _hhmmss_to_sec(events[-1].end))
    segments: List[str] = []
    for event in events:
        start_s = _hhmmss_to_sec(event.start)
        end_s = max(start_s + 1, _hhmmss_to_sec(event.end))
        width = 100.0 * (end_s - start_s) / total
        color = ACTIVITY_COLORS.get(event.activity, "#95a5a6")
        tooltip = f"{event.activity} {event.start}–{event.end} ({event.duration}s)"
        segments.append(
            f'<div title="{tooltip}" style="flex:0 0 {width:.4f}%;background:{color};height:24px;"></div>'
        )
    html = (
        '<div style="display:flex;width:100%;border-radius:4px;overflow:hidden;border:1px solid #444;">'
        + "".join(segments)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)

    legend_items: List[str] = []
    seen = set()
    for event in events:
        if event.activity in seen:
            continue
        seen.add(event.activity)
        color = ACTIVITY_COLORS.get(event.activity, "#95a5a6")
        legend_items.append(
            f'<span style="display:inline-block;margin-right:12px;">'
            f'<span style="display:inline-block;width:12px;height:12px;background:{color};'
            f'border-radius:2px;vertical-align:middle;margin-right:4px;"></span>{event.activity}</span>'
        )
    st.markdown(" ".join(legend_items), unsafe_allow_html=True)


def render_alerts(alerts_path: Path) -> None:
    json_path = alerts_path.with_suffix(".json")
    if not json_path.exists():
        if alerts_path.exists():
            st.code(alerts_path.read_text(encoding="utf-8"))
        return
    try:
        items = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        st.code(alerts_path.read_text(encoding="utf-8"))
        return

    for item in items:
        severity = str(item.get("severity", "info"))
        color = SEVERITY_COLORS.get(severity, "#555")
        category = item.get("category", "")
        message = item.get("message", "")
        window = ""
        if item.get("start") and item.get("end"):
            window = f" ({item['start']}–{item['end']}"
            if item.get("duration") is not None:
                window += f", {item['duration']}s"
            window += ")"
        st.markdown(
            f'<div style="border-left:4px solid {color};padding:8px 12px;margin:6px 0;'
            f'background:rgba(255,255,255,0.03);">'
            f'<strong style="color:{color};text-transform:uppercase;">{severity}</strong> '
            f'<em>{category}</em><br>{message}{window}</div>',
            unsafe_allow_html=True,
        )


st.set_page_config(page_title="AI Elderly / Dementia Monitoring", page_icon=":eye:", layout="wide")
st.title("AI Elderly / Dementia Monitoring System")
st.caption("Proof-of-concept only. This tool is not medical advice.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Source")
    mode = st.radio("Mode", options=["Recorded video", "Live stream"], index=0)

    video_path = ""
    live_source = ""
    live_duration = None

    if mode == "Recorded video":
        video_path = st.text_input("Video path", value="data/video.mp4")
    else:
        live_source = st.text_input(
            "Live source",
            value="0",
            help="Webcam index (e.g. 0) or RTSP/HTTP URL",
        )
        live_duration = st.number_input(
            "Stop after (seconds, 0 = run until manually stopped)",
            min_value=0,
            value=120,
            step=30,
        )

    st.header("Outputs")
    outputs_dir = st.text_input("Outputs dir", value="outputs")
    events_path = st.text_input("Events JSON path", value=f"{outputs_dir}/events.json")

    st.header("Run")
    run_now = st.button("Run pipeline")
    load_now = st.button("Load existing outputs")

events = []

if run_now:
    args = SimpleNamespace(
        video=video_path,
        outputs_dir=outputs_dir,
        stride=3,
        max_width=960,
        yolo_model="yolov8n.pt",
        live=live_source if mode == "Live stream" else None,
        live_duration=(live_duration or None) if mode == "Live stream" else None,
        snapshot_interval=30.0,
        config=None,
    )
    with st.spinner("Running pipeline..."):
        run_pipeline(args)
    st.success("Pipeline completed. Outputs refreshed.")

if load_now or Path(events_path).exists():
    events = load_events(events_path)

summary_col, timeline_col = st.columns([1, 2])
with summary_col:
    st.subheader("Activity Summary")
    if events:
        activity_counts: Dict[str, int] = {}
        activity_duration: Dict[str, int] = {}
        for event in events:
            activity_counts[event.activity] = activity_counts.get(event.activity, 0) + 1
            activity_duration[event.activity] = activity_duration.get(event.activity, 0) + event.duration
        st.write("**Events per activity**")
        st.json(activity_counts)
        st.write("**Seconds per activity**")
        st.json(activity_duration)
    else:
        st.info("No events loaded yet.")

with timeline_col:
    st.subheader("Timeline")
    if events:
        render_timeline(events)
    else:
        st.info("Timeline appears here once events are loaded.")

alerts_path = Path(outputs_dir) / "alerts.txt"
st.subheader("Alerts")
if alerts_path.exists() or alerts_path.with_suffix(".json").exists():
    render_alerts(alerts_path)
else:
    st.info("No alerts file yet. Run the pipeline to generate alerts.")

interpretation_file = Path(outputs_dir) / "interpretation.json"
if interpretation_file.exists():
    st.subheader("Gemma Analysis")
    st.code(interpretation_file.read_text(encoding="utf-8"), language="json")

st.divider()
st.subheader("Q&A")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about patient activity...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if not events:
        answer = "No events are loaded. Run the pipeline first or load outputs/events.json."
    else:
        history: List[Dict[str, str]] = st.session_state.messages[:-1]
        answer = ask_activity_question(events=events, question=question, history=history)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

st.caption("Tip: Keep `GEMMA_BASE_URL` and `GEMMA_MODEL` set to your local Ollama endpoint.")
