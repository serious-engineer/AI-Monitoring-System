from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from types import SimpleNamespace

import streamlit as st

from src.chat_interface import ask_activity_question, load_events
from src.main import run_pipeline


st.set_page_config(page_title="AI Dementia Monitoring", page_icon=":speech_balloon:", layout="wide")
st.title("AI Dementia Monitoring System")
st.caption("Proof-of-concept only. This tool is not medical advice.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Data")
    video_path = st.text_input("Video path", value="data/video.mp4")
    outputs_dir = st.text_input("Outputs dir", value="outputs")
    events_path = st.text_input("Events JSON path", value=f"{outputs_dir}/events.json")
    run_now = st.button("Run pipeline on video")
    load_now = st.button("Load existing events")

events = []

if run_now:
    args = SimpleNamespace(
        video=video_path,
        outputs_dir=outputs_dir,
        stride=3,
        max_width=960,
        yolo_model="yolov8n.pt",
    )
    run_pipeline(args)
    st.success("Pipeline completed. Outputs refreshed.")

if load_now or Path(events_path).exists():
    events = load_events(events_path)

left_col, right_col = st.columns([1, 2])
with left_col:
    st.subheader("Activity Summary")
    if events:
        activity_counts: Dict[str, int] = {}
        for event in events:
            activity_counts[event.activity] = activity_counts.get(event.activity, 0) + 1
        st.json(activity_counts)

        interpretation_file = Path(outputs_dir) / "interpretation.json"
        if interpretation_file.exists():
            st.subheader("Last Gemma Analysis")
            st.code(interpretation_file.read_text(encoding="utf-8"), language="json")
    else:
        st.info("No events loaded yet.")

with right_col:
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

st.divider()
st.caption("Tip: Keep `GEMMA_BASE_URL` and `GEMMA_MODEL` set to your local model endpoint.")

