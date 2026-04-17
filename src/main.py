from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import List

from src.activity_recognizer import ActivityRecognizer
from src.event_builder import ActivityTick, Event, build_events, save_events
from src.gemma_client import analyze_events
from src.object_detector import ObjectDetector
from src.pose_detector import PoseDetector
from src.video_processor import get_frames, load_video, resize_for_inference
from src.alert_system import generate_alerts, save_alerts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Dementia Monitoring System")
    parser.add_argument("--video", default="data/video.mp4", help="Input video path")
    parser.add_argument("--stride", type=int, default=3, help="Process every Nth frame")
    parser.add_argument("--max-width", type=int, default=960, help="Resize frame width before inference")
    parser.add_argument("--yolo-model", default="yolov8n.pt", help="YOLO model name/path")
    parser.add_argument("--outputs-dir", default="outputs", help="Directory to save artifacts")
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> tuple[List[Event], dict, List[str]]:
    cap = load_video(args.video)
    object_detector = ObjectDetector(model_name=args.yolo_model)
    pose_detector = PoseDetector()
    recognizer = ActivityRecognizer()

    ticks: List[ActivityTick] = []
    frame_count = 0
    try:
        for packet in get_frames(cap, stride=args.stride):
            frame_count += 1
            frame = resize_for_inference(packet.frame, max_width=args.max_width)
            objects = object_detector.detect_objects(frame)
            pose_state = pose_detector.detect_pose_state(frame)
            activity = recognizer.recognize_activity(
                objects=objects,
                pose=pose_state,
                timestamp_sec=packet.timestamp_sec,
            )
            ticks.append(ActivityTick(timestamp_sec=packet.timestamp_sec, activity=activity))
    finally:
        cap.release()
        pose_detector.close()

    events = build_events(ticks)
    output_dir = Path(args.outputs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_events(events, str(output_dir / "events.json"))

    gemma_output = analyze_events(events)
    (output_dir / "interpretation.json").write_text(
        json.dumps(gemma_output, indent=2),
        encoding="utf-8",
    )

    alerts = generate_alerts(gemma_output, events)
    save_alerts(alerts, str(output_dir / "alerts.txt"))

    counts = Counter(event.activity for event in events)
    logging.info("Processed %s sampled frames.", frame_count)
    logging.info("Activity events: %s", dict(counts))
    logging.info("Saved outputs to %s", output_dir)
    return events, gemma_output, alerts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()

