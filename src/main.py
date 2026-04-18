from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from src.activity_recognizer import ActivityRecognizer
from src.alert_system import Alert, generate_alerts, save_alerts
from src.config import MonitorConfig
from src.event_builder import ActivityTick, Event, build_events, save_events
from src.gemma_client import analyze_events, build_summary
from src.object_detector import ObjectDetector
from src.pose_detector import PoseDetector
from src.video_processor import (
    FramePacket,
    format_hhmmss,
    get_frames,
    load_stream,
    load_video,
    resize_for_inference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Dementia / Elderly Monitoring System")
    parser.add_argument("--video", default="data/video.mp4", help="Input video path (ignored if --live is set)")
    parser.add_argument("--live", default=None, help="Live source: webcam index (e.g. '0') or RTSP/HTTP URL")
    parser.add_argument("--live-duration", type=float, default=None, help="Stop live monitoring after N seconds")
    parser.add_argument("--snapshot-interval", type=float, default=None, help="Seconds between live snapshot writes")
    parser.add_argument("--stride", type=int, default=None, help="Process every Nth frame")
    parser.add_argument("--max-width", type=int, default=None, help="Resize frame width before inference")
    parser.add_argument("--yolo-model", default=None, help="YOLO model name/path")
    parser.add_argument("--outputs-dir", default="outputs", help="Directory to save artifacts")
    parser.add_argument("--config", default=None, help="Path to JSON config overriding defaults")
    return parser.parse_args()


def _apply_cli_overrides(cfg: MonitorConfig, args: argparse.Namespace) -> MonitorConfig:
    if args.stride is not None:
        cfg.stride = args.stride
    if args.max_width is not None:
        cfg.max_width = args.max_width
    if args.yolo_model is not None:
        cfg.yolo_model = args.yolo_model
    if args.live is not None:
        cfg.live_source = args.live
    if args.snapshot_interval is not None:
        cfg.live_snapshot_interval_sec = args.snapshot_interval
    return cfg


def _save_session(
    events: List[Event],
    cfg: MonitorConfig,
    output_dir: Path,
) -> tuple[dict, List[Alert]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_events(events, str(output_dir / "events.json"))

    summary = build_summary(events)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    gemma_output = analyze_events(events)
    (output_dir / "interpretation.json").write_text(
        json.dumps(gemma_output, indent=2),
        encoding="utf-8",
    )

    alerts = generate_alerts(gemma_output, events, config=cfg)
    save_alerts(alerts, str(output_dir / "alerts.txt"))
    return gemma_output, alerts


def _run_batch(cfg: MonitorConfig, args: argparse.Namespace) -> tuple[List[Event], dict, List[Alert]]:
    cap = load_video(args.video)
    object_detector = ObjectDetector(model_name=cfg.yolo_model, conf_threshold=cfg.yolo_conf_threshold)
    pose_detector = PoseDetector()
    recognizer = ActivityRecognizer(config=cfg)

    ticks: List[ActivityTick] = []
    frame_count = 0
    try:
        for packet in get_frames(cap, stride=cfg.stride):
            frame_count += 1
            frame = resize_for_inference(packet.frame, max_width=cfg.max_width)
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
    gemma_output, alerts = _save_session(events, cfg, output_dir)

    counts = Counter(event.activity for event in events)
    logging.info("Processed %s sampled frames.", frame_count)
    logging.info("Activity events: %s", dict(counts))
    logging.info("Saved outputs to %s", output_dir)
    return events, gemma_output, alerts


def _run_live(cfg: MonitorConfig, args: argparse.Namespace) -> tuple[List[Event], dict, List[Alert]]:
    assert cfg.live_source is not None
    cap = load_stream(cfg.live_source)
    object_detector = ObjectDetector(model_name=cfg.yolo_model, conf_threshold=cfg.yolo_conf_threshold)
    pose_detector = PoseDetector()
    recognizer = ActivityRecognizer(config=cfg)

    ticks: List[ActivityTick] = []
    output_dir = Path(args.outputs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_snapshot = time.monotonic()
    stop_requested = {"value": False}

    def _handle_signal(signum, _frame) -> None:  # type: ignore[no-untyped-def]
        logging.info("Received signal %s; stopping live monitoring...", signum)
        stop_requested["value"] = True

    try:
        signal.signal(signal.SIGINT, _handle_signal)
    except (ValueError, OSError):
        # Signal handling may not be available (e.g. non-main thread).
        pass

    start_wall = time.monotonic()
    logging.info("Live monitoring started (source=%s). Ctrl+C to stop.", cfg.live_source)
    last_activity_logged = None
    try:
        for packet in get_frames(cap, stride=cfg.stride, live=True):
            if stop_requested["value"]:
                break
            if args.live_duration is not None and (time.monotonic() - start_wall) >= args.live_duration:
                break

            frame = resize_for_inference(packet.frame, max_width=cfg.max_width)
            objects = object_detector.detect_objects(frame)
            pose_state = pose_detector.detect_pose_state(frame)
            activity = recognizer.recognize_activity(
                objects=objects,
                pose=pose_state,
                timestamp_sec=packet.timestamp_sec,
            )
            ticks.append(ActivityTick(timestamp_sec=packet.timestamp_sec, activity=activity))

            if activity != last_activity_logged:
                logging.info("[%s] activity=%s", format_hhmmss(packet.timestamp_sec), activity)
                last_activity_logged = activity

            if activity == "fall":
                logging.warning("FALL DETECTED at %s — writing snapshot.", format_hhmmss(packet.timestamp_sec))
                _save_session(build_events(ticks), cfg, output_dir)
                last_snapshot = time.monotonic()
                continue

            if (time.monotonic() - last_snapshot) >= cfg.live_snapshot_interval_sec:
                _save_session(build_events(ticks), cfg, output_dir)
                last_snapshot = time.monotonic()
    finally:
        cap.release()
        pose_detector.close()

    events = build_events(ticks)
    gemma_output, alerts = _save_session(events, cfg, output_dir)
    logging.info("Live session stopped. Outputs in %s", output_dir)
    return events, gemma_output, alerts


def run_pipeline(args: argparse.Namespace) -> tuple[List[Event], dict, List[Alert]]:
    cfg = MonitorConfig.load(getattr(args, "config", None))
    cfg = _apply_cli_overrides(cfg, args)
    if cfg.live_source:
        return _run_live(cfg, args)
    return _run_batch(cfg, args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
