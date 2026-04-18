# AI Elderly / Dementia Monitoring System (Smart Activity + Q&A)

## Runbook

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Add demo video (batch mode)

Place a local video at `data/video.mp4` with segments for:

- watching TV
- drinking water
- pacing
- inactivity
- (optional) a fall

### 3) Run batch pipeline

```bash
python -m src.main --video data/video.mp4
```

Outputs:

- `outputs/events.json` — per-activity timeline
- `outputs/summary.json` — aggregated session statistics
- `outputs/interpretation.json` — Gemma risk analysis
- `outputs/alerts.txt` — human-readable alerts
- `outputs/alerts.json` — structured alerts with severity/category

### 4) Run live monitoring

Point the system at a webcam or IP camera and let it write snapshots every
~30 seconds (configurable) plus immediately on detected falls:

```bash
# Webcam (device 0)
python -m src.main --live 0

# RTSP stream
python -m src.main --live rtsp://user:pass@192.168.1.50/stream1 --live-duration 3600
```

Press Ctrl+C to stop. Outputs land in the same `outputs/` directory and the
Streamlit app can load them as usual.

### 5) Run chat UI

```bash
streamlit run app.py
```

Open the app, pick *Recorded video* or *Live stream* in the sidebar, load or
run the pipeline, and ask questions.

### 6) Override thresholds with a config file (optional)

```bash
python -m src.main --video data/video.mp4 --config my_config.json
```

Example `my_config.json`:

```json
{
  "stride": 2,
  "max_width": 1280,
  "inactivity_threshold_sec": 180,
  "drink_face_ratio": 0.6,
  "smoothing_window": 9
}
```

See [src/config.py](src/config.py) for all available fields.

## What the system detects

| Activity          | Trigger                                                                 |
|-------------------|-------------------------------------------------------------------------|
| `fall`            | Rapid vertical drop + horizontal torso / lying pose                     |
| `inactivity`      | Sustained stillness while seated or lying                                |
| `pacing`          | Repeated horizontal direction changes over a rolling window              |
| `watching_tv`     | Seated near TV/laptop (normalized to person height)                      |
| `drinking_water`  | Bottle / cup near face, corroborated by wrist position                   |
| `walking`, `standing`, `sitting` | Posture + movement defaults                              |
| `unknown`         | No person detected                                                       |

## Alert severities

| Severity   | Example                                               |
|------------|-------------------------------------------------------|
| CRITICAL   | Fall, very long inactivity, high-risk Gemma rating     |
| WARNING    | Extended inactivity, repeated pacing, moderate risk    |
| INFO       | Hydration reminder, clean session summary              |

## Notes

- This is a proof of concept and not medical advice.
- For low-resource devices, increase `stride` and reduce `max_width`.
- All distance thresholds in the recognizer are normalized to the detected
  person's bounding-box height, so the same config works across cameras and
  resolutions.
- A brief per-frame label is smoothed via a majority-vote window
  (`smoothing_window`) to eliminate the flicker we used to see between
  `walking` and `pacing`.

## Demo scenes checklist

Use one clip (or a stitched clip) that includes:

1. Person sits near TV for at least 20 seconds (`watching_tv`).
2. Person picks up bottle/cup and brings it to their face (`drinking_water`).
3. Person walks back-and-forth in the room (`pacing`).
4. Person remains mostly still while seated for >120 seconds (`inactivity`).
5. (Optional) Controlled fall onto a mat / couch (`fall`).

Expected demo outputs:

- `outputs/events.json` — the above activities present, without second-level flicker.
- `outputs/alerts.json` — at least one WARNING or CRITICAL alert.
- Streamlit Q&A answers questions like *"was there a fall?"*, *"how long was the longest inactivity?"*, *"did they drink water?"*
