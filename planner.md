# AI Dementia Monitoring System (Smart Activity + Q&A)

## Runbook

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Add demo video

Place a local video at `data/video.mp4` with segments for:

- watching TV
- drinking water
- pacing
- inactivity

### 3) Run batch pipeline

```bash
python -m src.main --video data/video.mp4
```

Outputs:

- `outputs/events.json`
- `outputs/alerts.txt`
- `outputs/interpretation.json`

### 4) Run chat UI

```bash
streamlit run app.py
```

Open the app, load existing outputs, and ask questions about activity.

## Notes

- This is a proof of concept and not medical advice.
- For low-resource devices, increase `--stride` and reduce input resolution.

## Demo scenes checklist

Use one clip (or a stitched clip) that includes:

1. Person sits near TV for at least 20 seconds (`watching_tv`).
2. Person picks up bottle/cup and brings it near face/wrist area (`drinking_water`).
3. Person walks back-and-forth in the room (`pacing`).
4. Person remains mostly still for >60 seconds (`inactivity`).

Expected demo outputs:

- `outputs/events.json` contains the above activities.
- `outputs/alerts.txt` contains at least two alerts.
- Streamlit Q&A answers activity questions from event data.
