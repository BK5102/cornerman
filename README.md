# cornerman

Real-time voice feedback on boxing form from a phone camera. Pose estimation, rule-based
fault detection, and an evaluation on my own labeled training footage.

The fault-detection logic works on one frame at a time, so the same code runs on a
saved video ("replay", which logs when a cue would fire) and on a live camera (which
speaks the cue).

## Layout

```
cornerman/
├── requirements.txt
├── config.yaml              # fault thresholds, cue timing            (milestone 3)
├── scripts/
│   └── download_model.py    # fetches the PoseLandmarker .task model
├── src/
│   ├── pose.py              # PoseLandmarker wrapper + skeleton drawing (shared offline/live)
│   ├── extract.py           # videos -> per-frame landmark parquet files
│   ├── rules.py             # FaultDetector.update(landmarks, t) -> events (milestone 3)
│   ├── replay.py            # cached landmarks -> results/<video>_cues.csv (milestone 3)
│   ├── evaluate.py          # cues vs labels, precision/recall          (milestone 4)
│   ├── label_tool.py        # OpenCV labeling player                    (milestone 4)
│   └── live.py              # webcam -> detector -> spoken cue          (milestone 5)
├── notebooks/
│   └── explore.ipynb        # threshold exploration plots               (milestone 2)
├── labels/                  # <video>.csv: start_s, end_s, fault   (committed)
├── results/                 # <video>_cues.csv, eval reports         (committed)
├── models/                  # downloaded .task files                 (git-ignored)
└── data/
    ├── raw/                 # my training videos                     (git-ignored)
    ├── landmarks/           # <video>.parquet                        (git-ignored)
    └── annotated/           # skeleton overlay videos                (git-ignored)
```

Videos, landmarks, annotated videos and model files are never committed (see `.gitignore`).

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_model.py            # pose_landmarker_full.task -> models/
```

Use `--variant lite` (faster) or `--variant heavy` (more accurate) to download another model,
then pass it with `--model models/pose_landmarker_heavy.task`.

## 1. Extract landmarks

Put videos in `data/raw/`, then:

```powershell
python src/extract.py                 # every video; already-extracted ones are skipped
python src/extract.py --annotate      # also write data/annotated/<video>_annotated.mp4
python src/extract.py --video IMG_0579.MOV --force   # redo one video
```

Each `data/landmarks/<video>.parquet` has one row per decoded frame:

| column | meaning |
|---|---|
| `frame` | decoded frame index |
| `t_s` | presentation timestamp in seconds (real time, correct for variable frame rate) |
| `width`, `height` | frame size after rotation |
| `<landmark>_x`, `_y` | position normalized to frame width / height (0–1) |
| `<landmark>_z` | depth relative to the hips, roughly the same scale as `x` |
| `<landmark>_vis` | MediaPipe visibility score (0–1) |

The 33 landmark names are MediaPipe's (`nose`, `left_wrist`, `right_shoulder`, ...).
Frames with no detected person have NaN landmark values.

Because `x` is normalized by width and `y` by height, convert to pixels
(`x * width`, `y * height`) before measuring distances or angles on non-square video.

Phone video handling:
- **Rotation**: iPhone portrait clips are stored landscape with a rotation tag; OpenCV applies it.
- **Variable fps**: timestamps are each frame's real presentation time, not `frame / fps`.
- **4K**: frames are downscaled to 1280 px on the long side before pose estimation
  (the model runs at 256 px internally, so accuracy is unaffected).
- The annotated video plays at the average fps; the burned-in `t=` clock shows real time.
