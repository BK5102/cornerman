# cornerman

Real-time voice feedback on boxing form from a phone camera. Pose estimation, rule-based
fault detection, and an evaluation on my own labeled training footage.

**Long-term goal:** spoken cues in my headphones ("hands up", "chin down") while I shadowbox
in front of a phone. **Right now:** an offline Python version that runs on recorded
training videos, so the rules can be tuned and measured before going live.

## Status

> **⏸️ Project paused until January 10, 2027** (as of December 18, 2026). Milestones 1–3 are
> as described below; no work is planned before then. The tripod footage planned for Dec 5
> hasn't been recorded yet, so every "Dec 5" step in this README waits for that recording
> and the thresholds are still placeholders.

| Milestone | State |
|---|---|
| 1. Setup + landmark extraction | ✅ done |
| 2. Exploration notebook | ✅ done |
| 3. Rules + replay | 🚧 **rough skeleton**: detector, replay and tests work; thresholds in `config.yaml` are placeholders until the Dec 5 tripod footage (see the Milestone 3 TODO list) |
| 4. Labels + evaluation | ⏳ waiting on the tripod recordings (not recorded yet) |
| 5. Live webcam mode | ⏳ not started |

## Core design rule: one frame at a time

The fault-detection logic takes **one frame's landmarks and a timestamp** and returns events.
It never looks at the whole video at once.

*Why:* a live camera only ever gives you the current frame. If the offline code used the
whole video (e.g. centered smoothing, or "look ahead 1 s"), it would score better offline
than it could ever do live. With a streaming interface, the exact same `FaultDetector`
runs on a saved video ("replay", which logs when a cue *would* fire) and on the webcam
(which speaks the cue), so offline scores predict live behavior.

## Pipeline and why each step exists

| Step | Script | Why it exists |
|---|---|---|
| 1. Extract landmarks | `src/extract.py` | Pose estimation is the slow part (minutes per video). Running it once and caching the results means every later experiment (plots, threshold changes, evaluation) runs in seconds. |
| 2. Explore | `notebooks/explore.ipynb` | Thresholds like "how low is a dropped hand?" depend on my body, camera angle and gloves. Plotting the real signals lets me pick thresholds from data instead of guessing. |
| 3. Rules + replay | `src/rules.py`, `src/replay.py` | Turns signals into cues, with persistence and rate limiting so it doesn't nag on single noisy frames. Replay shows what the coach *would* have said on a recorded video. |
| 4. Labels + evaluation | `src/evaluate.py`, `src/label_tool.py` | Without ground truth I can't tell whether the coach is right. Hand labels give precision (are the cues correct?) and recall (are faults caught?). Tuning on some videos and scoring on others keeps me from fooling myself. |
| 5. Live | `src/live.py` | The actual goal: the same detector on a webcam, speaking cues. |

## Layout

```
cornerman/
├── README.md                # this file: setup, how to run, why, limitations
├── requirements.txt
├── config.yaml              # fault thresholds, cue timing (placeholders until Dec 5)
├── scripts/
│   └── download_model.py    # fetches the PoseLandmarker .task model
├── src/
│   ├── pose.py              # PoseLandmarker wrapper + skeleton drawing (shared offline/live)
│   ├── extract.py           # videos -> per-frame landmark parquet files
│   ├── features.py          # one frame's landmarks -> wrist/chin/head measurements
│   ├── rules.py             # FaultDetector.update(landmarks, t) -> cues (rough skeleton)
│   ├── replay.py            # cached landmarks -> results/<video>_cues.csv
│   ├── evaluate.py          # cues vs labels, precision/recall          (milestone 4)
│   ├── label_tool.py        # OpenCV labeling player                    (milestone 4)
│   └── live.py              # webcam -> detector -> spoken cue          (milestone 5)
├── tests/
│   └── test_rules.py        # cue logic on synthetic signals (pytest)
├── notebooks/
│   └── explore.ipynb        # threshold exploration plots
├── labels/                  # <video>.csv: start_s, end_s, fault   (committed)
├── results/                 # <video>_cues.csv, eval reports         (committed)
├── models/                  # downloaded .task files                 (git-ignored)
└── data/
    ├── raw/                 # my training videos                     (git-ignored)
    ├── landmarks/           # <video>.parquet                        (git-ignored)
    └── annotated/           # skeleton overlay videos                (git-ignored)
```

**Privacy:** videos of me, the landmarks extracted from them, overlay videos and model
files are never committed (see `.gitignore`). Labels, results and the notebook's line
plots are fine to share.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_model.py                                       # -> models/pose_landmarker_full.task
python -m ipykernel install --user --name cornerman --display-name "Python (cornerman)"
```

*Why a venv:* MediaPipe and OpenCV versions matter (see below). A venv pins them for this
project without touching other Python projects.

*Why the kernel step:* Jupyter otherwise runs notebooks with the system Python, which doesn't
have this project's packages. Pick the **Python (cornerman)** kernel in the notebook.

*Why the model is downloaded separately:* the `.task` file is a 9 MB binary that Google
hosts and versions. Downloading it keeps it out of git. `--variant lite` is faster,
`--variant heavy` more accurate; pass a non-default one with `--model models/<file>.task`.

### Why the MediaPipe Tasks API (not `mp.solutions`)

MediaPipe has two Python APIs. The old one, `mp.solutions.pose`, was **removed** in the
version installed here (1.2.3); it no longer exists. The Tasks API (`PoseLandmarker`) is
the supported one and the same model family that runs on Android/iOS, which matters for
the phone version later. Removing `mp.solutions` also removed its drawing helper, so
`pose.py` draws the skeleton with plain OpenCV.

We run it in **VIDEO mode**: synchronous, one frame in and one result out, and it tracks the
person between frames (steadier than detecting from scratch on every frame). It needs
strictly increasing timestamps in ms, which we pass from the video, or from the clock when live.

## Milestone 1: extract landmarks

Put videos in `data/raw/`, then:

```powershell
python src/extract.py                 # every video; already-extracted ones are skipped
python src/extract.py --annotate      # also write data/annotated/<video>_annotated.mp4
python src/extract.py --video IMG_0579.MOV --force   # redo one video
```

*Why caching:* extraction takes about 4–6× the video's length on 4K footage. A video is
skipped if its parquet file exists. Files are written to a temporary name and renamed at
the end, so an interrupted run never leaves a half-written file that looks finished.

*Why the annotated video:* the only way to know the tracking is right is to look at it.
The overlay also shows a `t=` clock, which matches the notebook's x-axis and will be used
for labeling.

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
Frames with no detected person have NaN values. They're kept rather than dropped so
time gaps stay visible.

*Why one wide row per frame:* it's exactly what the streaming detector consumes (one row
= one `update()` call), and it's easy to plot with pandas.

### Phone video handling

My clips are iPhone 4K (2160×3840) portrait H.264 `.MOV` at ~30 fps.

- **Rotation:** iPhones store portrait video sideways plus a "rotate 90°" tag. OpenCV's
  FFmpeg backend applies the tag, so frames come out upright. Checked on the overlay videos.
- **Variable frame rate:** phones drop or stretch frames under load. Each frame's timestamp
  is its real presentation time (`CAP_PROP_POS_MSEC`), not `frame / fps`. I verified these
  match PyAV's timestamps exactly, including irregular 31.7 / 35 ms gaps.
- **Unreliable frame counts:** the container claims more frames than actually decode
  (686 vs 672 for IMG_0579). Nothing relies on the stored count.
- **4K:** frames are downscaled to 1280 px on the long side before pose estimation. The
  model works at 256 px internally and outputs normalized coordinates, so this saves time
  without losing accuracy.

## Milestone 2: explore signals

```powershell
jupyter notebook notebooks/explore.ipynb     # choose the "Python (cornerman)" kernel
```

Open `data/annotated/<video>_annotated.mp4` alongside it. The plots show, over time:

| Signal | Meaning (> 0 = above) | For fault |
|---|---|---|
| `left_wrist_h`, `right_wrist_h` | wrist height above the estimated chin line | `hands_down` |
| `left_elbow_deg`, `right_elbow_deg` | elbow angle, 180° = straight arm | skipping the punching hand |
| `nose_h` | nose height above the shoulder midpoint | `chin_up` |
| `head_pitch` | nose height above the ear line | alternative `chin_up` signal |

All heights are in **torso lengths**. I'm orthodox: **left = lead, right = rear**.

*Why `features.py` is separate:* the notebook and the `FaultDetector` call the same
per-frame function, so the numbers I tune on are exactly the numbers the rules see.

*Why torso length, not shoulder width, as the scale:* dividing by a body measurement makes
values independent of distance from the camera. Shoulder width was the first plan, but on
screen it collapses when I turn side-on (punching, bladed stance). In IMG_0579 it drops to
19% of its median, which would blow every ratio up. Torso length (shoulder midpoint to hip
midpoint) stays within about 5–8%. The notebook plots both. Set `SCALE_BY = "shoulder"`
to compare.

*Why the elbow angle:* the punching hand is *supposed* to leave the face, so `hands_down`
should only judge a hand whose arm is bent (not mid-punch). The elbow plot shows where
punches are and what angle separates "punching" from "guard".

*Why trailing smoothing:* the notebook smooths with a rolling median over the **past**
0.15 s only, because that's all the live detector will have.

## Milestone 3: rules and replay (rough skeleton)

```powershell
python src/replay.py                    # every cached video -> results/<video>_cues.csv
python src/replay.py --video IMG_0631
python -m pytest tests                  # check the cue logic
```

Each `results/<video>_cues.csv` has `timestamp, fault, message`: when a cue *would* have
been spoken, which fault, and the words live mode will say.

**Status:** the structure is complete and tested. The thresholds in `config.yaml` are
**starting guesses** from four low-angle videos and must be re-tuned on the Dec 5 tripod
footage (see TODO below).

### How `FaultDetector.update(landmarks, t)` decides

| Step | What | Why |
|---|---|---|
| 1. Smooth | trailing median of landmarks over `smoothing_s` (0.15 s) | MediaPipe jitters frame to frame. A median ignores single glitched frames, and it's trailing because live mode has no future frames. |
| 2. Features | `features.py` (same as the notebook) | Thresholds tuned in the notebook mean the same thing here. |
| 3. Condition | is the fault happening in *this* frame? | See the two faults below. Missing or low-visibility data counts as "not happening", so the coach stays quiet rather than guessing. |
| 4. Persistence | must hold for `min_duration_s` (0.8 s) | Single frames are noisy, and a hand passing through low during a combination isn't a fault. Only a held fault is worth interrupting you for. |
| 5. Rate limit | max one cue per `cooldown_s` (3 s), and repeat an ongoing fault every `repeat_s` (6 s) | Back-to-back voice cues are distracting and you can't act on them all. If a second fault happens during the cooldown, it waits and is spoken when the cooldown ends (if it's still happening). |

**`hands_down`**: a wrist below `wrist_below[side]` while that arm is **bent**. If the elbow
angle is above `punch_elbow_deg` (100°), the arm is punching, and the punching hand is
*supposed* to leave your face, so it isn't judged. It's also ignored for `punch_grace_s`
(0.4 s) after a punch while it returns. This catches the classic faults: the rear hand
sagging while you jab, or either hand staying low after a punch. Each hand has its own
threshold and its own cue ("Left hand up" / "Right hand up"). The lead (left, orthodox)
hand is often held a bit lower, so it gets a lower threshold.

**`chin_up`**: `nose_h` (nose above the shoulder midpoint) above `above` (0.40, about the
97th percentile of current footage). `signal: head_pitch` switches to nose-above-ears,
which measures head tilt instead of overall head height. The Dec 5 deliberate chin raises
will show which one works better.

### First replay results (Nov 28, starting thresholds)

Two cues across 2.7 minutes of footage, both in IMG_0631:
- **13.2 s "Chin down": false positive.** I was walking up to the camera, not boxing.
  The low camera angle makes the head read as high when I'm close.
- **24.7 s "Left hand up": borderline.** The lead hand is at chest height for a moment.

On these videos no condition holds longer than ~0.9 s, so the thresholds are conservative.
Whether that's right can only be measured with labels (Milestone 4).

### TODO once the tripod footage is in (Dec 5)
- [ ] Extract the new videos and re-run the notebook. Pick `wrist_below`, `punch_elbow_deg`
      and `chin_up.above` from the tripod footage only.
- [ ] Choose `nose_h` vs `head_pitch` for `chin_up` using the deliberate chin raises.
- [ ] Tune `min_duration_s`, `cooldown_s` and `repeat_s` by feel: replay a video and
      ask "would I have wanted to hear that, then?"
- [ ] Consider an "in position" gate: only coach when I'm at a normal distance and in
      stance (e.g. torso length close to its usual value). That would remove false
      positives like the 13.2 s one above.
- [ ] Consider holding the fault state through short tracking dropouts instead of
      resetting it (currently any missing frame resets the timer).

## Limitations (and what to do about them)

**Measurement**
- **The wrist is not the glove.** MediaPipe's wrist point is the wrist joint at the bottom
  of the glove, about a fist-height below its top. A good guard (gloves at cheek level)
  reads ~0.2–0.4 torso lengths *below* the chin line, so the `hands_down` threshold will be
  negative, not 0.
- **There is no chin landmark.** The chin is estimated by extending the nose→mouth line
  1.5× downward. A constant error doesn't matter (the threshold absorbs it), but gloves
  covering the mouth can make it jitter.
- **Everything is 2D.** Heights are vertical distances on screen. Leaning toward or away
  from the camera, or crouching, changes them even if my guard is fine. Elbow angles are
  foreshortened: a jab thrown straight at the camera looks bent.
- **Torso length** changes when I bend at the waist (slips, ducks) or my hips leave the frame.
- **Left/right can swap** for a few frames when I'm side-on.
- **Gloves lower wrist visibility** (average ~0.55). A strict visibility cutoff would throw
  away most hand data, so the notebook uses 0.3.

**Camera and footage**
- **Camera angle changes the numbers.** The current videos are shot from low, looking up,
  and from different spots: IMG_0579's typical wrist height is ~0 while the others are
  −0.3 to −0.4. Distance cancels out, but angle doesn't. **Record from one fixed tripod
  position, the same one I'll use live** (about chest height, level, 2–3 m away, whole body
  in frame), so thresholds transfer.
- **Too close or partly out of frame breaks tracking.** At the left edge of IMG_0579 the
  pose is lost for ~1 s. Close to the camera in IMG_0631 (10–20 s) the skeleton lands on
  the wrong body parts.
- **Portrait framing** leaves little side-to-side room; landscape on a tripod gives more.
- **4K is slow and gains nothing.** The model sees 256 px. Recording at **1080p 30 fps**
  makes extraction several times faster with the same results. 60 fps doubles the work
  for little benefit.
- **Codec:** current clips are H.264 (iPhone "Most Compatible"). HEVC ("High Efficiency")
  and HDR should decode too but haven't been tested. Check the first extraction's
  "pose found %" if settings change.
- **Rotation depends on the tag.** Video from another phone or an editing app that stores
  rotation differently could come out sideways. That shows up as a low "pose found %".

**Rules**
- **Thresholds are absolute numbers tuned to one camera setup.** Moving the tripod higher
  or lower shifts them. A future option is a short "calibration" at the start of a session
  (stand in guard for 3 s, use that as the baseline), but that's not built yet.
- **The coach doesn't know when I'm actually boxing.** Walking to the camera, resting
  between rounds or adjusting the phone can trigger cues (see the 13.2 s example above).
- **Elbow-angle punch detection is 2D,** so a jab straight at the camera can look bent and
  be judged as a low guard hand. Side-on camera angles show extension best.
- **Cues are ordered:** when two faults want to speak in the same frame, `hands_down`
  goes first.

**Data**
- **Four videos (~2.7 min total) as of Nov 28.** Enough to explore, not enough to
  evaluate. Scores on held-out videos need roughly 20–30 labeled instances of each fault
  in the test set to be stable. Plan: ~8 more 2–3 min rounds on the tripod (recording on
  Dec 5), including some deliberate hand drops and chin raises, plus clean stretches.
