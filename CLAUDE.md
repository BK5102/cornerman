# CLAUDE.md

Guidance for Claude (or anyone) working in this repo. The original request and all
follow-up decisions are in `prompt.md`; user-facing docs are in `README.md`.

## Project

cornerman: a personal boxing form coach. Long-term: real-time voice cues in headphones
while shadowboxing, from a phone camera. Now: an offline Python pipeline on recorded
training videos in `data/raw/`.

## Status

| Milestone | State | Commit |
|---|---|---|
| 1. Setup + landmark extraction | done | `0036870` |
| 2. Exploration notebook | done | `7fe88f8` |
| 3. Rules + replay | **rough skeleton**: structure and tests done, thresholds are placeholders | see `git log` |
| 4. Labels + evaluation | not started; waiting on the Dec 5, 2026 tripod recordings | |
| 5. Live webcam mode | not started | |

**Milestone 3 is deliberately a rough skeleton.** `config.yaml` values are starting
guesses from four low-angle videos. They get re-tuned on the Dec 5 tripod footage; the
TODO list is in README → "Milestone 3". Don't treat the current thresholds or the current
`results/*_cues.csv` as meaningful.

## Working rules (from the user)

- **Build in milestones. Stop after each one, show how to run it, and wait.** Never start
  the next milestone unprompted.
- **Commit and push only when the user asks.**
- **Never commit videos of the user** (`data/raw/`), extracted landmarks, annotated videos
  or model files. All are in `.gitignore`; check `git status` before committing. Label
  CSVs, `results/` and the notebook's line plots are fine to commit.
- **Document the WHY and the limitations** of every step in `README.md`, not just how to run it.
- **Keep code simple and readable**; no over-engineering. The user is strong in Python.
- **Keep the docs current:** update `README.md`, `CLAUDE.md` and `prompt.md` when things change.

## Core design rule

Fault detection processes **one frame at a time**: `FaultDetector.update(landmarks, t)`.
The same code runs on saved videos (`replay.py` logs cues) and the live camera (`live.py`
will speak them). Never use future frames: smoothing is trailing, not centered.

## Code map

- `src/pose.py`: PoseLandmarker wrapper (MediaPipe **Tasks API**, VIDEO mode), landmark
  column names, skeleton drawing. Shared by extract and the future live mode.
- `src/extract.py`: `data/raw/*` → `data/landmarks/<video>.parquet` (wide: one row per
  frame, `frame, t_s, width, height, <landmark>_{x,y,z,vis}`). Cached; atomic writes.
- `src/features.py`: one frame → measurements. Used by **both** the notebook and the
  detector, so tuning and detection see identical numbers. Pure numpy, no MediaPipe import.
- `src/rules.py`: `LandmarkSmoother` → `compute_features` → conditions → `Persistence`
  → global cooldown. `update_features(f, t)` exists so tests can feed synthetic features.
- `src/replay.py`: parquet → detector → `results/<video>_cues.csv` (`timestamp, fault, message`).
- `tests/test_rules.py`: cue logic on synthetic signals.
- `notebooks/explore.ipynb`: built by a generator script during development; edit the
  notebook directly now.

## Key facts and decisions (don't re-derive)

- User is **orthodox**: MediaPipe `left_*` = lead hand, `right_*` = rear hand.
- **`hands_down` ignores the punching hand** (elbow angle ≥ `punch_elbow_deg`) plus a short
  grace period after the punch. Chosen by boxing convention: the non-punching hand
  must stay up.
- **Scale = torso length**, not shoulder width. Shoulder width collapses to ~19% of its
  median when side-on.
- **The wrist landmark sits at the bottom of the glove**, so a good guard reads about
  −0.2 to −0.4 torso lengths below the estimated chin. `hands_down` thresholds are negative.
- **The chin is estimated**: mouth midpoint + 1.5 × (mouth − nose tip).
- MediaPipe 1.2.3 has **no `mp.solutions`**; only the Tasks API exists.
- Footage: iPhone 4K portrait H.264 `.MOV` with a 90° rotation tag. OpenCV 5.x auto-rotates.
  `CAP_PROP_POS_MSEC` gives true presentation timestamps (verified against PyAV).
  Container frame counts are wrong; never rely on them.
- Current four videos are shot from a low angle. Future videos: tripod at chest height,
  level, 2–3 m, whole body in frame, 1080p 30 fps.
- Evaluation needs about 20–30 labeled instances of each fault in the held-out set.

## Environment

Windows 11, Python 3.12 venv at `.venv`. Jupyter kernel `cornerman`
("Python (cornerman)"). The Bash tool works with `.venv/Scripts/python`.

```powershell
.venv\Scripts\activate
python scripts/download_model.py
python src/extract.py --annotate
python src/replay.py
python -m pytest tests
```
