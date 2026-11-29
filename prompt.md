# prompt.md

The original build request and every follow-up instruction or decision, in order.
`CLAUDE.md` summarizes the current rules; this file is the history.

## Original request (Nov 28, 2026)

> I'm building "cornerman", a personal boxing form coach. Long-term goal: real-time
> voice cues through my headphones while I shadowbox, from a phone camera. Right now
> we're building the offline Python version that works on my recorded training videos
> in data/raw/. I'm strong in Python. Keep the code simple and readable, no over-engineering.
>
> Core design rule: the fault-detection logic must process one frame at a time
> (a streaming interface), so the exact same code runs on a saved video now and on a
> live camera later. Offline "replay" should log when a cue WOULD fire instead of speaking it.
>
> Build this in milestones. Stop after each one, show me how to run it, and wait for me.
>
> **Milestone 1: Setup + landmark extraction**
> - Python venv + requirements.txt. Use the MediaPipe Tasks PoseLandmarker API
>   (not the legacy mp.solutions API), and a script or README step to download the model file.
> - src/extract.py: run pose estimation on each video in data/raw/, save per-frame
>   landmarks (timestamp in seconds, frame index, x/y/z/visibility per landmark) to
>   data/landmarks/<video>.parquet. Cache it: skip videos that are already extracted.
> - Handle phone video quirks: rotation metadata and variable fps. Use real timestamps,
>   not frame counts.
> - Write an optional annotated video with the skeleton overlay so I can visually confirm tracking.
>
> **Milestone 2: Exploration**
> - notebooks/explore.ipynb: plot over time (a) wrist height relative to chin, for each wrist,
>   and (b) nose height relative to shoulder midpoint. Normalize by shoulder width so
>   distance from the camera doesn't matter. I'll use these plots to choose thresholds.
>
> **Milestone 3: Rules + replay**
> - src/rules.py: a FaultDetector class with update(landmarks, timestamp) -> list of events.
>   Start with two faults:
>   * hands_down: a wrist below the chin line for longer than a configurable duration
>   * chin_up: nose rising above a configurable threshold relative to the shoulders
>   Smooth landmarks lightly. All thresholds go in config.yaml.
> - Cue rate limiting: at most one cue every N seconds (configurable), and only fire
>   after a fault persists, not on single frames.
> - src/replay.py: run a cached landmark file through the detector and write
>   results/<video>_cues.csv (timestamp, fault).
>
> **Milestone 4: Labels + evaluation**
> - I will hand-label faults in labels/<video>.csv with columns start_s, end_s, fault.
> - src/evaluate.py: compare fired cues against my labels. Precision and recall per
>   fault, with a tolerance window. Support a train/test split by video, so I tune
>   thresholds on some videos and report scores only on held-out ones.
> - Optional: src/label_tool.py, an OpenCV player where I press keys to mark fault
>   start/end and it writes the label CSV.
>
> **Milestone 5: Live webcam mode**
> - src/live.py: webcam -> PoseLandmarker -> same FaultDetector -> spoken cue
>   (pyttsx3 or the system TTS). Keep latency low.
>
> Also: README with setup and run steps, and .gitignore covering data/raw/,
> data/landmarks/, model files and annotated videos.
>
> Start by showing me the planned file structure and asking me anything you need to know
> (for example, my OS). Then do Milestone 1.
>
> Make sure data/raw/ is in .gitignore. Don't push videos of yourself to a public repo.
> Your label CSVs and results are fine to commit. Repo: https://github.com/BK5102/cornerman

## Follow-ups and decisions

### After Milestone 1
- User asked to **commit and push Milestone 1** → commit `0036870`.
- **Stance: orthodox** (right-handed). Left = lead, right = rear.
- **hands_down:** "pick which one makes most sense in boxing terms." Decision: ignore the
  punching hand (arm extended) and a short grace period after a punch; flag only a hand
  that is low while its arm is bent.
- **Live setup:** may use a tripod. Decision: film all future videos on that tripod setup
  so thresholds transfer to live mode.
- **More videos:** about 8 more 2–3 min rounds, with deliberate faults and clean stretches,
  aiming for 20–30 labeled faults of each type in the test set. **Recording on Dec 5, 2026.**
- Clarified: we *do* use MediaPipe (Tasks API); only the legacy `mp.solutions` API is
  unavailable (removed in MediaPipe 1.2.3).

### Milestone 2
- User: "please document all limitations and the reasons WHY we are doing each step.
  that should also be mentioned in the README files."
- **Deviation from the original spec:** heights are normalized by **torso length**, not
  shoulder width, because shoulder width collapses to ~19% of its median when side-on.
  `SCALE_BY = "shoulder"` in the notebook (and `scale_by` in config) keeps the original option.
- Finding: the wrist landmark sits at the bottom of the glove, so a good guard reads below
  the chin line, and the `hands_down` threshold is negative.
- User asked to **commit and push Milestone 2** → commit `7fe88f8`.

### Milestone 3
- User: "build it now using starting thresholds, it should just be a **rough skeleton** to
  fill in missing pieces once the tripod footage is in place."
- Built `config.yaml`, `src/rules.py`, `src/replay.py`, `tests/test_rules.py`. The structure
  is complete; **thresholds are placeholders** to re-tune on the Dec 5 footage (TODO list
  in README → Milestone 3).
- `results/*_cues.csv` gained a `message` column (the words live mode will speak) beyond
  the requested `timestamp, fault`.
- User: "make sure u have noted down that this is a rough skeleton for milestone 3. commit
  and push. update all docs, including claude.md, prompt.md and readme.md" → created
  `CLAUDE.md` and this file. Committed as `3ed2d6f`.

## Next
- **Dec 5:** record tripod footage → extract → re-tune `config.yaml` (Milestone 3 TODOs).
- Then Milestone 4 (labels + evaluation), only when the user says go.
