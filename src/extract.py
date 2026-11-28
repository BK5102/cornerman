"""Extract per-frame pose landmarks from every video in data/raw/.

    python src/extract.py                      # all videos, skip ones already done
    python src/extract.py --annotate           # also write skeleton-overlay videos
    python src/extract.py --video IMG_0579.MOV --force

Output: data/landmarks/<video>.parquet, one row per decoded frame:
    frame, t_s, width, height, nose_x, nose_y, nose_z, nose_vis, ... (33 landmarks)
Frames where no person was found have NaN landmark values.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pose import ROOT, DEFAULT_MODEL, PoseTracker, draw_skeleton, landmark_columns

RAW_DIR = ROOT / "data" / "raw"
LANDMARKS_DIR = ROOT / "data" / "landmarks"
ANNOTATED_DIR = ROOT / "data" / "annotated"
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}


def read_frames(path):
    """Yield (frame_index, timestamp_s, frame_bgr) for each decoded frame.

    Phone quirks:
    - Rotation: iPhone portrait clips are stored landscape with a rotation tag.
      OpenCV's FFmpeg backend applies it when ORIENTATION_AUTO is on.
    - Variable frame rate: timestamps come from each frame's presentation time
      (CAP_PROP_POS_MSEC), not frame_index / fps.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open {path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame
            i += 1
    finally:
        cap.release()


def nominal_fps(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def extract_video(path, model_path, annotate):
    out_path = LANDMARKS_DIR / f"{path.stem}.parquet"
    columns = landmark_columns()
    rows = []
    writer = None
    ann_tmp = ANNOTATED_DIR / f"{path.stem}_annotated.partial.mp4"
    ann_path = ANNOTATED_DIR / f"{path.stem}_annotated.mp4"
    started = time.time()

    with PoseTracker(model_path) as tracker:
        for i, t_s, frame in read_frames(path):
            small = tracker.resize(frame)
            lms = tracker.process(small, t_s)

            values = lms.flatten() if lms is not None else np.full(len(columns), np.nan)
            rows.append([i, t_s, frame.shape[1], frame.shape[0], *values])

            if annotate:
                if writer is None:
                    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
                    h, w = small.shape[:2]
                    # mp4 can't store per-frame timing via OpenCV, so the overlay
                    # plays at the average fps. The burned-in clock shows real time.
                    writer = cv2.VideoWriter(str(ann_tmp), cv2.VideoWriter_fourcc(*"mp4v"),
                                             nominal_fps(path), (w, h))
                draw_skeleton(small, lms)
                cv2.putText(small, f"t={t_s:6.2f}s  f={i}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                writer.write(small)

            if i % 100 == 0:
                print(f"  {path.name}: frame {i}, t={t_s:.1f}s", end="\r", flush=True)

    if writer is not None:
        writer.release()
        ann_tmp.replace(ann_path)

    df = pd.DataFrame(rows, columns=["frame", "t_s", "width", "height", *columns])
    df["frame"] = df["frame"].astype("int32")
    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".partial.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)  # only a complete file counts as "cached"

    dt = np.diff(df["t_s"].to_numpy())
    detected = df["nose_x"].notna().mean()
    print(f"  {path.name}: {len(df)} frames, {df['t_s'].iloc[-1]:.1f}s, "
          f"frame gaps {dt.min()*1000:.1f}-{dt.max()*1000:.1f} ms, "
          f"pose found in {detected:.0%} of frames, "
          f"took {time.time() - started:.0f}s -> {out_path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", help="process only this file name from data/raw/")
    parser.add_argument("--annotate", action="store_true",
                        help="also write data/annotated/<video>_annotated.mp4")
    parser.add_argument("--force", action="store_true", help="re-extract even if cached")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    videos = sorted(p for p in RAW_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if args.video:
        videos = [p for p in videos if p.name == args.video]
        if not videos:
            raise SystemExit(f"{args.video} not found in {RAW_DIR}")
    if not videos:
        raise SystemExit(f"No videos in {RAW_DIR}")

    for path in videos:
        have_landmarks = (LANDMARKS_DIR / f"{path.stem}.parquet").exists()
        have_annotated = (ANNOTATED_DIR / f"{path.stem}_annotated.mp4").exists()
        if not args.force and have_landmarks and (have_annotated or not args.annotate):
            print(f"skip {path.name} (cached)")
            continue
        print(f"extract {path.name}")
        extract_video(path, args.model, args.annotate)


if __name__ == "__main__":
    main()
