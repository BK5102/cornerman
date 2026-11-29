"""Replay cached landmarks through the FaultDetector and log the cues it would speak.

    python src/replay.py                      # every video in data/landmarks/
    python src/replay.py --video IMG_0579     # one video
    python src/replay.py --config my_config.yaml

Output: results/<video>_cues.csv with columns timestamp, fault, message.
Frames are fed one at a time, exactly as live mode will feed them.
"""
import argparse
from pathlib import Path

import pandas as pd

from pose import landmark_columns
from rules import DEFAULT_CONFIG, FaultDetector, load_config

ROOT = Path(__file__).resolve().parent.parent
LANDMARKS_DIR = ROOT / "data" / "landmarks"
RESULTS_DIR = ROOT / "results"


def replay(video, config):
    df = pd.read_parquet(LANDMARKS_DIR / f"{video}.parquet")
    lms = df[landmark_columns()].to_numpy().reshape(len(df), 33, 4)
    detector = FaultDetector(config, frame_size=(df["width"].iloc[0], df["height"].iloc[0]))

    cues = []
    for frame_lms, t in zip(lms, df["t_s"]):
        frame_lms = None if pd.isna(frame_lms[0, 0]) else frame_lms
        cues.extend(detector.update(frame_lms, t))

    out = pd.DataFrame([(round(c.t, 3), c.fault, c.message) for c in cues],
                       columns=["timestamp", "fault", "message"])
    RESULTS_DIR.mkdir(exist_ok=True)
    out.to_csv(RESULTS_DIR / f"{video}_cues.csv", index=False)
    return out, df["t_s"].iloc[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", help="video name without extension, e.g. IMG_0579")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    config = load_config(args.config)
    videos = [args.video] if args.video else sorted(p.stem for p in LANDMARKS_DIR.glob("*.parquet"))
    for video in videos:
        cues, duration = replay(video, config)
        counts = cues["fault"].value_counts().to_dict() if len(cues) else {}
        print(f"{video}: {len(cues)} cues in {duration:.0f}s {counts}")
        for row in cues.itertuples():
            print(f"   {row.timestamp:7.2f}s  {row.message}")


if __name__ == "__main__":
    main()
