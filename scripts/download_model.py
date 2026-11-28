"""Download a MediaPipe PoseLandmarker model into models/.

    python scripts/download_model.py            # full (default)
    python scripts/download_model.py --variant lite
"""
import argparse
import urllib.request
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["lite", "full", "heavy"], default="full")
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"pose_landmarker_{args.variant}.task"
    if out.exists():
        print(f"Already have {out}")
        return
    url = URL.format(v=args.variant)
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, out)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
