"""Thin wrapper around the MediaPipe Tasks PoseLandmarker.

Shared by extract.py (saved videos) and live.py (webcam) so both see
landmarks the same way: one frame in, a (33, 4) array of x, y, z, visibility out.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_full.task"

LANDMARK_NAMES = [lm.name.lower() for lm in vision.PoseLandmark]  # 33 names, index order
FIELDS = ["x", "y", "z", "vis"]
CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


def landmark_columns():
    """Column names for the wide per-frame table: nose_x, nose_y, ..., right_foot_index_vis."""
    return [f"{name}_{f}" for name in LANDMARK_NAMES for f in FIELDS]


class PoseTracker:
    """Runs PoseLandmarker in VIDEO mode, one frame at a time.

    VIDEO mode is synchronous and uses temporal tracking between frames, which
    works for both saved files and a live camera (we just pass real timestamps).
    """

    def __init__(self, model_path=DEFAULT_MODEL, max_side=1280):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Run: python scripts/download_model.py")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.max_side = max_side
        self.last_ts_ms = -1

    def resize(self, frame_bgr):
        """Downscale big (e.g. 4K) frames. The model runs at 256px anyway, and
        landmarks are normalized to [0, 1], so this only saves time."""
        h, w = frame_bgr.shape[:2]
        scale = self.max_side / max(h, w)
        if scale >= 1:
            return frame_bgr
        return cv2.resize(frame_bgr, (round(w * scale), round(h * scale)),
                          interpolation=cv2.INTER_AREA)

    def process(self, frame_bgr, timestamp_s):
        """Returns a (33, 4) float array [x, y, z, visibility], or None if no person found.

        x, y are normalized to the frame's width and height (so they are NOT
        the same scale when the frame isn't square -- multiply by width/height
        to get pixels before measuring distances).
        """
        # MediaPipe needs strictly increasing integer milliseconds.
        ts_ms = max(int(round(timestamp_s * 1000)), self.last_ts_ms + 1)
        self.last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, ts_ms)
        if not result.pose_landmarks:
            return None
        return np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in result.pose_landmarks[0]], dtype=np.float32)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_skeleton(frame_bgr, landmarks, min_vis=0.5):
    """Draw the pose on the frame in place. Low-visibility points are skipped."""
    if landmarks is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _, _ in landmarks]
    vis = landmarks[:, 3]
    thickness = max(2, w // 300)
    for a, b in CONNECTIONS:
        if vis[a] >= min_vis and vis[b] >= min_vis:
            cv2.line(frame_bgr, pts[a], pts[b], (0, 255, 0), thickness)
    for p, v in zip(pts, vis):
        if v >= min_vis:
            cv2.circle(frame_bgr, p, thickness + 2, (0, 0, 255), -1)
    return frame_bgr
