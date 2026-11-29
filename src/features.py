"""Per-frame body measurements used both for exploration and for fault rules.

Everything here works on ONE frame: a (33, 4) array of [x, y, z, visibility]
from PoseLandmarker plus the frame's width and height. The notebook calls the
same function row by row, so the plots show exactly the numbers the
FaultDetector will see -- no second implementation that could drift apart.

Sign conventions (image y grows downward, so we flip it):
    *_wrist_h  > 0  wrist is ABOVE the estimated chin line (good guard)
    nose_h     > 0  nose is above the shoulder midpoint (bigger = head higher)
    head_pitch > 0  nose is above the ear line (bigger = chin tilted up)
All heights are divided by a body-size scale so camera distance cancels out.
"""
import numpy as np

# MediaPipe Pose landmark indices (fixed by the model; see pose.LANDMARK_NAMES).
NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
MOUTH_LEFT, MOUTH_RIGHT = 9, 10
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24

# MediaPipe has no chin point. Estimate it by continuing the nose-tip -> mouth
# line downward. On a typical face the mouth->chin distance is about 1.5x the
# nose-tip->mouth distance. Rough, but any constant offset is absorbed by the
# threshold you pick from the plots.
CHIN_FACTOR = 1.5

FEATURE_NAMES = [
    "shoulder_w", "torso_len", "scale",
    "left_wrist_h", "right_wrist_h", "nose_h", "head_pitch",
    "left_elbow_deg", "right_elbow_deg",
    "left_wrist_vis", "right_wrist_vis", "nose_vis",
]


def _angle_deg(a, b, c):
    """Angle at b (degrees) between segments b->a and b->c. 180 = straight arm."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def compute_features(landmarks, width, height, scale_by="torso"):
    """Measurements for one frame. Returns a dict of FEATURE_NAMES (NaN if no pose).

    scale_by: "torso"    -> shoulder-midpoint to hip-midpoint length (default)
              "shoulder" -> shoulder-to-shoulder width
    Torso length is the default because shoulder width collapses when you turn
    side-on (the shoulders overlap on screen), which blows up every ratio.
    """
    if landmarks is None or np.isnan(landmarks[NOSE, 0]):
        return {name: np.nan for name in FEATURE_NAMES}

    # Normalized coords use different units for x (width) and y (height);
    # convert to pixels so distances and angles are real.
    p = landmarks[:, :2] * np.array([width, height])
    vis = landmarks[:, 3]

    shoulder_mid = (p[LEFT_SHOULDER] + p[RIGHT_SHOULDER]) / 2
    hip_mid = (p[LEFT_HIP] + p[RIGHT_HIP]) / 2
    shoulder_w = float(np.linalg.norm(p[LEFT_SHOULDER] - p[RIGHT_SHOULDER]))
    torso_len = float(np.linalg.norm(shoulder_mid - hip_mid))
    scale = torso_len if scale_by == "torso" else shoulder_w

    mouth = (p[MOUTH_LEFT] + p[MOUTH_RIGHT]) / 2
    chin_y = mouth[1] + CHIN_FACTOR * (mouth[1] - p[NOSE][1])
    ear_y = (p[LEFT_EAR][1] + p[RIGHT_EAR][1]) / 2

    return {
        "shoulder_w": shoulder_w,
        "torso_len": torso_len,
        "scale": scale,
        "left_wrist_h": (chin_y - p[LEFT_WRIST][1]) / scale,
        "right_wrist_h": (chin_y - p[RIGHT_WRIST][1]) / scale,
        "nose_h": (shoulder_mid[1] - p[NOSE][1]) / scale,
        "head_pitch": (ear_y - p[NOSE][1]) / scale,
        "left_elbow_deg": _angle_deg(p[LEFT_SHOULDER], p[LEFT_ELBOW], p[LEFT_WRIST]),
        "right_elbow_deg": _angle_deg(p[RIGHT_SHOULDER], p[RIGHT_ELBOW], p[RIGHT_WRIST]),
        "left_wrist_vis": float(vis[LEFT_WRIST]),
        "right_wrist_vis": float(vis[RIGHT_WRIST]),
        "nose_vis": float(vis[NOSE]),
    }
