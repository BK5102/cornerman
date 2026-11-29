"""Streaming fault detection: one frame in, zero or more cues out.

STATUS: rough skeleton (Milestone 3). The logic is complete and tested; the
thresholds in config.yaml are placeholders until the Dec 5 tripod footage.

    detector = FaultDetector(load_config(), frame_size=(width, height))
    for landmarks, t in frames:                  # landmarks: (33, 4) array or None
        for cue in detector.update(landmarks, t):
            ...                                  # replay logs it, live speaks it

The detector only ever sees the current and past frames, so it behaves the same
on a saved video as on a live camera.

Pipeline per frame:
    1. smooth landmarks   (trailing median over the last `smoothing_s` seconds)
    2. compute features   (features.py: wrist heights, elbow angles, head height)
    3. check conditions   (is each fault happening in this frame?)
    4. persistence        (has it been happening for `min_duration_s`?)
    5. rate limiting      (global cooldown between cues, repeat for ongoing faults)
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from features import compute_features

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Cue:
    t: float        # seconds
    fault: str      # "hands_down" or "chin_up"
    message: str    # what live mode will say, e.g. "Right hand up"


class LandmarkSmoother:
    """Trailing median of the last `window_s` seconds of landmarks.

    A median (not a mean) so a single glitched frame can't drag a point away.
    Trailing (past frames only) because a live camera has no future frames.
    """

    def __init__(self, window_s):
        self.window_s = window_s
        self.buffer = deque()   # (t, landmarks)

    def update(self, landmarks, t):
        if landmarks is not None:
            self.buffer.append((t, landmarks))
        while self.buffer and t - self.buffer[0][0] > self.window_s:
            self.buffer.popleft()
        if not self.buffer:
            return None
        return np.median(np.stack([lm for _, lm in self.buffer]), axis=0)


class Persistence:
    """Tracks one condition (e.g. "right hand down") over time.

    It asks for a cue once the condition has held for `min_duration_s`, then again
    every `repeat_s` while it keeps holding. Any frame where the condition is false
    (or unknown) resets it.
    """

    def __init__(self, min_duration_s, repeat_s):
        self.min_duration_s = min_duration_s
        self.repeat_s = repeat_s
        self.since = None       # when the condition became true
        self.cued_at = None     # when we last cued this episode

    def wants_cue(self, active, t):
        if not active:
            self.since = self.cued_at = None
            return False
        if self.since is None:
            self.since = t
        if t - self.since < self.min_duration_s:
            return False
        return self.cued_at is None or t - self.cued_at >= self.repeat_s


class FaultDetector:
    def __init__(self, config, frame_size):
        self.cfg = config
        self.width, self.height = frame_size
        self.smoother = LandmarkSmoother(config["smoothing_s"])
        self.min_vis = config["min_visibility"]
        self.cooldown_s = config["cues"]["cooldown_s"]
        self.last_cue_t = -np.inf

        repeat_s = config["cues"]["repeat_s"]
        faults = config["faults"]
        self.hands = faults["hands_down"]
        self.chin = faults["chin_up"]
        # One persistence tracker per thing that can be cued.
        self.trackers = {}
        if self.hands["enabled"]:
            for side in ("left", "right"):
                self.trackers[("hands_down", side)] = Persistence(
                    self.hands["min_duration_s"], repeat_s)
        if self.chin["enabled"]:
            self.trackers[("chin_up", None)] = Persistence(
                self.chin["min_duration_s"], repeat_s)
        self.last_punch_t = {"left": -np.inf, "right": -np.inf}

        self.features = None    # latest features, handy for debugging / overlays

    # ---- per-frame conditions -------------------------------------------------

    def _hand_down(self, f, side, t):
        """True if this hand is low while NOT punching. False if unknown."""
        if np.isnan(f[f"{side}_wrist_h"]) or f[f"{side}_wrist_vis"] < self.min_vis:
            return False
        if f[f"{side}_elbow_deg"] >= self.hands["punch_elbow_deg"]:
            self.last_punch_t[side] = t
            return False            # punching hand is supposed to leave the face
        if t - self.last_punch_t[side] < self.hands["punch_grace_s"]:
            return False            # hand still coming back from a punch
        return f[f"{side}_wrist_h"] < self.hands["wrist_below"][side]

    def _chin_up(self, f):
        value = f[self.chin["signal"]]
        if np.isnan(value) or f["nose_vis"] < self.min_vis:
            return False
        return value > self.chin["above"]

    # ---- main entry point -----------------------------------------------------

    def update(self, landmarks, t):
        """Feed one frame. landmarks: (33, 4) array [x, y, z, vis] or None.
        Returns a list of Cue (empty most of the time, at most one)."""
        smoothed = self.smoother.update(landmarks, t)
        f = compute_features(smoothed, self.width, self.height, self.cfg["scale_by"])
        return self.update_features(f, t)

    def update_features(self, f, t):
        """Steps 3-5 on an already-computed feature dict (used directly by tests)."""
        self.features = f
        wanting = []
        for (fault, side), tracker in self.trackers.items():
            if fault == "hands_down":
                active = self._hand_down(f, side, t)
                message = self.hands["message"].format(side=side.capitalize())
            else:
                active = self._chin_up(f)
                message = self.chin["message"]
            # Always update every tracker so durations stay correct,
            # even when the cooldown will block the cue.
            if tracker.wants_cue(active, t):
                wanting.append((fault, tracker, message))

        if not wanting or t - self.last_cue_t < self.cooldown_s:
            return []   # blocked cues stay "wanted" and fire once the cooldown ends
        fault, tracker, message = wanting[0]
        tracker.cued_at = t
        self.last_cue_t = t
        return [Cue(t, fault, message)]
