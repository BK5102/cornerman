"""Checks the cue logic (persistence, punch exclusion, cooldown) on synthetic signals.

    python -m pytest tests

These don't test thresholds -- those come from data. They test that whatever
thresholds are in config.yaml are applied the way the rules promise.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rules import FaultDetector, load_config  # noqa: E402

FPS = 30


def guard(t):
    """Good guard: hands at normal height, arms bent, head level."""
    return dict(left_wrist_h=-0.2, right_wrist_h=-0.2, left_elbow_deg=50, right_elbow_deg=50,
                left_wrist_vis=0.9, right_wrist_vis=0.9, nose_vis=0.9, nose_h=0.3, head_pitch=0.0)


def run(signal, seconds):
    cfg = load_config()
    detector = FaultDetector(cfg, frame_size=(1, 1))
    cues = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        cues += detector.update_features(signal(t), t)
    return cfg, [(round(c.t, 2), c.fault) for c in cues]


def test_good_guard_never_cues():
    _, cues = run(guard, 10)
    assert cues == []


def test_hand_down_cues_after_min_duration_and_repeats():
    def rear_down(t):
        f = guard(t)
        f["right_wrist_h"] = -0.9 if t >= 1 else -0.2
        return f
    cfg, cues = run(rear_down, 10)
    first = 1 + cfg["faults"]["hands_down"]["min_duration_s"]
    repeat = first + cfg["cues"]["repeat_s"]
    assert [c[0] for c in cues] == [round(first, 2), round(repeat, 2)]
    assert all(fault == "hands_down" for _, fault in cues)


def test_short_blip_is_ignored():
    def blip(t):
        f = guard(t)
        f["nose_h"] = 0.9 if 1 <= t < 1.3 else 0.3
        return f
    _, cues = run(blip, 5)
    assert cues == []


def test_punching_hand_is_not_judged():
    def punching(t):
        f = guard(t)
        f["right_wrist_h"] = -0.9                                  # low the whole time...
        f["right_elbow_deg"] = 150 if int(t * 2) % 2 == 0 else 50  # ...but punching every 0.5 s
        return f
    _, cues = run(punching, 5)
    assert cues == []


def test_cooldown_delays_second_fault():
    def both(t):
        f = guard(t)
        f["right_wrist_h"] = -0.9 if t >= 1 else -0.2
        f["nose_h"] = 0.9 if t >= 1.2 else 0.3
        return f
    cfg, cues = run(both, 5)
    hand_t, chin_t = cues[0][0], cues[1][0]
    assert cues[0][1] == "hands_down" and cues[1][1] == "chin_up"
    assert abs((chin_t - hand_t) - cfg["cues"]["cooldown_s"]) < 1 / FPS + 1e-9
