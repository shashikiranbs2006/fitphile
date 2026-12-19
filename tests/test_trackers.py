"""Unit tests for One-Euro filter and biomechanical exercise trackers."""

import math
from dataclasses import dataclass

from trackers.base import PoseLandmark
from trackers.filters import OneEuroFilter
from trackers.lunge import LungeTracker
from trackers.plank import PlankTracker
from trackers.pushup import PushupTracker
from trackers.registry import create_tracker
from trackers.squat import SquatTracker


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


def _blank_landmarks() -> list[FakeLandmark]:
    return [FakeLandmark(0.5, 0.5) for _ in range(33)]


def _point_at_angle(vertex: tuple[float, float], length: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return (vertex[0] + length * math.cos(rad), vertex[1] + length * math.sin(rad))


def test_one_euro_filter_reduces_jitter():
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    noisy = [90.0, 93.0, 87.0, 92.5, 88.0, 91.0]
    outputs = [flt.filter(val, idx * 0.05) for idx, val in enumerate(noisy)]
    # Filtered variance should be strictly smaller than raw noisy variance
    raw_spread = max(noisy) - min(noisy)
    filtered_spread = max(outputs[1:]) - min(outputs[1:])
    assert filtered_spread < raw_spread


def test_pushup_tracker_counts_clean_rep_and_ignores_partial():
    tracker = PushupTracker()
    lms = _blank_landmarks()

    def set_elbow_angle(deg: float, body_straight: bool = True):
        shoulder = (0.3, 0.4)
        elbow = (0.3, 0.6)
        wrist = _point_at_angle(elbow, 0.2, -90 + deg)
        lms[PoseLandmark.LEFT_SHOULDER] = FakeLandmark(*shoulder)
        lms[PoseLandmark.LEFT_ELBOW] = FakeLandmark(*elbow)
        lms[PoseLandmark.LEFT_WRIST] = FakeLandmark(*wrist)
        lms[PoseLandmark.LEFT_HIP] = FakeLandmark(0.5, 0.4 if body_straight else 0.55)
        lms[PoseLandmark.LEFT_ANKLE] = FakeLandmark(0.7, 0.4)
        # Lower right visibility so left side is chosen deterministically
        lms[PoseLandmark.RIGHT_SHOULDER] = FakeLandmark(0.3, 0.4, visibility=0.1)

    # Start extended (175 deg)
    set_elbow_angle(175)
    t0 = 100.0
    tracker.process_landmarks(lms, timestamp_s=t0)
    assert tracker.count == 0

    # Partial dip (120 deg) then back up -> should NOT count
    set_elbow_angle(120)
    tracker.process_landmarks(lms, timestamp_s=t0 + 0.2)
    set_elbow_angle(172)
    tracker.process_landmarks(lms, timestamp_s=t0 + 0.4)
    assert tracker.count == 0

    # Deep push-up (80 deg) then full lockout (175 deg) -> counts 1 rep
    for i, ang in enumerate([140, 105, 80, 78, 120, 165, 175], start=1):
        set_elbow_angle(ang)
        res = tracker.process_landmarks(lms, timestamp_s=t0 + 0.5 + i * 0.1)

    assert tracker.count == 1
    assert res.completed_rep is not None
    assert res.completed_rep.form_score > 70.0


def test_squat_tracker_counts_rep():
    tracker = SquatTracker()
    lms = _blank_landmarks()

    def set_knee_angle(deg: float):
        hip = (0.5, 0.4)
        knee = (0.5, 0.6)
        ankle = _point_at_angle(knee, 0.2, -90 + deg)
        lms[PoseLandmark.LEFT_SHOULDER] = FakeLandmark(0.5, 0.2)
        lms[PoseLandmark.LEFT_HIP] = FakeLandmark(*hip)
        lms[PoseLandmark.LEFT_KNEE] = FakeLandmark(*knee)
        lms[PoseLandmark.LEFT_ANKLE] = FakeLandmark(*ankle)
        lms[PoseLandmark.RIGHT_HIP] = FakeLandmark(0.5, 0.4, visibility=0.1)

    for i, ang in enumerate([175, 130, 88, 85, 135, 172]):
        set_knee_angle(ang)
        res = tracker.process_landmarks(lms, timestamp_s=10.0 + i * 0.15)

    assert tracker.count == 1
    assert res.completed_rep is not None


def test_lunge_tracker_counts_rep():
    tracker = LungeTracker()
    lms = _blank_landmarks()

    def set_knees(left_deg: float, right_deg: float):
        lms[PoseLandmark.LEFT_HIP] = FakeLandmark(0.4, 0.4)
        lms[PoseLandmark.LEFT_KNEE] = FakeLandmark(0.4, 0.6)
        lms[PoseLandmark.LEFT_ANKLE] = FakeLandmark(*_point_at_angle((0.4, 0.6), 0.2, -90 + left_deg))
        lms[PoseLandmark.RIGHT_HIP] = FakeLandmark(0.6, 0.4)
        lms[PoseLandmark.RIGHT_KNEE] = FakeLandmark(0.6, 0.6)
        lms[PoseLandmark.RIGHT_ANKLE] = FakeLandmark(*_point_at_angle((0.6, 0.6), 0.2, -90 + right_deg))

    for i, (la, ra) in enumerate(
        [(170, 170), (130, 130), (90, 92), (88, 90), (135, 135), (168, 168), (172, 172)]
    ):
        set_knees(la, ra)
        tracker.process_landmarks(lms, timestamp_s=20.0 + i * 0.2)

    assert tracker.count == 1


def test_plank_tracker_measures_hold_duration():
    tracker = PlankTracker()
    lms = _blank_landmarks()
    lms[PoseLandmark.LEFT_SHOULDER] = FakeLandmark(0.2, 0.5)
    lms[PoseLandmark.LEFT_HIP] = FakeLandmark(0.45, 0.5)
    lms[PoseLandmark.LEFT_KNEE] = FakeLandmark(0.65, 0.5)
    lms[PoseLandmark.LEFT_ANKLE] = FakeLandmark(0.85, 0.5)
    lms[PoseLandmark.RIGHT_SHOULDER] = FakeLandmark(0.2, 0.5, visibility=0.1)

    tracker.process_landmarks(lms, timestamp_s=50.0)
    res = tracker.process_landmarks(lms, timestamp_s=55.0)
    assert res.state == "Active"
    assert res.duration_seconds == 5
    assert res.form_score >= 85.0


def test_pushup_ignores_sitting_or_offscreen_landmarks():
    tracker = PushupTracker()
    lms = _blank_landmarks()
    # Upright sitting posture (shoulder above hip) + low-visibility off-screen wrists
    lms[PoseLandmark.LEFT_SHOULDER] = FakeLandmark(0.4, 0.3, visibility=0.95)
    lms[PoseLandmark.LEFT_ELBOW] = FakeLandmark(0.35, 0.6, visibility=0.9)
    lms[PoseLandmark.LEFT_WRIST] = FakeLandmark(0.4, 1.15, visibility=0.2)
    lms[PoseLandmark.LEFT_HIP] = FakeLandmark(0.4, 0.85, visibility=0.9)
    lms[PoseLandmark.RIGHT_SHOULDER] = FakeLandmark(0.6, 0.3, visibility=0.1)

    for i in range(10):
        res = tracker.process_landmarks(lms, timestamp_s=1.0 + i * 0.1)
    assert tracker.count == 0
    assert "frame" in res.feedback.lower() or "plank" in res.feedback.lower()


def test_registry_creates_expected_trackers():
    assert isinstance(create_tracker("pushups"), PushupTracker)
    assert isinstance(create_tracker("squat"), SquatTracker)
    assert isinstance(create_tracker("lunges"), LungeTracker)
    assert isinstance(create_tracker("plank"), PlankTracker)
