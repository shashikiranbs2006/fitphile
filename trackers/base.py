"""Base classes, landmarks, and telemetry types for exercise trackers."""

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from trackers.filters import OneEuroFilter


class PoseLandmark:
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28


@dataclass
class RepEvent:
    """Biomechanical telemetry emitted upon completing a single repetition."""

    rep_number: int
    form_score: float
    min_angle: float
    max_angle: float
    tempo_ms: int
    symmetry_score: float = 100.0
    feedback: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameTelemetry:
    """Per-frame output returned to the client over WebSocket or REST."""

    exercise: str
    count: int
    state: str
    feedback: str
    primary_angle: float
    secondary_angle: float | None
    form_score: float
    avg_form_score: float
    duration_seconds: int
    calories: float
    completed_rep: RepEvent | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.completed_rep is not None:
            data["completed_rep"] = self.completed_rep.to_dict()
        return data


def get_calorie_estimate(exercise: str, count: int, duration_seconds: int) -> float:
    """Estimate calories burned for a given exercise, rep count, and duration."""
    rates = {
        "pushup": count * 0.45,
        "squat": count * 0.32,
        "lunge": count * 0.35,
        "plank": duration_seconds * 0.15,
    }
    return round(rates.get(exercise, 0.0), 2)


class ExerciseTracker:
    """Abstract base class for deterministic biomechanical exercise trackers."""

    MIN_VISIBILITY = 0.60
    MIN_REP_TEMPO_MS = 450
    MIN_DOWN_FRAMES = 2

    def __init__(self, name: str) -> None:
        self.name = name
        self.count = 0
        self.state = "Up"
        self.feedback = "Position yourself in front of the camera"
        self.duration_seconds = 0
        self.start_time: float | None = None
        self.session_start_time: float = time.time()
        self.primary_angle: float = 0.0
        self.secondary_angle: float | None = None
        self.current_form_score: float = 100.0
        self.rep_history: list[RepEvent] = []

        self._angle_filter = OneEuroFilter(min_cutoff=1.4, beta=0.025)
        self._secondary_filter = OneEuroFilter(min_cutoff=1.2, beta=0.015)

        self._rep_start_ts: float | None = None
        self._rep_min_angle: float = 180.0
        self._rep_max_angle: float = 0.0
        self._rep_posture_penalties: list[float] = []
        self._down_frames: int = 0

    @property
    def avg_form_score(self) -> float:
        if not self.rep_history:
            return round(self.current_form_score, 1) if self.duration_seconds > 0 else 0.0
        return round(sum(r.form_score for r in self.rep_history) / len(self.rep_history), 1)

    def reset(self) -> None:
        self.count = 0
        self.state = "Up"
        self.feedback = "Tracker reset. Ready to start!"
        self.duration_seconds = 0
        self.start_time = None
        self.session_start_time = time.time()
        self.primary_angle = 0.0
        self.secondary_angle = None
        self.current_form_score = 100.0
        self.rep_history.clear()
        self._angle_filter.reset()
        self._secondary_filter.reset()
        self._rep_start_ts = None
        self._rep_min_angle = 180.0
        self._rep_max_angle = 0.0
        self._rep_posture_penalties.clear()
        self._down_frames = 0

    @staticmethod
    def calculate_angle(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        """Calculate the 2D interior angle (degrees) at joint `b` given points a, b, c."""
        pa = np.array(a, dtype=float)
        pb = np.array(b, dtype=float)
        pc = np.array(c, dtype=float)
        ba = pa - pb
        bc = pc - pb
        denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-9
        cosine_angle = float(np.dot(ba, bc)) / denom
        return float(np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0))))

    @staticmethod
    def torso_angle_from_horizontal(
        shoulder: tuple[float, float], hip: tuple[float, float]
    ) -> float:
        """Return torso inclination in degrees from horizontal (0 = flat plank, 90 = upright)."""
        dx = abs(hip[0] - shoulder[0])
        dy = abs(hip[1] - shoulder[1])
        return math.degrees(math.atan2(dy, max(dx, 1e-6)))

    @classmethod
    def landmarks_are_valid(
        cls, landmarks, indices: list[int], min_visibility: float | None = None
    ) -> bool:
        """Verify all required landmarks are in-frame (0.02..0.98) and meet visibility threshold."""
        thresh = min_visibility if min_visibility is not None else cls.MIN_VISIBILITY
        for idx in indices:
            lm = landmarks[idx]
            vis = getattr(lm, "visibility", 1.0)
            if vis < thresh:
                return False
            if not (0.02 <= lm.x <= 0.98 and 0.02 <= lm.y <= 0.98):
                return False
        return True

    @staticmethod
    def get_more_visible_side(landmarks, left_indices: list[int], right_indices: list[int]):
        """Return ((x, y) points..., side) for whichever body side has higher visibility."""
        left_visibility = sum(getattr(landmarks[idx], "visibility", 1.0) for idx in left_indices)
        right_visibility = sum(getattr(landmarks[idx], "visibility", 1.0) for idx in right_indices)

        chosen = left_indices if left_visibility >= right_visibility else right_indices
        side = "left" if left_visibility >= right_visibility else "right"
        points = [(landmarks[idx].x, landmarks[idx].y) for idx in chosen]
        return *points, side

    def _begin_rep_window(self, angle: float, ts: float) -> None:
        if self._rep_start_ts is None:
            self._rep_start_ts = ts
            self._rep_min_angle = angle
            self._rep_max_angle = angle
            self._rep_posture_penalties.clear()
        else:
            self._rep_min_angle = min(self._rep_min_angle, angle)
            self._rep_max_angle = max(self._rep_max_angle, angle)

    def _reset_rep_window(self) -> None:
        self._rep_start_ts = None
        self._down_frames = 0
        self._rep_posture_penalties.clear()

    def process_landmarks(self, landmarks, timestamp_s: float | None = None) -> FrameTelemetry:
        """Process pose landmarks and return structured FrameTelemetry."""
        raise NotImplementedError("Subclasses must implement process_landmarks")
