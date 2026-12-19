"""Plank isometric hold tracker with visibility gating and spinal alignment scoring."""

import time

import numpy as np

from trackers.base import (
    ExerciseTracker,
    FrameTelemetry,
    PoseLandmark,
    get_calorie_estimate,
)


class PlankTracker(ExerciseTracker):
    def __init__(self) -> None:
        super().__init__("plank")
        self.state = "Rest"
        self._hold_scores: list[float] = []

    def reset(self) -> None:
        super().reset()
        self.state = "Rest"
        self._hold_scores.clear()

    @property
    def avg_form_score(self) -> float:
        if not self._hold_scores:
            return 0.0
        return round(sum(self._hold_scores) / len(self._hold_scores), 1)

    def process_landmarks(self, landmarks, timestamp_s: float | None = None) -> FrameTelemetry:
        ts = timestamp_s if timestamp_s is not None else time.time()

        try:
            left_indices = [
                PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_HIP,
                PoseLandmark.LEFT_KNEE, PoseLandmark.LEFT_ANKLE,
            ]
            right_indices = [
                PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_HIP,
                PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_ANKLE,
            ]

            left_vis = sum(getattr(landmarks[i], "visibility", 1.0) for i in left_indices)
            right_vis = sum(getattr(landmarks[i], "visibility", 1.0) for i in right_indices)
            chosen = left_indices if left_vis >= right_vis else right_indices

            if not self.landmarks_are_valid(landmarks, chosen):
                self.state = "Rest"
                self.feedback = "Place camera side-on so shoulders, hips, knees, and ankles are in frame."
                return self._snapshot()

            shoulder = (landmarks[chosen[0]].x, landmarks[chosen[0]].y)
            hip = (landmarks[chosen[1]].x, landmarks[chosen[1]].y)
            knee = (landmarks[chosen[2]].x, landmarks[chosen[2]].y)
            ankle = (landmarks[chosen[3]].x, landmarks[chosen[3]].y)

            hip_angle = self._angle_filter.filter(self.calculate_angle(shoulder, hip, knee), ts)
            knee_angle = self._secondary_filter.filter(self.calculate_angle(hip, knee, ankle), ts)

            dx = ankle[0] - shoulder[0]
            dy = ankle[1] - shoulder[1]
            body_tilt = float(np.degrees(np.arctan2(abs(dy), abs(dx)))) if dx != 0 else 90.0

            self.primary_angle = round(hip_angle, 1)
            self.secondary_angle = round(body_tilt, 1)

            hip_score = max(0.0, 100.0 - max(0.0, 175.0 - hip_angle) * 2.5)
            knee_score = max(0.0, 100.0 - max(0.0, 175.0 - knee_angle) * 2.0)
            tilt_score = max(0.0, 100.0 - max(0.0, body_tilt - 10.0) * 2.0)
            self.current_form_score = round(0.5 * hip_score + 0.3 * knee_score + 0.2 * tilt_score, 1)

            is_correct_form = (hip_angle > 158) and (knee_angle > 158) and (body_tilt < 35)

            if is_correct_form:
                if self.state != "Active":
                    self.state = "Active"
                    self.start_time = ts - self.duration_seconds
                self.duration_seconds = int(ts - (self.start_time or ts))
                self._hold_scores.append(self.current_form_score)
                self.feedback = f"Solid plank line! Hold steady: {self.duration_seconds}s"
            else:
                if self.state == "Active":
                    self.state = "Rest"
                    self.feedback = "Hips drifting — brace core and straighten your line."
                else:
                    self.feedback = "Align shoulders, hips, knees, and ankles horizontally."

        except (IndexError, AttributeError):
            self.feedback = "Place camera side-on for plank detection."

        return self._snapshot()

    def _snapshot(self) -> FrameTelemetry:
        return FrameTelemetry(
            exercise=self.name,
            count=self.duration_seconds,
            state=self.state,
            feedback=self.feedback,
            primary_angle=self.primary_angle,
            secondary_angle=self.secondary_angle,
            form_score=self.current_form_score,
            avg_form_score=self.avg_form_score,
            duration_seconds=self.duration_seconds,
            calories=get_calorie_estimate(self.name, 0, self.duration_seconds),
            completed_rep=None,
        )
