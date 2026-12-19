"""Lunge biomechanical tracker with bilateral knee visibility gating and symmetry scoring."""

import time

from trackers.base import (
    ExerciseTracker,
    FrameTelemetry,
    PoseLandmark,
    RepEvent,
    get_calorie_estimate,
)


class LungeTracker(ExerciseTracker):
    def __init__(self) -> None:
        super().__init__("lunge")
        self.state = "Up"

    def process_landmarks(self, landmarks, timestamp_s: float | None = None) -> FrameTelemetry:
        ts = timestamp_s if timestamp_s is not None else time.time()
        completed_rep: RepEvent | None = None

        try:
            required = [
                PoseLandmark.LEFT_HIP, PoseLandmark.LEFT_KNEE, PoseLandmark.LEFT_ANKLE,
                PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_ANKLE,
            ]
            if not self.landmarks_are_valid(landmarks, required):
                self._reset_rep_window()
                self.state = "Up"
                self.feedback = "Step back so both legs (hips, knees, ankles) are fully in frame."
                return self._snapshot(ts, completed_rep)

            left_knee = self.calculate_angle(
                (landmarks[PoseLandmark.LEFT_HIP].x, landmarks[PoseLandmark.LEFT_HIP].y),
                (landmarks[PoseLandmark.LEFT_KNEE].x, landmarks[PoseLandmark.LEFT_KNEE].y),
                (landmarks[PoseLandmark.LEFT_ANKLE].x, landmarks[PoseLandmark.LEFT_ANKLE].y),
            )
            right_knee = self.calculate_angle(
                (landmarks[PoseLandmark.RIGHT_HIP].x, landmarks[PoseLandmark.RIGHT_HIP].y),
                (landmarks[PoseLandmark.RIGHT_KNEE].x, landmarks[PoseLandmark.RIGHT_KNEE].y),
                (landmarks[PoseLandmark.RIGHT_ANKLE].x, landmarks[PoseLandmark.RIGHT_ANKLE].y),
            )

            smooth_left = self._angle_filter.filter(left_knee, ts)
            smooth_right = self._secondary_filter.filter(right_knee, ts)
            lead_knee = min(smooth_left, smooth_right)
            self.primary_angle = round(lead_knee, 1)
            self.secondary_angle = round(max(smooth_left, smooth_right), 1)

            if lead_knee < 140:
                self._begin_rep_window(lead_knee, ts)

            if smooth_left < 100 or smooth_right < 100:
                self._down_frames += 1
                if self._down_frames >= self.MIN_DOWN_FRAMES and self.state != "Down":
                    self.state = "Down"
                    self.feedback = "Good lunge depth! Push back to start."
            elif smooth_left > 145 and smooth_right > 145:
                if self.state == "Down":
                    tempo_ms = int((ts - (self._rep_start_ts or ts)) * 1000)
                    if tempo_ms >= self.MIN_REP_TEMPO_MS:
                        self.count += 1
                        self.state = "Up"

                        depth_score = max(0.0, min(100.0, (120.0 - self._rep_min_angle) / 30.0 * 100.0))
                        angle_diff = abs(smooth_left - smooth_right)
                        symmetry_score = max(0.0, min(100.0, 100.0 - angle_diff * 0.6))
                        form_score = round(0.75 * depth_score + 0.25 * symmetry_score, 1)
                        self.current_form_score = form_score

                        rep_note = (
                            "Balanced lunge!" if form_score >= 82 else "Drop back knee closer to floor."
                        )
                        self.feedback = f"{rep_note} Total: {self.count}"

                        completed_rep = RepEvent(
                            rep_number=self.count,
                            form_score=form_score,
                            min_angle=round(self._rep_min_angle, 1),
                            max_angle=round(max(smooth_left, smooth_right), 1),
                            tempo_ms=tempo_ms,
                            symmetry_score=round(symmetry_score, 1),
                            feedback=rep_note,
                        )
                        self.rep_history.append(completed_rep)
                    else:
                        self.state = "Up"
                        self.feedback = "Control your lunge tempo."
                    self._reset_rep_window()
                else:
                    self._down_frames = 0
            else:
                if self.state == "Down":
                    self.feedback = "Return to upright standing position."
                else:
                    self.feedback = "Step forward and lower your back knee."

        except (IndexError, AttributeError):
            self.feedback = "Align your full body in the camera frame."

        return self._snapshot(ts, completed_rep)

    def _snapshot(self, ts: float, completed_rep: RepEvent | None) -> FrameTelemetry:
        elapsed = max(0, int(ts - self.session_start_time))
        return FrameTelemetry(
            exercise=self.name,
            count=self.count,
            state=self.state,
            feedback=self.feedback,
            primary_angle=self.primary_angle,
            secondary_angle=self.secondary_angle,
            form_score=self.current_form_score,
            avg_form_score=self.avg_form_score,
            duration_seconds=elapsed,
            calories=get_calorie_estimate(self.name, self.count, elapsed),
            completed_rep=completed_rep,
        )
