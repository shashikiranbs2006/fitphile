"""Squat biomechanical tracker with knee depth and tempo scoring."""

import time

from trackers.base import ExerciseTracker, FrameTelemetry, PoseLandmark, RepEvent, get_calorie_estimate


class SquatTracker(ExerciseTracker):
    def __init__(self) -> None:
        super().__init__("squat")
        self.state = "Up"

    def process_landmarks(self, landmarks, timestamp_s: float | None = None) -> FrameTelemetry:
        ts = timestamp_s if timestamp_s is not None else time.time()
        completed_rep: RepEvent | None = None

        try:
            left_leg = [PoseLandmark.LEFT_HIP, PoseLandmark.LEFT_KNEE, PoseLandmark.LEFT_ANKLE]
            right_leg = [PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_ANKLE]
            hip, knee, ankle, side = self.get_more_visible_side(landmarks, left_leg, right_leg)

            raw_knee = self.calculate_angle(hip, knee, ankle)
            knee_angle = self._angle_filter.filter(raw_knee, ts)
            self.primary_angle = round(knee_angle, 1)

            # Secondary angle: hip hinge (shoulder - hip - knee) to detect excessive forward lean
            shoulder_idx = PoseLandmark.LEFT_SHOULDER if side == "left" else PoseLandmark.RIGHT_SHOULDER
            shoulder = (landmarks[shoulder_idx].x, landmarks[shoulder_idx].y)
            raw_hip = self.calculate_angle(shoulder, hip, knee)
            hip_angle = self._secondary_filter.filter(raw_hip, ts)
            self.secondary_angle = round(hip_angle, 1)

            if knee_angle < 150:
                self._begin_rep_window(knee_angle, ts)
                if hip_angle < 55:
                    self._rep_posture_penalties.append(15.0)
                else:
                    self._rep_posture_penalties.append(0.0)

            if knee_angle < 100:
                if self.state != "Down":
                    self.state = "Down"
                    self.feedback = "Parallel depth hit! Drive through your heels."
            elif knee_angle > 160:
                if self.state == "Down":
                    self.count += 1
                    self.state = "Up"

                    depth_score = max(0.0, min(100.0, (120.0 - self._rep_min_angle) / 35.0 * 100.0))
                    lockout_score = max(0.0, min(100.0, (knee_angle - 145.0) / 25.0 * 100.0))
                    avg_penalty = (
                        sum(self._rep_posture_penalties) / len(self._rep_posture_penalties)
                        if self._rep_posture_penalties
                        else 0.0
                    )
                    posture_score = max(0.0, 100.0 - avg_penalty * 3.0)
                    form_score = round(0.55 * depth_score + 0.25 * lockout_score + 0.20 * posture_score, 1)
                    self.current_form_score = form_score

                    tempo_ms = int((ts - (self._rep_start_ts or ts)) * 1000)
                    rep_note = (
                        "Strong squat!"
                        if form_score >= 85
                        else ("Sink slightly deeper." if depth_score < 75 else "Keep chest upright.")
                    )
                    self.feedback = f"{rep_note} Total: {self.count}"

                    completed_rep = RepEvent(
                        rep_number=self.count,
                        form_score=form_score,
                        min_angle=round(self._rep_min_angle, 1),
                        max_angle=round(max(self._rep_max_angle, knee_angle), 1),
                        tempo_ms=max(0, tempo_ms),
                        symmetry_score=100.0,
                        feedback=rep_note,
                    )
                    self.rep_history.append(completed_rep)
                    self._rep_start_ts = None
            else:
                if self.state == "Down":
                    self.feedback = "Stand all the way up to finish the rep."
                else:
                    self.feedback = "Lower hips until thighs are parallel."

        except (IndexError, AttributeError):
            self.feedback = "Stand side-on so your hip, knee, and ankle are visible."

        elapsed = int(ts - self.session_start_time)
        return FrameTelemetry(
            exercise=self.name,
            count=self.count,
            state=self.state,
            feedback=self.feedback,
            primary_angle=self.primary_angle,
            secondary_angle=self.secondary_angle,
            form_score=self.current_form_score,
            avg_form_score=self.avg_form_score,
            duration_seconds=max(0, elapsed),
            calories=get_calorie_estimate(self.name, self.count, max(0, elapsed)),
            completed_rep=completed_rep,
        )
