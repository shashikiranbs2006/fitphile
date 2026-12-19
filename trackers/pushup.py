"""Push-up biomechanical tracker with posture gating, visibility checks, and form scoring."""

import time

from trackers.base import (
    ExerciseTracker,
    FrameTelemetry,
    PoseLandmark,
    RepEvent,
    get_calorie_estimate,
)


class PushupTracker(ExerciseTracker):
    def __init__(self) -> None:
        super().__init__("pushup")
        self.state = "Up"

    def process_landmarks(self, landmarks, timestamp_s: float | None = None) -> FrameTelemetry:
        ts = timestamp_s if timestamp_s is not None else time.time()
        completed_rep: RepEvent | None = None

        try:
            left_arm = [PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST]
            right_arm = [PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST]
            shoulder, elbow, wrist, side = self.get_more_visible_side(landmarks, left_arm, right_arm)

            arm_indices = left_arm if side == "left" else right_arm
            hip_idx = PoseLandmark.LEFT_HIP if side == "left" else PoseLandmark.RIGHT_HIP
            ankle_idx = PoseLandmark.LEFT_ANKLE if side == "left" else PoseLandmark.RIGHT_ANKLE

            # Gate 1: Arm + hip must be genuinely visible inside the camera frame
            if not self.landmarks_are_valid(landmarks, [*arm_indices, hip_idx]):
                self._reset_rep_window()
                self.state = "Up"
                self.feedback = "Step back so your arms, shoulders, and hips are fully in frame."
                return self._snapshot(ts, completed_rep)

            hip = (landmarks[hip_idx].x, landmarks[hip_idx].y)
            # Gate 2: Torso must be roughly horizontal (< 50 deg from horizontal)
            torso_tilt = self.torso_angle_from_horizontal(shoulder, hip)
            if torso_tilt > 50.0:
                self._reset_rep_window()
                self.state = "Up"
                self.feedback = "Get into a horizontal plank position (camera side-on) to start."
                return self._snapshot(ts, completed_rep)

            raw_elbow = self.calculate_angle(shoulder, elbow, wrist)
            elbow_angle = self._angle_filter.filter(raw_elbow, ts)
            self.primary_angle = round(elbow_angle, 1)

            if self.landmarks_are_valid(landmarks, [ankle_idx], min_visibility=0.45):
                ankle = (landmarks[ankle_idx].x, landmarks[ankle_idx].y)
                raw_body_line = self.calculate_angle(shoulder, hip, ankle)
                body_line = self._secondary_filter.filter(raw_body_line, ts)
                self.secondary_angle = round(body_line, 1)
            else:
                body_line = 175.0
                self.secondary_angle = None

            if elbow_angle < 150:
                self._begin_rep_window(elbow_angle, ts)
                if body_line < 155:
                    self._rep_posture_penalties.append(min(25.0, (155.0 - body_line) * 0.8))
                else:
                    self._rep_posture_penalties.append(0.0)

            if elbow_angle < 95:
                self._down_frames += 1
                if self._down_frames >= self.MIN_DOWN_FRAMES and self.state != "Down":
                    self.state = "Down"
                    if body_line < 155:
                        self.feedback = "Keep your core tight — avoid hip sag."
                    else:
                        self.feedback = "Great depth! Drive through your palms."
            elif elbow_angle > 160:
                if self.state == "Down":
                    tempo_ms = int((ts - (self._rep_start_ts or ts)) * 1000)
                    if tempo_ms >= self.MIN_REP_TEMPO_MS:
                        self.count += 1
                        self.state = "Up"

                        depth_score = max(0.0, min(100.0, (115.0 - self._rep_min_angle) / 30.0 * 100.0))
                        lockout_score = max(0.0, min(100.0, (elbow_angle - 140.0) / 25.0 * 100.0))
                        avg_penalty = (
                            sum(self._rep_posture_penalties) / len(self._rep_posture_penalties)
                            if self._rep_posture_penalties
                            else 0.0
                        )
                        alignment_score = max(0.0, 100.0 - avg_penalty * 3.0)
                        form_score = round(
                            0.50 * depth_score + 0.25 * lockout_score + 0.25 * alignment_score, 1
                        )
                        self.current_form_score = form_score

                        if form_score >= 85:
                            rep_note = "Clean rep!"
                        elif depth_score < 75:
                            rep_note = "Lower chest further."
                        else:
                            rep_note = "Brace core to keep hips level."
                        self.feedback = f"{rep_note} Total: {self.count}"

                        completed_rep = RepEvent(
                            rep_number=self.count,
                            form_score=form_score,
                            min_angle=round(self._rep_min_angle, 1),
                            max_angle=round(max(self._rep_max_angle, elbow_angle), 1),
                            tempo_ms=tempo_ms,
                            symmetry_score=100.0,
                            feedback=rep_note,
                        )
                        self.rep_history.append(completed_rep)
                    else:
                        self.state = "Up"
                        self.feedback = "Move with control — avoid bouncing."
                    self._reset_rep_window()
                else:
                    self._down_frames = 0
            else:
                if self.state == "Down":
                    self.feedback = "Push all the way up to lock out."
                else:
                    self.feedback = "Lower your chest toward the floor."

        except (IndexError, AttributeError):
            self.feedback = "Adjust camera so your shoulder, elbow, and wrist are visible."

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
