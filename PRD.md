# Product Requirements Document (PRD) — Fitphile

## 1. Overview
**Fitphile** is a privacy-first, real-time biomechanical workout and daily habit studio. It turns any standard webcam into an interactive form coach using client-side MediaPipe Pose estimation and a FastAPI WebSocket telemetry engine, paired with daily hydration, cardio, and consistency tracking.

## 2. Problem Statement
Most home-workout apps either require manual rep logging or stream raw webcam video to remote servers for inference—raising privacy, latency, and hosting-cost issues. Conversely, hobbyist pose-counter scripts suffer from landmark jitter (false reps), lack form quality feedback, and don't support multi-user sessions or daily habit tracking.

## 3. Target Users
- **Home & Bodyweight Athletes:** Users wanting automated rep counting, form-quality scoring, and guided rest intervals without wearables.
- **Habit-Focused Individuals:** Users tracking daily hydration, running pace/distance, sleep, and training streaks in one place.

## 4. Functional Requirements
### 4.1 Real-Time Movement Tracking
- **Client-Side Inference:** Extract 33 pose landmarks in-browser via MediaPipe Tasks Vision (WASM); zero video frames leave the client.
- **WebSocket Telemetry:** Stream throttled (~20 FPS) landmarks over `/ws/workout/{exercise}` with per-connection tracker isolation.
- **Supported Movements:** Push-ups, Squats, Lunges, and Isometric Plank Holds.
- **Signal Smoothing & Form Scoring:** Apply a One-Euro adaptive low-pass filter to joint angles; score every rep (`0–100%`) across range of motion, lockout, core/hip alignment, bilateral symmetry, and tempo (`ms`).

### 4.2 Guided Routines & Rest Timer
- Pre-built multi-set routines (*Upper Body Control*, *Lower Body Foundation*, *Full Body Express*).
- Automatic set completion detection, configurable rest countdown overlay, and Web Speech voice cues.

### 4.3 Daily Habits & Analytics
- Log water intake (`ml` quick-add), running/cardio (`km` + duration + auto-calculated pace), sleep, and custom daily habits.
- Editable daily hydration and running goals with consecutive-day streak tracking.
- 7-day volume & form-score charts, personal records (PRs), and one-click CSV/JSON export.

### 4.4 Accounts & Multi-User Isolation
- Password-hashed (`bcrypt`) accounts with signed HTTP-only JWT session cookies, plus a zero-friction `Guest` demo mode.

## 5. Non-Functional Requirements
- **Latency:** WebSocket round-trip `< 50 ms` on local/regional connections; adaptive smoothing prevents false-positive reps from webcam noise.
- **Concurrency:** Stateless HTTP handlers + connection-scoped WebSocket trackers (no shared mutable global state).
- **Data Integrity:** SQLAlchemy 2.0 ORM with foreign-key cascades and Alembic schema migrations (SQLite default, PostgreSQL-ready via `DATABASE_URL`).
- **Quality & CI:** Automated `ruff` linting and `pytest` unit + integration + WebSocket tests on every push.

## 6. Success Metrics
- Rep counting accuracy on synthetic and live webcam sequences with zero false counts from micro-jitter.
- 100% test pass rate across tracker state machines, REST endpoints, and WebSocket telemetry streams.
- Single-command local and Docker startup.
