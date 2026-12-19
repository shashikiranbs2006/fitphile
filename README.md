# Fitphile — Biomechanical Workout & Habit Studio

Fitphile is a full-stack computer-vision fitness companion. Pose detection runs **100% client-side in WebAssembly** via MediaPipe Pose Landmarker (no video leaves the user's device), while normalized 33-point landmarks stream over **WebSockets** to a **FastAPI** biomechanics engine for signal smoothing, repetition counting, and per-rep form scoring.

---

## Architecture

```
Browser (MediaPipe WASM) ──[WebSocket ~20 FPS]──▶ FastAPI WS Gateway
         │                                                │
         │                                      One-Euro Angle Filter
         │                                                │
         │                                    Tracker Strategy Registry
         │                                    (Depth, Symmetry, Tempo)
         │                                                │
         └────────[REST + JWT Cookie]────────▶ SQLAlchemy 2.0 + Alembic
                                                (SQLite / PostgreSQL)
```

### Key Engineering Decisions
- **WebSockets over per-frame HTTP POST:** Eliminates repeated TCP/HTTP header overhead during live 20 FPS tracking and isolates each workout connection to its own tracker instance (zero shared global state).
- **One-Euro Adaptive Filtering (`trackers/filters.py`):** Suppresses webcam landmark jitter during holds/rest while scaling cutoff frequency with angular velocity so fast repetitions have minimal phase lag.
- **Per-Rep Form Scoring (`trackers/`):** Computes a 0–100% quality score from joint range of motion, lockout extension, core/hip alignment, and bilateral symmetry, persisted as `RepTelemetry` rows.
- **Guided Routines & Daily Habits:** Multi-set routines with automatic rest countdowns and Web Speech cues, paired with hydration (`ml`), running (`km` + pace), and sleep/custom habit tracking.

---

## Local Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt
alembic upgrade head
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`).

## Running Tests & Linting

```bash
ruff check backend trackers tests
pytest -v
```

## Docker

```bash
docker build -t fitphile .
docker run -p 8000:8000 fitphile
```
