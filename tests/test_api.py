"""Integration tests for FastAPI REST endpoints and WebSocket telemetry."""

import math

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base, get_db
from backend.main import create_app
from trackers.base import PoseLandmark


@pytest.fixture()
def client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    app = create_app()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_auth_register_and_login_flow(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={"username": "shashi", "email": "shashi@example.com", "password": "secret123"},
    )
    assert reg.status_code == 201
    assert reg.json()["username"] == "shashi"

    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["username"] == "shashi"

    client.post("/api/auth/logout")
    login = client.post(
        "/api/auth/login",
        json={"username": "shashi", "password": "secret123"},
    )
    assert login.status_code == 200
    assert login.json()["username"] == "shashi"


def test_workout_persistence_analytics_and_csv_export(client: TestClient):
    save_res = client.post(
        "/api/workouts/sets",
        json={
            "routine_name": "Upper Body Control",
            "exercise_type": "pushup",
            "set_number": 1,
            "target_reps": 10,
            "completed_reps": 10,
            "duration_seconds": 32,
            "avg_form_score": 91.5,
            "reps": [
                {
                    "rep_number": 1,
                    "form_score": 91.5,
                    "min_angle": 82.0,
                    "max_angle": 172.0,
                    "tempo_ms": 1800,
                    "symmetry_score": 100.0,
                    "feedback": "Clean rep!",
                }
            ],
        },
    )
    assert save_res.status_code == 200
    assert save_res.json()["success"] is True

    summary = client.get("/api/analytics/summary").json()
    assert summary["total_sessions"] == 1
    assert summary["total_reps"] == 10
    assert summary["personal_records"]["pushup_reps"] == 10

    csv_res = client.get("/api/workouts/export?format=csv")
    assert csv_res.status_code == 200
    assert "Upper Body Control" in csv_res.text


def test_habits_crud_and_goals(client: TestClient):
    w = client.post(
        "/api/habits",
        json={"habit_type": "water", "label": "Water intake", "value": 500, "unit": "ml"},
    )
    assert w.status_code == 201
    habit_id = w.json()["id"]

    r = client.post(
        "/api/habits",
        json={
            "habit_type": "run",
            "label": "Run",
            "value": 3.5,
            "unit": "km",
            "duration_seconds": 1050,
        },
    )
    assert r.status_code == 201

    today = client.get("/api/habits/today").json()
    assert today["water_ml"] == 500
    assert today["run_km"] == 3.5
    assert today["streak_days"] >= 1

    del_res = client.delete(f"/api/habits/{habit_id}")
    assert del_res.status_code == 200


def test_websocket_pushup_telemetry(client: TestClient):
    def make_frame(elbow_deg: float, ts_ms: float) -> dict:
        lms = [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 1.0} for _ in range(33)]
        shoulder = (0.3, 0.4)
        elbow = (0.3, 0.6)
        rad = math.radians(-90 + elbow_deg)
        wrist = (elbow[0] + 0.2 * math.cos(rad), elbow[1] + 0.2 * math.sin(rad))
        lms[PoseLandmark.LEFT_SHOULDER] = {"x": shoulder[0], "y": shoulder[1], "z": 0.0, "visibility": 1.0}
        lms[PoseLandmark.LEFT_ELBOW] = {"x": elbow[0], "y": elbow[1], "z": 0.0, "visibility": 1.0}
        lms[PoseLandmark.LEFT_WRIST] = {"x": wrist[0], "y": wrist[1], "z": 0.0, "visibility": 1.0}
        lms[PoseLandmark.LEFT_HIP] = {"x": 0.5, "y": 0.4, "z": 0.0, "visibility": 1.0}
        lms[PoseLandmark.LEFT_ANKLE] = {"x": 0.7, "y": 0.4, "z": 0.0, "visibility": 1.0}
        lms[PoseLandmark.RIGHT_SHOULDER] = {"x": 0.3, "y": 0.4, "z": 0.0, "visibility": 0.1}
        return {"landmarks": lms, "timestamp_ms": ts_ms}

    with client.websocket_connect("/ws/workout/pushups") as ws:
        for idx, angle in enumerate([175, 130, 82, 80, 125, 174]):
            ws.send_json(make_frame(angle, 1000.0 + idx * 120.0))
            msg = ws.receive_json()
            assert msg["type"] == "telemetry"
        assert msg["count"] == 1
