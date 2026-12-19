"""Workout routines, set persistence, history, and CSV/JSON export routes."""

import csv
import io
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, joinedload

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import ExerciseSet, RepTelemetry, User, WorkoutSession
from backend.schemas import FinishSetRequest
from trackers.base import get_calorie_estimate

router = APIRouter(prefix="/api/workouts", tags=["workouts"])

GUIDED_ROUTINES = [
    {
        "id": "upper-blast",
        "name": "Upper Body Control",
        "description": "Three controlled sets of push-ups with core-line plank finishers.",
        "rest_seconds": 35,
        "steps": [
            {"exercise": "pushups", "label": "Push-ups", "target_reps": 12, "sets": 3},
            {"exercise": "plank", "label": "Plank Hold", "target_seconds": 45, "sets": 2},
        ],
    },
    {
        "id": "lower-strength",
        "name": "Lower Body Foundation",
        "description": "Deep squats paired with alternating lunges for bilateral balance.",
        "rest_seconds": 40,
        "steps": [
            {"exercise": "squats", "label": "Squats", "target_reps": 15, "sets": 3},
            {"exercise": "lunges", "label": "Lunges", "target_reps": 12, "sets": 2},
        ],
    },
    {
        "id": "full-express",
        "name": "Full Body Express",
        "description": "10-minute circuit hitting push, legs, and isometric core stability.",
        "rest_seconds": 30,
        "steps": [
            {"exercise": "pushups", "label": "Push-ups", "target_reps": 10, "sets": 2},
            {"exercise": "squats", "label": "Squats", "target_reps": 15, "sets": 2},
            {"exercise": "plank", "label": "Plank Hold", "target_seconds": 30, "sets": 1},
        ],
    },
]


@router.get("/routines")
def list_routines():
    """Return curated guided workout routines."""
    return {"routines": GUIDED_ROUTINES}


@router.post("/sets")
def save_exercise_set(
    payload: FinishSetRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Persist a completed exercise set and its per-rep biomechanical telemetry."""
    if payload.session_id is not None:
        session = (
            db.query(WorkoutSession)
            .filter(WorkoutSession.id == payload.session_id, WorkoutSession.user_id == current_user.id)
            .first()
        )
        if not session:
            raise HTTPException(status_code=404, detail="Workout session not found.")
    else:
        session = WorkoutSession(
            user_id=current_user.id,
            routine_name=payload.routine_name,
        )
        db.add(session)
        db.flush()

    calories = get_calorie_estimate(
        payload.exercise_type, payload.completed_reps, payload.duration_seconds
    )

    if payload.reps:
        avg_score = round(sum(r.form_score for r in payload.reps) / len(payload.reps), 1)
    else:
        avg_score = round(payload.avg_form_score, 1)

    ex_set = ExerciseSet(
        session_id=session.id,
        exercise_type=payload.exercise_type,
        set_number=payload.set_number,
        target_reps=payload.target_reps,
        completed_reps=payload.completed_reps,
        duration_seconds=payload.duration_seconds,
        calories=calories,
        avg_form_score=avg_score,
    )
    db.add(ex_set)
    db.flush()

    for rep in payload.reps:
        db.add(
            RepTelemetry(
                set_id=ex_set.id,
                rep_number=rep.rep_number,
                form_score=rep.form_score,
                min_angle=rep.min_angle,
                max_angle=rep.max_angle,
                tempo_ms=rep.tempo_ms,
                symmetry_score=rep.symmetry_score,
                feedback=rep.feedback,
            )
        )

    # Recompute session aggregates
    db.flush()
    all_sets = db.query(ExerciseSet).filter(ExerciseSet.session_id == session.id).all()
    session.total_calories = round(sum(s.calories for s in all_sets), 2)
    scored_sets = [s.avg_form_score for s in all_sets if s.avg_form_score > 0]
    session.avg_form_score = round(sum(scored_sets) / len(scored_sets), 1) if scored_sets else 0.0
    session.ended_at = datetime.now(UTC)

    db.commit()
    return {
        "success": True,
        "session_id": session.id,
        "set_id": ex_set.id,
        "calories": calories,
        "avg_form_score": avg_score,
    }


@router.get("/history")
def get_history(
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return recent workout sessions with nested sets for the current user."""
    sessions = (
        db.query(WorkoutSession)
        .options(joinedload(WorkoutSession.sets))
        .filter(WorkoutSession.user_id == current_user.id)
        .order_by(WorkoutSession.started_at.desc())
        .limit(limit)
        .all()
    )

    items = []
    for s in sessions:
        items.append({
            "id": s.id,
            "routine_name": s.routine_name,
            "started_at": s.started_at.isoformat(),
            "ended_at": s.ended_at.isoformat() if s.ended_at else None,
            "total_calories": s.total_calories,
            "avg_form_score": s.avg_form_score,
            "sets": [
                {
                    "id": st.id,
                    "exercise_type": st.exercise_type,
                    "set_number": st.set_number,
                    "target_reps": st.target_reps,
                    "completed_reps": st.completed_reps,
                    "duration_seconds": st.duration_seconds,
                    "calories": st.calories,
                    "avg_form_score": st.avg_form_score,
                }
                for st in s.sets
            ],
        })
    return {"sessions": items}


@router.get("/export")
def export_history(
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Export all workout sets for the active user as CSV or JSON."""
    sessions = (
        db.query(WorkoutSession)
        .options(joinedload(WorkoutSession.sets))
        .filter(WorkoutSession.user_id == current_user.id)
        .order_by(WorkoutSession.started_at.desc())
        .all()
    )

    rows = []
    for s in sessions:
        for st in s.sets:
            rows.append({
                "session_id": s.id,
                "routine": s.routine_name,
                "date": s.started_at.strftime("%Y-%m-%d %H:%M:%S"),
                "exercise": st.exercise_type,
                "set_number": st.set_number,
                "completed_reps": st.completed_reps,
                "duration_seconds": st.duration_seconds,
                "avg_form_score": st.avg_form_score,
                "calories": st.calories,
            })

    if format == "json":
        return {"username": current_user.username, "workouts": rows}

    buf = io.StringIO()
    fieldnames = [
        "session_id", "routine", "date", "exercise",
        "set_number", "completed_reps", "duration_seconds", "avg_form_score", "calories",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=fitphile_{current_user.username}.csv"},
    )
