"""Analytics, personal records, and 7-day trend endpoints."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session, joinedload

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import User, WorkoutSession

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/summary")
def get_analytics_summary(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Aggregate workout volume, form quality, personal records, and 7-day trends."""
    sessions = (
        db.query(WorkoutSession)
        .options(joinedload(WorkoutSession.sets))
        .filter(WorkoutSession.user_id == current_user.id)
        .order_by(WorkoutSession.started_at.desc())
        .all()
    )

    total_sessions = len(sessions)
    total_reps = 0
    total_duration = 0
    total_calories = 0.0
    form_scores: list[float] = []

    prs = {
        "pushup_reps": 0,
        "squat_reps": 0,
        "lunge_reps": 0,
        "plank_seconds": 0,
        "best_form_score": 0.0,
    }

    today = date.today()
    day_buckets: dict[date, dict] = {
        today - timedelta(days=offset): {"reps": 0, "calories": 0.0, "scores": []}
        for offset in range(6, -1, -1)
    }

    active_dates: set[date] = set()

    for s in sessions:
        s_date = s.started_at.date()
        active_dates.add(s_date)
        total_calories += s.total_calories

        for st in s.sets:
            total_duration += st.duration_seconds
            if st.exercise_type != "plank":
                total_reps += st.completed_reps

            if st.avg_form_score > 0:
                form_scores.append(st.avg_form_score)
                prs["best_form_score"] = max(prs["best_form_score"], st.avg_form_score)

            if st.exercise_type == "pushup":
                prs["pushup_reps"] = max(prs["pushup_reps"], st.completed_reps)
            elif st.exercise_type == "squat":
                prs["squat_reps"] = max(prs["squat_reps"], st.completed_reps)
            elif st.exercise_type == "lunge":
                prs["lunge_reps"] = max(prs["lunge_reps"], st.completed_reps)
            elif st.exercise_type == "plank":
                prs["plank_seconds"] = max(prs["plank_seconds"], st.duration_seconds)

            if s_date in day_buckets:
                if st.exercise_type != "plank":
                    day_buckets[s_date]["reps"] += st.completed_reps
                day_buckets[s_date]["calories"] += st.calories
                if st.avg_form_score > 0:
                    day_buckets[s_date]["scores"].append(st.avg_form_score)

    # Consecutive workout streak up to today (or yesterday if not worked out yet today)
    streak = 0
    cursor = today if today in active_dates else today - timedelta(days=1)
    while cursor in active_dates:
        streak += 1
        cursor -= timedelta(days=1)

    weekly_series = [
        {
            "date": d.isoformat(),
            "label": d.strftime("%a"),
            "reps": bucket["reps"],
            "calories": round(bucket["calories"], 1),
            "avg_form_score": (
                round(sum(bucket["scores"]) / len(bucket["scores"]), 1)
                if bucket["scores"]
                else 0.0
            ),
        }
        for d, bucket in day_buckets.items()
    ]

    return {
        "total_sessions": total_sessions,
        "total_reps": total_reps,
        "total_duration_seconds": total_duration,
        "total_calories": round(total_calories, 1),
        "avg_form_score": round(sum(form_scores) / len(form_scores), 1) if form_scores else 0.0,
        "workout_streak_days": streak,
        "personal_records": prs,
        "weekly_series": weekly_series,
    }
