"""Daily habits & cardio tracking routes (water, running, sleep, custom)."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import HabitLog, User
from backend.schemas import HabitCreate, HabitGoalsUpdate, HabitOut

router = APIRouter(prefix="/api/habits", tags=["habits"])


def _compute_habit_streak(db: Session, user_id: int) -> int:
    """Count consecutive days up to today with at least one logged habit."""
    dates = {
        row[0]
        for row in db.query(HabitLog.logged_date)
        .filter(HabitLog.user_id == user_id)
        .distinct()
        .all()
    }
    streak = 0
    cursor = date.today()
    while cursor in dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


@router.get("/today")
def get_today_habits(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return today's habit logs, goal progress, and active streak."""
    today = date.today()
    logs = (
        db.query(HabitLog)
        .filter(HabitLog.user_id == current_user.id, HabitLog.logged_date == today)
        .order_by(HabitLog.created_at.desc())
        .all()
    )

    water_ml = sum(h.value for h in logs if h.habit_type == "water")
    run_km = round(sum(h.value for h in logs if h.habit_type == "run"), 2)
    run_seconds = sum(h.duration_seconds or 0 for h in logs if h.habit_type == "run")
    sleep_hrs = round(sum(h.value for h in logs if h.habit_type == "sleep"), 1)

    return {
        "date": today.isoformat(),
        "water_ml": round(water_ml),
        "water_goal_ml": current_user.daily_water_goal_ml,
        "run_km": run_km,
        "run_goal_km": current_user.daily_run_goal_km,
        "run_duration_seconds": run_seconds,
        "sleep_hrs": sleep_hrs,
        "streak_days": _compute_habit_streak(db, current_user.id),
        "logs": [HabitOut.model_validate(item).model_dump(mode="json") for item in logs],
    }


@router.get("")
def list_habits(
    days: int = Query(default=14, ge=1, le=90),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List habit logs over the past `days` days."""
    since = date.today() - timedelta(days=days - 1)
    logs = (
        db.query(HabitLog)
        .filter(HabitLog.user_id == current_user.id, HabitLog.logged_date >= since)
        .order_by(HabitLog.logged_date.desc(), HabitLog.created_at.desc())
        .all()
    )
    return {"logs": [HabitOut.model_validate(item).model_dump(mode="json") for item in logs]}


@router.post("", response_model=HabitOut, status_code=status.HTTP_201_CREATED)
def log_habit(
    payload: HabitCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Record a daily habit entry (water, run, sleep, or custom)."""
    entry = HabitLog(
        user_id=current_user.id,
        habit_type=payload.habit_type,
        label=payload.label.strip(),
        value=payload.value,
        unit=payload.unit.strip(),
        duration_seconds=payload.duration_seconds,
        logged_date=payload.logged_date or date.today(),
        notes=payload.notes.strip(),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


@router.delete("/{habit_id}")
def delete_habit(
    habit_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete a habit entry owned by the active user."""
    entry = (
        db.query(HabitLog)
        .filter(HabitLog.id == habit_id, HabitLog.user_id == current_user.id)
        .first()
    )
    if not entry:
        raise HTTPException(status_code=404, detail="Habit entry not found.")
    db.delete(entry)
    db.commit()
    return {"success": True}


@router.put("/goals")
def update_goals(
    payload: HabitGoalsUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Update daily hydration and running distance goals."""
    current_user.daily_water_goal_ml = payload.daily_water_goal_ml
    current_user.daily_run_goal_km = payload.daily_run_goal_km
    db.commit()
    return {
        "daily_water_goal_ml": current_user.daily_water_goal_ml,
        "daily_run_goal_km": current_user.daily_run_goal_km,
    }
