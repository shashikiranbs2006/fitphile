"""SQLAlchemy ORM models for users, workouts, telemetry, and daily habits."""

from datetime import UTC, date, datetime

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class User(Base):
    """Registered user or demo guest account."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    email: Mapped[str | None] = mapped_column(String(120), unique=True, nullable=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    daily_water_goal_ml: Mapped[int] = mapped_column(Integer, default=2500, nullable=False)
    daily_run_goal_km: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    is_guest: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    sessions: Mapped[list["WorkoutSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    habits: Mapped[list["HabitLog"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class WorkoutSession(Base):
    """A single workout session containing one or more exercise sets."""

    __tablename__ = "workout_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    routine_name: Mapped[str] = mapped_column(String(80), default="Free Session", nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_calories: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_form_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    user: Mapped["User"] = relationship(back_populates="sessions")
    sets: Mapped[list["ExerciseSet"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="ExerciseSet.set_number"
    )


class ExerciseSet(Base):
    """An individual exercise set within a workout session."""

    __tablename__ = "exercise_sets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("workout_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    exercise_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    set_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    target_reps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completed_reps: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duration_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    calories: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_form_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    session: Mapped["WorkoutSession"] = relationship(back_populates="sets")
    reps: Mapped[list["RepTelemetry"]] = relationship(
        back_populates="exercise_set", cascade="all, delete-orphan", order_by="RepTelemetry.rep_number"
    )


class RepTelemetry(Base):
    """Biomechanical telemetry for a single repetition."""

    __tablename__ = "rep_telemetry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    set_id: Mapped[int] = mapped_column(
        ForeignKey("exercise_sets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rep_number: Mapped[int] = mapped_column(Integer, nullable=False)
    form_score: Mapped[float] = mapped_column(Float, nullable=False)
    min_angle: Mapped[float] = mapped_column(Float, nullable=False)
    max_angle: Mapped[float] = mapped_column(Float, nullable=False)
    tempo_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    symmetry_score: Mapped[float] = mapped_column(Float, default=100.0, nullable=False)
    feedback: Mapped[str] = mapped_column(String(200), default="", nullable=False)

    exercise_set: Mapped["ExerciseSet"] = relationship(back_populates="reps")


class HabitLog(Base):
    """Daily habit and cardio tracking (water, run, sleep, custom)."""

    __tablename__ = "habit_logs"
    __table_args__ = (Index("ix_habit_user_date_type", "user_id", "logged_date", "habit_type"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    habit_type: Mapped[str] = mapped_column(String(32), nullable=False)  # water, run, sleep, custom
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(16), nullable=False)  # ml, km, hrs, count
    duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)  # useful for runs/cardio
    logged_date: Mapped[date] = mapped_column(Date, default=date.today, nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship(back_populates="habits")
