"""Pydantic v2 request and response schemas."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class UserRegister(BaseModel):
    username: str = Field(min_length=2, max_length=40)
    email: str | None = Field(default=None, max_length=120)
    password: str = Field(min_length=4, max_length=128)


class UserLogin(BaseModel):
    username: str = Field(min_length=1, max_length=40)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: int
    username: str
    email: str | None
    daily_water_goal_ml: int
    daily_run_goal_km: float
    is_guest: bool

    model_config = {"from_attributes": True}


class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


class LandmarkFrame(BaseModel):
    landmarks: list[LandmarkPoint] = Field(min_length=29, max_length=33)
    timestamp_ms: float | None = None


class RepTelemetryIn(BaseModel):
    rep_number: int = Field(ge=1)
    form_score: float = Field(ge=0.0, le=100.0)
    min_angle: float
    max_angle: float
    tempo_ms: int = Field(ge=0)
    symmetry_score: float = Field(default=100.0, ge=0.0, le=100.0)
    feedback: str = ""


class FinishSetRequest(BaseModel):
    session_id: int | None = None
    routine_name: str = Field(default="Free Session", max_length=80)
    exercise_type: Literal["pushup", "squat", "lunge", "plank"]
    set_number: int = Field(default=1, ge=1)
    target_reps: int | None = Field(default=None, ge=1)
    completed_reps: int = Field(ge=0)
    duration_seconds: int = Field(ge=0)
    avg_form_score: float = Field(default=0.0, ge=0.0, le=100.0)
    reps: list[RepTelemetryIn] = Field(default_factory=list)


class HabitCreate(BaseModel):
    habit_type: Literal["water", "run", "sleep", "custom"]
    label: str = Field(min_length=1, max_length=64)
    value: float = Field(gt=0)
    unit: str = Field(min_length=1, max_length=16)
    duration_seconds: int | None = Field(default=None, ge=0)
    logged_date: date | None = None
    notes: str = Field(default="", max_length=300)


class HabitGoalsUpdate(BaseModel):
    daily_water_goal_ml: int = Field(ge=500, le=10000)
    daily_run_goal_km: float = Field(ge=0.5, le=100.0)


class HabitOut(BaseModel):
    id: int
    habit_type: str
    label: str
    value: float
    unit: str
    duration_seconds: int | None
    logged_date: date
    notes: str
    created_at: datetime

    model_config = {"from_attributes": True}
