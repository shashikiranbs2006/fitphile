"""FastAPI application factory, page routes, and static asset mounting."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.auth import get_current_user
from backend.config import get_settings
from backend.database import init_db
from backend.models import User
from backend.routers import analytics, auth, habits, workouts, ws
from trackers.registry import normalize_exercise_name

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema and default Guest user on startup."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Construct and configure the Fitphile FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description="Real-time biomechanical workout tracking, form scoring, and daily habit analytics.",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

    app.include_router(auth.router)
    app.include_router(workouts.router)
    app.include_router(habits.router)
    app.include_router(analytics.router)
    app.include_router(ws.router)

    @app.get("/health", tags=["ops"])
    def health_check():
        return {"status": "ok", "service": "fitphile", "version": "2.0.0"}

    @app.get("/", response_class=HTMLResponse)
    def home_page(request: Request, current_user: User = Depends(get_current_user)):
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={"active_user": current_user, "page": "dashboard"},
        )

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard_page(request: Request, current_user: User = Depends(get_current_user)):
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={"active_user": current_user, "page": "dashboard"},
        )

    @app.get("/workout/{exercise}", response_class=HTMLResponse)
    def workout_page(
        request: Request,
        exercise: str,
        routine: str | None = None,
        current_user: User = Depends(get_current_user),
    ):
        try:
            canonical = normalize_exercise_name(exercise)
        except ValueError:
            return RedirectResponse(url="/dashboard", status_code=302)

        return templates.TemplateResponse(
            request=request,
            name="workout.html",
            context={
                "active_user": current_user,
                "exercise": exercise.lower(),
                "canonical_exercise": canonical,
                "routine_id": routine or "",
                "page": "workout",
            },
        )

    @app.get("/habits", response_class=HTMLResponse)
    def habits_page(request: Request, current_user: User = Depends(get_current_user)):
        return templates.TemplateResponse(
            request=request,
            name="habits.html",
            context={"active_user": current_user, "page": "habits"},
        )

    @app.get("/history", response_class=HTMLResponse)
    def history_page(request: Request, current_user: User = Depends(get_current_user)):
        return templates.TemplateResponse(
            request=request,
            name="history.html",
            context={"active_user": current_user, "page": "history"},
        )

    @app.get("/account", response_class=HTMLResponse)
    def account_page(request: Request, current_user: User = Depends(get_current_user)):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"active_user": current_user, "page": "account"},
        )

    return app


app = create_app()
