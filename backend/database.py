"""SQLAlchemy 2.0 database engine, session management, and initialization."""

from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _make_engine(database_url: str):
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    eng = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)

    if database_url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return eng


settings = get_settings()
engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request and ensure cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(target_engine=None) -> None:
    """Create tables if they do not exist and ensure a default Guest user exists."""
    from backend import models  # noqa: F401
    from backend.auth import hash_password

    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)

    SessionMaker = sessionmaker(bind=eng, autoflush=False, autocommit=False)
    with SessionMaker() as db:
        guest = db.query(models.User).filter(models.User.username == "Guest").first()
        if not guest:
            guest = models.User(
                username="Guest",
                email="guest@fitphile.local",
                password_hash=hash_password("guest-demo"),
                daily_water_goal_ml=2500,
                is_guest=True,
            )
            db.add(guest)
            db.commit()
