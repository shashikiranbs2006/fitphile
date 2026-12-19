"""Authentication helpers: bcrypt password hashing, JWT cookies, and current user lookup."""

from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from fastapi import Cookie, Depends, Response
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import User


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(user_id: int, username: str) -> str:
    """Create a signed JWT for the given user."""
    settings = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "username": username,
        "iat": now,
        "exp": now + timedelta(hours=settings.session_expire_hours),
    }
    return jwt.encode(payload, settings.secret_key, algorithm="HS256")


def decode_access_token(token: str) -> dict | None:
    """Decode and validate a JWT; return payload dict or None if invalid/expired."""
    settings = get_settings()
    try:
        return jwt.decode(token, settings.secret_key, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def set_session_cookie(response: Response, user: User) -> str:
    """Attach an HTTP-only signed JWT cookie to the response."""
    settings = get_settings()
    token = create_access_token(user.id, user.username)
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=settings.session_expire_hours * 3600,
    )
    return token


def clear_session_cookie(response: Response) -> None:
    """Remove the session cookie."""
    settings = get_settings()
    response.delete_cookie(key=settings.session_cookie_name)


def get_current_user(
    db: Session = Depends(get_db),
    fitphile_session: str | None = Cookie(default=None),
) -> User:
    """
    Resolve the authenticated user from the session cookie.
    Falls back to the default Guest demo account if unauthenticated so first-time
    visitors can explore the app immediately.
    """
    if fitphile_session:
        payload = decode_access_token(fitphile_session)
        if payload and payload.get("sub"):
            user = db.query(User).filter(User.id == int(payload["sub"])).first()
            if user:
                return user

    guest = db.query(User).filter(User.username == "Guest").first()
    if not guest:
        guest = User(
            username="Guest",
            email="guest@fitphile.local",
            password_hash=hash_password("guest-demo"),
            is_guest=True,
        )
        db.add(guest)
        db.commit()
        db.refresh(guest)
    return guest
