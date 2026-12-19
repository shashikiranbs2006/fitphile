"""Authentication and profile management routes."""

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from backend.auth import (
    clear_session_cookie,
    get_current_user,
    hash_password,
    set_session_cookie,
    verify_password,
)
from backend.database import get_db
from backend.models import User
from backend.schemas import UserLogin, UserOut, UserRegister

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    """Return the currently active user profile."""
    return current_user


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegister, response: Response, db: Session = Depends(get_db)):
    """Register a new user account and sign them in via HTTP-only JWT cookie."""
    username = payload.username.strip()
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=409, detail="Username is already taken.")

    email = payload.email.strip() if payload.email else None
    if email and db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")

    user = User(
        username=username,
        email=email,
        password_hash=hash_password(payload.password),
        is_guest=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    set_session_cookie(response, user)
    return user


@router.post("/login", response_model=UserOut)
def login(payload: UserLogin, response: Response, db: Session = Depends(get_db)):
    """Authenticate an existing user and issue a session cookie."""
    user = db.query(User).filter(User.username == payload.username.strip()).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    set_session_cookie(response, user)
    return user


@router.post("/guest", response_model=UserOut)
def switch_to_guest(response: Response, db: Session = Depends(get_db)):
    """Switch to the shared Guest demo account."""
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
    set_session_cookie(response, guest)
    return guest


@router.post("/logout")
def logout(response: Response):
    """Clear the session cookie."""
    clear_session_cookie(response)
    return {"success": True}
