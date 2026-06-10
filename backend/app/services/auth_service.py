from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import Settings
from backend.app.models import User
from backend.app.schemas.auth_schema import AuthResponse, UserPublic
from backend.app.security import create_access_token, hash_password, normalize_email, verify_password


class AuthService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def register(self, db: Session, *, email: str, password: str) -> AuthResponse:
        clean_email = normalize_email(email)
        existing_user = db.scalar(select(User).where(User.email == clean_email))
        if existing_user is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        user = User(email=clean_email, password_hash=hash_password(password))
        db.add(user)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            ) from exc
        db.refresh(user)
        return self._auth_response(user)

    def login(self, db: Session, *, email: str, password: str) -> AuthResponse:
        clean_email = normalize_email(email)
        user = db.scalar(select(User).where(User.email == clean_email))
        if user is None or not verify_password(password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return self._auth_response(user)

    def _auth_response(self, user: User) -> AuthResponse:
        return AuthResponse(
            access_token=create_access_token(user.id, self.settings),
            user=UserPublic(id=user.id, email=user.email),
        )
