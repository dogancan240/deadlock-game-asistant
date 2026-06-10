from __future__ import annotations

from pydantic import BaseModel, EmailStr, Field, field_validator

from backend.app.security import PASSWORD_RULE_MESSAGE, password_validation_error


class UserPublic(BaseModel):
    id: int
    email: EmailStr


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if password_validation_error(value):
            raise ValueError(PASSWORD_RULE_MESSAGE)
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic
