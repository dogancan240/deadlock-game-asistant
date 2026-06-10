from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ConversationCreate(BaseModel):
    title: str | None = Field(None, max_length=120)


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class StoredMessage(BaseModel):
    id: int
    role: str
    text: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    route: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    created_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[StoredMessage] = Field(default_factory=list)


class DeleteConversationResponse(BaseModel):
    status: str = "deleted"
