from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.schemas.retrieval_schema import RouteInfo, SourceCitation


class ModelInfo(BaseModel):
    provider: str = "openai"
    model: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    route: RouteInfo = Field(default_factory=RouteInfo)
    guardrails: list[GuardrailDecision] = Field(default_factory=list)
    llm_called: bool = False
    model: ModelInfo
    debug: dict[str, Any] | None = None
    conversation_id: int | None = None
