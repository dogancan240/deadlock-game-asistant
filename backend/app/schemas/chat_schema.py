from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User question for the Deadlock RAG assistant.")
    top_k: int = Field(5, ge=1, le=10, description="Number of chunks and sources to return.")
    include_debug: bool = Field(False, description="Include raw retrieval/debug payload in the response.")
    conversation_id: int | None = Field(None, ge=1, description="Existing conversation to append to.")
