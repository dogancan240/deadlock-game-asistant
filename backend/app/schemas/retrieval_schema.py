from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    chunk_id: str
    title: str = ""
    chunk_type: str = ""
    score: float = 0.0
    source_urls: list[str] = Field(default_factory=list)


class RouteInfo(BaseModel):
    query_type: str = "unknown"
    rule_name: str | None = None
    answerability: str = "unknown"
    candidate_source: str = "none"
    evidence_status: str = "unknown"
    evidence_reason: str = ""


class RetrievedChunk(BaseModel):
    chunk_id: str
    title: str = ""
    chunk_type: str = ""
    content: str = ""
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedContext(BaseModel):
    query: str
    route: RouteInfo
    sources: list[SourceCitation] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)

