from __future__ import annotations

from backend.app.config import Settings
from backend.app.rag_adapter.v2_pipeline_adapter import V2PipelineAdapter
from backend.app.schemas.retrieval_schema import RetrievedContext


class RetrievalService:
    def __init__(self, settings: Settings, adapter: V2PipelineAdapter | None = None) -> None:
        self.settings = settings
        self.adapter = adapter or V2PipelineAdapter(settings)

    def retrieve(self, query: str, *, top_k: int | None = None) -> RetrievedContext:
        return self.adapter.retrieve(query, top_k=top_k)

