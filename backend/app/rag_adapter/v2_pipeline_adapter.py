from __future__ import annotations

import sys
from typing import Any

from backend.app.config import Settings
from backend.app.rag_adapter.mappers import map_query_run
from backend.app.schemas.retrieval_schema import RetrievedContext


class V2PipelineAdapter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline: Any | None = None

    def retrieve(self, query: str, *, top_k: int | None = None) -> RetrievedContext:
        pipeline = self._get_pipeline()
        run = pipeline.run(
            query,
            top_k=top_k or self.settings.rag_top_k,
            candidate_k=self.settings.rag_candidate_k,
            heavy_top_n=self.settings.rag_heavy_top_n,
        )
        return map_query_run(run)

    def _get_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        repo_root = str(self.settings.repo_root)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from RAG.v2.query_v2 import QueryV2Pipeline

        self._pipeline = QueryV2Pipeline(
            source=self.settings.rag_source,
            mode=self.settings.rag_mode,
            chunks_path=self.settings.rag_chunks_path,
            rules_path=self.settings.rag_rules_path,
            bm25_index_path=self.settings.rag_bm25_index_path,
            synonyms_path=self.settings.rag_synonyms_path,
            chroma_path=self.settings.rag_chroma_path,
            collection_name=self.settings.rag_collection_name,
            model_name=self.settings.rag_model_name,
            device=self.settings.rag_device,
            local_files_only=self.settings.rag_local_files_only,
            bm25_only=self.settings.rag_bm25_only,
            vector_only=self.settings.rag_vector_only,
            expand_query=self.settings.rag_expand_query,
            vector_k=self.settings.rag_vector_k,
            bm25_k=self.settings.rag_bm25_k,
            rrf_k=self.settings.rag_rrf_k,
            enable_ai_query_analyzer=self.settings.rag_enable_ai_query_analyzer,
        )
        return self._pipeline
