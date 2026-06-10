from __future__ import annotations

import json
from pathlib import Path

from backend.app.config import Settings
from backend.app.schemas.retrieval_schema import RetrievedContext, RetrievedChunk


class PromptService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.prompts_dir = settings.backend_root / "app" / "prompts"

    def system_prompt(self) -> str:
        return self._read_prompt("system_prompt.txt")

    def build_user_prompt(self, *, question: str, retrieval: RetrievedContext) -> str:
        template = self._read_prompt("answer_prompt.txt")
        return template.format(
            question=question,
            route_context=self._format_route_context(retrieval),
            context=self._format_context(retrieval.chunks),
        )

    def _format_route_context(self, retrieval: RetrievedContext) -> str:
        raw = retrieval.raw or {}
        payload = {
            "route": retrieval.route.model_dump() if hasattr(retrieval.route, "model_dump") else retrieval.route.dict(),
            "analysis": raw.get("analysis") or {},
            "query_plan": raw.get("query_plan") or {},
            "structured_results": raw.get("structured_results") or {},
            "coverage": raw.get("coverage") or {},
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            urls = chunk.metadata.get("source_urls") or []
            if isinstance(urls, str):
                urls = [urls]
            source_url = chunk.metadata.get("source_url")
            if source_url and source_url not in urls:
                urls.append(source_url)
            source_text = ", ".join(str(url) for url in urls if url) or "repo metadata only"
            blocks.append(
                "\n".join(
                    [
                        f"[{idx}] chunk_id: {chunk.chunk_id}",
                        f"title: {chunk.title}",
                        f"chunk_type: {chunk.chunk_type}",
                        f"score: {chunk.score:.6f}",
                        f"sources: {source_text}",
                        "content:",
                        chunk.content,
                    ]
                )
            )
        return "\n\n---\n\n".join(blocks)

    def _read_prompt(self, name: str) -> str:
        path = self.prompts_dir / name
        return path.read_text(encoding="utf-8")
