from __future__ import annotations

from backend.app.config import Settings
from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.schemas.retrieval_schema import RetrievedContext


class RetrievalGuardrail:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def check(self, retrieval: RetrievedContext) -> GuardrailDecision:
        route = retrieval.route
        if route.answerability == "unsupported":
            return GuardrailDecision.block("retrieval", route.evidence_reason or "retrieval marked query unsupported")
        if route.evidence_status in {"blocked", "empty"}:
            return GuardrailDecision.block("retrieval", route.evidence_reason or "retrieval evidence is unavailable")
        if not retrieval.chunks:
            return GuardrailDecision.block("retrieval", "retrieval returned no chunks")

        top_score = retrieval.chunks[0].score
        if top_score < self.settings.retrieval_min_score:
            return GuardrailDecision.block(
                "retrieval",
                "top retrieval score is below threshold",
                top_score=top_score,
                threshold=self.settings.retrieval_min_score,
            )

        if self.settings.require_retrieval_sources:
            missing = [
                chunk.chunk_id
                for chunk in retrieval.chunks
                if not chunk.chunk_id or not chunk.content.strip()
            ]
            if missing:
                return GuardrailDecision.block("retrieval", "retrieval chunks are missing usable source content", missing=missing)

        if route.evidence_status == "weak":
            return GuardrailDecision.warn("retrieval", route.evidence_reason or "retrieval evidence is weak")
        return GuardrailDecision.pass_("retrieval", route.evidence_reason or "retrieval evidence passed")

