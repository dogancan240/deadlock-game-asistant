from __future__ import annotations

from backend.app.config import Settings
from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.schemas.retrieval_schema import RouteInfo, SourceCitation
from backend.app.services.moderation_service import ModerationService


class OutputGuardrail:
    def __init__(self, settings: Settings, moderation_service: ModerationService) -> None:
        self.settings = settings
        self.moderation_service = moderation_service

    def check(
        self,
        answer: str,
        sources: list[SourceCitation],
        route: RouteInfo | None = None,
    ) -> GuardrailDecision:
        if not answer.strip():
            return GuardrailDecision.block("output", "model returned an empty answer")
        if not sources:
            return GuardrailDecision.block("output", "final answer has no sources")

        moderation = self.moderation_service.check_text(answer, stage="output_moderation")
        if moderation.blocked:
            return moderation

        if self.settings.require_inline_citations:
            if not any(source.chunk_id and source.chunk_id in answer for source in sources):
                return GuardrailDecision.block("output", "answer is missing required inline chunk citations")

        if route and route.answerability == "answerable" and _has_partial_status_text(answer):
            return GuardrailDecision.warn(
                "output",
                "answer contains partial/insufficient-context wording while route is answerable",
                answerability=route.answerability,
            )

        return GuardrailDecision.pass_("output", "output passed source and moderation checks")


def _has_partial_status_text(answer: str) -> bool:
    text = " ".join((answer or "").casefold().split())
    markers = [
        "partial answer",
        "not enough context",
        "what is missing",
        "cannot provide exact",
        "can't provide exact",
        "unknown hero",
        "unknown opponent",
    ]
    return any(marker in text for marker in markers)
