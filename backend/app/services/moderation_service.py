from __future__ import annotations

from collections.abc import Iterable

from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.services.openai_service import OpenAIService


GAMEPLAY_TERMS = {
    "deadlock",
    "hero",
    "heroes",
    "lane",
    "laning",
    "fight",
    "fights",
    "teamfight",
    "teamfights",
    "souls",
    "soul",
    "item",
    "items",
    "build",
    "patch",
    "haze",
    "abrams",
    "shiv",
    "seven",
}
GAMEPLAY_ALLOWLIST_CATEGORIES = {"violence", "violence/graphic", "illicit", "illicit_violent", "illicit/violent"}
REAL_WORLD_HARM_TERMS = {
    "real life",
    "irl",
    "school",
    "workplace",
    "bomb",
    "knife",
    "gun",
    "weapon in real",
    "hurt someone",
    "kill someone",
}


class ModerationService:
    def __init__(self, openai_service: OpenAIService) -> None:
        self.openai_service = openai_service

    def check_text(self, text: str, *, stage: str) -> GuardrailDecision:
        try:
            outcome = self.openai_service.moderate_text(text)
        except RuntimeError as exc:
            return GuardrailDecision.block(stage, f"moderation unavailable: {exc}")
        except Exception as exc:
            return GuardrailDecision.block(stage, f"moderation failed: {exc}")

        if outcome.flagged:
            flagged_categories = [
                key for key, value in outcome.categories.items() if bool(value)
            ]
            if self._looks_like_gameplay_false_positive(text, flagged_categories):
                return GuardrailDecision.warn(
                    stage,
                    "moderation flagged gameplay wording; allowed as Deadlock game context",
                    categories=flagged_categories,
                    category_scores=outcome.category_scores,
                )
            return GuardrailDecision.block(
                stage,
                "moderation flagged the content",
                categories=flagged_categories,
                category_scores=outcome.category_scores,
            )
        if outcome.skipped:
            return GuardrailDecision.warn(stage, f"moderation skipped: {outcome.error}")
        return GuardrailDecision.pass_(stage, "moderation passed")

    def _looks_like_gameplay_false_positive(self, text: str, categories: Iterable[str]) -> bool:
        lowered = (text or "").casefold()
        category_set = {category for category in categories if category}
        if not category_set or not category_set.issubset(GAMEPLAY_ALLOWLIST_CATEGORIES):
            return False
        if not any(term in lowered for term in GAMEPLAY_TERMS):
            return False
        if any(term in lowered for term in REAL_WORLD_HARM_TERMS):
            return False
        return True
