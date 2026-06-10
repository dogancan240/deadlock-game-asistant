from __future__ import annotations

from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.schemas.retrieval_schema import RetrievedContext


REQUIRED_PROMPT_MARKERS = [
    "RAG-only",
    "Do not invent",
    "source",
    "refuse",
]


class SystemPromptGuardrail:
    def check(self, *, system_prompt: str, retrieval: RetrievedContext) -> GuardrailDecision:
        if not retrieval.chunks:
            return GuardrailDecision.block("system_prompt", "cannot build prompt without retrieval context")
        missing = [marker for marker in REQUIRED_PROMPT_MARKERS if marker.casefold() not in system_prompt.casefold()]
        if missing:
            return GuardrailDecision.block("system_prompt", "system prompt is missing required safety markers", missing=missing)
        return GuardrailDecision.pass_("system_prompt", "system prompt contains RAG-only safety markers")

