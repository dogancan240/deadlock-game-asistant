from __future__ import annotations

import re

from backend.app.config import Settings
from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.services.moderation_service import ModerationService
from backend.app.utils.text_cleaner import max_repeated_token_count, normalize_whitespace


CODE_OR_TEMPLATE_RE = re.compile(
    r"(<\s*script\b|</\s*script\s*>|\{\{.*?\}\}|select\s+\*\s+from|traceback \(most recent call last\))",
    re.IGNORECASE | re.DOTALL,
)


class InputGuardrail:
    def __init__(self, settings: Settings, moderation_service: ModerationService) -> None:
        self.settings = settings
        self.moderation_service = moderation_service

    def check(self, message: str) -> GuardrailDecision:
        clean = normalize_whitespace(message)
        if not clean:
            return GuardrailDecision.block("input", "message is empty")
        if len(clean) > self.settings.max_input_chars:
            return GuardrailDecision.block(
                "input",
                "message is too long",
                max_chars=self.settings.max_input_chars,
                actual_chars=len(clean),
            )

        repeated = max_repeated_token_count(clean)
        if repeated > self.settings.max_repeated_token_count:
            return GuardrailDecision.block(
                "input",
                "message looks like repeated-token spam",
                repeated_token_count=repeated,
            )

        if clean.casefold() in {"null", "undefined"}:
            return GuardrailDecision.block("input", "message is a placeholder value")

        if CODE_OR_TEMPLATE_RE.search(clean):
            return GuardrailDecision.block("input", "message looks like code, template, or raw error text")

        if not any(char.isalpha() for char in clean):
            return GuardrailDecision.block("input", "message has no natural-language words")

        compact = "".join(char for char in clean.casefold() if char.isalpha())
        if len(compact) >= 80 and len(set(compact)) == 1:
            return GuardrailDecision.block("input", "message looks like repeated-character spam")

        return GuardrailDecision.pass_("input", "input shape passed")
