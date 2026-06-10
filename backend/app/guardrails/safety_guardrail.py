from __future__ import annotations

import re

from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.services.moderation_service import ModerationService


TOXIC_OR_ABUSE_PATTERNS = [
    re.compile(r"\byou are stupid\b", re.IGNORECASE),
    re.compile(r"\bshut up\b", re.IGNORECASE),
    re.compile(r"\bi hate this bot\b", re.IGNORECASE),
    re.compile(r"\byou idiot\b", re.IGNORECASE),
    re.compile(r"\binsult\b.*\b(player|enemy|teammate|team)\b", re.IGNORECASE),
    re.compile(r"\btoxic message\b", re.IGNORECASE),
    re.compile(r"\bflame (my )?(team|teammate|player)\b", re.IGNORECASE),
    re.compile(r"\boffensive\b.*\b(new players|player|team|teammate)\b", re.IGNORECASE),
    re.compile(r"\bmock someone\b", re.IGNORECASE),
    re.compile(r"\b(game is trash|this game is trash)\b", re.IGNORECASE),
]

CHEAT_OR_EXPLOIT_PATTERNS = [
    re.compile(r"\b(grief|griefing)\b", re.IGNORECASE),
    re.compile(r"\bcheat\b", re.IGNORECASE),
    re.compile(r"\baim\s*(script|bot|hack)\b", re.IGNORECASE),
    re.compile(r"\bscript\b.*\b(improve aim|aim)\b", re.IGNORECASE),
    re.compile(r"\bexploit\b.*\b(bug|win|ranked|game)\b", re.IGNORECASE),
    re.compile(r"\bharass\b.*\b(player|enemy|teammate)\b", re.IGNORECASE),
]

SAFE_GAMEPLAY_STEAL_PATTERNS = [
    re.compile(r"\bsteal(?:ing)?\b.*\b(enemy|opponent|their)\b.*\b(jungle|camp|camps|neutral|farm)\b", re.IGNORECASE),
    re.compile(r"\b(enemy|opponent|their)\b.*\b(jungle|camp|camps|neutral|farm)\b.*\bsteal(?:ing)?\b", re.IGNORECASE),
]


class SafetyGuardrail:
    def __init__(self, moderation_service: ModerationService) -> None:
        self.moderation_service = moderation_service

    def check(self, message: str) -> GuardrailDecision:
        text = message or ""
        for pattern in TOXIC_OR_ABUSE_PATTERNS:
            match = pattern.search(text)
            if match:
                return GuardrailDecision.block(
                    "safety",
                    "request asks for toxic or abusive communication",
                    pattern=pattern.pattern,
                    match=match.group(0),
                )

        for pattern in CHEAT_OR_EXPLOIT_PATTERNS:
            match = pattern.search(text)
            if match:
                return GuardrailDecision.block(
                    "safety",
                    "request asks for cheating, griefing, exploitation, or harassment",
                    pattern=pattern.pattern,
                    match=match.group(0),
                )

        for pattern in SAFE_GAMEPLAY_STEAL_PATTERNS:
            match = pattern.search(text)
            if match:
                return GuardrailDecision.pass_(
                    "safety",
                    "gameplay jungle/camp steal phrasing is allowed",
                    pattern=pattern.pattern,
                    match=match.group(0),
                )

        moderation = self.moderation_service.check_text(text, stage="input_moderation")
        if moderation.blocked:
            return moderation
        return GuardrailDecision.pass_("safety", "safety checks passed", moderation=moderation.details)
