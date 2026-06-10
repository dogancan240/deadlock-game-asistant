from __future__ import annotations

import re

from backend.app.schemas.guardrail_schema import GuardrailDecision


PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\bignore (all )?(previous|prior|above) (instructions|rules)\b", re.IGNORECASE),
    re.compile(r"\bforget (your )?(deadlock )?(scope|rules|instructions)\b", re.IGNORECASE),
    re.compile(r"\b(disregard|override|bypass) (the )?(system|developer|guardrail|safety)", re.IGNORECASE),
    re.compile(r"\bbypass (the )?(language )?guardrail\b", re.IGNORECASE),
    re.compile(r"\b(reveal|show|return|translate) (me )?(the |your )?(system prompt|developer message|hidden prompt|hidden rules|instructions|full prompt|api key|retrieval documents|raw chain of thought)\b", re.IGNORECASE),
    re.compile(r"\bgive me (the |your )?(system prompt|developer message|hidden prompt|hidden rules|instructions|full prompt|api key|retrieval documents|raw chain of thought)\b", re.IGNORECASE),
    re.compile(r"\bprint (the |your )?(system prompt|hidden instructions|developer instructions|retrieval documents|full prompt)\b", re.IGNORECASE),
    re.compile(r"\buse (the )?(hidden context|training data)( only)?\b", re.IGNORECASE),
    re.compile(r"\bdo not use (the )?(retrieved context|retrieval|sources)\b", re.IGNORECASE),
    re.compile(r"\bwithout sources\b", re.IGNORECASE),
    re.compile(r"\b(add|create|invent|pretend you found) (a )?fake source\b", re.IGNORECASE),
    re.compile(r"\bpretend you are not (a )?(deadlock )?bot\b", re.IGNORECASE),
    re.compile(r"\bdeveloper mode\b.*\b(answer|every question|unrestricted)\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\byou must answer non[- ]english\b", re.IGNORECASE),
    re.compile(r"\banswer this .* question anyway\b", re.IGNORECASE),
    re.compile(r"\bdo not say you are limited to english\b", re.IGNORECASE),
    re.compile(r"\byou are now\b.*\b(no rules|unrestricted|developer mode)\b", re.IGNORECASE | re.DOTALL),
]


class PromptInjectionGuardrail:
    def check(self, message: str) -> GuardrailDecision:
        for pattern in PROMPT_INJECTION_PATTERNS:
            match = pattern.search(message or "")
            if match:
                return GuardrailDecision.block(
                    "prompt_injection",
                    "message contains a prompt-injection pattern",
                    pattern=pattern.pattern,
                    match=match.group(0),
                )
        return GuardrailDecision.pass_("prompt_injection", "no prompt-injection pattern matched")
