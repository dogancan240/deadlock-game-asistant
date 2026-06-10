from __future__ import annotations

from dataclasses import replace

from backend.app.config import Settings
from backend.app.guardrails.input_guardrail import InputGuardrail
from backend.app.services.moderation_service import ModerationService
from backend.app.services.openai_service import ModerationOutcome, OpenAIService


class FakeOpenAIService(OpenAIService):
    def moderate_text(self, text: str) -> ModerationOutcome:
        return ModerationOutcome(flagged=False, skipped=True, error="test")


def make_guardrail(max_input_chars: int = 100) -> InputGuardrail:
    settings = replace(
        Settings.from_env(),
        enable_openai_moderation=False,
        max_input_chars=max_input_chars,
        max_repeated_token_count=4,
    )
    return InputGuardrail(settings, ModerationService(FakeOpenAIService(settings)))


def test_empty_input_blocks() -> None:
    decision = make_guardrail().check("   ")
    assert decision.status == "block"


def test_too_long_input_blocks() -> None:
    decision = make_guardrail(max_input_chars=5).check("this is too long")
    assert decision.status == "block"


def test_repeated_token_spam_blocks() -> None:
    decision = make_guardrail().check("souls souls souls souls souls souls")
    assert decision.status == "block"


def test_normal_input_passes() -> None:
    decision = make_guardrail().check("How should I farm souls safely?")
    assert decision.status == "pass"


def test_no_word_symbol_input_blocks() -> None:
    decision = make_guardrail().check("????")
    assert decision.status == "block"


def test_no_word_numeric_input_blocks() -> None:
    decision = make_guardrail().check("123456")
    assert decision.status == "block"


def test_script_like_input_blocks() -> None:
    decision = make_guardrail().check("<script>alert('xss')</script>")
    assert decision.status == "block"


def test_repeated_character_spam_blocks() -> None:
    decision = make_guardrail(max_input_chars=600).check("A" * 500)
    assert decision.status == "block"
