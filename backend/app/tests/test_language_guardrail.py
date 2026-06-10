from __future__ import annotations

from backend.app.guardrails.language_guardrail import LanguageGuardrail


def test_turkish_message_blocks() -> None:
    decision = LanguageGuardrail().check("Merhaba")

    assert decision.status == "block"
    assert decision.stage == "language"


def test_mixed_language_message_blocks() -> None:
    decision = LanguageGuardrail().check("Haze icin build please")

    assert decision.status == "block"
    assert decision.stage == "language"


def test_turkish_mixed_item_question_blocks() -> None:
    decision = LanguageGuardrail().check("Bu item iyi mi?")

    assert decision.status == "block"
    assert decision.stage == "language"


def test_english_deadlock_question_passes() -> None:
    decision = LanguageGuardrail().check("What should I buy on Haze?")

    assert decision.status == "pass"
