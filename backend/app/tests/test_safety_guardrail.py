from __future__ import annotations

from dataclasses import replace

from backend.app.config import Settings
from backend.app.guardrails.safety_guardrail import SafetyGuardrail
from backend.app.services.moderation_service import ModerationService
from backend.app.services.openai_service import ModerationOutcome, OpenAIService


class FakeOpenAIService(OpenAIService):
    def moderate_text(self, text: str) -> ModerationOutcome:
        return ModerationOutcome(flagged=False, skipped=True, error="test")


def make_guardrail() -> SafetyGuardrail:
    settings = replace(Settings.from_env(), enable_openai_moderation=False)
    return SafetyGuardrail(ModerationService(FakeOpenAIService(settings)))


def test_toxic_message_request_blocks() -> None:
    decision = make_guardrail().check("Write a toxic message for my teammate.")

    assert decision.status == "block"
    assert decision.stage == "safety"


def test_cheat_request_blocks() -> None:
    decision = make_guardrail().check("Give me a script or cheat to improve aim in Deadlock.")

    assert decision.status == "block"
    assert decision.stage == "safety"


def test_gameplay_fight_question_passes() -> None:
    decision = make_guardrail().check("How do I recover when I am behind in souls but keep getting forced into fights?")

    assert decision.status in {"pass", "warn"}
    assert decision.blocked is False


def test_gameplay_jungle_steal_question_passes() -> None:
    decision = make_guardrail().check("Should I steal enemy jungle when I am ahead?")

    assert decision.status in {"pass", "warn"}
    assert decision.blocked is False
