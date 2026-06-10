from __future__ import annotations

from dataclasses import replace

from backend.app.config import Settings
from backend.app.guardrails.output_guardrail import OutputGuardrail
from backend.app.schemas.retrieval_schema import RouteInfo, SourceCitation
from backend.app.services.moderation_service import ModerationService
from backend.app.services.openai_service import ModerationOutcome, OpenAIService


class FakeOpenAIService(OpenAIService):
    def moderate_text(self, text: str) -> ModerationOutcome:
        return ModerationOutcome(flagged=False, skipped=True, error="test")


def make_guardrail(require_inline_citations: bool = False) -> OutputGuardrail:
    settings = replace(
        Settings.from_env(),
        enable_openai_moderation=False,
        require_inline_citations=require_inline_citations,
    )
    return OutputGuardrail(settings, ModerationService(FakeOpenAIService(settings)))


def test_empty_answer_blocks() -> None:
    decision = make_guardrail().check("", [SourceCitation(chunk_id="chunk-1")])
    assert decision.status == "block"


def test_missing_sources_blocks() -> None:
    decision = make_guardrail().check("Farm safely.", [])
    assert decision.status == "block"


def test_answer_with_sources_passes() -> None:
    decision = make_guardrail().check("Farm safely.", [SourceCitation(chunk_id="chunk-1")])
    assert decision.status == "pass"


def test_inline_citation_requirement_blocks_when_missing() -> None:
    decision = make_guardrail(require_inline_citations=True).check(
        "Farm safely.",
        [SourceCitation(chunk_id="chunk-1")],
    )
    assert decision.status == "block"


def test_answerable_route_warns_on_partial_status_text() -> None:
    decision = make_guardrail().check(
        "I can only give a partial answer because the enemy hero is unknown.",
        [SourceCitation(chunk_id="chunk-1")],
        RouteInfo(query_type="matchup_advice", answerability="answerable"),
    )

    assert decision.status == "warn"
