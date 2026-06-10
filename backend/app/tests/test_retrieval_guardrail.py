from __future__ import annotations

from dataclasses import replace

from backend.app.config import Settings
from backend.app.guardrails.retrieval_guardrail import RetrievalGuardrail
from backend.app.schemas.retrieval_schema import RetrievedChunk, RetrievedContext, RouteInfo, SourceCitation


def make_guardrail() -> RetrievalGuardrail:
    return RetrievalGuardrail(replace(Settings.from_env(), retrieval_min_score=0.1))


def test_unsupported_answerability_blocks() -> None:
    retrieval = RetrievedContext(
        query="pizza",
        route=RouteInfo(query_type="unsupported", answerability="unsupported", evidence_status="blocked"),
    )
    decision = make_guardrail().check(retrieval)
    assert decision.status == "block"


def test_good_retrieval_passes() -> None:
    retrieval = RetrievedContext(
        query="farm souls",
        route=RouteInfo(query_type="macro", answerability="answerable", evidence_status="pass"),
        sources=[SourceCitation(chunk_id="chunk-1", title="Farm", chunk_type="macro_strategy", score=0.4)],
        chunks=[RetrievedChunk(chunk_id="chunk-1", title="Farm", chunk_type="macro_strategy", score=0.4, content="Farm safely.")],
    )
    decision = make_guardrail().check(retrieval)
    assert decision.status == "pass"

