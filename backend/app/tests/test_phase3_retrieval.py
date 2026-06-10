from __future__ import annotations

import pytest

from RAG.v2.entity_resolver import EntityResolver
from RAG.v2.query_v2 import QueryV2Pipeline
from RAG.v2.retrieval.decision_rules import ChunkStore, DecisionRules
from backend.app.rag_adapter.mappers import classify_query_type
from backend.app.schemas.retrieval_schema import RetrievedChunk


@pytest.fixture(scope="module")
def rules() -> DecisionRules:
    return DecisionRules(chunk_store=ChunkStore.load())


@pytest.mark.parametrize(
    ("query", "hero_id"),
    [
        ("What is weakness of shiv?", "hero:shiv"),
        ("What is weakness of rem?", "hero:rem"),
        ("What is weakness of abrams?", "hero:abrams"),
    ],
)
def test_named_hero_weakness_uses_exact_hero_profile(rules: DecisionRules, query: str, hero_id: str) -> None:
    result = rules.apply(query, top_k=5)

    assert result.matched is True
    assert result.rule_name == "entity_definition"
    assert result.results
    top = result.results[0]
    assert top.chunk_type == "hero_profile"
    assert top.metadata.get("primary_entity_id") == hero_id
    assert top.metadata.get("hero_id") == hero_id


def test_possessive_hero_profile_query_resolves_hero() -> None:
    resolved = EntityResolver().resolve("What are Abrams's strengths and weaknesses?")

    assert [hero.entity_id for hero in resolved.heroes] == ["hero:abrams"]
    assert "entity_definition" in resolved.intents


@pytest.mark.parametrize(
    ("query", "hero_id"),
    [
        ("In which patch was Billy updated?", "hero:billy"),
        ("can you tell me last patch for warden", "hero:warden"),
        ("How did Warden change in the last update?", "hero:warden"),
    ],
)
def test_patch_update_phrasings_resolve_latest_patch(query: str, hero_id: str) -> None:
    resolved = EntityResolver().resolve(query)

    assert [hero.entity_id for hero in resolved.heroes] == [hero_id]
    assert "latest_patch" in resolved.intents


@pytest.mark.parametrize(
    ("query", "hero_id", "patch_id"),
    [
        ("In which patch was Billy updated?", "hero:billy", "patch:04-10-2026-update"),
        ("can you tell me last patch for warden", "hero:warden", "patch:03-06-2026-update"),
        ("How did Warden change in the last update?", "hero:warden", "patch:03-06-2026-update"),
    ],
)
def test_entity_latest_patch_uses_newest_resolved_hero_patch(
    rules: DecisionRules,
    query: str,
    hero_id: str,
    patch_id: str,
) -> None:
    result = rules.apply(query, top_k=8)

    assert result.matched is True
    assert result.rule_name == "latest_patch"
    assert result.results
    assert result.results[0].metadata.get("patch_id") == patch_id
    assert any(
        item.metadata.get("hero_id") == hero_id or hero_id in item.metadata.get("entity_ids", [])
        for item in result.results
    )


def test_broad_gameplay_queries_retrieve_rule_evidence() -> None:
    pipeline = QueryV2Pipeline(source="rules", mode="light")

    queries = [
        "Which hero roles are most forgiving for new players?",
        "How should teams layer abilities before committing to a fight?",
        "When a team is behind, what should they prioritize?",
    ]
    for query in queries:
        run = pipeline.run(query, top_k=3, candidate_k=30)
        assert run.answerability == "answerable"
        assert run.results
        assert run.candidate_source == "rules"


@pytest.mark.parametrize(
    ("query", "intent"),
    [
        ("List every hero win rate.", "hero_win_rates"),
        ("What soul target should I have at 10 minutes?", "soul_target"),
        ("When should I leave lane to take jungle camps?", "jungle_timing"),
        ("Give me matchup advice for Haze versus Infernus.", "matchup_advice"),
        ("What changed in the April 10 2026 update?", "latest_patch"),
        ("Is Paradox a good first hero for beginners?", "beginner_hero_recommendation"),
    ],
)
def test_presentation_queries_resolve_expected_intents(query: str, intent: str) -> None:
    resolved = EntityResolver().resolve(query)

    assert intent in resolved.intents


@pytest.mark.parametrize(
    ("query", "rule_name", "chunk_type"),
    [
        (
            "I am playing Haze against Infernus at 8 minutes with 3500 souls. Am I behind, what should I buy, and should I stay lane or farm jungle?",
            "live_lane_decision",
            "soul_target",
        ),
        ("List every hero win rate.", "hero_win_rates", "hero_win_rate_snapshot"),
        ("What soul target should I have at 10 minutes?", "soul_target", "soul_target"),
        ("When should I leave lane to take jungle camps?", "jungle_timing", "macro_strategy"),
        ("Give me matchup advice for Haze versus Infernus.", "matchup_advice", "matchup_advice"),
    ],
)
def test_presentation_rules_return_direct_evidence(
    rules: DecisionRules,
    query: str,
    rule_name: str,
    chunk_type: str,
) -> None:
    result = rules.apply(query, top_k=5)

    assert result.matched is True
    assert result.rule_name == rule_name
    assert result.results
    assert any(item.chunk_type == chunk_type for item in result.results)


def test_beginner_hero_build_query_includes_build_evidence(rules: DecisionRules) -> None:
    result = rules.apply("Give me a beginner summary for Kelvin with a starter build.", top_k=5)

    assert result.matched is True
    assert result.rule_name in {"beginner_hero_build_recommendation", "beginner_hero_recommendation"}
    assert any(item.chunk_type in {"build_advice", "build_phase_advice"} for item in result.results)


@pytest.mark.parametrize(
    ("query", "hero_id"),
    [
        ("can you tell me build for seven", "hero:seven"),
        ("what should I buy for seven", "hero:seven"),
        ("can you tell me items for seven", "hero:seven"),
        ("I am playing haze, what should I buy", "hero:haze"),
    ],
)
def test_short_hero_build_queries_return_build_evidence(
    rules: DecisionRules,
    query: str,
    hero_id: str,
) -> None:
    resolved = EntityResolver().resolve(query)

    assert [hero.entity_id for hero in resolved.heroes] == [hero_id]
    assert "item_recommendation" in resolved.intents

    result = rules.apply(resolved, top_k=5)

    assert result.matched is True
    assert result.rule_name == "item_recommendation"
    assert result.results
    assert result.results[0].metadata.get("hero_id") == hero_id
    assert any(item.chunk_type in {"build_advice", "build_phase_advice"} for item in result.results)


def _retrieved_chunk(chunk_type: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"test:{chunk_type}",
        title=f"Test {chunk_type}",
        chunk_type=chunk_type,
        content="test",
        score=1.0,
        metadata={},
    )


@pytest.mark.parametrize(
    ("raw", "chunks", "expected"),
    [
        (
            {
                "answerability": "answerable",
                "rule_name": "live_lane_decision",
                "resolved_query": {"intents": ["live_lane_decision", "matchup_advice"]},
            },
            [_retrieved_chunk("matchup_advice"), _retrieved_chunk("soul_target")],
            "live_lane_decision",
        ),
        (
            {
                "answerability": "answerable",
                "rule_name": "jungle_timing",
                "resolved_query": {"intents": ["jungle_timing", "soul_target"]},
            },
            [_retrieved_chunk("soul_target"), _retrieved_chunk("macro_strategy")],
            "jungle_timing",
        ),
        (
            {
                "answerability": "answerable",
                "rule_name": "beginner_hero_recommendation",
                "resolved_query": {"intents": ["beginner_hero_recommendation"]},
            },
            [_retrieved_chunk("hero_profile"), _retrieved_chunk("build_advice")],
            "beginner_hero_recommendation",
        ),
    ],
)
def test_presentation_query_type_prefers_specific_rule_over_context_chunks(
    raw: dict[str, object],
    chunks: list[RetrievedChunk],
    expected: str,
) -> None:
    assert classify_query_type(raw, chunks) == expected
