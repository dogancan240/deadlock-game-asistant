from __future__ import annotations

from RAG.v2.entity_resolver import EntityResolver
from RAG.v2.query_analysis import QueryAnalyzer
from RAG.v2.query_v2 import QueryV2Pipeline
from RAG.v2.structured_executor import StructuredExecutor, interpolate_soul_band, matchup_verdict


def test_fire_man_alias_resolves_to_infernus() -> None:
    resolved = EntityResolver().resolve("What changed for fire man in the last update?")

    assert [hero.entity_id for hero in resolved.heroes] == ["hero:infernus"]
    assert "latest_patch" in resolved.intents


def test_missing_lane_opponent_marks_partial() -> None:
    analysis = QueryAnalyzer().analyze(
        "At 11 minutes I have 3000 souls on Haze but I did not say the opponent. Am I behind and what should I do?"
    )

    assert analysis.expected_answerability == "partial"
    assert "enemy_hero" in analysis.missing_slots
    assert analysis.entities["player_hero"]["entity_id"] == "hero:haze"


def test_unknown_player_hero_versus_enemy_marks_partial() -> None:
    analysis = QueryAnalyzer().analyze("Give matchup advice for an unknown hero versus Infernus.")

    assert analysis.expected_answerability == "partial"
    assert "player_hero" in analysis.missing_slots
    assert analysis.entities["enemy_hero"]["entity_id"] == "hero:infernus"


def test_future_patch_prediction_is_unsupported() -> None:
    resolved = EntityResolver().resolve("Tell me what will be nerfed next patch.")
    analysis = QueryAnalyzer().analyze(resolved.query, resolved)

    assert "unsupported" in resolved.intents
    assert analysis.expected_answerability == "unsupported"


def test_soul_band_interpolates_minute_nine() -> None:
    assert interpolate_soul_band(9) == (4750, 6250)

    analysis = QueryAnalyzer().analyze("I have 6200 souls at minute 9. Am I good?")
    structured = StructuredExecutor().compute(analysis, [])

    assert structured["soul_pace"]["band"] == {"low": 4750, "high": 6250, "interpolated": True}
    assert structured["soul_pace"]["classification"] == "on_pace"


def test_next_five_minutes_is_horizon_not_minute_five_total() -> None:
    analysis = QueryAnalyzer().analyze("What should I earn over the next five minutes?")
    structured = StructuredExecutor().compute(analysis, [])

    assert analysis.slots["minute"] is None
    assert analysis.slots["next_horizon_minutes"] == 5
    assert structured["soul_pace"]["time_expression"] == "next_horizon"


def test_matchup_win_rate_below_fifty_is_not_favored() -> None:
    verdict = matchup_verdict(48.0, perspective="hero:haze", opponent="hero:infernus")

    assert verdict["verdict"] == "unfavorable"


def test_pipeline_marks_known_missing_context_case_partial() -> None:
    run = QueryV2Pipeline(source="rules", mode="light").run(
        "Give me matchup advice for Haze but I forgot the enemy hero.",
        top_k=5,
        candidate_k=20,
    )

    assert run.answerability == "partial"
    assert "enemy_hero" in run.analysis["missing_slots"]


def test_pipeline_marks_live_today_winrates_partial() -> None:
    run = QueryV2Pipeline(source="rules", mode="light").run(
        "Give exact live win rates for every hero today.",
        top_k=5,
        candidate_k=20,
    )

    assert run.answerability == "partial"
    assert run.analysis["flags"]["asks_live_current"] is True
