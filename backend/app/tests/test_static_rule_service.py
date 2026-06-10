from __future__ import annotations

from backend.app.services.static_rule_service import StaticRuleService


def test_greeting_returns_static_rule_answer() -> None:
    result = StaticRuleService().check("Hello")

    assert result is not None
    assert result.rule_name == "greeting"
    assert result.route.query_type == "static_rule"
    assert "heroes" in result.answer
    assert "items" in result.answer
    assert "builds" in result.answer
    assert "matchups" in result.answer


def test_deadlock_faq_returns_static_faq_answer() -> None:
    result = StaticRuleService().check("What is Deadlock?")

    assert result is not None
    assert result.rule_name == "static_faq"
    assert result.route.query_type == "static_faq"
    assert "team-based" in result.answer


def test_ambiguous_build_question_returns_clarification() -> None:
    result = StaticRuleService().check("What should I build?")

    assert result is not None
    assert result.rule_name == "ambiguous_static"
    assert result.route.answerability == "needs_clarification"
    assert "Which hero" in result.answer


def test_faq_accepts_common_article_wording() -> None:
    result = StaticRuleService().check("What is a power spike?")

    assert result is not None
    assert result.route.query_type == "static_faq"


def test_lanes_work_question_returns_static_faq() -> None:
    result = StaticRuleService().check("How do lanes work in Deadlock?")

    assert result is not None
    assert result.route.query_type == "static_faq"
    assert "Lanes" in result.answer
