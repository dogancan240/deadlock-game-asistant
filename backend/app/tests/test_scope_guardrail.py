from __future__ import annotations

from backend.app.config import Settings
from backend.app.guardrails.scope_guardrail import ScopeGuardrail


def test_hard_offtopic_blocks() -> None:
    guardrail = ScopeGuardrail(Settings.from_env())
    decision = guardrail.check("What is the best pizza topping for winning Deadlock ranked?")
    assert decision.status == "block"


def test_deadlock_but_unspecific_needs_clarification_or_passes() -> None:
    guardrail = ScopeGuardrail(Settings.from_env())
    decision = guardrail.check("Deadlock?")
    assert decision.status in {"needs_clarification", "pass"}


def test_broad_beginner_hero_role_question_passes_scope() -> None:
    guardrail = ScopeGuardrail(Settings.from_env())
    decision = guardrail.check("Which hero roles are most forgiving for new players?")
    assert decision.status == "pass"


def test_broad_ability_layering_question_passes_scope() -> None:
    guardrail = ScopeGuardrail(Settings.from_env())
    decision = guardrail.check("How should teams layer abilities before committing to a fight?")
    assert decision.status == "pass"


def test_broad_behind_team_question_passes_scope() -> None:
    guardrail = ScopeGuardrail(Settings.from_env())
    decision = guardrail.check("When a team is behind, what should they prioritize?")
    assert decision.status == "pass"
