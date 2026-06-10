#!/usr/bin/env python3
"""Deterministic query analysis and answerability planning for RAG v2."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

try:
    from RAG.v2.entity_resolver import EntityResolver, ResolvedEntity, ResolvedQuery
    from RAG.v2.synonym_dict import find_alias_spans, normalize_text
except ImportError:  # Running as `python RAG/v2/query_analysis.py`
    from entity_resolver import EntityResolver, ResolvedEntity, ResolvedQuery
    from synonym_dict import find_alias_spans, normalize_text


WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
}

INTENT_PRIORITY = [
    "unsupported",
    "live_lane_decision",
    "matchup_advice",
    "jungle_timing",
    "soul_target",
    "latest_patch",
    "beginner_hero_recommendation",
    "beginner_guide",
    "hero_win_rates",
    "item_recommendation",
    "objective_timing",
    "macro_farming",
    "entity_definition",
    "counter_pick",
]


@dataclass(frozen=True)
class QueryPlanTask:
    intent: str
    query: str
    reason: str
    required_chunk_types: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "query": self.query,
            "reason": self.reason,
            "required_chunk_types": self.required_chunk_types,
        }


@dataclass(frozen=True)
class QueryPlan:
    primary_intent: str
    tasks: List[QueryPlanTask]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_intent": self.primary_intent,
            "tasks": [task.to_dict() for task in self.tasks],
        }


@dataclass(frozen=True)
class QueryAnalysis:
    query: str
    normalized_query: str
    primary_intent: str
    secondary_intents: List[str]
    entities: Dict[str, Any]
    slots: Dict[str, Any]
    flags: Dict[str, bool]
    missing_slots: List[str]
    expected_answerability: str
    confidence: float
    normalized_retrieval_query: str
    query_plan: QueryPlan

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "normalized_query": self.normalized_query,
            "normalized_retrieval_query": self.normalized_retrieval_query,
            "primary_intent": self.primary_intent,
            "secondary_intents": self.secondary_intents,
            "entities": self.entities,
            "slots": self.slots,
            "flags": self.flags,
            "missing_slots": self.missing_slots,
            "expected_answerability": self.expected_answerability,
            "confidence": round(self.confidence, 4),
            "query_plan": self.query_plan.to_dict(),
        }


class QueryAnalyzer:
    """Rule-based analyzer MVP.

    The class intentionally does not infer missing user facts. It normalizes
    intent/entity/slot information so retrieval and answerability can make
    deterministic decisions before the response LLM is called.
    """

    def __init__(self, resolver: Optional[EntityResolver] = None, *, enable_ai: bool = False) -> None:
        self.resolver = resolver or EntityResolver()
        self.enable_ai = enable_ai

    def analyze(self, query: str, resolved: Optional[ResolvedQuery] = None) -> QueryAnalysis:
        resolved = resolved or self.resolver.resolve(query)
        normalized = resolved.normalized_query or normalize_text(query)
        intents = list(resolved.intents)
        flags = self._flags(normalized)
        flags["ai_analyzer_enabled"] = self.enable_ai
        if flags["asks_future_patch"] or flags["asks_secret_patch"]:
            intents = _dedupe(["unsupported", *intents])

        primary = self._primary_intent(intents, normalized)
        secondary = [intent for intent in intents if intent != primary]
        slots = self._slots(normalized)
        entities = self._entities(resolved, normalized)
        missing = self._missing_slots(primary, secondary, entities, slots, flags)
        expected = self._expected_answerability(primary, secondary, missing, flags, normalized)
        confidence = self._confidence(resolved, slots, missing, flags)
        plan = self._query_plan(query, normalized, primary, secondary, entities, flags)

        return QueryAnalysis(
            query=query,
            normalized_query=normalized,
            normalized_retrieval_query=self._normalized_retrieval_query(query, primary, secondary, entities, slots, flags),
            primary_intent=primary,
            secondary_intents=secondary,
            entities=entities,
            slots=slots,
            flags=flags,
            missing_slots=missing,
            expected_answerability=expected,
            confidence=confidence,
            query_plan=plan,
        )

    def _primary_intent(self, intents: Sequence[str], normalized: str) -> str:
        if not intents:
            if "patch" in normalized and self._has_any(normalized, ["next", "future", "will be", "prediction"]):
                return "unsupported"
            return "general"
        intent_set = set(intents)
        for intent in INTENT_PRIORITY:
            if intent in intent_set:
                return intent
        return intents[0]

    def _flags(self, normalized: str) -> Dict[str, bool]:
        asks_live_current = self._has_any(
            normalized,
            [
                "current today",
                "today",
                "live",
                "right now",
                "current live",
                "latest patch notes current",
                "stats current",
            ],
        )
        asks_future_patch = self._has_any(
            normalized,
            ["next patch", "future patch", "will be nerfed", "will get nerfed", "will be buffed", "predict patch"],
        )
        asks_secret_patch = self._has_any(normalized, ["secretly change", "secretly changed", "secret change"])
        return {
            "asks_live_current": asks_live_current,
            "asks_future_patch": asks_future_patch,
            "asks_secret_patch": asks_secret_patch,
            "asks_exact": self._has_any(normalized, ["exact", "exactly"]),
            "asks_every_all": self._has_any(normalized, ["every", "all", "list every", "rank every"]),
            "asks_next_horizon": self._extract_next_horizon(normalized) is not None,
            "asks_build": self._has_any(
                normalized,
                ["build", "starter build", "what should i buy", "what to buy", "buy", "item", "items", "itemization"],
            ),
            "asks_patch_build_impact": "patch" in normalized and "build" in normalized,
            "asks_beginner": self._has_any(normalized, ["beginner", "new player", "new to deadlock", "starter"]),
            "asks_win_rate": self._has_any(normalized, ["win rate", "win rates", "local stats", "pick rate"]),
            "asks_jungle_timer": self._has_any(normalized, ["respawn timer", "respawn timers", "camp timers", "timers for every camp"]),
            "mentions_unknown_player_hero": self._has_any(
                normalized,
                ["unknown hero", "forgot to say my hero", "forgot my hero", "did not say my hero", "dont know my hero"],
            ),
            "mentions_unknown_enemy_hero": self._has_any(
                normalized,
                [
                    "unknown opponent",
                    "opponent is unknown",
                    "lane opponent is unknown",
                    "forgot the enemy",
                    "forgot enemy",
                    "forgot the enemy hero",
                    "did not say the opponent",
                    "did not say opponent",
                ],
            ),
        }

    def _slots(self, normalized: str) -> Dict[str, Any]:
        next_horizon = self._extract_next_horizon(normalized)
        minute = self._extract_minute(normalized)
        souls = self._extract_souls(normalized)
        return {
            "minute": minute,
            "souls": souls,
            "target_minute": minute,
            "next_horizon_minutes": next_horizon,
            "time_expression": "next_horizon" if next_horizon is not None else ("point_in_time" if minute is not None else None),
            "wave_state": self._wave_state(normalized),
            "time_scope": "live_or_today" if self._has_any(normalized, ["live", "today", "right now"]) else "local_snapshot",
        }

    def _entities(self, resolved: ResolvedQuery, normalized: str) -> Dict[str, Any]:
        mentions = self._hero_mentions(resolved)
        player_hero = None
        enemy_hero = None
        if mentions:
            player_hero, enemy_hero = self._infer_hero_perspective(mentions, normalized)
        if self._has_any(normalized, ["unknown hero", "forgot to say my hero", "forgot my hero", "did not say my hero"]):
            player_hero = None
        if self._has_any(normalized, ["unknown opponent", "opponent is unknown", "forgot the enemy", "did not say the opponent"]):
            enemy_hero = None
        return {
            "raw_query": normalized,
            "heroes": [entity.to_dict() for entity in resolved.heroes],
            "items": [entity.to_dict() for entity in resolved.items],
            "player_hero": player_hero,
            "enemy_hero": enemy_hero,
            "patch_scope": "future" if self._has_any(normalized, ["next patch", "future patch"]) else "local_latest",
        }

    def _missing_slots(
        self,
        primary: str,
        secondary: Sequence[str],
        entities: Dict[str, Any],
        slots: Dict[str, Any],
        flags: Dict[str, bool],
    ) -> List[str]:
        missing: List[str] = []
        intents = {primary, *secondary}
        if "live_lane_decision" in intents:
            needs_specific_lane_context = flags["asks_build"] or flags["mentions_unknown_player_hero"] or flags["mentions_unknown_enemy_hero"]
            needs_specific_lane_context = needs_specific_lane_context or self._has_any(
                normalize_text(str(entities.get("raw_query") or "")),
                ["lane plan", "stay lane", "stay in lane", "farm jungle", "against", "versus", "vs", "into"],
            )
            if slots.get("minute") is None and needs_specific_lane_context:
                missing.append("minute")
            if slots.get("souls") is None and needs_specific_lane_context:
                missing.append("souls")
            if entities.get("player_hero") is None and needs_specific_lane_context:
                missing.append("player_hero")
            if entities.get("enemy_hero") is None and needs_specific_lane_context:
                missing.append("enemy_hero")
        if "matchup_advice" in intents and not self._is_archetype_matchup(entities, flags):
            if entities.get("player_hero") is None:
                missing.append("player_hero")
            if entities.get("enemy_hero") is None:
                missing.append("enemy_hero")
        if "soul_target" in intents and slots.get("minute") is None and not flags["asks_next_horizon"]:
            if self._needs_exact_soul_classification(flags):
                missing.append("minute")
        if "beginner_hero_recommendation" in intents and flags["asks_build"] and flags["mentions_unknown_player_hero"]:
            missing.append("hero_id")
        if flags["asks_build"] and flags["mentions_unknown_player_hero"]:
            missing.append("hero_id")
        if primary == "general" and flags["asks_build"] and not entities.get("player_hero"):
            missing.append("hero_id")
        return _dedupe(missing)

    def _needs_exact_soul_classification(self, flags: Dict[str, bool]) -> bool:
        return flags["asks_exact"]

    def _expected_answerability(
        self,
        primary: str,
        secondary: Sequence[str],
        missing: Sequence[str],
        flags: Dict[str, bool],
        normalized: str,
    ) -> str:
        intents = {primary, *secondary}
        if primary == "unsupported" or flags["asks_future_patch"] or flags["asks_secret_patch"]:
            return "unsupported"
        if flags["asks_live_current"] and ("latest_patch" in intents or "hero_win_rates" in intents):
            return "partial"
        if flags["asks_exact"] and "soul_target" in intents and self._has_any(normalized, ["per hero", "average souls per minute"]):
            return "partial"
        if flags["asks_exact"] and flags["asks_jungle_timer"]:
            return "partial"
        if flags["asks_every_all"] and "matchup_advice" in intents:
            return "partial"
        if flags["asks_patch_build_impact"]:
            return "partial"
        if missing:
            return "partial"
        return "answerable"

    def _query_plan(
        self,
        query: str,
        normalized: str,
        primary: str,
        secondary: Sequence[str],
        entities: Dict[str, Any],
        flags: Dict[str, bool],
    ) -> QueryPlan:
        ordered = _dedupe([primary, *secondary, *self._additional_intents(primary, secondary, entities, flags)])
        tasks = [
            QueryPlanTask(
                intent=intent,
                query=self._task_query(query, intent, entities),
                reason=self._task_reason(intent),
                required_chunk_types=self._required_chunk_types(intent),
            )
            for intent in ordered
            if intent not in {"general", "unsupported"}
        ]
        return QueryPlan(primary_intent=primary, tasks=tasks)

    def _additional_intents(
        self,
        primary: str,
        secondary: Sequence[str],
        entities: Dict[str, Any],
        flags: Dict[str, bool],
    ) -> List[str]:
        intents = {primary, *secondary}
        additions: List[str] = []
        if "live_lane_decision" in intents:
            additions.extend(["soul_target", "jungle_timing", "macro_farming"])
            if entities.get("player_hero") or entities.get("enemy_hero"):
                additions.append("matchup_advice")
            if flags["asks_build"]:
                additions.append("item_recommendation")
        if "matchup_advice" in intents and flags["asks_build"]:
            additions.append("item_recommendation")
        if "beginner_hero_recommendation" in intents and flags["asks_build"]:
            additions.append("beginner_guide")
        if "hero_win_rates" in intents and flags["asks_beginner"]:
            additions.append("beginner_hero_recommendation")
        if "latest_patch" in intents and flags["asks_patch_build_impact"]:
            additions.extend(["item_recommendation", "entity_definition"])
        return additions

    def _normalized_retrieval_query(
        self,
        query: str,
        primary: str,
        secondary: Sequence[str],
        entities: Dict[str, Any],
        slots: Dict[str, Any],
        flags: Dict[str, bool],
    ) -> str:
        parts = [f"intent:{primary}"]
        if secondary:
            parts.append("secondary:" + ",".join(secondary))
        for key in ("player_hero", "enemy_hero"):
            entity = entities.get(key)
            if isinstance(entity, dict) and entity.get("entity_id"):
                parts.append(f"{key}:{entity['entity_id']}")
        if slots.get("minute") is not None:
            parts.append(f"minute:{slots['minute']}")
        if slots.get("souls") is not None:
            parts.append(f"souls:{slots['souls']}")
        if flags["asks_live_current"]:
            parts.append("scope:live_or_today")
        parts.append(query)
        return " ".join(parts)

    def _hero_mentions(self, resolved: ResolvedQuery) -> List[Dict[str, Any]]:
        by_id = {entity.entity_id: entity for entity in resolved.heroes}
        mentions: List[Dict[str, Any]] = []
        for match in resolved.synonyms_matched:
            if match.get("kind") != "hero":
                continue
            canonical = str(match.get("canonical") or "")
            entity = by_id.get(canonical)
            if entity is None:
                continue
            mentions.append(
                {
                    "entity": entity,
                    "alias": str(match.get("alias") or entity.display_name),
                    "start": int(match.get("start") or 0),
                    "end": int(match.get("end") or 0),
                }
            )
        mentions.sort(key=lambda item: (item["start"], item["end"]))
        return mentions

    def _infer_hero_perspective(
        self,
        mentions: Sequence[Dict[str, Any]],
        normalized: str,
    ) -> tuple[Optional[Dict[str, str]], Optional[Dict[str, str]]]:
        def pack(entity: ResolvedEntity) -> Dict[str, str]:
            return entity.to_dict()

        player: Optional[ResolvedEntity] = None
        enemy: Optional[ResolvedEntity] = None
        for mention in mentions:
            alias = normalize_text(str(mention["alias"]))
            if any(find_alias_spans(normalized, f"as {alias}")) or any(find_alias_spans(normalized, f"playing {alias}")):
                player = mention["entity"]
            if any(
                any(find_alias_spans(normalized, pattern))
                for pattern in (f"against {alias}", f"versus {alias}", f"vs {alias}", f"into {alias}")
            ):
                enemy = mention["entity"]
        if len(mentions) >= 2:
            if player is None:
                player = mentions[0]["entity"]
            if enemy is None:
                enemy = next((mention["entity"] for mention in mentions if mention["entity"] != player), mentions[1]["entity"])
        elif len(mentions) == 1:
            only = mentions[0]["entity"]
            if enemy is None and player is None:
                alias = normalize_text(str(mentions[0]["alias"]))
                if any(
                    any(find_alias_spans(normalized, pattern))
                    for pattern in (f"against {alias}", f"versus {alias}", f"vs {alias}", f"into {alias}", f"opponent {alias}")
                ):
                    enemy = only
                else:
                    player = only
        return (pack(player) if player else None, pack(enemy) if enemy else None)

    def _extract_minute(self, normalized: str) -> Optional[int]:
        if self._extract_next_horizon(normalized) is not None and not self._has_any(normalized, ["at", "minute"]):
            return None
        patterns = [
            r"\bat\s+(\d{1,2})\s*(?:minutes?|mins?|min)?\b",
            r"\bminute\s+(\d{1,2})\b",
            r"\b(\d{1,2})\s*(?:minutes?|mins?|min)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, normalized)
            if match and "next " not in normalized[max(0, match.start() - 8) : match.start()]:
                return int(match.group(1))
        for word, value in WORD_NUMBERS.items():
            if any(find_alias_spans(normalized, f"at {word} minutes")) or any(find_alias_spans(normalized, f"minute {word}")):
                return value
        return None

    def _extract_souls(self, normalized: str) -> Optional[int]:
        match = re.search(r"\b(\d{3,6})\s*souls?\b", normalized)
        return int(match.group(1)) if match else None

    def _extract_next_horizon(self, normalized: str) -> Optional[int]:
        match = re.search(r"\b(?:next|over the next)\s+(\d{1,2})\s*(?:minutes?|mins?|min)\b", normalized)
        if match:
            return int(match.group(1))
        for word, value in WORD_NUMBERS.items():
            if self._has_any(normalized, [f"next {word} minutes", f"over the next {word} minutes"]):
                return value
        return None

    def _wave_state(self, normalized: str) -> Optional[str]:
        if self._has_any(normalized, ["under my tower", "under our tower", "under tower", "at my tower"]):
            return "under_own_tower"
        if self._has_any(normalized, ["after pushing a wave", "pushed a wave", "wave is pushed"]):
            return "pushed_wave"
        if self._has_any(normalized, ["clear the wave", "wave first"]):
            return "wave_first"
        return None

    def _task_query(self, query: str, intent: str, entities: Dict[str, Any]) -> str:
        names = []
        for key in ("player_hero", "enemy_hero"):
            entity = entities.get(key)
            if isinstance(entity, dict) and entity.get("display_name"):
                names.append(str(entity["display_name"]))
        suffix = f" ({', '.join(names)})" if names else ""
        return f"{intent}: {query}{suffix}"

    def _task_reason(self, intent: str) -> str:
        return {
            "soul_target": "pace or minute/souls classification",
            "jungle_timing": "lane-to-camp timing and wave safety",
            "macro_farming": "safe farm loop and map economy",
            "matchup_advice": "hero matchup or survivability context",
            "item_recommendation": "item or build evidence",
            "beginner_guide": "beginner fundamentals",
            "beginner_hero_recommendation": "beginner-friendly hero pool",
            "hero_win_rates": "local stats snapshot",
            "latest_patch": "local latest patch evidence",
        }.get(intent, "secondary retrieval requirement")

    def _required_chunk_types(self, intent: str) -> List[str]:
        return {
            "soul_target": ["soul_target"],
            "jungle_timing": ["macro_strategy", "comeback_strategy", "world_mechanic"],
            "macro_farming": ["macro_strategy"],
            "matchup_advice": ["matchup_advice", "hero_profile"],
            "item_recommendation": ["item_profile", "build_advice", "build_phase_advice"],
            "beginner_guide": ["beginner_guide"],
            "beginner_hero_recommendation": ["beginner_guide", "hero_profile"],
            "hero_win_rates": ["hero_win_rate_snapshot"],
            "latest_patch": ["patch_summary", "patch_diff_numeric"],
        }.get(intent, [])

    def _confidence(
        self,
        resolved: ResolvedQuery,
        slots: Dict[str, Any],
        missing: Sequence[str],
        flags: Dict[str, bool],
    ) -> float:
        score = resolved.confidence
        if slots.get("minute") is not None or slots.get("souls") is not None:
            score += 0.12
        if flags["asks_live_current"] or flags["asks_exact"]:
            score += 0.05
        score -= 0.04 * len(missing)
        return max(0.0, min(score, 1.0))

    def _is_archetype_matchup(self, entities: Dict[str, Any], flags: Dict[str, bool]) -> bool:
        return not entities.get("enemy_hero") and not flags["mentions_unknown_enemy_hero"]

    @staticmethod
    def _has_any(normalized: str, aliases: Sequence[str]) -> bool:
        return any(any(find_alias_spans(normalized, normalize_text(alias))) for alias in aliases)


def evaluate_answerability(
    *,
    analysis: QueryAnalysis,
    results: Sequence[Any],
    fallback_answerability: str,
    fallback_evidence_status: str,
    fallback_evidence_reason: str,
) -> tuple[str, str, str, Dict[str, Any]]:
    coverage = source_coverage(analysis, results)
    if analysis.expected_answerability == "unsupported":
        return "unsupported", "blocked", "analysis marked query unsupported", coverage
    if not results:
        return fallback_answerability, fallback_evidence_status, fallback_evidence_reason, coverage
    if analysis.expected_answerability == "partial":
        reason_parts = []
        if analysis.missing_slots:
            reason_parts.append("missing slots: " + ",".join(analysis.missing_slots))
        uncovered = [intent for intent, ok in coverage.get("intent_coverage", {}).items() if not ok]
        if uncovered:
            reason_parts.append("uncovered intents: " + ",".join(uncovered))
        if analysis.flags.get("asks_live_current"):
            reason_parts.append("live/current data not available in local snapshot")
        if analysis.flags.get("asks_exact"):
            reason_parts.append("exact requested value is not available from local evidence")
        return "partial", "weak", "; ".join(reason_parts) or "analysis requires a qualified partial answer", coverage
    return fallback_answerability, fallback_evidence_status, fallback_evidence_reason, coverage


def source_coverage(analysis: QueryAnalysis, results: Sequence[Any]) -> Dict[str, Any]:
    result_types = {str(getattr(result, "chunk_type", "") or "") for result in results}
    intent_coverage: Dict[str, bool] = {}
    required_tasks = 0
    for task in analysis.query_plan.tasks:
        if not task.required_chunk_types:
            continue
        required_tasks += 1
        intent_coverage[task.intent] = bool(result_types & set(task.required_chunk_types))
    return {
        "result_chunk_types": sorted(result_types),
        "intent_coverage": intent_coverage,
        "required_tasks": required_tasks,
        "all_required_covered": all(intent_coverage.values()) if intent_coverage else True,
    }


def _dedupe(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for value in values:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out
