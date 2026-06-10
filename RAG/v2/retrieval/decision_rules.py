#!/usr/bin/env python3
"""Phase 5 rule-based direct retrieval for RAG v2.

The rules intentionally handle only high-confidence shortcuts. If no rule
matches, callers should fall back to Phase 4 hybrid search and Phase 6 rerank.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

try:
    from RAG.v2.entity_resolver import EntityResolver, ResolvedQuery
    from RAG.v2.synonym_dict import find_alias_spans, normalize_text
except ImportError:  # Running from a nested path without package context.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from entity_resolver import EntityResolver, ResolvedQuery
    from synonym_dict import find_alias_spans, normalize_text


DEFAULT_CHUNKS = Path("data-source/rag/chunks_v2/all_chunks_v2.jsonl")
DEFAULT_RULES = Path("RAG/v2/rules/decision_rules.json")

SUPPORTED_ACTIONS = {
    "latest_patch",
    "cc_definition",
    "item_recommendation",
    "counter_pick",
    "hero_by_role",
    "entity_definition",
    "objective_timing",
    "macro_farming",
    "soul_deficit_recovery",
    "live_lane_decision",
    "matchup_advice",
    "jungle_timing",
    "soul_target",
    "hero_win_rates",
    "beginner_guide",
    "beginner_hero_recommendation",
    "laning_vs_archetype",
    "teamfight_cc_combo",
    "unsupported_offtopic",
    "teamfight_post_fight_reset",
    "fight_selection",
    "chase_vs_disengage",
    "ability_layering",
    "anti_dive_positioning",
    "split_push_response",
    "defend_vs_cross_map_trade",
    "playing_from_ahead",
    "map_awareness_training",
    "mobile_hero_counterplay",
    "tank_heavy_counterplay",
    "weak_side_recovery",
}

GENERIC_TOPIC_ACTIONS = {
    "teamfight_post_fight_reset",
    "fight_selection",
    "chase_vs_disengage",
    "ability_layering",
    "anti_dive_positioning",
    "split_push_response",
    "defend_vs_cross_map_trade",
    "playing_from_ahead",
    "map_awareness_training",
    "mobile_hero_counterplay",
    "tank_heavy_counterplay",
    "weak_side_recovery",
}


@dataclass(frozen=True)
class RuleSpec:
    id: str
    priority: int
    enabled: bool
    when_intents: Tuple[str, ...]
    when_patterns: Tuple[str, ...]
    action_type: str
    action_handler: str
    action_params: Dict[str, Any]
    description: str = ""

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RuleSpec":
        rule_id = str(payload.get("id") or "").strip()
        if not rule_id:
            raise ValueError("decision rule missing id")
        when = payload.get("when")
        if not isinstance(when, dict):
            when = {}
        patterns_raw = when.get("patterns") or []
        if isinstance(patterns_raw, str):
            patterns_raw = [patterns_raw]
        if not isinstance(patterns_raw, list):
            raise ValueError(f"decision rule {rule_id} invalid when.patterns")
        when_patterns = tuple(str(item).strip() for item in patterns_raw if str(item).strip())

        intents_raw = when.get("intents") or payload.get("intent") or ([] if when_patterns else [rule_id])
        if isinstance(intents_raw, str):
            intents_raw = [intents_raw]
        if not isinstance(intents_raw, list):
            raise ValueError(f"decision rule {rule_id} invalid when.intents")
        when_intents = tuple(str(item).strip() for item in intents_raw if str(item).strip())
        if not when_intents and not when_patterns:
            raise ValueError(f"decision rule {rule_id} missing when.intents/when.patterns")

        action_payload = payload.get("action")
        if isinstance(action_payload, str):
            action_type = "direct_fetch"
            action_handler = action_payload
            action_params: Dict[str, Any] = {}
        elif isinstance(action_payload, dict):
            action_type = str(action_payload.get("type") or "direct_fetch").strip()
            action_handler = str(action_payload.get("handler") or rule_id).strip()
            params = action_payload.get("params") or {}
            action_params = params if isinstance(params, dict) else {}
        else:
            raise ValueError(f"decision rule {rule_id} missing action")
        if action_handler not in SUPPORTED_ACTIONS:
            raise ValueError(f"decision rule {rule_id} unsupported action handler: {action_handler}")
        if action_type not in {"direct_fetch", "block_answer"}:
            raise ValueError(f"decision rule {rule_id} unsupported action type: {action_type}")
        return cls(
            id=rule_id,
            priority=int(payload.get("priority") or 1000),
            enabled=bool(payload.get("enabled", True)),
            when_intents=when_intents,
            when_patterns=when_patterns,
            action_type=action_type,
            action_handler=action_handler,
            action_params=action_params,
            description=str(payload.get("description") or ""),
        )


def load_rule_config(path: Path = DEFAULT_RULES) -> Tuple[Dict[str, Tuple[str, ...]], List[RuleSpec]]:
    if not path.exists():
        raise FileNotFoundError(f"Decision-rule config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected decision-rule config object: {path}")
    patterns_raw = obj.get("patterns") or {}
    if not isinstance(patterns_raw, dict):
        raise ValueError(f"Decision-rule config patterns must be an object: {path}")
    patterns: Dict[str, Tuple[str, ...]] = {}
    for key, value in patterns_raw.items():
        if isinstance(value, list):
            patterns[str(key)] = tuple(str(item) for item in value if str(item).strip())
        elif isinstance(value, str) and value.strip():
            patterns[str(key)] = (value,)
    rules_raw = obj.get("rules")
    if not isinstance(rules_raw, list):
        raise ValueError(f"Decision-rule config missing rules array: {path}")
    specs = [RuleSpec.from_dict(rule) for rule in rules_raw if isinstance(rule, dict)]
    if not specs:
        raise ValueError(f"Decision-rule config has no valid rules: {path}")
    seen: Set[str] = set()
    for spec in specs:
        if spec.id in seen:
            raise ValueError(f"Duplicate decision rule id: {spec.id}")
        seen.add(spec.id)
    return patterns, sorted(specs, key=lambda spec: (spec.priority, spec.id))


def load_rule_specs(path: Path = DEFAULT_RULES) -> List[RuleSpec]:
    return load_rule_config(path)[1]


@dataclass
class RuleChunk:
    id: str
    chunk_type: str
    title: str
    content: str
    metadata: Dict[str, Any]
    score: float
    match_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "chunk_type": self.chunk_type,
            "title": self.title,
            "score": round(self.score, 4),
            "match_reason": self.match_reason,
            "content": self.content,
            "metadata": self.metadata,
        }


@dataclass
class RuleResult:
    matched: bool
    rule_name: str
    reason: str
    confidence: float
    resolved_query: Dict[str, Any]
    results: List[RuleChunk] = field(default_factory=list)
    action_type: str = "direct_fetch"
    answerability: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "matched": self.matched,
            "rule_name": self.rule_name,
            "reason": self.reason,
            "confidence": round(self.confidence, 4),
            "resolved_query": self.resolved_query,
            "results": [result.to_dict() for result in self.results],
            "action_type": self.action_type,
            "answerability": self.answerability,
        }


class ChunkStore:
    def __init__(self, chunks: Sequence[Dict[str, Any]]) -> None:
        self.chunks = list(chunks)
        self.by_type: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in self.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            self.by_type.setdefault(chunk_type, []).append(chunk)

    @classmethod
    def load(cls, path: Path = DEFAULT_CHUNKS) -> "ChunkStore":
        if not path.exists():
            raise FileNotFoundError(f"Chunk file not found: {path}")
        chunks: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no} invalid JSON: {exc}") from exc
                if isinstance(obj, dict):
                    chunks.append(obj)
        return cls(chunks)

    def get_type(self, chunk_type: str) -> List[Dict[str, Any]]:
        return self.by_type.get(chunk_type, [])


class DecisionRules:
    def __init__(
        self,
        *,
        chunk_store: Optional[ChunkStore] = None,
        resolver: Optional[EntityResolver] = None,
        rules_path: Path = DEFAULT_RULES,
    ) -> None:
        self.chunk_store = chunk_store or ChunkStore.load()
        self.resolver = resolver or EntityResolver()
        self.rules_path = rules_path
        self.patterns, self.rule_specs = load_rule_config(rules_path)

    def apply(self, query: str | ResolvedQuery, *, top_k: int = 8) -> RuleResult:
        resolved = query if isinstance(query, ResolvedQuery) else self.resolver.resolve(query)
        if top_k <= 0:
            raise ValueError("top_k must be > 0")

        for spec in self.rule_specs:
            if not spec.enabled:
                continue
            if not self._matches(spec, resolved):
                continue
            if spec.action_type == "block_answer":
                return self._block_answer(spec, resolved)
            if spec.action_handler == "latest_patch":
                result = self._latest_patch(resolved, top_k)
            elif spec.action_handler == "cc_definition":
                result = self._cc_definition(resolved, top_k)
            elif spec.action_handler == "item_recommendation":
                result = self._item_recommendation(resolved, top_k, params=spec.action_params)
            elif spec.action_handler == "counter_pick":
                result = self._counter_pick(resolved, top_k)
            elif spec.action_handler == "hero_by_role":
                result = self._hero_by_role(resolved, top_k)
            elif spec.action_handler == "entity_definition":
                result = self._entity_definition(resolved, top_k)
            elif spec.action_handler == "objective_timing":
                result = self._objective_timing(resolved, top_k)
            elif spec.action_handler == "macro_farming":
                result = self._macro_farming(resolved, top_k)
            elif spec.action_handler == "soul_deficit_recovery":
                result = self._soul_deficit_recovery(resolved, top_k)
            elif spec.action_handler == "live_lane_decision":
                result = self._live_lane_decision(resolved, top_k)
            elif spec.action_handler == "matchup_advice":
                result = self._matchup_advice(resolved, top_k)
            elif spec.action_handler == "jungle_timing":
                result = self._jungle_timing(resolved, top_k)
            elif spec.action_handler == "soul_target":
                result = self._soul_target(resolved, top_k)
            elif spec.action_handler == "hero_win_rates":
                result = self._hero_win_rates(resolved, top_k)
            elif spec.action_handler == "beginner_guide":
                result = self._beginner_guide(resolved, top_k)
            elif spec.action_handler == "beginner_hero_recommendation":
                result = self._beginner_hero_recommendation(resolved, top_k)
            elif spec.action_handler == "laning_vs_archetype":
                result = self._laning_vs_archetype(resolved, top_k)
            elif spec.action_handler == "teamfight_cc_combo":
                result = self._teamfight_cc_combo(resolved, top_k)
            elif spec.action_handler in GENERIC_TOPIC_ACTIONS:
                result = self._generic_topic_result(resolved, top_k, spec)
            else:
                result = None
            if result is not None and result.results:
                return result

        return RuleResult(
            matched=False,
            rule_name="no_rule",
            reason="No high-confidence direct rule matched; use hybrid search fallback.",
            confidence=0.0,
            resolved_query=resolved.to_dict(),
            results=[],
        )

    def _matches(self, spec: RuleSpec, resolved: ResolvedQuery) -> bool:
        if spec.when_intents:
            return bool(set(spec.when_intents).intersection(resolved.intents))
        return self._patterns_match(spec.when_patterns, resolved.normalized_query)

    def _patterns_match(self, pattern_names: Sequence[str], normalized_query: str) -> bool:
        if not pattern_names:
            return False
        for pattern_name in pattern_names:
            aliases = self.patterns.get(pattern_name, ())
            if any(normalized_has_alias(normalized_query, alias) for alias in aliases):
                return True
        return False

    def _block_answer(self, spec: RuleSpec, resolved: ResolvedQuery) -> RuleResult:
        answerability = str(spec.action_params.get("answerability") or "unsupported")
        reason = str(spec.action_params.get("reason") or "Rule blocks this query as unsupported.")
        return RuleResult(
            matched=True,
            rule_name=spec.id,
            reason=reason,
            confidence=1.0,
            resolved_query=resolved.to_dict(),
            results=[],
            action_type="block_answer",
            answerability=answerability,
        )

    def _latest_patch(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        item_ids = {entity.entity_id for entity in resolved.items}

        if hero_ids or item_ids:
            entity_results = self._latest_entity_patch(resolved, top_k, hero_ids=hero_ids, item_ids=item_ids)
            if entity_results:
                return RuleResult(
                    matched=True,
                    rule_name="latest_patch",
                    reason="Query asks for an entity's latest patch; direct fetch returned the newest patch touching the resolved hero/item.",
                    confidence=0.95,
                    resolved_query=resolved.to_dict(),
                    results=entity_results[:top_k],
                )

        results: List[RuleChunk] = []

        for chunk in self.chunk_store.get_type("patch_summary"):
            meta = metadata(chunk)
            if meta.get("patch_rank") == 0 or meta.get("is_latest_patch") is True:
                results.append(self._result(chunk, 10.0, "latest patch summary"))

        diff_candidates: List[Tuple[float, Dict[str, Any], str]] = []
        for chunk in self.chunk_store.get_type("patch_diff_numeric"):
            meta = metadata(chunk)
            if meta.get("patch_rank") != 0:
                continue
            score = 4.0 + quality_score(meta)
            reasons = ["latest numeric diff"]
            if hero_ids and meta.get("hero_id") in hero_ids:
                score += 4.0
                reasons.append("hero match")
            if item_ids and (meta.get("item_id") in item_ids or set(as_list(meta.get("item_ids"))) & item_ids):
                score += 4.0
                reasons.append("item match")
            if (hero_ids or item_ids) and len(reasons) == 1:
                continue
            if any(category in resolved.categories for category in ("weapon_damage", "spirit_damage", "health_pool", "defensive_bullet", "defensive_spirit")):
                if content_has_any(chunk, ["damage", "health", "toughness", "resist", "armor", "spirit", "weapon"]):
                    score += 1.0
                    reasons.append("topic hint")
            diff_candidates.append((score, chunk, ", ".join(reasons)))

        diff_candidates.sort(key=lambda item: item[0], reverse=True)
        for score, chunk, reason in diff_candidates[: max(top_k - len(results), 0)]:
            results.append(self._result(chunk, score, reason))

        return RuleResult(
            matched=bool(results),
            rule_name="latest_patch",
            reason="Query asks for the latest patch; direct fetch returned latest patch_summary and patch_diff_numeric chunks.",
            confidence=0.95,
            resolved_query=resolved.to_dict(),
            results=results[:top_k],
        )

    def _latest_entity_patch(
        self,
        resolved: ResolvedQuery,
        top_k: int,
        *,
        hero_ids: Set[str],
        item_ids: Set[str],
    ) -> List[RuleChunk]:
        patch_id = self._latest_patch_id_for_entities(hero_ids=hero_ids, item_ids=item_ids)
        if not patch_id:
            return []

        results: List[RuleChunk] = []
        for chunk in self.chunk_store.get_type("general_strategy"):
            meta = metadata(chunk)
            if meta.get("patch_id") != patch_id or not metadata_matches_targets(meta, hero_ids, item_ids):
                continue
            results.append(self._result(chunk, 12.0 + quality_score(meta), "entity latest patch note"))

        for chunk in self.chunk_store.get_type("patch_summary"):
            meta = metadata(chunk)
            if meta.get("patch_id") != patch_id:
                continue
            reason = "entity latest patch summary"
            score = 10.0 + quality_score(meta)
            if metadata_matches_targets(meta, hero_ids, item_ids):
                score += 1.0
                reason += ", entity touched"
            results.append(self._result(chunk, score, reason))

        diff_candidates: List[RuleChunk] = []
        seen_diff_keys: Set[str] = set()
        for chunk in self.chunk_store.get_type("patch_diff_numeric"):
            meta = metadata(chunk)
            if meta.get("patch_id") != patch_id or not metadata_matches_targets(meta, hero_ids, item_ids):
                continue
            diff_key = numeric_diff_dedupe_key(chunk)
            if diff_key in seen_diff_keys:
                continue
            seen_diff_keys.add(diff_key)
            score = 8.0 + quality_score(meta)
            reasons = ["entity latest numeric diff"]
            if any(category in resolved.categories for category in ("weapon_damage", "spirit_damage", "health_pool", "defensive_bullet", "defensive_spirit")):
                if content_has_any(chunk, ["damage", "health", "toughness", "resist", "armor", "spirit", "weapon"]):
                    score += 1.0
                    reasons.append("topic hint")
            diff_candidates.append(self._result(chunk, score, ", ".join(reasons)))

        diff_candidates.sort(key=lambda item: (-item.score, item.title))
        results.extend(diff_candidates)
        results.sort(key=lambda item: (-item.score, item.title))
        return results

    def _latest_patch_id_for_entities(self, *, hero_ids: Set[str], item_ids: Set[str]) -> str:
        best_patch_id = ""
        best_key: Tuple[str, int] = ("", -999999)
        for chunk in self.chunk_store.chunks:
            meta = metadata(chunk)
            patch_id = str(meta.get("patch_id") or "")
            if not patch_id or not metadata_matches_targets(meta, hero_ids, item_ids):
                continue
            key = patch_recency_key(meta)
            if key > best_key:
                best_key = key
                best_patch_id = patch_id
        return best_patch_id

    def _cc_definition(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        wanted = set(resolved.cc_kinds)
        results: List[RuleChunk] = []
        for chunk in self.chunk_store.get_type("ability_taxonomy"):
            meta = metadata(chunk)
            cc_kind = str(meta.get("cc_kind") or meta.get("semantic_kind") or "")
            if cc_kind in wanted:
                score = 9.0
                if len(wanted) > 1:
                    score += 1.0
                results.append(self._result(chunk, score, f"cc kind match: {cc_kind}"))

        results.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(results),
            rule_name="cc_definition",
            reason="Query asks for a crowd-control definition/comparison; direct fetch returned ability_taxonomy chunks.",
            confidence=0.95,
            resolved_query=resolved.to_dict(),
            results=results[:top_k],
        )

    def _item_recommendation(self, resolved: ResolvedQuery, top_k: int, *, params: Optional[Dict[str, Any]] = None) -> RuleResult:
        params = params or {}
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        wanted_items = {entity.entity_id for entity in resolved.items}
        wanted_categories = set(resolved.categories)
        wanted_categories.update(literal_condition_values(params, "categories"))
        if not wanted_categories:
            wanted_categories.update(as_list(params.get("fallback_categories")))
        wanted_phases = set(resolved.phases)
        chunk_types = set(as_list(params.get("chunk_types"))) or {"item_profile"}
        hero_build_request = bool(hero_ids) and any(
            normalized_has_alias(resolved.normalized_query, alias)
            for alias in ("build", "buy", "item", "items", "purchase", "itemization", "what to buy", "what should i buy")
        )
        if hero_build_request and not wanted_categories and not wanted_items:
            chunk_types.update({"build_advice", "build_phase_advice"})
        scored: List[RuleChunk] = []

        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in chunk_types:
                continue
            meta = metadata(chunk)
            item_id = str(meta.get("item_id") or meta.get("primary_entity_id") or "")
            hero_overlap = hero_ids & metadata_entity_ids(meta)
            categories = set(as_list(meta.get("categories")))
            categories.update(as_list(meta.get("intent_tags")))
            categories.update(as_list(meta.get("tags")))
            phases = set(as_list(meta.get("typical_phase"))) or set(as_list(meta.get("phase")))

            score = 0.0
            reasons: List[str] = []
            if chunk_type != "item_profile":
                score += 0.8
            if hero_build_request and hero_overlap:
                if chunk_type == "build_advice":
                    score += 8.0
                elif chunk_type == "build_phase_advice":
                    score += 6.0
                else:
                    score += 1.2
                reasons.append("hero build match: " + ",".join(sorted(hero_overlap)))
            if wanted_items and item_id in wanted_items:
                score += 6.0
                reasons.append("item match")
            category_overlap = wanted_categories & categories
            if category_overlap:
                score += 2.5 * len(category_overlap)
                reasons.append("category: " + ",".join(sorted(category_overlap)))
            phase_overlap = wanted_phases & phases
            if phase_overlap:
                score += 2.0 * len(phase_overlap)
                reasons.append("phase: " + ",".join(sorted(phase_overlap)))

            if wanted_categories and not category_overlap and not wanted_items:
                continue
            if wanted_phases and not phase_overlap and not wanted_items:
                continue
            if score <= 0:
                continue

            score += quality_score(meta)
            score += numeric_bonus(meta.get("tracklock_win_rate"), center=50.0, scale=50.0)
            score += numeric_bonus(meta.get("tracklock_usage"), center=10.0, scale=100.0)
            if category_overlap and categories:
                score += 0.4 * (len(category_overlap) / max(len(categories), 1))
            if phase_overlap and phases:
                score += 0.3 * (len(phase_overlap) / max(len(phases), 1))
            scored.append(self._result(chunk, score, ", ".join(reasons)))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="item_recommendation",
            reason="Query asks for item options; direct fetch filtered item_profile by phase/category/entity hints.",
            confidence=0.85 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _generic_topic_result(self, resolved: ResolvedQuery, top_k: int, spec: RuleSpec) -> RuleResult:
        params = spec.action_params
        chunk_types = set(as_list(params.get("chunk_types")))
        preferred_ids = set(as_list(params.get("preferred_chunk_ids")))
        literal_categories = literal_condition_values(params, "categories")
        keywords = self._pattern_keywords(spec.when_patterns)
        rule_tags = {
            spec.id,
            spec.action_handler,
            spec.id.replace("_", "-"),
            spec.action_handler.replace("_", "-"),
        }
        scored: List[RuleChunk] = []

        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_types and chunk_type not in chunk_types:
                continue
            meta = metadata(chunk)
            tags = set(as_list(meta.get("intent_tags")))
            tags.update(as_list(meta.get("tags")))
            tags.update(as_list(meta.get("categories")))
            tags.update(as_list(meta.get("recommended_when")))
            macro_topic = meta.get("macro_topic")
            if isinstance(macro_topic, str) and macro_topic:
                tags.add(macro_topic)

            score = chunk_type_score(chunk_type, chunk_types, {"source_provenance", "build_advice", "build_phase_advice"})
            reasons: List[str] = []
            if chunk.get("id") in preferred_ids:
                score += 8.0
                reasons.append("preferred chunk")
            tag_overlap = tags & rule_tags
            if tag_overlap:
                score += 1.4 * len(tag_overlap)
                reasons.append("rule tag: " + ",".join(sorted(tag_overlap)))
            category_overlap = set(resolved.categories) & tags
            if category_overlap:
                score += 1.0 * len(category_overlap)
                reasons.append("category: " + ",".join(sorted(category_overlap)))
            literal_overlap = literal_categories & tags
            if literal_overlap:
                score += 2.0 * len(literal_overlap)
                reasons.append("literal category: " + ",".join(sorted(literal_overlap)))
            keyword_score = text_signal_score(chunk, keywords, bonus=0.45)
            if keyword_score:
                score += keyword_score
                reasons.append("keyword match")
            query_score = query_term_score(resolved.normalized_query, chunk)
            if query_score:
                score += query_score
                reasons.append("query term overlap")
            score += quality_score(meta)

            if chunk_type in {"hero_profile", "item_profile"} and not (literal_overlap or category_overlap or query_score):
                score -= 1.2
            if chunk_type == "mechanic_explainer" and is_hero_specific_chunk(meta):
                score -= 4.0
            if score <= 1.6:
                continue
            scored.append(self._result(chunk, score, ", ".join(reasons) or "topic match"))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name=spec.id,
            reason=spec.description or f"Pattern rule {spec.id} returned direct topic evidence.",
            confidence=0.76 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _pattern_keywords(self, pattern_names: Sequence[str]) -> List[str]:
        keywords: List[str] = []
        for pattern_name in pattern_names:
            keywords.extend(self.patterns.get(pattern_name, ()))
        return keywords

    def _counter_pick(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        results: List[RuleChunk] = []
        for chunk in self.chunk_store.get_type("hero_profile"):
            meta = metadata(chunk)
            if meta.get("hero_id") in hero_ids or meta.get("primary_entity_id") in hero_ids:
                score = 9.0 + quality_score(meta)
                results.append(self._result(chunk, score, "target hero profile for counter advice"))

        results.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(results),
            rule_name="counter_pick",
            reason="Query asks how to counter/play against a named hero; direct fetch returned that hero_profile.",
            confidence=0.88,
            resolved_query=resolved.to_dict(),
            results=results[:top_k],
        )

    def _hero_by_role(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        wanted_traits = set(resolved.hero_traits)
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.get_type("hero_profile"):
            meta = metadata(chunk)
            traits = set(as_list(meta.get("roles")))
            for key in ("archetype", "range_band", "mobility_tier", "primary_damage_type"):
                value = meta.get(key)
                if isinstance(value, str) and value:
                    traits.add(value)
            traits.update(as_list(meta.get("cc_kinds")))
            overlap = wanted_traits & traits
            if not overlap:
                continue
            score = 2.5 * len(overlap)
            score += quality_score(meta)
            score += numeric_bonus(meta.get("tier_win_rate"), center=50.0, scale=50.0)
            score += tier_bonus(meta.get("tier_label"))
            scored.append(self._result(chunk, score, "hero trait: " + ",".join(sorted(overlap))))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="hero_by_role",
            reason="Query asks for heroes by role/archetype/range; direct fetch filtered hero_profile chunks.",
            confidence=0.82 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _entity_definition(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        wanted_ids = {entity.entity_id for entity in resolved.heroes}
        wanted_ids.update(entity.entity_id for entity in resolved.items)
        preferred_types = {"hero_profile", "item_profile", "general_strategy", "entity_lookup", "item_lookup"}
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in preferred_types:
                continue
            meta = metadata(chunk)
            matched_ids = wanted_ids & primary_entity_ids(meta)
            if not matched_ids:
                continue
            score = 12.0 + chunk_type_score(chunk_type, {"hero_profile", "item_profile"}, {"entity_lookup"})
            if chunk_type in {"hero_profile", "item_profile"}:
                score += 4.0
            score += intent_tag_score(meta, {"entity_definition", "hero_profile", "item_profile", "guide"})
            score += quality_score(meta)
            scored.append(self._result(chunk, score, "primary entity match: " + ",".join(sorted(matched_ids))))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="entity_definition",
            reason="Query asks for a named entity definition/profile; direct fetch prioritized profile chunks.",
            confidence=0.9 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _objective_timing(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        return self._topic_result(
            resolved,
            top_k,
            rule_name="objective_timing",
            reason="Query asks about objective timing, posture, or contest windows.",
            chunk_types={"objective_setup", "soul_timing", "mechanic_explainer", "world_mechanic"},
            preferred_types={"objective_setup", "soul_timing", "mechanic_explainer"},
            avoided_types={"hero_profile", "build_advice", "build_phase_advice"},
            wanted_tags={"objective", "macro", "mechanic_definition"},
            keywords=["soul urn", "urn", "mid boss", "midboss", "rejuvenator", "objective", "respawn", "contest", "posture", "group"],
            confidence=0.86,
        )

    def _macro_farming(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        return self._topic_result(
            resolved,
            top_k,
            rule_name="macro_farming",
            reason="Query asks about farming, souls, XP/gold translation, camps, waves, or map efficiency.",
            chunk_types={"macro_strategy", "world_mechanic", "mechanic_explainer", "soul_timing"},
            preferred_types={"macro_strategy", "world_mechanic", "mechanic_explainer", "soul_timing"},
            avoided_types={"hero_profile", "build_advice", "build_phase_advice", "entity_lookup"},
            wanted_tags={"macro", "farm", "objective", "mechanic_definition", "early_game", "mid_game"},
            keywords=["souls", "soul", "farm", "wave", "camp", "camps", "jungle", "denizen", "crate", "statue", "objective", "urn", "mid boss", "ability point"],
            confidence=0.82,
        )

    def _soul_deficit_recovery(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        return self._topic_result(
            resolved,
            top_k,
            rule_name="soul_deficit_recovery",
            reason="Query asks how to recover when behind in souls or map economy.",
            chunk_types={"comeback_strategy", "macro_strategy", "world_mechanic", "mechanic_explainer", "soul_timing"},
            preferred_types={"comeback_strategy", "macro_strategy", "world_mechanic", "mechanic_explainer", "soul_timing"},
            avoided_types={"hero_profile", "build_advice", "build_phase_advice", "item_profile"},
            wanted_tags={"macro", "farm", "objective", "early_game", "mid_game"},
            keywords=["souls", "behind", "catch up", "comeback", "recover", "safe", "farm", "wave", "camp", "objective", "urn", "mid boss"],
            confidence=0.78,
        )

    def _live_lane_decision(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        wanted_types = {
            "soul_target",
            "macro_strategy",
            "comeback_strategy",
            "laning_archetype",
            "item_profile",
            "hero_profile",
            "matchup_advice",
            "objective_setup",
            "world_mechanic",
        }
        preferred_types = {
            "soul_target",
            "comeback_strategy",
            "macro_strategy",
            "item_profile",
            "hero_profile",
            "matchup_advice",
        }
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in wanted_types:
                continue
            meta = metadata(chunk)
            ids = metadata_entity_ids(meta)
            score = chunk_type_score(chunk_type, preferred_types, {"source_provenance"})
            reasons: List[str] = []
            if chunk_type == "soul_target":
                score += 12.0
                reasons.append("approximate soul target evidence")
            if chunk_type == "comeback_strategy" and content_has_any(chunk, ["behind", "recover", "safe"]):
                score += 4.0
                reasons.append("behind recovery")
            if chunk_type == "macro_strategy" and content_has_any(chunk, ["wave", "camp", "shop", "safe farm"]):
                score += 3.0
                reasons.append("lane/jungle macro")
            if chunk_type == "matchup_advice" and hero_ids:
                overlap = hero_ids & ids
                if overlap:
                    score += 3.5 * len(overlap)
                    reasons.append("matchup hero overlap")
            if chunk_type == "hero_profile" and hero_ids and primary_entity_ids(meta) & hero_ids:
                score += 5.0
                reasons.append("hero profile match")
            if chunk_type == "item_profile":
                category_overlap = set(resolved.categories) & set(as_list(meta.get("categories")))
                if hero_ids and ids & hero_ids:
                    score += 4.0
                    reasons.append("hero item usage")
                if category_overlap:
                    score += 2.5 * len(category_overlap)
                    reasons.append("item category: " + ",".join(sorted(category_overlap)))
                if not reasons:
                    score -= 2.0
            score += text_signal_score(
                chunk,
                ["souls", "behind", "lane", "wave", "camp", "jungle", "shop", "sustain", "mobility", "defensive"],
                bonus=0.45,
            )
            score += query_term_score(resolved.normalized_query, chunk)
            score += quality_score(meta)
            if score <= 2.2:
                continue
            scored.append(self._result(chunk, score, ", ".join(reasons) or "live lane decision evidence"))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="live_lane_decision",
            reason="Query provides lane state, minute, souls, and/or matchup context; direct fetch mixed soul target, macro, item, hero, and matchup evidence.",
            confidence=0.86 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _matchup_advice(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        wanted_categories = set(resolved.categories)
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in {"matchup_advice", "hero_profile", "item_profile", "laning_archetype"}:
                continue
            meta = metadata(chunk)
            ids = metadata_entity_ids(meta)
            score = 0.0
            reasons: List[str] = []
            if chunk_type == "matchup_advice":
                score += 5.0
                if hero_ids:
                    overlap = hero_ids & ids
                    if overlap:
                        score += 3.5 * len(overlap)
                        reasons.append("matchup hero overlap")
                score += text_signal_score(chunk, ["best vs", "worst vs", "overall win rate", "matchup"], bonus=0.9)
            elif chunk_type == "hero_profile":
                if hero_ids and primary_entity_ids(meta) & hero_ids:
                    score += 8.0
                    reasons.append("hero profile match")
                else:
                    continue
            elif chunk_type == "item_profile":
                item_categories = set(as_list(meta.get("categories")))
                category_overlap = wanted_categories & item_categories
                if category_overlap:
                    score += 5.0 + 2.0 * len(category_overlap)
                    reasons.append("defensive item category")
                elif hero_ids and ids & hero_ids and content_has_any(chunk, ["defensive", "sustain", "mobility", "resist", "debuff"]):
                    score += 4.0
                    reasons.append("hero item usage")
                else:
                    continue
            elif chunk_type == "laning_archetype":
                score += 4.0 + text_signal_score(chunk, ["poke", "lane", "range", "sustain", "burst"], bonus=0.8)
                reasons.append("laning archetype fallback")
            score += query_term_score(resolved.normalized_query, chunk)
            score += quality_score(meta)
            if score <= 2.0:
                continue
            scored.append(self._result(chunk, score, ", ".join(reasons) or "matchup evidence"))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="matchup_advice",
            reason="Query asks for named or archetype matchup advice; direct fetch prioritized matchup aggregates and hero profiles.",
            confidence=0.86 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _jungle_timing(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        return self._topic_result(
            resolved,
            top_k,
            rule_name="jungle_timing",
            reason="Query asks when to leave lane, take jungle camps, or follow a safe farm loop.",
            chunk_types={"macro_strategy", "comeback_strategy", "objective_setup", "world_mechanic", "mechanic_explainer", "soul_timing", "soul_target"},
            preferred_types={"macro_strategy", "comeback_strategy", "world_mechanic", "soul_target"},
            avoided_types={"hero_profile", "build_advice", "build_phase_advice", "item_profile"},
            wanted_tags={"macro", "farm", "objective", "early_game", "mid_game", "mechanic_definition"},
            keywords=["wave", "camp", "camps", "jungle", "farm", "safe", "shop", "reset", "unsecured souls", "dark map", "rotate"],
            confidence=0.84,
        )

    def _soul_target(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in {"soul_target", "macro_strategy", "comeback_strategy", "objective_setup", "hero_profile"}:
                continue
            meta = metadata(chunk)
            ids = metadata_entity_ids(meta)
            score = chunk_type_score(chunk_type, {"soul_target", "macro_strategy", "comeback_strategy"}, {"source_provenance"})
            reasons: List[str] = []
            if chunk_type == "soul_target":
                score += 14.0
                reasons.append("approximate soul target snapshot")
            if chunk_type == "comeback_strategy" and content_has_any(chunk, ["behind", "souls", "recover"]):
                score += 3.0
                reasons.append("behind recovery")
            if chunk_type == "macro_strategy" and content_has_any(chunk, ["souls", "farm", "wave", "camp"]):
                score += 2.5
                reasons.append("economy macro")
            if chunk_type == "objective_setup" and content_has_any(chunk, ["10:00", "Soul Urn", "Mid Boss"]):
                score += 2.0
                reasons.append("objective timing")
            if chunk_type == "hero_profile":
                if hero_ids and primary_entity_ids(meta) & hero_ids:
                    score += 3.5
                    reasons.append("hero context")
                else:
                    continue
            score += text_signal_score(chunk, ["soul", "souls", "target", "behind", "ahead", "minute", "farm"], bonus=0.5)
            score += quality_score(meta)
            if score <= 2.5:
                continue
            scored.append(self._result(chunk, score, ", ".join(reasons) or "soul target evidence"))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="soul_target",
            reason="Query asks for soul pace or minute-based soul target; direct fetch returned approximate local heuristic evidence.",
            confidence=0.84 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _hero_win_rates(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in {"hero_win_rate_snapshot", "hero_profile", "entity_lookup"}:
                continue
            meta = metadata(chunk)
            ids = metadata_entity_ids(meta)
            score = 0.0
            reasons: List[str] = []
            if chunk_type == "hero_win_rate_snapshot":
                score += 16.0
                reasons.append("compact local win-rate snapshot")
            elif hero_ids and primary_entity_ids(meta) & hero_ids:
                score += 8.0
                reasons.append("hero stat row")
            elif not hero_ids and chunk_type == "entity_lookup":
                score += 1.5 + numeric_bonus(meta.get("tier_win_rate"), center=50.0, scale=20.0)
                reasons.append("local hero stat row")
            else:
                continue
            score += text_signal_score(chunk, ["win rate", "pick rate", "tier", "tracklock", "local snapshot"], bonus=0.6)
            score += quality_score(meta)
            if score <= 1.0:
                continue
            scored.append(self._result(chunk, score, ", ".join(reasons)))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="hero_win_rates",
            reason="Query asks for local hero win-rate or pick-rate stats; direct fetch returned compact snapshot evidence.",
            confidence=0.9 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _beginner_guide(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        return self._topic_result(
            resolved,
            top_k,
            rule_name="beginner_guide",
            reason="Query asks for broad beginner guidance; direct fetch uses mechanics and broad guide chunks until curated beginner sources are added.",
            chunk_types={"beginner_guide", "macro_strategy", "objective_setup", "world_mechanic", "mechanic_explainer", "soul_timing", "general_strategy"},
            preferred_types={"beginner_guide", "objective_setup", "world_mechanic", "mechanic_explainer", "soul_timing"},
            avoided_types={"build_advice", "build_phase_advice", "item_profile"},
            wanted_tags={"macro", "farm", "objective", "mechanic_definition", "early_game", "mid_game", "late_game", "defensive", "sustain"},
            keywords=["souls", "soul", "lane", "laning", "objective", "urn", "mid boss", "camp", "wave", "shop", "zipline", "rejuvenator"],
            confidence=0.7,
        )

    def _beginner_hero_recommendation(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        scored: List[RuleChunk] = []
        hero_ids = {entity.entity_id for entity in resolved.heroes}
        for chunk in self.chunk_store.get_type("beginner_guide"):
            meta = metadata(chunk)
            if meta.get("macro_topic") != "beginner_hero_recommendation":
                continue
            score = 9.0
            score += intent_tag_score(meta, {"beginner_hero_recommendation", "beginner_guide", "hero_by_role"})
            score += text_signal_score(chunk, ["beginner", "hero", "forgiving", "Kelvin", "Seven", "Abrams", "McGinnis"], bonus=0.8)
            score += quality_score(meta)
            scored.append(self._result(chunk, score, "curated beginner hero research"))

        for chunk in self.chunk_store.get_type("hero_profile"):
            meta = metadata(chunk)
            traits = set(as_list(meta.get("roles")))
            for key in ("archetype", "range_band", "mobility_tier"):
                value = meta.get(key)
                if isinstance(value, str) and value:
                    traits.add(value)
            score = 1.0 + quality_score(meta)
            positive = traits & {"frontline", "support", "medium", "long", "area_denial", "peeler", "tank"}
            if positive:
                score += 1.6 * len(positive)
            score += numeric_bonus(meta.get("tier_win_rate"), center=50.0, scale=50.0)
            text = f"{chunk.get('title') or ''}\n{chunk.get('content') or ''}".casefold()
            if content_has_any(chunk, ["high skill", "skill ceiling", "mechanically demanding", "weak when behind"]):
                score -= 1.2
            if content_has_any(chunk, ["sustain", "healing", "tanky", "support", "easy", "safe"]):
                score += 0.8
            if score > 1.2:
                scored.append(self._result(chunk, score, "beginner heuristic traits: " + ",".join(sorted(positive)) if positive else "beginner heuristic"))

        if hero_ids and content_has_any({"title": resolved.query, "content": resolved.query}, ["build", "starter", "items"]):
            for chunk in self.chunk_store.chunks:
                chunk_type = str(chunk.get("chunk_type") or "")
                if chunk_type not in {"build_advice", "build_phase_advice"}:
                    continue
                meta = metadata(chunk)
                matched = hero_ids & metadata_entity_ids(meta)
                if not matched:
                    continue
                score = 9.0 if chunk_type == "build_advice" else 7.0
                score += quality_score(meta)
                score += text_signal_score(chunk, ["early game", "starter", "items", "build", "sustain", "defensive"], bonus=0.5)
                scored.append(self._result(chunk, score, "beginner build evidence for: " + ",".join(sorted(matched))))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="beginner_hero_recommendation",
            reason="Query asks for beginner-friendly heroes; direct fetch ranks hero_profile chunks with forgiving-role heuristics.",
            confidence=0.72 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _laning_vs_archetype(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        return self._topic_result(
            resolved,
            top_k,
            rule_name="laning_vs_archetype",
            reason="Query asks how to lane against an archetype such as long-range poke.",
            chunk_types={"laning_archetype", "general_strategy", "item_profile", "hero_profile", "mechanic_explainer"},
            preferred_types={"laning_archetype", "general_strategy", "item_profile", "hero_profile"},
            avoided_types={"build_advice", "build_phase_advice"},
            wanted_tags={"poke", "defensive", "mobility", "sustain", "early_game", "anti_heal", "macro"},
            keywords=["poke", "long range", "long-range", "harass", "lane", "laning", "range", "cover", "distance", "sustain", "mobility"],
            confidence=0.78,
        )

    def _teamfight_cc_combo(self, resolved: ResolvedQuery, top_k: int) -> RuleResult:
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in {"teamfight_combo", "synergy_advice", "hero_profile", "ability_taxonomy", "general_strategy"}:
                continue
            meta = metadata(chunk)
            score = chunk_type_score(chunk_type, {"teamfight_combo", "synergy_advice", "hero_profile", "ability_taxonomy"}, set())
            if chunk_type == "teamfight_combo":
                score += 6.0
            score += intent_tag_score(meta, {"synergy", "team_composition", "crowd_control", "cc_definition", "macro", "guide"})
            score += text_signal_score(chunk, ["combo", "synergy", "follow up", "initiation", "initiator", "engage", "crowd control", "cc", "stun", "displacement", "silence"], bonus=0.9)
            traits = set(as_list(meta.get("roles")))
            traits.update(as_list(meta.get("cc_kinds")))
            overlap = traits & {"initiator", "support", "frontline", "area_denial", "stun", "slow", "immobilize", "displacement", "silence"}
            if overlap:
                score += 1.2 * len(overlap)
            score += quality_score(meta)
            if score > 2.0:
                scored.append(self._result(chunk, score, "teamfight/cc match"))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name="teamfight_cc_combo",
            reason="Query asks for CC combos, initiation, or follow-up; direct fetch prioritized synergy, hero profiles, and CC taxonomy.",
            confidence=0.8 if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    def _topic_result(
        self,
        resolved: ResolvedQuery,
        top_k: int,
        *,
        rule_name: str,
        reason: str,
        chunk_types: Set[str],
        preferred_types: Set[str],
        avoided_types: Set[str],
        wanted_tags: Set[str],
        keywords: Sequence[str],
        confidence: float,
    ) -> RuleResult:
        scored: List[RuleChunk] = []
        for chunk in self.chunk_store.chunks:
            chunk_type = str(chunk.get("chunk_type") or "")
            if chunk_type not in chunk_types:
                continue
            meta = metadata(chunk)
            score = chunk_type_score(chunk_type, preferred_types, avoided_types)
            tag_score = intent_tag_score(meta, wanted_tags)
            keyword_score = text_signal_score(chunk, keywords, bonus=0.8)
            phase_overlap = set(resolved.phases) & (set(as_list(meta.get("typical_phase"))) | {str(meta.get("phase") or "")})
            category_overlap = set(resolved.categories) & set(as_list(meta.get("categories")))
            score += tag_score + keyword_score
            score += 0.6 * len(phase_overlap)
            score += 0.6 * len(category_overlap)
            score += quality_score(meta)
            if chunk_type in primary_chunk_types_for_rule(rule_name):
                score += 2.0
            if chunk_type == "mechanic_explainer" and not resolved.heroes and is_hero_specific_chunk(meta):
                score -= 4.0
            if chunk_type in avoided_types:
                score -= 3.0
            if score <= 1.5:
                continue
            reasons = []
            if tag_score:
                reasons.append("tag match")
            if keyword_score:
                reasons.append("keyword match")
            if phase_overlap:
                reasons.append("phase: " + ",".join(sorted(phase_overlap)))
            if category_overlap:
                reasons.append("category: " + ",".join(sorted(category_overlap)))
            scored.append(self._result(chunk, score, ", ".join(reasons) or "topic match"))

        scored.sort(key=lambda item: (-item.score, item.title))
        return RuleResult(
            matched=bool(scored),
            rule_name=rule_name,
            reason=reason,
            confidence=confidence if scored else 0.0,
            resolved_query=resolved.to_dict(),
            results=scored[:top_k],
        )

    @staticmethod
    def _result(chunk: Dict[str, Any], score: float, reason: str) -> RuleChunk:
        return RuleChunk(
            id=str(chunk.get("id") or ""),
            chunk_type=str(chunk.get("chunk_type") or ""),
            title=str(chunk.get("title") or ""),
            content=str(chunk.get("content") or ""),
            metadata=metadata(chunk),
            score=float(score),
            match_reason=reason,
        )


def normalized_has_alias(normalized: str, alias: str) -> bool:
    norm_alias = normalize_text(str(alias or ""))
    if not norm_alias:
        return False
    return any(find_alias_spans(normalized, norm_alias))


def metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
    meta = chunk.get("metadata")
    return meta if isinstance(meta, dict) else {}


def as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if isinstance(item, (str, int, float, bool))]
    if isinstance(value, (str, int, float, bool)):
        return [str(value)]
    return []


def primary_entity_ids(meta: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for key in ("primary_entity_id", "hero_id", "item_id", "spell_id", "opponent_hero_id", "patch_id"):
        value = meta.get(key)
        if isinstance(value, str) and value:
            out.add(value)
    out.update(as_list(meta.get("item_ids")))
    return {item for item in out if item}


def metadata_entity_ids(meta: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    for key in ("primary_entity_id", "hero_id", "item_id", "spell_id", "opponent_hero_id", "patch_id"):
        value = meta.get(key)
        if isinstance(value, str) and value:
            out.add(value)
    out.update(as_list(meta.get("entity_ids")))
    out.update(as_list(meta.get("item_ids")))
    links = meta.get("entity_links")
    if isinstance(links, dict):
        for value in links.values():
            out.update(as_list(value))
    return {item for item in out if item}


def metadata_matches_targets(meta: Dict[str, Any], hero_ids: Set[str], item_ids: Set[str]) -> bool:
    entity_ids = metadata_entity_ids(meta)
    return bool((hero_ids and entity_ids & hero_ids) or (item_ids and entity_ids & item_ids))


def numeric_diff_dedupe_key(chunk: Dict[str, Any]) -> str:
    content = str(chunk.get("content") or "")
    for line in content.splitlines():
        clean = line.strip()
        if clean.casefold().startswith("original:"):
            return clean.casefold()
    return " ".join(content.casefold().split())


def patch_recency_key(meta: Dict[str, Any]) -> Tuple[str, int]:
    iso_date = str(meta.get("patch_iso_date") or "") or patch_iso_from_id(str(meta.get("patch_id") or ""))
    rank = int_or_none(meta.get("patch_rank"))
    return (iso_date, -rank if rank is not None else -999999)


def patch_iso_from_id(patch_id: str) -> str:
    key = str(patch_id or "").split(":")[-1]
    parts = key.split("-")
    if len(parts) < 3:
        return ""
    month, day, year = parts[0], parts[1], parts[2]
    if not (month.isdigit() and day.isdigit() and year.isdigit() and len(year) == 4):
        return ""
    return f"{year}-{month.zfill(2)}-{day.zfill(2)}"


def int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def literal_condition_values(params: Dict[str, Any], field: str) -> Set[str]:
    values: Set[str] = set()
    conditions = params.get("metadata_conditions")
    if not isinstance(conditions, list):
        return values
    for condition in conditions:
        if not isinstance(condition, dict):
            continue
        if condition.get("field") != field or condition.get("op") != "overlap_literal":
            continue
        values.update(as_list(condition.get("value")))
    return values


def is_hero_specific_chunk(meta: Dict[str, Any]) -> bool:
    hero_id = meta.get("hero_id")
    if isinstance(hero_id, str) and hero_id.startswith("hero:"):
        return True
    primary = meta.get("primary_entity_id")
    if isinstance(primary, str) and primary.startswith(("hero:", "spell:")):
        return True
    return any(item.startswith("hero:") for item in as_list(meta.get("entity_ids")))


def intent_tag_score(meta: Dict[str, Any], wanted_tags: Set[str]) -> float:
    tags = set(as_list(meta.get("intent_tags")))
    tags.update(as_list(meta.get("tags")))
    tags.update(as_list(meta.get("categories")))
    tags.update(as_list(meta.get("typical_phase")))
    tags.update(as_list(meta.get("roles")))
    tags.update(as_list(meta.get("cc_kinds")))
    cc_kind = meta.get("cc_kind")
    if isinstance(cc_kind, str) and cc_kind:
        tags.add(cc_kind)
    overlap = tags & wanted_tags
    return 1.3 * len(overlap)


def chunk_type_score(chunk_type: str, preferred: Set[str], avoided: Set[str]) -> float:
    if chunk_type in avoided:
        return -2.0
    if chunk_type in preferred:
        return 2.0
    return 0.4


def primary_chunk_types_for_rule(rule_name: str) -> Set[str]:
    return {
        "objective_timing": {"objective_setup"},
        "macro_farming": {"macro_strategy"},
        "soul_deficit_recovery": {"comeback_strategy"},
        "jungle_timing": {"macro_strategy", "comeback_strategy"},
        "soul_target": {"soul_target"},
        "beginner_guide": {"beginner_guide"},
        "laning_vs_archetype": {"laning_archetype"},
    }.get(rule_name, set())


def text_signal_score(chunk: Dict[str, Any], keywords: Sequence[str], *, bonus: float = 1.0) -> float:
    text = f"{chunk.get('title') or ''}\n{chunk.get('content') or ''}".casefold()
    return sum(bonus for keyword in keywords if keyword.casefold() in text)


def query_term_score(normalized_query: str, chunk: Dict[str, Any]) -> float:
    stopwords = {
        "the", "and", "for", "with", "when", "what", "which", "how", "should",
        "team", "teams", "deadlock", "players", "player", "against", "instead",
        "before", "after", "first", "most", "more", "into", "from", "that",
        "this", "they", "their", "your", "our", "are", "is", "it", "to", "of",
        "a", "an", "in", "on", "do", "does", "be", "by", "or", "as",
    }
    terms = [
        term
        for term in normalized_query.split()
        if len(term) >= 4 and term not in stopwords
    ]
    if not terms:
        return 0.0
    text = f"{chunk.get('title') or ''}\n{chunk.get('content') or ''}".casefold()
    hits = sum(1 for term in set(terms) if term in text)
    return min(2.4, hits * 0.4)


def quality_score(meta: Dict[str, Any]) -> float:
    quality = meta.get("quality")
    if not isinstance(quality, dict):
        return 0.0
    value = quality.get("content_quality_score")
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def numeric_bonus(value: Any, *, center: float, scale: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(min((number - center) / max(scale, 1.0), 0.5), -0.5)


def tier_bonus(value: Any) -> float:
    label = str(value or "").strip().upper()
    if label.startswith("S"):
        return 0.8
    if label == "A":
        return 0.5
    if label == "B":
        return 0.2
    return 0.0


def content_has_any(chunk: Dict[str, Any], needles: Sequence[str]) -> bool:
    text = f"{chunk.get('title') or ''}\n{chunk.get('content') or ''}".casefold()
    return any(needle.casefold() in text for needle in needles)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply RAG v2 direct retrieval decision rules.")
    parser.add_argument("--query", action="append", required=True, help="Query text. Repeat for multiple queries.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="all_chunks_v2 JSONL path.")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES, help="Versioned decision-rule JSON config path.")
    parser.add_argument("--top-k", type=int, default=8, help="Maximum direct chunks to return.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--max-doc-chars", type=int, default=360, help="Text preview length for readable output.")
    return parser.parse_args()


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def preview(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rstrip() + "..."


def main() -> int:
    configure_stdio()
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0")
    rules = DecisionRules(chunk_store=ChunkStore.load(args.chunks), rules_path=args.rules)
    payload = [rules.apply(query, top_k=args.top_k).to_dict() for query in args.query]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in payload:
            print(f"\nQuery: {item['resolved_query']['query']}")
            print(f"Rule: {item['rule_name']} matched={item['matched']} confidence={item['confidence']:.2f}")
            print(f"Reason: {item['reason']}")
            for idx, result in enumerate(item["results"], start=1):
                print(f"\n  #{idx} {result['id']}")
                print(f"    score={result['score']:.3f} chunk_type={result['chunk_type']} reason={result['match_reason']}")
                print(f"    title: {result['title']}")
                print(f"    document: {preview(result['content'], args.max_doc_chars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
