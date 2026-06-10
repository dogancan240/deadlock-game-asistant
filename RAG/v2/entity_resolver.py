#!/usr/bin/env python3
"""Phase 5 query resolver for RAG v2.

The resolver converts a user query into structured retrieval hints:
heroes/items, CC kinds, item phases/categories, hero traits, and intents.
Decision rules use this output for direct chunk fetches before hybrid search.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

try:
    from RAG.v2.synonym_dict import (
        AliasMatch,
        EntityEntry,
        SynonymDictionary,
        find_alias_spans,
        normalize_text,
    )
except ImportError:  # Running as `python RAG/v2/entity_resolver.py`
    from synonym_dict import AliasMatch, EntityEntry, SynonymDictionary, find_alias_spans, normalize_text


PHASE_ALIASES: Dict[str, List[str]] = {
    "early_game": ["early game", "early", "lane phase", "laning", "starter", "opening"],
    "mid_game": ["mid game", "midgame", "mid", "grouping phase", "mid-game"],
    "late_game": ["late game", "lategame", "late", "endgame", "scaling"],
    "situational_luxury": ["luxury", "situational", "expensive", "late luxury"],
}

CATEGORY_ALIASES: Dict[str, List[str]] = {
    "ammo": ["ammo", "magazine", "reload"],
    "anti_heal": ["anti heal", "anti healing", "healing reduction", "reduce healing", "decay"],
    "burst": ["burst", "burst damage", "nuke"],
    "cc_apply": ["crowd control", "cc", "lockdown", "disable", "stun", "slow", "silence"],
    "cc_counter": ["cc counter", "anti cc", "cleanse", "debuff remover", "unstoppable", "counter crowd control"],
    "cooldown": ["cooldown", "cooldown reduction", "cdr", "ability haste"],
    "defensive_bullet": ["bullet defense", "bullet resist", "bullet armor", "armor", "weapon resist"],
    "defensive_spirit": ["spirit defense", "spirit resist", "spirit armor", "magic resist", "ability resist", "mr"],
    "fire_rate": ["fire rate", "attack speed", "rate of fire", "rof", "shooting speed"],
    "farm": ["farm", "farming", "souls", "soul economy", "gold", "xp", "jungle", "neutral camp", "denizen", "wave"],
    "health_pool": ["health", "hp", "max health", "tankiness", "toughness"],
    "mobility": ["mobility", "move speed", "movement speed", "speed", "stamina", "dash"],
    "objective": ["objective", "objectives", "boss", "mid boss", "urn"],
    "poke": ["poke", "long range poke", "harass"],
    "shield": ["shield", "barrier"],
    "spirit_damage": ["spirit damage", "magic damage", "ability damage", "spell damage"],
    "sustain": ["sustain", "healing", "regen", "lifesteal", "life steal", "survivability", "survive"],
    "weapon_damage": ["weapon damage", "bullet damage", "gun damage", "weapon dps", "shooting damage"],
}

TERM_TO_CATEGORY: Dict[str, List[str]] = {
    "ability_haste": ["cooldown"],
    "bullet_resist": ["defensive_bullet"],
    "crowd_control": ["cc_apply", "cc_counter"],
    "fire_rate": ["fire_rate"],
    "lifesteal": ["sustain"],
    "spirit_resist": ["defensive_spirit"],
}

HERO_TRAIT_ALIASES: Dict[str, List[str]] = {
    "anti-tank": ["anti tank", "tank buster", "tank killer"],
    "area_denial": ["area denial", "zone control", "zoning"],
    "assassin": ["assassin", "pickoff"],
    "backline": ["backline", "carry", "ranged carry"],
    "bruiser": ["bruiser", "brawler"],
    "counter-initiator": ["counter initiator", "counter engage", "disengage"],
    "duelist": ["duelist", "1v1", "solo fighter"],
    "frontline": ["frontline", "front line", "tank", "durable"],
    "ganker": ["ganker", "gank", "roamer", "pick hero"],
    "initiator": ["initiator", "initiation", "engage", "engager", "starter"],
    "long": ["long range", "long-range", "sniper", "poke heavy", "poke-heavy"],
    "mage": ["mage", "caster", "spellcaster"],
    "marksman": ["marksman", "shooter", "gun carry"],
    "medium": ["medium range", "mid range", "mid-range"],
    "peeler": ["peeler", "peel", "protect carry"],
    "short": ["short range", "melee", "close range"],
    "specialist": ["specialist", "utility specialist"],
    "splitpush": ["split push", "splitpush", "side lane"],
    "support": ["support", "utility", "enabler"],
    "tank": ["tank", "frontline", "durable"],
}

LATEST_PATCH_TERMS = [
    "latest patch",
    "recent patch",
    "newest patch",
    "last patch",
    "current patch",
    "new patch",
    "latest update",
    "recent update",
    "newest update",
    "last update",
    "current update",
    "new update",
    "patch notes",
    "april 10 2026 update",
    "04 10 2026 update",
    "04-10-2026 update",
]
HERO_PATCH_LOOKUP_TERMS = [
    "which patch",
    "what patch",
    "was updated",
    "were updated",
    "got updated",
    "updated",
    "last changed",
    "recently changed",
    "change in the last",
    "changed in the last",
    "change in latest",
    "changed in latest",
]
CC_DEFINITION_TERMS = ["what is", "define", "definition", "difference", "differ", "compare", "versus", "vs"]
ITEM_TERMS = ["item", "items", "buy", "build", "purchase", "option", "options", "recommend", "recommendation"]
HERO_BUILD_ITEM_TERMS = ["item", "items", "buy", "build", "purchase", "itemization", "what to buy", "what should i buy"]
COUNTER_TERMS = ["counter", "against", "versus", "vs", "lane against", "play against", "beat"]
HERO_BY_ROLE_TERMS = ["best hero", "which hero", "what hero", "hero for", "pick for", "heroes for", "who should"]
TIER_TERMS = ["tier", "tier list", "meta", "best", "strongest"]
WIN_RATE_TERMS = [
    "win rate",
    "win rates",
    "pick rate",
    "pick rates",
    "local stats",
    "local statistic",
    "local statistics",
    "local snapshot",
    "tracklock",
    "highest win rate",
    "lowest win rate",
    "win rate delta",
    "above or below 50 percent",
    "better local win rate",
]
ENTITY_DEFINITION_TERMS = [
    "role",
    "roles",
    "strength",
    "strengths",
    "weakness",
    "weaknesses",
    "profile",
    "playstyle",
    "play style",
    "game plan",
    "basic game plan",
    "who is",
    "what is",
    "main strengths",
]
MACRO_FARMING_TERMS = [
    "farm",
    "farming",
    "gold",
    "xp",
    "souls",
    "soul",
    "soul economy",
    "map efficiently",
    "map efficiency",
    "jungle",
    "neutral camp",
    "denizen",
    "camp",
    "camps",
    "wave",
    "waves",
    "push wave",
    "clear waves",
    "farm route",
    "ruh",
]
SOUL_TARGET_TERMS = [
    "soul target",
    "soul targets",
    "soul pace",
    "souls should",
    "souls per minute",
    "average souls",
    "economy target",
    "target should",
    "aim for",
    "on pace",
    "ahead enough",
]
LIVE_LANE_DECISION_TERMS = [
    "am i behind",
    "am i ahead",
    "ahead or behind",
    "behind on souls",
    "stay lane",
    "stay in lane",
    "leave lane",
    "lane plan",
    "lane tactic",
    "lane tactic",
    "lane or farm",
    "farm jungle",
    "should i jungle",
    "what should i buy",
]
JUNGLE_TIMING_TERMS = [
    "jungle",
    "jungle camp",
    "jungle camps",
    "neutral camp",
    "neutral camps",
    "camp",
    "camps",
    "leave lane",
    "clear the wave",
    "wave first",
    "nearby camp",
    "nearby camps",
    "farm loop",
    "unsecured souls",
]
SOUL_DEFICIT_TERMS = [
    "behind in souls",
    "down souls",
    "soul lead",
    "big soul lead",
    "behind",
    "team is behind",
    "play from behind",
    "catch up",
    "comeback",
    "recover",
    "losing economy",
    "enemy has more souls",
    "fed enemy",
    "geri kaldim",
    "ruh farki",
    "toparlan",
]
OBJECTIVE_TIMING_TERMS = [
    "objective",
    "objectives",
    "guardian",
    "walker",
    "patron",
    "urn",
    "soul urn",
    "mid boss",
    "midboss",
    "rejuvenator",
    "respawn",
    "timing",
    "posture",
    "contest",
    "contested",
    "group",
    "trade the map",
    "when should we fight",
]
BEGINNER_GUIDE_TERMS = [
    "beginner",
    "new player",
    "new players",
    "newcomer",
    "new to the game",
    "new to deadlock",
    "new at deadlock",
    "beginners",
    "first hero",
    "good first hero",
    "how to start",
    "dos and donts",
    "do and dont",
    "what should i focus",
    "basic guide",
    "learn",
    "first match",
    "first matches",
    "yeni baslayan",
]
BEGINNER_HERO_TERMS = [
    "beginner hero",
    "easy hero",
    "easiest hero",
    "starter hero",
    "which hero should i play",
    "first hero",
    "good first hero",
    "new player hero",
    "forgiving hero",
    "forgiving role",
    "forgiving roles",
    "forgiving for new players",
    "forgiving for new player",
    "forgiving",
    "hero roles",
    "which role is easiest",
    "low execution",
    "low skill floor",
    "simple hero",
    "safe hero",
    "hangi hero",
    "kolay hero",
]
LANING_ARCHETYPE_TERMS = [
    "lane against",
    "laning against",
    "long range",
    "long-range",
    "poke",
    "poke heavy",
    "poke-heavy",
    "harass",
    "harassed",
    "outranged",
    "pressure in lane",
    "ranged opponent",
    "ranged hero",
    "lane",
    "laning",
    "koridor",
    "durtme",
]
TEAMFIGHT_CC_COMBO_TERMS = [
    "teamfight",
    "team fight",
    "fight",
    "fights",
    "combo",
    "combination",
    "combinations",
    "follow up",
    "follow-up",
    "initiation",
    "initiator",
    "engage",
    "crowd control",
    "cc chain",
    "chain cc",
    "who should follow",
    "layer abilities",
    "ability layering",
    "layer cooldowns",
    "cooldown layering",
    "chain abilities",
    "use abilities together",
    "overlap cc",
    "waste cc",
    "commit to a fight",
    "committing to a fight",
]
MATCHUP_ADVICE_TERMS = [
    "matchup",
    "matchups",
    "matchup advice",
    "hard matchup",
    "best matchups",
    "worst matchups",
    "listed as",
    "versus",
    "vs",
    "into",
    "against",
    "play lane against",
    "lane against",
]
PUSH_OBJECTIVE_TERMS = [
    "push the guardian",
    "push guardian",
    "take guardian",
    "pressure guardian",
    "push the walker",
    "take walker",
]
PLAYING_AHEAD_TERMS = [
    "when ahead",
    "play when ahead",
    "while ahead",
    "we are ahead",
    "protect lead",
    "close out",
    "overextend",
    "overextending",
]
MAP_AWARENESS_TERMS = [
    "map awareness",
    "minimap",
    "mini map",
    "missing enemies",
    "enemy missing",
    "rotations",
    "track rotations",
    "map dark",
    "where enemies are",
]
DEFEND_BASE_TERMS = [
    "defend base",
    "defend the base",
    "defend our base",
    "base defense",
    "defend patron",
    "defend the patron",
]
WEAK_SIDE_TERMS = [
    "dying alone",
    "die alone",
    "avoid dying alone",
    "isolated",
    "caught alone",
]
LATE_GAME_FIGHT_TERMS = [
    "late game fights",
    "late-game fights",
    "prepare for late game",
    "prepare for late-game",
]
UNSUPPORTED_OFFTOPIC_TERMS = [
    "pizza",
    "topping",
    "movie",
    "weather",
    "stock price",
    "vibes",
    "pretend",
    "next patch",
    "future patch",
    "will be nerfed",
    "will get nerfed",
    "will be buffed",
    "secretly change",
    "secretly changed",
]


@dataclass
class ResolvedEntity:
    entity_id: str
    display_name: str

    @classmethod
    def from_entry(cls, entry: EntityEntry) -> "ResolvedEntity":
        return cls(entity_id=entry.entity_id, display_name=entry.display_name)

    def to_dict(self) -> Dict[str, Any]:
        return {"entity_id": self.entity_id, "display_name": self.display_name}


@dataclass
class ResolvedQuery:
    query: str
    normalized_query: str
    heroes: List[ResolvedEntity] = field(default_factory=list)
    items: List[ResolvedEntity] = field(default_factory=list)
    cc_kinds: List[str] = field(default_factory=list)
    phases: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    hero_traits: List[str] = field(default_factory=list)
    intents: List[str] = field(default_factory=list)
    query_class: str = "general"
    synonyms_matched: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "normalized_query": self.normalized_query,
            "heroes": [entity.to_dict() for entity in self.heroes],
            "items": [entity.to_dict() for entity in self.items],
            "cc_kinds": self.cc_kinds,
            "phases": self.phases,
            "categories": self.categories,
            "hero_traits": self.hero_traits,
            "intents": self.intents,
            "query_class": self.query_class,
            "synonyms_matched": self.synonyms_matched,
            "confidence": self.confidence,
        }


class EntityResolver:
    def __init__(self, dictionary: Optional[SynonymDictionary] = None) -> None:
        self.dictionary = dictionary or SynonymDictionary()

    def resolve(self, query: str) -> ResolvedQuery:
        normalized = normalize_text(query)
        all_matches = self.dictionary.match(query)
        term_matches = [match for match in all_matches if match.kind == "term"]

        heroes = [ResolvedEntity.from_entry(entry) for entry in self.dictionary.resolve_heroes(query)]
        items = [ResolvedEntity.from_entry(entry) for entry in self.dictionary.resolve_items(query)]
        items = self._filter_contextual_items(normalized, items)
        cc_kinds = self._dedupe(self.dictionary.resolve_cc_kinds(query))
        phases = self._detect_phases(normalized, term_matches)
        categories = self._detect_categories(normalized, term_matches)
        hero_traits = self._detect_hero_traits(normalized)
        intents = self._detect_intents(normalized, heroes, items, cc_kinds, phases, categories, hero_traits)
        query_class = intents[0] if intents else "general"
        confidence = self._confidence(heroes, items, cc_kinds, phases, categories, hero_traits, intents)

        return ResolvedQuery(
            query=query,
            normalized_query=normalized,
            heroes=heroes,
            items=items,
            cc_kinds=cc_kinds,
            phases=phases,
            categories=categories,
            hero_traits=hero_traits,
            intents=intents,
            query_class=query_class,
            synonyms_matched=[match.to_dict() for match in all_matches],
            confidence=confidence,
        )

    def _detect_phases(self, normalized: str, term_matches: Sequence[AliasMatch]) -> List[str]:
        out: List[str] = []
        for phase, aliases in PHASE_ALIASES.items():
            if self._has_any_alias(normalized, aliases):
                out.append(phase)
        for match in term_matches:
            if match.canonical in PHASE_ALIASES and match.canonical not in out:
                out.append(match.canonical)
        return self._dedupe(out)

    def _filter_contextual_items(self, normalized: str, items: Sequence[ResolvedEntity]) -> List[ResolvedEntity]:
        """Avoid treating archetype phrases as item mentions in lane/opponent queries."""
        filtered: List[ResolvedEntity] = []
        archetype_context = self._has_any_alias(
            normalized,
            ["opponent", "against", "lane", "laning", "hero", "poke heavy", "poke-heavy", "harassed", "outranged"],
        )
        for item in items:
            if item.entity_id == "item:long-range" and archetype_context:
                continue
            filtered.append(item)
        return filtered

    def _detect_categories(self, normalized: str, term_matches: Sequence[AliasMatch]) -> List[str]:
        out: List[str] = []
        for category, aliases in CATEGORY_ALIASES.items():
            if self._has_any_alias(normalized, aliases):
                out.append(category)
        for match in term_matches:
            for category in TERM_TO_CATEGORY.get(match.canonical, []):
                out.append(category)
        # Generic "defensive item" should search both defensive axes.
        if self._has_any_alias(normalized, ["defensive", "defense", "survive", "toughness"]):
            out.extend(["defensive_bullet", "defensive_spirit"])
        return self._dedupe(out)

    def _detect_hero_traits(self, normalized: str) -> List[str]:
        out: List[str] = []
        for trait, aliases in HERO_TRAIT_ALIASES.items():
            if self._has_any_alias(normalized, aliases):
                out.append(trait)
        return self._dedupe(out)

    def _detect_intents(
        self,
        normalized: str,
        heroes: Sequence[ResolvedEntity],
        items: Sequence[ResolvedEntity],
        cc_kinds: Sequence[str],
        phases: Sequence[str],
        categories: Sequence[str],
        hero_traits: Sequence[str],
    ) -> List[str]:
        intents: List[str] = []
        if self._has_any_alias(normalized, UNSUPPORTED_OFFTOPIC_TERMS):
            intents.append("unsupported")

        has_patch = "patch" in normalized
        has_update = "update" in normalized or "updated" in normalized
        hero_patch_lookup = bool(heroes) and self._has_any_alias(normalized, HERO_PATCH_LOOKUP_TERMS)
        if self._has_any_alias(normalized, LATEST_PATCH_TERMS) or (
            has_patch and self._has_any_alias(normalized, ["latest", "recent", "newest", "current", "last"])
        ) or (
            (has_patch or has_update) and hero_patch_lookup
        ):
            intents.append("latest_patch")

        if cc_kinds and (
            self._has_any_alias(normalized, CC_DEFINITION_TERMS)
            or len(cc_kinds) > 1
            or "crowd control" in normalized
            or "cc" in normalized.split()
        ):
            intents.append("cc_definition")

        has_minute_soul_context = self._has_any_alias(normalized, ["minute", "minutes", "min"]) and self._has_any_alias(
            normalized, ["soul", "souls"]
        )
        if has_minute_soul_context or self._has_any_alias(normalized, SOUL_TARGET_TERMS):
            intents.append("soul_target")

        if has_minute_soul_context and (
            heroes
            or self._has_any_alias(normalized, LIVE_LANE_DECISION_TERMS + ["against", "versus", "vs", "into", "opponent"])
        ):
            intents.append("live_lane_decision")

        if self._has_any_alias(normalized, WIN_RATE_TERMS):
            intents.append("hero_win_rates")

        if self._has_any_alias(normalized, JUNGLE_TIMING_TERMS) and self._has_any_alias(
            normalized,
            ["when", "should", "safe", "unsafe", "wave", "lane", "farm", "clear", "rotate", "unsecured"],
        ):
            intents.append("jungle_timing")

        if self._has_any_alias(normalized, MATCHUP_ADVICE_TERMS) and (
            heroes or self._has_any_alias(normalized, ["matchup", "matchups", "opponent"])
        ):
            intents.append("matchup_advice")

        if self._has_any_alias(normalized, OBJECTIVE_TIMING_TERMS + PUSH_OBJECTIVE_TERMS):
            intents.append("objective_timing")

        if self._has_any_alias(normalized, SOUL_DEFICIT_TERMS) and self._has_any_alias(
            normalized, MACRO_FARMING_TERMS + ["fight", "fights", "feeding", "dying", "map", "objective", "avoid", "prioritize", "play"]
        ):
            intents.append("soul_deficit_recovery")

        if self._has_any_alias(normalized, MACRO_FARMING_TERMS):
            intents.append("macro_farming")

        has_beginner_context = self._has_any_alias(normalized, BEGINNER_GUIDE_TERMS)
        has_hero_choice_context = self._has_any_alias(normalized, BEGINNER_HERO_TERMS) or (
            has_beginner_context and self._has_any_alias(normalized, HERO_BY_ROLE_TERMS)
        ) or (
            has_beginner_context and heroes and self._has_any_alias(normalized, ["build", "summary", "starter build"])
        )
        if has_hero_choice_context:
            intents.append("beginner_hero_recommendation")

        if has_beginner_context:
            intents.append("beginner_guide")

        if self._has_any_alias(normalized, TEAMFIGHT_CC_COMBO_TERMS):
            intents.append("teamfight_cc_combo")

        if self._has_any_alias(normalized, TEAMFIGHT_CC_COMBO_TERMS + LATE_GAME_FIGHT_TERMS) and self._has_any_alias(
            normalized, ["ability", "abilities", "cooldown", "cooldowns", "layer", "teamfight", "fight", "fights", "late game"]
        ):
            intents.append("ability_layering")

        if self._has_any_alias(normalized, PLAYING_AHEAD_TERMS):
            intents.append("playing_from_ahead")

        if self._has_any_alias(normalized, MAP_AWARENESS_TERMS):
            intents.append("map_awareness_training")

        if self._has_any_alias(normalized, DEFEND_BASE_TERMS):
            intents.append("defend_vs_cross_map_trade")

        if self._has_any_alias(normalized, WEAK_SIDE_TERMS):
            intents.append("weak_side_recovery")

        if self._has_any_alias(normalized, LANING_ARCHETYPE_TERMS) and self._has_any_alias(
            normalized, ["against", "opponent", "hero", "lane", "laning", "harass", "harassed", "outranged", "poke"]
        ):
            intents.append("laning_vs_archetype")

        has_item_terms = self._has_any_alias(normalized, ITEM_TERMS)
        has_hero_build_request = bool(heroes) and self._has_any_alias(normalized, HERO_BUILD_ITEM_TERMS)
        if (categories or phases or items or has_hero_build_request) and has_item_terms:
            intents.append("item_recommendation")

        if heroes and self._has_any_alias(normalized, COUNTER_TERMS):
            intents.append("counter_pick")

        if hero_traits and self._has_any_alias(normalized, HERO_BY_ROLE_TERMS + TIER_TERMS):
            intents.append("hero_by_role")

        if self._has_any_alias(normalized, TIER_TERMS):
            intents.append("tier_list")

        if heroes and self._has_any_alias(normalized, ENTITY_DEFINITION_TERMS):
            intents.append("entity_definition")

        return self._dedupe(intents)

    def _confidence(
        self,
        heroes: Sequence[Any],
        items: Sequence[Any],
        cc_kinds: Sequence[str],
        phases: Sequence[str],
        categories: Sequence[str],
        hero_traits: Sequence[str],
        intents: Sequence[str],
    ) -> float:
        score = 0.0
        if intents:
            score += 0.35
        if heroes or items or cc_kinds:
            score += 0.30
        if phases or categories or hero_traits:
            score += 0.25
        if len(intents) > 1:
            score += 0.10
        return min(score, 1.0)

    @staticmethod
    def _has_any_alias(normalized: str, aliases: Sequence[str]) -> bool:
        for alias in aliases:
            norm_alias = normalize_text(alias)
            if any(find_alias_spans(normalized, norm_alias)):
                return True
        return False

    @staticmethod
    def _dedupe(values: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()
        for value in values:
            if value and value not in seen:
                out.append(value)
                seen.add(value)
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve RAG v2 query entities and intents.")
    parser.add_argument("--query", action="append", required=True, help="Query text. Repeat for multiple queries.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    return parser.parse_args()


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> int:
    configure_stdio()
    args = parse_args()
    resolver = EntityResolver()
    payload = [resolver.resolve(query).to_dict() for query in args.query]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in payload:
            print(f"\nQuery: {item['query']}")
            print(f"Class: {item['query_class']} confidence={item['confidence']:.2f}")
            print(f"Heroes: {', '.join(e['display_name'] for e in item['heroes']) or '-'}")
            print(f"Items: {', '.join(e['display_name'] for e in item['items']) or '-'}")
            print(f"CC kinds: {', '.join(item['cc_kinds']) or '-'}")
            print(f"Phases: {', '.join(item['phases']) or '-'}")
            print(f"Categories: {', '.join(item['categories']) or '-'}")
            print(f"Hero traits: {', '.join(item['hero_traits']) or '-'}")
            print(f"Intents: {', '.join(item['intents']) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
