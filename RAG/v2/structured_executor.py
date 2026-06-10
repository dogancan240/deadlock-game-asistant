#!/usr/bin/env python3
"""Deterministic structured computations for RAG v2 query answers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

try:
    from RAG.v2.query_analysis import QueryAnalysis
except ImportError:  # Running as `python RAG/v2/structured_executor.py`
    from query_analysis import QueryAnalysis


SOUL_BANDS = {
    5: (2500, 3500),
    8: (4000, 5500),
    10: (5500, 7000),
    12: (7000, 9000),
    15: (9500, 12000),
    20: (15000, 19000),
}


@dataclass(frozen=True)
class StructuredExecutor:
    """Computes simple numeric/snapshot operations outside the answer LLM."""

    def compute(self, analysis: QueryAnalysis, results: Sequence[Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        soul = self._soul_pace(analysis)
        if soul:
            payload["soul_pace"] = soul
        win_rates = self._win_rates(analysis, results)
        if win_rates:
            payload["win_rates"] = win_rates
        matchup = self._matchup_perspective(analysis, results)
        if matchup:
            payload["matchup_perspective"] = matchup
        patch = self._patch_scope(analysis, results)
        if patch:
            payload["patch_scope"] = patch
        return payload

    def _soul_pace(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        minute = analysis.slots.get("minute")
        souls = analysis.slots.get("souls")
        horizon = analysis.slots.get("next_horizon_minutes")
        if minute is None and horizon is None:
            return {}
        if horizon is not None:
            return {
                "time_expression": "next_horizon",
                "horizon_minutes": horizon,
                "note": "This means additional income over the next interval, not the total at minute five.",
            }
        band = interpolate_soul_band(int(minute))
        payload: Dict[str, Any] = {
            "time_expression": "point_in_time",
            "minute": int(minute),
            "band": {"low": band[0], "high": band[1], "interpolated": int(minute) not in SOUL_BANDS},
            "source": "local approximate presentation heuristic bands",
        }
        if souls is not None:
            payload["souls"] = int(souls)
            payload["classification"] = classify_soul_pace(int(souls), band)
        return payload

    def _win_rates(self, analysis: QueryAnalysis, results: Sequence[Any]) -> Dict[str, Any]:
        if analysis.primary_intent != "hero_win_rates" and "hero_win_rates" not in analysis.secondary_intents:
            return {}
        rows: List[Dict[str, Any]] = []
        for result in results:
            meta = getattr(result, "metadata", {}) or {}
            title = str(getattr(result, "title", "") or "")
            hero_id = str(meta.get("hero_id") or meta.get("primary_entity_id") or "")
            win_rate = _float_or_none(meta.get("tracklock_win_rate"))
            if win_rate is None:
                win_rate = _float_or_none(meta.get("tier_win_rate"))
            if hero_id.startswith("hero:") and win_rate is not None:
                rows.append({"hero_id": hero_id, "title": title, "win_rate": win_rate})
        rows.sort(key=lambda item: (-float(item["win_rate"]), str(item["hero_id"])))
        return {
            "scope": "local_snapshot",
            "count": len(rows),
            "top": rows[:10],
            "complete": bool(any(str(getattr(result, "chunk_type", "")) == "hero_win_rate_snapshot" for result in results)),
        }

    def _matchup_perspective(self, analysis: QueryAnalysis, results: Sequence[Any]) -> Dict[str, Any]:
        if analysis.primary_intent != "matchup_advice" and "matchup_advice" not in analysis.secondary_intents:
            return {}
        player = analysis.entities.get("player_hero") or {}
        enemy = analysis.entities.get("enemy_hero") or {}
        if not isinstance(player, dict) or not isinstance(enemy, dict):
            return {}
        player_id = str(player.get("entity_id") or "")
        enemy_id = str(enemy.get("entity_id") or "")
        for result in results:
            meta = getattr(result, "metadata", {}) or {}
            win_rate = _float_or_none(meta.get("win_rate_pct"))
            if win_rate is None:
                win_rate = _float_or_none(meta.get("tracklock_win_rate"))
            if win_rate is None:
                continue
            hero_id = str(meta.get("hero_id") or meta.get("primary_entity_id") or "")
            opponent_id = str(meta.get("opponent_hero_id") or "")
            if player_id and enemy_id and hero_id == player_id and opponent_id == enemy_id:
                return matchup_verdict(win_rate, perspective=player_id, opponent=enemy_id)
        return {}

    def _patch_scope(self, analysis: QueryAnalysis, results: Sequence[Any]) -> Dict[str, Any]:
        if analysis.primary_intent != "latest_patch" and "latest_patch" not in analysis.secondary_intents:
            return {}
        patch_ids = []
        for result in results:
            meta = getattr(result, "metadata", {}) or {}
            patch_id = str(meta.get("patch_id") or "")
            if patch_id and patch_id not in patch_ids:
                patch_ids.append(patch_id)
        return {
            "scope": analysis.entities.get("patch_scope") or "local_latest",
            "patch_ids": patch_ids,
            "live_current_confirmed": False,
        }


def interpolate_soul_band(minute: int) -> tuple[int, int]:
    if minute in SOUL_BANDS:
        return SOUL_BANDS[minute]
    keys = sorted(SOUL_BANDS)
    lower = max((key for key in keys if key < minute), default=keys[0])
    upper = min((key for key in keys if key > minute), default=keys[-1])
    if lower == upper:
        return SOUL_BANDS[lower]
    low_a, high_a = SOUL_BANDS[lower]
    low_b, high_b = SOUL_BANDS[upper]
    ratio = (minute - lower) / (upper - lower)
    return (round(low_a + (low_b - low_a) * ratio), round(high_a + (high_b - high_a) * ratio))


def classify_soul_pace(souls: int, band: tuple[int, int]) -> str:
    low, high = band
    if souls < low:
        return "behind"
    if souls > high:
        return "ahead"
    return "on_pace"


def matchup_verdict(win_rate: float, *, perspective: str, opponent: str) -> Dict[str, Any]:
    if win_rate < 49.0:
        verdict = "unfavorable"
    elif win_rate > 51.0:
        verdict = "favorable"
    else:
        verdict = "close"
    return {
        "perspective": perspective,
        "opponent": opponent,
        "win_rate": win_rate,
        "verdict": verdict,
        "note": "Win rate is interpreted from the stated hero perspective; below 50% is not favored.",
    }


def _float_or_none(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
