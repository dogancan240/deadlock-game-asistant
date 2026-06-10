from __future__ import annotations

from typing import Any

from backend.app.schemas.retrieval_schema import RetrievedChunk, RetrievedContext, RouteInfo, SourceCitation


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if hasattr(value, "__dict__"):
        return {key: _plain(item) for key, item in vars(value).items() if not key.startswith("_")}
    return str(value)


def _source_urls(metadata: dict[str, Any]) -> list[str]:
    urls = metadata.get("source_urls") or []
    if isinstance(urls, str):
        urls = [urls]
    if not isinstance(urls, list):
        urls = []
    source_url = metadata.get("source_url")
    if source_url:
        urls.append(source_url)
    return sorted({str(url) for url in urls if str(url).strip()})


def map_query_run(run: Any) -> RetrievedContext:
    raw = run.to_dict(include_content=True) if hasattr(run, "to_dict") else _plain(run)
    result_items = getattr(run, "results", []) or []

    chunks: list[RetrievedChunk] = []
    sources: list[SourceCitation] = []
    for item in result_items:
        metadata = _plain(getattr(item, "metadata", {}) or {})
        chunk_id = str(getattr(item, "id", "") or "")
        title = str(getattr(item, "title", "") or "")
        chunk_type = str(getattr(item, "chunk_type", "") or "")
        score = float(getattr(item, "final_score", 0.0) or 0.0)
        content = str(getattr(item, "content", "") or "")
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                title=title,
                chunk_type=chunk_type,
                content=content,
                score=score,
                metadata=metadata,
            )
        )
        sources.append(
            SourceCitation(
                chunk_id=chunk_id,
                title=title,
                chunk_type=chunk_type,
                score=round(score, 6),
                source_urls=_source_urls(metadata),
            )
        )

    route = RouteInfo(
        query_type=classify_query_type(raw, chunks),
        rule_name=raw.get("rule_name") or None,
        answerability=raw.get("answerability") or "unknown",
        candidate_source=raw.get("candidate_source") or "none",
        evidence_status=raw.get("evidence_status") or "unknown",
        evidence_reason=raw.get("evidence_reason") or "",
    )
    return RetrievedContext(
        query=raw.get("query") or "",
        route=route,
        sources=sources,
        chunks=chunks,
        raw=raw,
    )


def classify_query_type(raw: dict[str, Any], chunks: list[RetrievedChunk]) -> str:
    answerability = str(raw.get("answerability") or "")
    if answerability == "unsupported":
        return "unsupported"

    rule_name = str(raw.get("rule_name") or "")
    resolved = raw.get("resolved_query") if isinstance(raw.get("resolved_query"), dict) else {}
    intents = {str(item) for item in resolved.get("intents") or []}
    chunk_types = {chunk.chunk_type for chunk in chunks}

    if "hero_win_rates" in intents or rule_name == "hero_win_rates" or "hero_win_rate_snapshot" in chunk_types:
        return "hero_win_rates"
    if "live_lane_decision" in intents or rule_name == "live_lane_decision":
        return "live_lane_decision"
    if "jungle_timing" in intents or rule_name == "jungle_timing":
        return "jungle_timing"
    if "soul_target" in intents or rule_name == "soul_target" or "soul_target" in chunk_types:
        return "soul_target"
    if "matchup_advice" in intents or rule_name == "matchup_advice" or "matchup_advice" in chunk_types:
        return "matchup_advice"
    if (
        "beginner_hero_recommendation" in intents
        or rule_name in {"beginner_hero_recommendation", "beginner_hero_build_recommendation"}
    ):
        return "beginner_hero_recommendation"
    if rule_name == "latest_patch" or "patch_query" in intents or any("patch" in item for item in chunk_types):
        return "patch"
    if "item_recommendation" in intents or "item_lookup" in chunk_types or "item_profile" in chunk_types:
        return "item"
    if "build_advice" in chunk_types or "build_phase_advice" in chunk_types:
        return "build"
    if resolved.get("heroes") or "hero_profile" in chunk_types or rule_name in {"hero_by_role", "counter_pick"}:
        return "hero"
    if (
        "macro_farming" in intents
        or "soul_deficit_recovery" in intents
        or "objective_timing" in intents
        or any(item in chunk_types for item in {"macro_strategy", "objective_setup", "comeback_strategy"})
    ):
        return "macro"
    if "beginner_guide" in intents or "beginner_guide" in chunk_types:
        return "general_guide"
    return "general"
