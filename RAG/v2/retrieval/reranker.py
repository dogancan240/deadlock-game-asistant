#!/usr/bin/env python3
"""Phase 6: final feature reranker for RAG v2.

Light mode is deterministic and dependency-light. It scores direct-rule
candidates and Phase 4 hybrid candidates with the planned formula:

    final_score = weighted_feature_sum * extraction_confidence

Heavy mode is opt-in and adds a cross-encoder pass over the light top-N.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from RAG.v2.entity_resolver import EntityResolver, ResolvedQuery
    from RAG.v2.retrieval.decision_rules import ChunkStore, DecisionRules, RuleChunk
    from RAG.v2.retrieval.hybrid_search import HybridSearcher, SearchResult
except ImportError:  # Running as `python RAG/v2/retrieval/reranker.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from entity_resolver import EntityResolver, ResolvedQuery
    from retrieval.decision_rules import ChunkStore, DecisionRules, RuleChunk
    from retrieval.hybrid_search import HybridSearcher, SearchResult


DEFAULT_HEAVY_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_WEIGHTS = {
    "vector": 0.30,
    "bm25": 0.20,
    "intent": 0.15,
    "entity": 0.10,
    "freshness": 0.05,
    "quality": 0.10,
    "source": 0.10,
}


@dataclass(frozen=True)
class RerankWeights:
    vector: float = 0.30
    bm25: float = 0.20
    intent: float = 0.15
    entity: float = 0.10
    freshness: float = 0.05
    quality: float = 0.10
    source: float = 0.10

    @classmethod
    def default(cls) -> "RerankWeights":
        return cls(**DEFAULT_WEIGHTS)

    @classmethod
    def from_json(cls, value: Optional[str]) -> "RerankWeights":
        if not value:
            return cls.default()
        payload = json.loads(value)
        if not isinstance(payload, dict):
            raise ValueError("--weights-json must be a JSON object")
        data = dict(DEFAULT_WEIGHTS)
        for key in data:
            if key in payload:
                data[key] = float(payload[key])
        return cls(**data)

    def to_dict(self) -> Dict[str, float]:
        return {
            "vector": self.vector,
            "bm25": self.bm25,
            "intent": self.intent,
            "entity": self.entity,
            "freshness": self.freshness,
            "quality": self.quality,
            "source": self.source,
        }


@dataclass
class Candidate:
    id: str
    chunk_type: str
    title: str
    content: str
    metadata: Dict[str, Any]
    vector_distance: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rule_score: Optional[float] = None
    rule_name: Optional[str] = None
    match_reason: Optional[str] = None

    @classmethod
    def from_any(cls, value: Any, *, rule_name: Optional[str] = None) -> "Candidate":
        if isinstance(value, Candidate):
            return value
        if isinstance(value, SearchResult):
            return cls(
                id=value.row_id,
                chunk_type=value.chunk_type,
                title=value.title,
                content=value.document,
                metadata=value.metadata or {},
                vector_distance=value.vector_distance,
                bm25_score=value.bm25_score,
                rrf_score=value.rrf_score,
            )
        if isinstance(value, RuleChunk):
            return cls(
                id=value.id,
                chunk_type=value.chunk_type,
                title=value.title,
                content=value.content,
                metadata=value.metadata or {},
                rule_score=value.score,
                rule_name=rule_name,
                match_reason=value.match_reason,
            )
        if isinstance(value, dict):
            metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
            return cls(
                id=str(value.get("id") or value.get("row_id") or ""),
                chunk_type=str(value.get("chunk_type") or metadata.get("chunk_type") or ""),
                title=str(value.get("title") or ""),
                content=str(value.get("content") or value.get("document") or ""),
                metadata=metadata,
                vector_distance=to_optional_float(value.get("vector_distance")),
                bm25_score=to_optional_float(value.get("bm25_score")),
                rrf_score=to_optional_float(value.get("rrf_score")),
                rule_score=to_optional_float(value.get("score") if "score" in value else value.get("rule_score")),
                rule_name=value.get("rule_name") if isinstance(value.get("rule_name"), str) else rule_name,
                match_reason=value.get("match_reason") if isinstance(value.get("match_reason"), str) else None,
            )
        raise TypeError(f"Unsupported candidate type: {type(value)!r}")


@dataclass
class RerankFeatures:
    norm_vector_sim: float
    norm_bm25_score: float
    intent_tag_overlap: float
    entity_match: float
    freshness_score: float
    content_quality: float
    source_priority: float
    extraction_confidence: float

    def weighted_sum(self, weights: RerankWeights) -> float:
        return (
            weights.vector * self.norm_vector_sim
            + weights.bm25 * self.norm_bm25_score
            + weights.intent * self.intent_tag_overlap
            + weights.entity * self.entity_match
            + weights.freshness * self.freshness_score
            + weights.quality * self.content_quality
            + weights.source * self.source_priority
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "norm_vector_sim": round(self.norm_vector_sim, 6),
            "norm_bm25_score": round(self.norm_bm25_score, 6),
            "intent_tag_overlap": round(self.intent_tag_overlap, 6),
            "entity_match": round(self.entity_match, 6),
            "freshness_score": round(self.freshness_score, 6),
            "content_quality": round(self.content_quality, 6),
            "source_priority": round(self.source_priority, 6),
            "extraction_confidence": round(self.extraction_confidence, 6),
        }


@dataclass
class RerankedResult:
    rank: int
    id: str
    chunk_type: str
    title: str
    content: str
    metadata: Dict[str, Any]
    final_score: float
    light_score: float
    features: RerankFeatures
    weighted_sum: float
    vector_distance: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rule_score: Optional[float] = None
    rule_name: Optional[str] = None
    match_reason: Optional[str] = None
    heavy_score: Optional[float] = None

    def to_dict(self, *, include_content: bool = True) -> Dict[str, Any]:
        payload = {
            "rank": self.rank,
            "id": self.id,
            "chunk_type": self.chunk_type,
            "title": self.title,
            "final_score": round(self.final_score, 6),
            "light_score": round(self.light_score, 6),
            "weighted_sum": round(self.weighted_sum, 6),
            "features": self.features.to_dict(),
            "vector_distance": self.vector_distance,
            "bm25_score": self.bm25_score,
            "rrf_score": self.rrf_score,
            "rule_score": self.rule_score,
            "rule_name": self.rule_name,
            "match_reason": self.match_reason,
            "heavy_score": self.heavy_score,
            "metadata": self.metadata,
        }
        if include_content:
            payload["content"] = self.content
        return payload


class Reranker:
    def __init__(
        self,
        *,
        weights: Optional[RerankWeights] = None,
        heavy_model_name: str = DEFAULT_HEAVY_MODEL,
        device: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        self.weights = weights or RerankWeights.default()
        self.heavy_model_name = heavy_model_name
        self.device = device
        self.local_files_only = local_files_only
        self._heavy_model: Any = None

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        *,
        resolved_query: Optional[ResolvedQuery] = None,
        top_k: int = 5,
        mode: str = "light",
        heavy_top_n: int = 20,
    ) -> List[RerankedResult]:
        if top_k <= 0:
            raise ValueError("top_k must be > 0")
        normalized_candidates = [Candidate.from_any(candidate) for candidate in candidates]
        normalized_candidates = [candidate for candidate in normalized_candidates if candidate.id]
        if not normalized_candidates:
            return []

        resolved = resolved_query or EntityResolver().resolve(query)
        vector_norms = normalize_values(
            [vector_similarity(candidate.vector_distance) for candidate in normalized_candidates],
            missing_as_zero=True,
        )
        bm25_norms = normalize_values(
            [candidate.bm25_score for candidate in normalized_candidates],
            missing_as_zero=True,
        )
        rule_norms = normalize_values(
            [candidate.rule_score for candidate in normalized_candidates],
            missing_as_zero=True,
        )

        light_results: List[RerankedResult] = []
        for idx, candidate in enumerate(normalized_candidates):
            features = self._features(candidate, resolved, vector_norms[idx], bm25_norms[idx])
            weighted_sum = features.weighted_sum(self.weights)
            rule_boost = 0.05 * rule_norms[idx] if candidate.rule_score is not None else 0.0
            light_score = (weighted_sum * features.extraction_confidence) + rule_boost
            light_results.append(
                RerankedResult(
                    rank=0,
                    id=candidate.id,
                    chunk_type=candidate.chunk_type,
                    title=candidate.title,
                    content=candidate.content,
                    metadata=candidate.metadata,
                    final_score=light_score,
                    light_score=light_score,
                    features=features,
                    weighted_sum=weighted_sum,
                    vector_distance=candidate.vector_distance,
                    bm25_score=candidate.bm25_score,
                    rrf_score=candidate.rrf_score,
                    rule_score=candidate.rule_score,
                    rule_name=candidate.rule_name,
                    match_reason=candidate.match_reason,
                )
            )

        ranked = sorted(light_results, key=sort_key)
        if mode == "heavy":
            ranked = self._apply_heavy(query, ranked[:heavy_top_n]) + ranked[heavy_top_n:]
            ranked = sorted(ranked, key=sort_key)
        elif mode != "light":
            raise ValueError("--mode must be light or heavy")

        for rank, result in enumerate(ranked[:top_k], start=1):
            result.rank = rank
        return ranked[:top_k]

    def _features(
        self,
        candidate: Candidate,
        resolved: ResolvedQuery,
        norm_vector_sim: float,
        norm_bm25_score: float,
    ) -> RerankFeatures:
        meta = candidate.metadata or {}
        intent_score = intent_overlap(meta, resolved)
        if candidate.rule_name and candidate.rule_name in set(resolved.intents):
            intent_score = max(intent_score, 0.5)
        return RerankFeatures(
            norm_vector_sim=clamp01(norm_vector_sim),
            norm_bm25_score=clamp01(norm_bm25_score),
            intent_tag_overlap=intent_score,
            entity_match=entity_match_score(meta, resolved),
            freshness_score=freshness_score(meta),
            content_quality=content_quality(meta, candidate.content),
            source_priority=source_priority(meta),
            extraction_confidence=extraction_confidence(meta),
        )

    def _apply_heavy(self, query: str, results: List[RerankedResult]) -> List[RerankedResult]:
        if not results:
            return results
        model = self._load_heavy_model()
        pairs = [(query, result.content or result.title) for result in results]
        scores = model.predict(pairs)
        normalized_scores = normalize_values([float(score) for score in scores], missing_as_zero=True)
        for result, heavy_score in zip(results, normalized_scores):
            result.heavy_score = heavy_score
            result.final_score = (0.80 * result.light_score) + (0.20 * heavy_score)
        return results

    def _load_heavy_model(self) -> Any:
        if self._heavy_model is not None:
            return self._heavy_model
        if self.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Heavy rerank requires sentence-transformers CrossEncoder.") from exc
        kwargs: Dict[str, Any] = {}
        if self.device:
            kwargs["device"] = self.device
        if self.local_files_only:
            kwargs["local_files_only"] = True
        self._heavy_model = CrossEncoder(self.heavy_model_name, **kwargs)
        return self._heavy_model


def sort_key(result: RerankedResult) -> Tuple[float, float, float, str]:
    return (
        -result.final_score,
        -(result.rrf_score or 0.0),
        -(result.rule_score or 0.0),
        result.id,
    )


def to_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def normalize_values(values: Sequence[Optional[float]], *, missing_as_zero: bool) -> List[float]:
    present = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not present:
        return [0.0 for _ in values]
    lo = min(present)
    hi = max(present)
    if math.isclose(lo, hi):
        return [1.0 if value is not None else 0.0 for value in values]
    out: List[float] = []
    for value in values:
        if value is None:
            out.append(0.0 if missing_as_zero else lo)
        else:
            out.append((float(value) - lo) / (hi - lo))
    return [clamp01(value) for value in out]


def vector_similarity(distance: Optional[float]) -> Optional[float]:
    if distance is None or not math.isfinite(distance):
        return None
    # Chroma cosine distance is usually in [0, 2] for normalized vectors.
    return clamp01(1.0 - max(distance, 0.0) / 2.0)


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


def resolved_entity_ids(resolved: ResolvedQuery) -> Set[str]:
    out = {entity.entity_id for entity in resolved.heroes}
    out.update(entity.entity_id for entity in resolved.items)
    out.update(f"ability_kind:{kind}" for kind in resolved.cc_kinds)
    return {item for item in out if item}


def intent_overlap(meta: Dict[str, Any], resolved: ResolvedQuery) -> float:
    query_tags = set(resolved.intents)
    query_tags.update(resolved.categories)
    query_tags.update(resolved.phases)
    query_tags.update(resolved.cc_kinds)
    query_tags.update(resolved.hero_traits)
    if not query_tags:
        return 0.0

    chunk_tags = set(as_list(meta.get("intent_tags")))
    chunk_tags.update(as_list(meta.get("tags")))
    chunk_tags.update(as_list(meta.get("categories")))
    chunk_tags.update(as_list(meta.get("typical_phase")))
    chunk_tags.update(as_list(meta.get("roles")))
    chunk_tags.update(as_list(meta.get("cc_kinds")))
    cc_kind = meta.get("cc_kind")
    if isinstance(cc_kind, str):
        chunk_tags.add(cc_kind)
    if not chunk_tags:
        return 0.0
    overlap = query_tags & chunk_tags
    return clamp01(len(overlap) / max(min(len(query_tags), 4), 1))


def entity_match_score(meta: Dict[str, Any], resolved: ResolvedQuery) -> float:
    wanted = resolved_entity_ids(resolved)
    if not wanted:
        return 0.0
    exact_matches = wanted & primary_entity_ids(meta)
    if exact_matches:
        return clamp01(len(exact_matches) / max(len(wanted), 1))
    candidate_ids = metadata_entity_ids(meta)
    cc_kind = meta.get("cc_kind")
    if isinstance(cc_kind, str):
        candidate_ids.add(f"ability_kind:{cc_kind}")
    matched = wanted & candidate_ids
    return 0.4 * clamp01(len(matched) / max(len(wanted), 1))


def freshness_score(meta: Dict[str, Any]) -> float:
    if meta.get("is_latest_patch") is True:
        return 1.0
    rank = to_optional_float(meta.get("patch_rank"))
    if rank is not None and rank >= 0:
        return clamp01(1.0 / (1.0 + rank))
    scope = str(meta.get("time_scope") or "").casefold()
    if scope == "snapshot":
        return 0.65
    if scope == "evergreen":
        return 0.55
    if scope == "historical":
        return 0.35
    return 0.50


def content_quality(meta: Dict[str, Any], content: str) -> float:
    quality = meta.get("quality")
    if isinstance(quality, dict):
        value = to_optional_float(quality.get("content_quality_score"))
        if value is not None:
            return clamp01(value)
    length = len(content or "")
    if length <= 0:
        return 0.0
    return clamp01(length / 600.0)


def source_priority(meta: Dict[str, Any]) -> float:
    value = to_optional_float(meta.get("source_priority"))
    if value is not None:
        return clamp01(value)
    quality = meta.get("quality")
    if isinstance(quality, dict):
        value = to_optional_float(quality.get("source_priority"))
        if value is not None:
            return clamp01(value)
    return 0.50


def extraction_confidence(meta: Dict[str, Any]) -> float:
    quality = meta.get("quality")
    if isinstance(quality, dict):
        value = to_optional_float(quality.get("extraction_confidence"))
        if value is not None:
            return clamp01(value)
    value = to_optional_float(meta.get("confidence"))
    if value is not None:
        return clamp01(value)
    return 1.0


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6: final rerank for RAG v2 retrieval candidates.")
    parser.add_argument("--query", action="append", required=True, help="Query text. Repeat for multiple queries.")
    parser.add_argument("--source", choices=("auto", "rules", "hybrid"), default="auto", help="Candidate source.")
    parser.add_argument("--mode", choices=("light", "heavy"), default="light", help="Rerank mode.")
    parser.add_argument("--top-k", type=int, default=5, help="Final top K results.")
    parser.add_argument("--candidate-k", type=int, default=30, help="Candidate count from source retrieval.")
    parser.add_argument("--heavy-top-n", type=int, default=20, help="How many light candidates heavy mode reranks.")
    parser.add_argument("--weights-json", type=str, default=None, help="Optional weight override JSON object.")
    parser.add_argument("--bm25-only", action="store_true", help="For source=hybrid, skip vector search.")
    parser.add_argument("--local-files-only", action="store_true", help="Load embedding/reranker models from local cache only.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--max-doc-chars", type=int, default=320, help="Text preview length.")
    return parser.parse_args()


def gather_candidates(
    query: str,
    *,
    source: str,
    candidate_k: int,
    bm25_only: bool,
    local_files_only: bool,
    device: Optional[str],
) -> Tuple[ResolvedQuery, List[Any], Optional[str]]:
    resolver = EntityResolver()
    resolved = resolver.resolve(query)
    rule_name: Optional[str] = None

    if source in {"auto", "rules"}:
        rule_result = DecisionRules(resolver=resolver).apply(resolved, top_k=candidate_k)
        if rule_result.matched or source == "rules":
            rule_name = rule_result.rule_name
            return resolved, [Candidate.from_any(item, rule_name=rule_result.rule_name) for item in rule_result.results], rule_name

    searcher = HybridSearcher(load_vector=not bm25_only, local_files_only=local_files_only, device=device)
    candidates = searcher.search(
        query,
        top_k=candidate_k,
        vector_k=max(candidate_k, 10),
        bm25_k=max(candidate_k, 10),
        use_vector=not bm25_only,
        use_bm25=True,
    )
    return resolved, candidates, rule_name


def preview(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rstrip() + "..."


def print_text(query: str, results: Sequence[RerankedResult], max_doc_chars: int) -> None:
    print(f"\n=== Query: {query} ===")
    print(f"results: {len(results)}")
    for item in results:
        print(f"\n  #{item.rank} id={item.id}")
        print(
            f"    final={item.final_score:.6f} light={item.light_score:.6f} "
            f"chunk_type={item.chunk_type} rule={item.rule_name or '-'}"
        )
        print(
            "    features: "
            f"v={item.features.norm_vector_sim:.3f} "
            f"b={item.features.norm_bm25_score:.3f} "
            f"intent={item.features.intent_tag_overlap:.3f} "
            f"entity={item.features.entity_match:.3f} "
            f"fresh={item.features.freshness_score:.3f} "
            f"quality={item.features.content_quality:.3f} "
            f"source={item.features.source_priority:.3f} "
            f"conf={item.features.extraction_confidence:.3f}"
        )
        if item.title:
            print(f"    title: {item.title}")
        print(f"    document: {preview(item.content, max_doc_chars)}")


def main() -> int:
    configure_stdio()
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k <= 0 or args.heavy_top_n <= 0:
        raise ValueError("--top-k, --candidate-k, and --heavy-top-n must be > 0")
    weights = RerankWeights.from_json(args.weights_json)
    reranker = Reranker(weights=weights, device=args.device, local_files_only=args.local_files_only)

    payload: List[Dict[str, Any]] = []
    for query in args.query:
        resolved, candidates, rule_name = gather_candidates(
            query,
            source=args.source,
            candidate_k=args.candidate_k,
            bm25_only=args.bm25_only,
            local_files_only=args.local_files_only,
            device=args.device,
        )
        results = reranker.rerank(
            query,
            candidates,
            resolved_query=resolved,
            top_k=args.top_k,
            mode=args.mode,
            heavy_top_n=args.heavy_top_n,
        )
        if args.json:
            payload.append(
                {
                    "query": query,
                    "source": args.source,
                    "rule_name": rule_name,
                    "mode": args.mode,
                    "weights": weights.to_dict(),
                    "candidate_count": len(candidates),
                    "resolved_query": resolved.to_dict(),
                    "results": [result.to_dict(include_content=True) for result in results],
                }
            )
        else:
            print_text(query, results, args.max_doc_chars)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
