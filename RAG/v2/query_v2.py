#!/usr/bin/env python3
"""Phase 7: v2 query CLI.

Pipeline:
1. Resolve entities/intents.
2. Try high-confidence decision rules.
3. Fall back to Phase 4 hybrid vector+BM25 retrieval.
4. Apply Phase 6 final reranker.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

try:
    from RAG.v2.entity_resolver import EntityResolver, ResolvedQuery
    from RAG.v2.query_analysis import QueryAnalysis, QueryAnalyzer, evaluate_answerability
    from RAG.v2.retrieval.decision_rules import ChunkStore, DecisionRules, RuleResult
    from RAG.v2.retrieval.hybrid_search import (
        DEFAULT_BM25_INDEX,
        DEFAULT_CHROMA_PATH,
        DEFAULT_MAIN_COLLECTION_PREFIX,
        DEFAULT_MODEL_KEY,
        DEFAULT_MODEL_NAME,
        DEFAULT_RRF_K,
        DEFAULT_SYNONYMS,
        HybridSearcher,
    )
    from RAG.v2.retrieval.reranker import Candidate, Reranker, RerankWeights, RerankedResult
    from RAG.v2.structured_executor import StructuredExecutor
except ImportError:  # Running as `python RAG/v2/query_v2.py`
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from RAG.v2.entity_resolver import EntityResolver, ResolvedQuery
    from RAG.v2.query_analysis import QueryAnalysis, QueryAnalyzer, evaluate_answerability
    from RAG.v2.retrieval.decision_rules import ChunkStore, DecisionRules, RuleResult
    from RAG.v2.retrieval.hybrid_search import (
        DEFAULT_BM25_INDEX,
        DEFAULT_CHROMA_PATH,
        DEFAULT_MAIN_COLLECTION_PREFIX,
        DEFAULT_MODEL_KEY,
        DEFAULT_MODEL_NAME,
        DEFAULT_RRF_K,
        DEFAULT_SYNONYMS,
        HybridSearcher,
    )
    from RAG.v2.retrieval.reranker import Candidate, Reranker, RerankWeights, RerankedResult
    from RAG.v2.structured_executor import StructuredExecutor


DEFAULT_CHUNKS = Path("data-source/rag/chunks_v2/all_chunks_v2.jsonl")
DEFAULT_RULES = Path("RAG/v2/rules/decision_rules.json")
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 30
DEFAULT_VECTOR_K = 50
DEFAULT_BM25_K = 50


@dataclass
class QueryV2Run:
    query: str
    source_requested: str
    candidate_source: str
    rule_matched: bool
    rule_name: Optional[str]
    rule_reason: str
    mode: str
    weights: Dict[str, float]
    candidate_count: int
    resolved_query: Dict[str, Any]
    analysis: Dict[str, Any]
    query_plan: Dict[str, Any]
    structured_results: Dict[str, Any]
    coverage: Dict[str, Any]
    answerability: str
    evidence_status: str
    evidence_reason: str
    results: List[RerankedResult]

    def to_dict(self, *, include_content: bool = True) -> Dict[str, Any]:
        return {
            "query": self.query,
            "source_requested": self.source_requested,
            "candidate_source": self.candidate_source,
            "rule_matched": self.rule_matched,
            "rule_name": self.rule_name,
            "rule_reason": self.rule_reason,
            "mode": self.mode,
            "weights": self.weights,
            "candidate_count": self.candidate_count,
            "resolved_query": self.resolved_query,
            "analysis": self.analysis,
            "query_plan": self.query_plan,
            "structured_results": self.structured_results,
            "coverage": self.coverage,
            "answerability": self.answerability,
            "evidence_status": self.evidence_status,
            "evidence_reason": self.evidence_reason,
            "results": [result.to_dict(include_content=include_content) for result in self.results],
        }


class QueryV2Pipeline:
    def __init__(
        self,
        *,
        source: str = "auto",
        mode: str = "light",
        weights: Optional[RerankWeights] = None,
        chunks_path: Path = DEFAULT_CHUNKS,
        rules_path: Path = DEFAULT_RULES,
        bm25_index_path: Path = DEFAULT_BM25_INDEX,
        synonyms_path: Path = DEFAULT_SYNONYMS,
        chroma_path: Path = DEFAULT_CHROMA_PATH,
        collection_name: str = f"{DEFAULT_MAIN_COLLECTION_PREFIX}_{DEFAULT_MODEL_KEY}",
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
        local_files_only: bool = False,
        bm25_only: bool = False,
        vector_only: bool = False,
        expand_query: bool = True,
        vector_k: int = DEFAULT_VECTOR_K,
        bm25_k: int = DEFAULT_BM25_K,
        rrf_k: int = DEFAULT_RRF_K,
        enable_ai_query_analyzer: bool = False,
    ) -> None:
        if source not in {"auto", "rules", "hybrid"}:
            raise ValueError("source must be auto, rules, or hybrid")
        if mode not in {"light", "heavy"}:
            raise ValueError("mode must be light or heavy")
        if bm25_only and vector_only:
            raise ValueError("bm25_only and vector_only cannot both be true")

        self.source = source
        self.mode = mode
        self.weights = weights or RerankWeights.default()
        self.bm25_index_path = bm25_index_path
        self.synonyms_path = synonyms_path
        self.chroma_path = chroma_path
        self.collection_name = collection_name
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        self.bm25_only = bm25_only
        self.vector_only = vector_only
        self.expand_query = expand_query
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.rrf_k = rrf_k

        self.resolver = EntityResolver()
        self.analyzer = QueryAnalyzer(self.resolver, enable_ai=enable_ai_query_analyzer)
        self.chunk_store = ChunkStore.load(chunks_path)
        self.rules = DecisionRules(chunk_store=self.chunk_store, resolver=self.resolver, rules_path=rules_path)
        self.structured_executor = StructuredExecutor()
        self.reranker = Reranker(weights=self.weights, device=device, local_files_only=local_files_only)
        self._hybrid_searcher: Optional[HybridSearcher] = None

    def run(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        heavy_top_n: int = 20,
    ) -> QueryV2Run:
        if top_k <= 0 or candidate_k <= 0 or heavy_top_n <= 0:
            raise ValueError("top_k, candidate_k, and heavy_top_n must be > 0")

        resolved = self.resolver.resolve(query)
        analysis = self.analyzer.analyze(query, resolved)
        if analysis.expected_answerability == "unsupported":
            return QueryV2Run(
                query=query,
                source_requested=self.source,
                candidate_source="analysis",
                rule_matched=False,
                rule_name="query_analysis_unsupported",
                rule_reason="Query analysis marked this request unsupported.",
                mode=self.mode,
                weights=self.weights.to_dict(),
                candidate_count=0,
                resolved_query=resolved.to_dict(),
                analysis=analysis.to_dict(),
                query_plan=analysis.query_plan.to_dict(),
                structured_results={},
                coverage={"intent_coverage": {}, "required_tasks": 0, "all_required_covered": False},
                answerability="unsupported",
                evidence_status="blocked",
                evidence_reason="analysis marked query unsupported",
                results=[],
            )
        rule_result: Optional[RuleResult] = None
        candidates: List[Any] = []
        candidate_source = "none"

        if self.source in {"auto", "rules"}:
            rule_result = self.rules.apply(resolved, top_k=max(candidate_k, top_k))
            if rule_result.matched and rule_result.action_type == "block_answer":
                return QueryV2Run(
                    query=query,
                    source_requested=self.source,
                    candidate_source="rules",
                    rule_matched=True,
                    rule_name=rule_result.rule_name,
                    rule_reason=rule_result.reason,
                    mode=self.mode,
                    weights=self.weights.to_dict(),
                    candidate_count=0,
                    resolved_query=resolved.to_dict(),
                    analysis=analysis.to_dict(),
                    query_plan=analysis.query_plan.to_dict(),
                    structured_results={},
                    coverage={"intent_coverage": {}, "required_tasks": 0, "all_required_covered": False},
                    answerability=rule_result.answerability or "unsupported",
                    evidence_status="blocked",
                    evidence_reason=rule_result.reason,
                    results=[],
                )
            if rule_result.matched or self.source == "rules":
                candidates = [
                    Candidate.from_any(item, rule_name=rule_result.rule_name)
                    for item in rule_result.results
                ]
                candidates.extend(
                    self._planned_rule_candidates(
                        analysis,
                        resolved,
                        skip_rule=rule_result.rule_name,
                        existing_ids={candidate.id for candidate in candidates if isinstance(candidate, Candidate)},
                        limit=max(candidate_k, top_k),
                    )
                )
                candidate_source = "rules"

        if not candidates and self.source in {"auto", "hybrid"}:
            candidates = list(self._hybrid_candidates(query, candidate_k=candidate_k))
            if self.bm25_only:
                candidate_source = "bm25"
            elif self.vector_only:
                candidate_source = "vector"
            else:
                candidate_source = "hybrid"

        results = self.reranker.rerank(
            query,
            candidates,
            resolved_query=resolved,
            top_k=top_k,
            mode=self.mode,
            heavy_top_n=heavy_top_n,
        )
        fallback_answerability, fallback_evidence_status, fallback_evidence_reason = evaluate_evidence(
            resolved=resolved,
            results=results,
            rule_matched=bool(rule_result and rule_result.matched),
            candidate_source=candidate_source,
        )
        structured_results = self.structured_executor.compute(analysis, results)
        answerability, evidence_status, evidence_reason, coverage = evaluate_answerability(
            analysis=analysis,
            results=results,
            fallback_answerability=fallback_answerability,
            fallback_evidence_status=fallback_evidence_status,
            fallback_evidence_reason=fallback_evidence_reason,
        )
        if answerability == "unsupported" and evidence_status in {"blocked", "empty", "weak"}:
            results = []

        return QueryV2Run(
            query=query,
            source_requested=self.source,
            candidate_source=candidate_source,
            rule_matched=bool(rule_result and rule_result.matched),
            rule_name=rule_result.rule_name if rule_result else None,
            rule_reason=rule_result.reason if rule_result else "",
            mode=self.mode,
            weights=self.weights.to_dict(),
            candidate_count=len(candidates),
            resolved_query=resolved.to_dict(),
            analysis=analysis.to_dict(),
            query_plan=analysis.query_plan.to_dict(),
            structured_results=structured_results,
            coverage=coverage,
            answerability=answerability,
            evidence_status=evidence_status,
            evidence_reason=evidence_reason,
            results=results,
        )

    def _hybrid_candidates(self, query: str, *, candidate_k: int) -> Sequence[Any]:
        searcher = self._get_hybrid_searcher()
        return searcher.search(
            query,
            top_k=candidate_k,
            vector_k=self.vector_k,
            bm25_k=self.bm25_k,
            rrf_k=self.rrf_k,
            use_vector=not self.bm25_only,
            use_bm25=not self.vector_only,
            expand_query=self.expand_query,
        )

    def _planned_rule_candidates(
        self,
        analysis: QueryAnalysis,
        resolved: ResolvedQuery,
        *,
        skip_rule: Optional[str],
        existing_ids: Set[str],
        limit: int,
    ) -> List[Candidate]:
        out: List[Candidate] = []
        seen = set(existing_ids)
        for task in analysis.query_plan.tasks:
            if task.intent == skip_rule or task.intent in {"unsupported", "general"}:
                continue
            task_resolved = replace(resolved, intents=[task.intent], query_class=task.intent)
            task_result = self.rules.apply(task_resolved, top_k=limit)
            if not task_result.matched or task_result.action_type == "block_answer":
                continue
            for item in task_result.results:
                candidate = Candidate.from_any(item, rule_name=task_result.rule_name)
                if not candidate.id or candidate.id in seen:
                    continue
                out.append(candidate)
                seen.add(candidate.id)
                if len(out) >= limit:
                    return out
        return out

    def _get_hybrid_searcher(self) -> HybridSearcher:
        if self._hybrid_searcher is None:
            self._hybrid_searcher = HybridSearcher(
                bm25_index_path=self.bm25_index_path,
                chroma_path=self.chroma_path,
                collection_name=self.collection_name,
                model_name=self.model_name,
                synonyms_path=self.synonyms_path,
                device=self.device,
                local_files_only=self.local_files_only,
                load_vector=not self.bm25_only,
            )
        return self._hybrid_searcher


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 7: query the Deadlock RAG v2 pipeline.")
    parser.add_argument("--query", action="append", required=True, help="Query text. Repeat for multiple queries.")
    parser.add_argument("--source", choices=("auto", "rules", "hybrid"), default="auto", help="Candidate source.")
    parser.add_argument("--mode", choices=("light", "heavy"), default="light", help="Rerank mode.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Final top K results.")
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K, help="Candidate count before rerank.")
    parser.add_argument("--vector-k", type=int, default=DEFAULT_VECTOR_K, help="Hybrid vector candidate count.")
    parser.add_argument("--bm25-k", type=int, default=DEFAULT_BM25_K, help="Hybrid BM25 candidate count.")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF k constant.")
    parser.add_argument("--heavy-top-n", type=int, default=20, help="How many light candidates heavy mode reranks.")
    parser.add_argument("--weights-json", type=str, default=None, help="Optional weight override JSON object.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="v2 all_chunks JSONL path.")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES, help="Decision rule JSON path.")
    parser.add_argument("--bm25-index", type=Path, default=DEFAULT_BM25_INDEX, help="BM25 index.pkl path.")
    parser.add_argument("--synonyms", type=Path, default=DEFAULT_SYNONYMS, help="Synonyms JSON path.")
    parser.add_argument("--chroma-path", type=Path, default=DEFAULT_CHROMA_PATH, help="Persistent Chroma folder path.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="SentenceTransformers model name.")
    parser.add_argument("--model-key", type=str, default=DEFAULT_MODEL_KEY, help="Model key used in collection name.")
    parser.add_argument("--collection", type=str, default=None, help="Optional explicit Chroma collection name.")
    parser.add_argument("--collection-prefix", type=str, default=DEFAULT_MAIN_COLLECTION_PREFIX)
    parser.add_argument("--device", type=str, default=None, help="Optional device override for local models.")
    parser.add_argument("--local-files-only", action="store_true", help="Load local HF cache only.")
    parser.add_argument("--bm25-only", action="store_true", help="For hybrid fallback, skip vector search.")
    parser.add_argument("--vector-only", action="store_true", help="For hybrid fallback, skip BM25 scoring.")
    parser.add_argument("--no-query-expansion", action="store_true", help="Disable BM25 synonym expansion.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--max-doc-chars", type=int, default=420, help="Document preview length for text output.")
    return parser.parse_args()


def clean_preview(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rstrip() + "..."


def compact_resolved(resolved: Dict[str, Any]) -> str:
    parts = []
    for key in ("intents", "heroes", "items", "cc_kinds", "phases", "categories", "hero_traits"):
        value = resolved.get(key)
        if not value:
            continue
        if key in {"heroes", "items"}:
            names = [str(item.get("display_name") or item.get("entity_id")) for item in value if isinstance(item, dict)]
        else:
            names = [str(item) for item in value]
        if names:
            parts.append(f"{key}={','.join(names)}")
    return " ".join(parts) if parts else "no structured hints"


def evaluate_evidence(
    *,
    resolved: ResolvedQuery,
    results: Sequence[RerankedResult],
    rule_matched: bool,
    candidate_source: str,
) -> tuple[str, str, str]:
    intents = set(resolved.intents)
    if "unsupported" in intents:
        return "unsupported", "blocked", "query contains off-topic unsupported terms"
    if not results:
        return "unsupported", "empty", "no retrieval evidence returned"

    top = results[0]
    top_types = {result.chunk_type for result in results[:3]}
    curated_types = {
        "macro_strategy",
        "beginner_guide",
        "comeback_strategy",
        "objective_setup",
        "laning_archetype",
        "teamfight_combo",
        "soul_target",
        "hero_win_rate_snapshot",
        "matchup_advice",
    }
    research_backed_intents = {
        "macro_farming",
        "soul_deficit_recovery",
        "beginner_guide",
        "beginner_hero_recommendation",
        "laning_vs_archetype",
        "teamfight_cc_combo",
    }

    if intents & research_backed_intents and not (top_types & curated_types):
        if "objective_timing" in intents and top_types & {"soul_timing", "mechanic_explainer", "world_mechanic"}:
            return "answerable", "pass", "objective timing has direct mechanics evidence"
        if rule_matched:
            return "partial", "weak", "rule matched but curated v2.1 research chunks are not present yet"
        return "partial", "weak", "general/macro query has no curated v2.1 research chunks yet"

    if not intents and candidate_source in {"hybrid", "vector", "bm25"}:
        if top.final_score < 0.38 or top.chunk_type in {"build_advice", "build_phase_advice", "hero_profile"}:
            return "unsupported", "weak", "no structured intent and top evidence is weak or hero-specific"
        return "partial", "weak", "no structured intent; answer should be qualified"

    if top.final_score < 0.16:
        return "partial", "weak", "top evidence score is low"
    if rule_matched:
        return "answerable", "pass", "direct rule returned evidence"
    return "answerable", "pass", "hybrid retrieval returned usable evidence"


def print_text(run: QueryV2Run, max_doc_chars: int) -> None:
    print(f"\n=== Query: {run.query} ===")
    print(
        f"source: {run.source_requested} -> {run.candidate_source} "
        f"rule={run.rule_name or '-'} matched={str(run.rule_matched).lower()}"
    )
    print(f"resolved: {compact_resolved(run.resolved_query)}")
    print(f"answerability: {run.answerability} evidence={run.evidence_status} reason={run.evidence_reason}")
    print(f"candidates: {run.candidate_count} results: {len(run.results)} mode={run.mode}")
    for item in run.results:
        print(f"\n  #{item.rank} id={item.id}")
        print(
            f"    final={item.final_score:.6f} light={item.light_score:.6f} "
            f"chunk_type={item.chunk_type} rule={item.rule_name or '-'}"
        )
        print(
            "    retrieval: "
            f"rrf={format_optional(item.rrf_score)} "
            f"vector_distance={format_optional(item.vector_distance)} "
            f"bm25={format_optional(item.bm25_score)} "
            f"rule_score={format_optional(item.rule_score)}"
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
        print(f"    document: {clean_preview(item.content, max_doc_chars)}")


def format_optional(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value:.6f}"


def build_pipeline_from_args(args: argparse.Namespace) -> QueryV2Pipeline:
    collection_name = args.collection or f"{args.collection_prefix}_{args.model_key}"
    return QueryV2Pipeline(
        source=args.source,
        mode=args.mode,
        weights=RerankWeights.from_json(args.weights_json),
        chunks_path=args.chunks,
        rules_path=args.rules,
        bm25_index_path=args.bm25_index,
        synonyms_path=args.synonyms,
        chroma_path=args.chroma_path,
        collection_name=collection_name,
        model_name=args.model_name,
        device=args.device,
        local_files_only=args.local_files_only,
        bm25_only=args.bm25_only,
        vector_only=args.vector_only,
        expand_query=not args.no_query_expansion,
        vector_k=args.vector_k,
        bm25_k=args.bm25_k,
        rrf_k=args.rrf_k,
    )


def main() -> int:
    configure_stdio()
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k <= 0 or args.vector_k <= 0 or args.bm25_k <= 0:
        raise ValueError("--top-k, --candidate-k, --vector-k, and --bm25-k must be > 0")
    if args.rrf_k <= 0 or args.heavy_top_n <= 0:
        raise ValueError("--rrf-k and --heavy-top-n must be > 0")

    pipeline = build_pipeline_from_args(args)
    runs = [
        pipeline.run(query, top_k=args.top_k, candidate_k=args.candidate_k, heavy_top_n=args.heavy_top_n)
        for query in args.query
    ]
    if args.json:
        print(json.dumps([run.to_dict(include_content=True) for run in runs], ensure_ascii=False, indent=2))
    else:
        for run in runs:
            print_text(run, args.max_doc_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
