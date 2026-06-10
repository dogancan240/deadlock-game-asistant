#!/usr/bin/env python3
"""Phase 4: hybrid vector + BM25 retrieval with Reciprocal Rank Fusion.

Default flow:
1. Embed the query with BGE-m3 and query `deadlock_rag_bge_m3_v2`.
2. Score the same query against the Phase 4 BM25 sparse index.
3. Fuse vector top-N and BM25 top-N with RRF (`1 / (k + rank)`).

The module exposes `HybridSearcher` for later Phase 7 query/benchmark code and
also works as a standalone smoke-test CLI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from RAG.v2.retrieval.bm25_index_builder import expand_with_synonyms, load_synonyms, tokenize
except ImportError:  # Running as `python RAG/v2/retrieval/hybrid_search.py`
    from bm25_index_builder import expand_with_synonyms, load_synonyms, tokenize


DEFAULT_BM25_INDEX = Path("data-source/rag/bm25-indexes/bge_m3_v2/index.pkl")
DEFAULT_SYNONYMS = Path("RAG/v2/taxonomy/synonyms.json")
DEFAULT_CHROMA_PATH = Path("data-source/rag/chroma")
DEFAULT_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_MODEL_KEY = "bge_m3_v2"
DEFAULT_MAIN_COLLECTION_PREFIX = "deadlock_rag"
DEFAULT_RRF_K = 60


@dataclass
class VectorHit:
    row_id: str
    rank: int
    distance: float
    document: str
    metadata: Dict[str, Any]


@dataclass
class BM25Hit:
    row_id: str
    rank: int
    score: float
    document: str
    metadata: Dict[str, Any]
    title: str = ""
    chunk_type: str = ""


@dataclass
class SearchResult:
    row_id: str
    rank: int
    rrf_score: float
    vector_rank: Optional[int] = None
    vector_distance: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    chunk_type: str = ""
    title: str = ""
    document: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "id": self.row_id,
            "rrf_score": self.rrf_score,
            "vector_rank": self.vector_rank,
            "vector_distance": self.vector_distance,
            "bm25_rank": self.bm25_rank,
            "bm25_score": self.bm25_score,
            "chunk_type": self.chunk_type,
            "title": self.title,
            "metadata": self.metadata,
            "document": self.document,
        }


class BM25Index:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload
        self.docs: List[Dict[str, Any]] = payload.get("docs") or []
        self.doc_lengths: List[int] = payload.get("doc_lengths") or []
        self.idf: Dict[str, float] = payload.get("idf") or {}
        self.postings: Dict[str, List[Tuple[int, int]]] = payload.get("postings") or {}
        params = payload.get("bm25_params") or {}
        self.k1 = float(params.get("k1", 1.5))
        self.b = float(params.get("b", 0.75))
        self.avg_doc_len = float(payload.get("avg_doc_len") or 0.0)
        tokenization = payload.get("tokenization") or {}
        self.min_token_len = int(tokenization.get("min_token_len") or 2)

        if not self.docs:
            raise ValueError("BM25 index contains no docs.")
        if len(self.docs) != len(self.doc_lengths):
            raise ValueError("BM25 index is malformed: docs/doc_lengths mismatch.")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")
        with path.open("rb") as f:
            payload = pickle.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected BM25 pickle payload dict: {path}")
        return cls(payload)

    def query(self, query_text: str, *, top_k: int, synonyms: Optional[Dict[str, List[str]]] = None) -> List[BM25Hit]:
        expanded = expand_with_synonyms(query_text, synonyms or {})
        query_tokens = tokenize(expanded, min_token_len=self.min_token_len)
        if not query_tokens:
            return []

        scores: Dict[int, float] = {}
        query_counts = Counter(query_tokens)
        avg_doc_len = self.avg_doc_len if self.avg_doc_len > 0 else 1.0

        for token, qtf in query_counts.items():
            idf = float(self.idf.get(token) or 0.0)
            if idf <= 0:
                continue
            postings = self.postings.get(token) or []
            if not postings:
                continue
            query_weight = 1.0 + math.log(qtf)
            for doc_idx, tf in postings:
                doc_len = self.doc_lengths[doc_idx] if doc_idx < len(self.doc_lengths) else avg_doc_len
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avg_doc_len))
                if denom <= 0:
                    continue
                score = idf * ((tf * (self.k1 + 1.0)) / denom) * query_weight
                scores[doc_idx] = scores.get(doc_idx, 0.0) + score

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        hits: List[BM25Hit] = []
        for rank, (doc_idx, score) in enumerate(ranked, start=1):
            doc = self.docs[doc_idx]
            metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            hits.append(
                BM25Hit(
                    row_id=str(doc.get("id") or ""),
                    rank=rank,
                    score=float(score),
                    document=str(doc.get("content") or ""),
                    metadata=metadata,
                    title=str(doc.get("title") or ""),
                    chunk_type=str(doc.get("chunk_type") or metadata.get("chunk_type") or ""),
                )
            )
        return hits


class HybridSearcher:
    def __init__(
        self,
        *,
        bm25_index_path: Path = DEFAULT_BM25_INDEX,
        chroma_path: Path = DEFAULT_CHROMA_PATH,
        collection_name: str = f"{DEFAULT_MAIN_COLLECTION_PREFIX}_{DEFAULT_MODEL_KEY}",
        model_name: str = DEFAULT_MODEL_NAME,
        synonyms_path: Path = DEFAULT_SYNONYMS,
        device: Optional[str] = None,
        local_files_only: bool = False,
        load_vector: bool = True,
    ) -> None:
        self.bm25 = BM25Index.load(bm25_index_path)
        self.synonyms = load_synonyms(synonyms_path)
        self.collection_name = collection_name
        self.model_name = model_name
        self.device = device
        self.encoder: Any = None
        self.collection: Any = None
        if load_vector:
            self.encoder = load_encoder(model_name, device, local_files_only=local_files_only)
            self.collection = load_collection(chroma_path, collection_name)

    def vector_query(self, query_text: str, *, top_k: int) -> List[VectorHit]:
        if self.encoder is None or self.collection is None:
            return []
        vec = self.encoder.encode([query_text], convert_to_numpy=True, normalize_embeddings=True)[0]
        query_vector = [float(v) for v in vec.tolist()]
        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        hits: List[VectorHit] = []
        for idx, row_id in enumerate(ids, start=1):
            meta = metas[idx - 1] if idx - 1 < len(metas) and isinstance(metas[idx - 1], dict) else {}
            doc = docs[idx - 1] if idx - 1 < len(docs) and isinstance(docs[idx - 1], str) else ""
            dist = float(dists[idx - 1]) if idx - 1 < len(dists) else float("nan")
            hits.append(VectorHit(row_id=str(row_id), rank=idx, distance=dist, document=doc, metadata=meta))
        return hits

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 30,
        vector_k: int = 50,
        bm25_k: int = 50,
        rrf_k: int = DEFAULT_RRF_K,
        use_vector: bool = True,
        use_bm25: bool = True,
        expand_query: bool = True,
    ) -> List[SearchResult]:
        vector_hits = self.vector_query(query_text, top_k=vector_k) if use_vector else []
        bm25_hits = self.bm25.query(
            query_text,
            top_k=bm25_k,
            synonyms=self.synonyms if expand_query else None,
        ) if use_bm25 else []

        fused: Dict[str, SearchResult] = {}

        for hit in vector_hits:
            rrf = 1.0 / (rrf_k + hit.rank)
            item = fused.setdefault(
                hit.row_id,
                SearchResult(
                    row_id=hit.row_id,
                    rank=0,
                    rrf_score=0.0,
                    chunk_type=str(hit.metadata.get("chunk_type") or ""),
                    document=hit.document,
                    metadata=hit.metadata,
                ),
            )
            item.rrf_score += rrf
            item.vector_rank = hit.rank
            item.vector_distance = hit.distance
            if not item.document:
                item.document = hit.document
            if not item.metadata:
                item.metadata = hit.metadata
            if not item.chunk_type:
                item.chunk_type = str(hit.metadata.get("chunk_type") or "")

        for hit in bm25_hits:
            rrf = 1.0 / (rrf_k + hit.rank)
            item = fused.setdefault(
                hit.row_id,
                SearchResult(
                    row_id=hit.row_id,
                    rank=0,
                    rrf_score=0.0,
                    chunk_type=hit.chunk_type,
                    title=hit.title,
                    document=hit.document,
                    metadata=hit.metadata,
                ),
            )
            item.rrf_score += rrf
            item.bm25_rank = hit.rank
            item.bm25_score = hit.score
            if not item.title:
                item.title = hit.title
            if not item.document:
                item.document = hit.document
            if not item.metadata:
                item.metadata = hit.metadata
            if not item.chunk_type:
                item.chunk_type = hit.chunk_type

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                item.rrf_score,
                -(item.vector_rank or 10**9),
                -(item.bm25_rank or 10**9),
            ),
            reverse=True,
        )[:top_k]
        for rank, item in enumerate(ranked, start=1):
            item.rank = rank
        return ranked


def load_encoder(model_name: str, device: Optional[str], *, local_files_only: bool = False) -> Any:
    if local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is required. Install with: pip install sentence-transformers") from exc
    kwargs: Dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    if local_files_only:
        kwargs["local_files_only"] = True
        kwargs["model_kwargs"] = {"local_files_only": True}
        kwargs["config_kwargs"] = {"local_files_only": True}
    return SentenceTransformer(model_name, **kwargs)


def load_collection(chroma_path: Path, collection_name: str) -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("chromadb is required. Install with: pip install chromadb") from exc
    if not chroma_path.exists():
        raise FileNotFoundError(f"Chroma path not found: {chroma_path}")
    client = chromadb.PersistentClient(path=str(chroma_path))
    return client.get_collection(collection_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4: hybrid vector + BM25 search for RAG v2.")
    parser.add_argument("--query", action="append", required=True, help="Query text. Repeat for multiple queries.")
    parser.add_argument("--bm25-index", type=Path, default=DEFAULT_BM25_INDEX, help="BM25 index.pkl path.")
    parser.add_argument("--synonyms", type=Path, default=DEFAULT_SYNONYMS, help="Synonyms JSON path.")
    parser.add_argument("--chroma-path", type=Path, default=DEFAULT_CHROMA_PATH, help="Persistent Chroma folder path.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="SentenceTransformers model name.")
    parser.add_argument("--model-key", type=str, default=DEFAULT_MODEL_KEY, help="Model key used in collection name.")
    parser.add_argument("--collection", type=str, default=None, help="Optional explicit Chroma collection name.")
    parser.add_argument("--collection-prefix", type=str, default=DEFAULT_MAIN_COLLECTION_PREFIX)
    parser.add_argument("--device", type=str, default=None, help="Optional device override for query encoder.")
    parser.add_argument("--local-files-only", action="store_true", help="Load the embedding model from local HF cache only.")
    parser.add_argument("--top-k", type=int, default=30, help="Final fused result count.")
    parser.add_argument("--vector-k", type=int, default=50, help="Vector candidate count.")
    parser.add_argument("--bm25-k", type=int, default=50, help="BM25 candidate count.")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF k constant.")
    parser.add_argument("--bm25-only", action="store_true", help="Skip vector search; useful for fast BM25 smoke tests.")
    parser.add_argument("--vector-only", action="store_true", help="Skip BM25 scoring.")
    parser.add_argument("--no-query-expansion", action="store_true", help="Disable synonym expansion for BM25 queries.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of readable text.")
    parser.add_argument("--max-doc-chars", type=int, default=320, help="Document preview length for text output.")
    return parser.parse_args()


def clean_preview(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rstrip() + "..."


def print_text_results(query: str, results: Sequence[SearchResult], max_doc_chars: int) -> None:
    print(f"\n=== Query: {query} ===")
    print(f"results: {len(results)}")
    for item in results:
        vector_part = f"v#{item.vector_rank} dist={item.vector_distance:.6f}" if item.vector_rank else "v-"
        bm25_part = f"b#{item.bm25_rank} score={item.bm25_score:.3f}" if item.bm25_rank else "b-"
        print(f"\n  #{item.rank} id={item.row_id}")
        print(f"    rrf={item.rrf_score:.6f} {vector_part} {bm25_part} chunk_type={item.chunk_type}")
        if item.title:
            print(f"    title: {item.title}")
        print(f"    document: {clean_preview(item.document, max_doc_chars)}")


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.vector_k <= 0 or args.bm25_k <= 0 or args.rrf_k <= 0:
        raise ValueError("--top-k, --vector-k, --bm25-k, and --rrf-k must be > 0")
    if args.bm25_only and args.vector_only:
        raise ValueError("--bm25-only and --vector-only cannot be used together")

    collection_name = args.collection or f"{args.collection_prefix}_{args.model_key}"
    searcher = HybridSearcher(
        bm25_index_path=args.bm25_index,
        chroma_path=args.chroma_path,
        collection_name=collection_name,
        model_name=args.model_name,
        synonyms_path=args.synonyms,
        device=args.device,
        local_files_only=args.local_files_only,
        load_vector=not args.bm25_only,
    )

    output: List[Dict[str, Any]] = []
    for query in args.query:
        results = searcher.search(
            query,
            top_k=args.top_k,
            vector_k=args.vector_k,
            bm25_k=args.bm25_k,
            rrf_k=args.rrf_k,
            use_vector=not args.bm25_only,
            use_bm25=not args.vector_only,
            expand_query=not args.no_query_expansion,
        )
        if args.json:
            output.append({"query": query, "results": [item.to_dict() for item in results]})
        else:
            print_text_results(query, results, args.max_doc_chars)

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
