#!/usr/bin/env python3
"""Phase 4: build a portable BM25 index for RAG v2 chunks.

The artifact is intentionally a plain pickle payload rather than a pickled
third-party class. That keeps `hybrid_search.py` able to load and score the
index even when `rank_bm25` is not installed in the runtime environment.

Default behavior excludes `source_provenance` chunks so the sparse index aligns
with the main Chroma collection (`deadlock_rag_bge_m3_v2`). Pass
`--include-provenance` to index every chunk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple


DEFAULT_INPUT = Path("data-source/rag/chunks_v2/all_chunks_v2.jsonl")
DEFAULT_OUTPUT = Path("data-source/rag/bm25-indexes/bge_m3_v2")
DEFAULT_SYNONYMS = Path("RAG/v2/taxonomy/synonyms.json")
INDEX_FILENAME = "index.pkl"
MANIFEST_FILENAME = "manifest.json"
PROGRESS_FILENAME = "progress.json"
PROVENANCE_CHUNK_TYPE = "source_provenance"
SCHEMA_VERSION = "2.0.0"

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_:][a-z0-9]+)*", re.IGNORECASE)
SPLIT_RE = re.compile(r"[-_:]+")

STOPWORDS: Set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "give",
    "how",
    "in",
    "is",
    "it",
    "its",
    "main",
    "of",
    "on",
    "or",
    "should",
    "the",
    "their",
    "this",
    "through",
    "to",
    "what",
    "when",
    "which",
    "who",
    "with",
    "you",
    "your",
}

METADATA_TEXT_KEYS = (
    "primary_entity_id",
    "hero_id",
    "item_id",
    "spell_id",
    "opponent_hero_id",
    "patch_id",
    "semantic_kind",
    "change_kind",
    "lane_context",
    "phase",
    "tier_label",
    "mobalytics_tier_label",
    "archetype",
    "range_band",
    "mobility_tier",
    "primary_damage_type",
    "cc_kind",
    "item_tree",
    "tier",
    "tier_roman",
    "typical_phase",
)

METADATA_LIST_KEYS = (
    "item_ids",
    "tags",
    "entity_ids",
    "intent_tags",
    "provenance_sources",
    "roles",
    "cc_kinds",
    "categories",
    "power_curve",
    "counter_items",
    "example_spells",
)


@dataclass
class BuildStats:
    parsed_rows: int = 0
    indexed_rows: int = 0
    invalid_rows: int = 0
    duplicate_ids: int = 0
    skipped_provenance: int = 0
    skipped_empty_tokens: int = 0


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def fmt_duration(sec: Optional[float]) -> str:
    if sec is None:
        return "?"
    if sec < 60:
        return f"{sec:.1f}s"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{int(mins)}m {s:.0f}s"
    hours, mins = divmod(mins, 60)
    return f"{int(hours)}h {int(mins)}m {s:.0f}s"


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open("rb") as f:
        for _ in f:
            count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4: build BM25 sparse index for RAG v2 chunks.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input all_chunks_v2 JSONL path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory for BM25 artifacts.")
    parser.add_argument("--synonyms", type=Path, default=DEFAULT_SYNONYMS, help="Synonyms JSON path.")
    parser.add_argument("--k1", type=float, default=1.5, help="BM25 k1 parameter.")
    parser.add_argument("--b", type=float, default=0.75, help="BM25 b parameter.")
    parser.add_argument("--min-token-len", type=int, default=2, help="Drop non-numeric tokens shorter than this.")
    parser.add_argument("--include-provenance", action="store_true", help="Also index source_provenance chunks.")
    parser.add_argument("--no-synonym-expansion", action="store_true", help="Disable index-time synonym expansion.")
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Optional[Dict[str, Any]], Optional[str]]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                yield (line_no, None, f"invalid_json:{exc}")
                continue
            if not isinstance(obj, dict):
                yield (line_no, None, "not_object")
                continue
            yield (line_no, obj, None)


def load_synonyms(path: Path) -> Dict[str, List[str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected synonyms JSON object: {path}")
    out: Dict[str, List[str]] = {}
    for canonical, aliases in obj.items():
        if not isinstance(canonical, str):
            continue
        values: List[str] = [canonical]
        if isinstance(aliases, list):
            values.extend(str(x) for x in aliases if isinstance(x, (str, int, float)))
        cleaned: List[str] = []
        seen: Set[str] = set()
        for value in values:
            text = str(value).strip().casefold()
            if text and text not in seen:
                cleaned.append(text)
                seen.add(text)
        if cleaned:
            out[canonical.casefold()] = cleaned
    return out


def flatten_metadata_value(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (str, int, float, bool)):
        return [str(value)]
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            out.extend(flatten_metadata_value(item))
        return out
    if isinstance(value, dict):
        out: List[str] = []
        for item in value.values():
            out.extend(flatten_metadata_value(item))
        return out
    return [str(value)]


def chunk_to_search_text(chunk: Dict[str, Any], synonyms: Dict[str, List[str]], expand_synonyms: bool) -> str:
    metadata = chunk.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    parts: List[str] = [
        str(chunk.get("title") or ""),
        str(chunk.get("content") or ""),
        str(chunk.get("chunk_type") or ""),
    ]
    for key in METADATA_TEXT_KEYS:
        parts.extend(flatten_metadata_value(metadata.get(key)))
    for key in METADATA_LIST_KEYS:
        parts.extend(flatten_metadata_value(metadata.get(key)))

    entity_links = metadata.get("entity_links")
    if isinstance(entity_links, dict):
        parts.extend(flatten_metadata_value(entity_links))

    dense = " ".join(part for part in parts if part)
    if expand_synonyms:
        dense = expand_with_synonyms(dense, synonyms)
    return dense


def expand_with_synonyms(text: str, synonyms: Dict[str, List[str]]) -> str:
    """Append synonym groups whose canonical term or alias appears in text."""
    if not synonyms:
        return text
    folded = f" {text.casefold()} "
    additions: List[str] = []
    for canonical, aliases in synonyms.items():
        needle_forms = set(aliases)
        needle_forms.add(canonical.replace("_", " "))
        needle_forms.add(canonical)
        for needle in needle_forms:
            if not needle:
                continue
            # Phrase-aware enough for aliases like "attack speed" and "late game".
            if f" {needle} " in folded or needle.replace(" ", "_") in folded:
                additions.extend(aliases)
                additions.append(canonical)
                additions.append(canonical.replace("_", " "))
                break
    if not additions:
        return text
    return text + "\nSynonyms: " + " ".join(additions)


def normalize_token(token: str) -> str:
    return token.casefold().strip("'\".,;!?()[]{}")


def tokenize(text: str, min_token_len: int = 2) -> List[str]:
    tokens: List[str] = []
    for raw in TOKEN_RE.findall(text.casefold()):
        token = normalize_token(raw)
        if not token:
            continue
        candidates = [token]
        if SPLIT_RE.search(token):
            parts = [part for part in SPLIT_RE.split(token) if part]
            candidates.extend(parts)
            if len(parts) > 1:
                candidates.append("".join(parts))
        for candidate in candidates:
            if candidate in STOPWORDS:
                continue
            if len(candidate) < min_token_len and not candidate.isdigit():
                continue
            tokens.append(candidate)
    return tokens


def validate_chunk(chunk: Dict[str, Any]) -> Optional[Tuple[str, str, str, Dict[str, Any]]]:
    chunk_id = chunk.get("id")
    chunk_type = chunk.get("chunk_type")
    content = chunk.get("content")
    metadata = chunk.get("metadata", {})
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        return None
    if not isinstance(chunk_type, str) or not chunk_type.strip():
        return None
    if not isinstance(content, str) or not content.strip():
        return None
    if not isinstance(metadata, dict):
        metadata = {}
    return chunk_id, chunk_type, content, metadata


def build_index(
    *,
    input_path: Path,
    synonyms: Dict[str, List[str]],
    include_provenance: bool,
    expand_synonyms: bool,
    k1: float,
    b: float,
    min_token_len: int,
    total_rows: int,
    progress_path: Path,
    started_at: str,
    started_monotonic: float,
) -> Tuple[Dict[str, Any], BuildStats, Dict[str, int]]:
    stats = BuildStats()
    docs: List[Dict[str, Any]] = []
    tokenized_docs: List[List[str]] = []
    doc_freq: Counter[str] = Counter()
    token_total = 0
    seen_ids: Set[str] = set()
    chunk_type_counts: Counter[str] = Counter()

    def write_progress(status: str) -> None:
        elapsed = time.monotonic() - started_monotonic
        rate = stats.parsed_rows / max(elapsed, 0.001)
        remaining = max(total_rows - stats.parsed_rows, 0)
        eta = remaining / rate if rate > 0 else None
        payload = {
            "status": status,
            "started_at": started_at,
            "updated_at": now_utc(),
            "total_input_rows": total_rows,
            "parsed_rows": stats.parsed_rows,
            "indexed_rows": stats.indexed_rows,
            "invalid_rows": stats.invalid_rows,
            "duplicate_ids": stats.duplicate_ids,
            "skipped_provenance": stats.skipped_provenance,
            "skipped_empty_tokens": stats.skipped_empty_tokens,
            "elapsed_seconds": round(elapsed, 2),
            "rate_per_sec": round(rate, 2),
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "eta_human": fmt_duration(eta) if eta is not None else None,
        }
        tmp = progress_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, progress_path)

    write_progress("running")
    for line_no, chunk, parse_error in iter_jsonl(input_path):
        stats.parsed_rows += 1
        if parse_error or chunk is None:
            stats.invalid_rows += 1
            continue

        validated = validate_chunk(chunk)
        if validated is None:
            stats.invalid_rows += 1
            continue
        chunk_id, chunk_type, content, metadata = validated
        if chunk_id in seen_ids:
            stats.duplicate_ids += 1
            continue
        seen_ids.add(chunk_id)

        if chunk_type == PROVENANCE_CHUNK_TYPE and not include_provenance:
            stats.skipped_provenance += 1
            continue

        search_text = chunk_to_search_text(chunk, synonyms, expand_synonyms)
        tokens = tokenize(search_text, min_token_len=min_token_len)
        if not tokens:
            stats.skipped_empty_tokens += 1
            continue

        tokenized_docs.append(tokens)
        token_total += len(tokens)
        doc_freq.update(set(tokens))
        chunk_type_counts[chunk_type] += 1
        stats.indexed_rows += 1

        docs.append(
            {
                "id": chunk_id,
                "chunk_type": chunk_type,
                "title": chunk.get("title") or "",
                "content": content,
                "metadata": metadata,
            }
        )

        if stats.parsed_rows % 2500 == 0:
            print(
                f"[bm25_index_builder] parsed {stats.parsed_rows}/{total_rows} | "
                f"indexed={stats.indexed_rows} | skipped_prov={stats.skipped_provenance}",
                flush=True,
            )
            write_progress("running")

    doc_count = len(tokenized_docs)
    avg_doc_len = token_total / doc_count if doc_count else 0.0
    idf: Dict[str, float] = {}
    for token, df in doc_freq.items():
        idf[token] = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))

    postings_map: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    doc_lengths: List[int] = []
    for doc_idx, tokens in enumerate(tokenized_docs):
        counts = Counter(tokens)
        doc_lengths.append(len(tokens))
        for token, tf in counts.items():
            postings_map[token].append((doc_idx, int(tf)))

    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "bm25_sparse_index",
        "builder": "RAG/v2/retrieval/bm25_index_builder.py",
        "created_at": now_utc(),
        "input_file": str(input_path.as_posix()),
        "input_sha1": sha1_file(input_path),
        "bm25_params": {"k1": k1, "b": b},
        "tokenization": {
            "regex": TOKEN_RE.pattern,
            "split_compound_tokens": True,
            "min_token_len": min_token_len,
            "stopword_count": len(STOPWORDS),
            "synonym_expansion": expand_synonyms,
            "synonym_groups": len(synonyms),
        },
        "include_provenance": include_provenance,
        "doc_count": doc_count,
        "avg_doc_len": avg_doc_len,
        "docs": docs,
        "doc_lengths": doc_lengths,
        "idf": idf,
        "postings": dict(postings_map),
        "chunk_type_counts": dict(sorted(chunk_type_counts.items())),
    }
    write_progress("done")
    return payload, stats, dict(sorted(chunk_type_counts.items()))


def write_manifest(
    *,
    manifest_path: Path,
    index_path: Path,
    input_path: Path,
    synonyms_path: Path,
    stats: BuildStats,
    chunk_type_counts: Dict[str, int],
    payload: Dict[str, Any],
    started_at: str,
    finished_at: str,
    total_rows: int,
    duration_sec: float,
) -> Dict[str, Any]:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "phase": "04_bm25_hybrid",
        "status": "DONE",
        "builder": "RAG/v2/retrieval/bm25_index_builder.py",
        "index_file": str(index_path.as_posix()),
        "manifest_file": str(manifest_path.as_posix()),
        "input_file": str(input_path.as_posix()),
        "input_sha1": sha1_file(input_path),
        "synonyms_file": str(synonyms_path.as_posix()),
        "started_at": started_at,
        "finished_at": finished_at,
        "total_duration_sec": round(duration_sec, 3),
        "total_duration_human": fmt_duration(duration_sec),
        "counts": {
            "total_input_rows": total_rows,
            "parsed_rows": stats.parsed_rows,
            "indexed_rows": stats.indexed_rows,
            "invalid_rows": stats.invalid_rows,
            "duplicate_ids": stats.duplicate_ids,
            "skipped_provenance": stats.skipped_provenance,
            "skipped_empty_tokens": stats.skipped_empty_tokens,
            "doc_count": payload["doc_count"],
            "vocabulary_size": len(payload["idf"]),
            "posting_terms": len(payload["postings"]),
        },
        "bm25_params": payload["bm25_params"],
        "tokenization": payload["tokenization"],
        "include_provenance": payload["include_provenance"],
        "avg_doc_len": round(float(payload["avg_doc_len"]), 3),
        "chunk_type_counts": chunk_type_counts,
        "artifact": {
            "index_size_bytes": index_path.stat().st_size if index_path.exists() else 0,
            "index_sha1": sha1_file(index_path) if index_path.exists() else None,
        },
        "manual_tasks_pending": [],
        "known_issues": [],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    args = parse_args()
    if args.k1 <= 0:
        raise ValueError("--k1 must be > 0")
    if not (0 <= args.b <= 1):
        raise ValueError("--b must be between 0 and 1")
    if args.min_token_len < 1:
        raise ValueError("--min-token-len must be >= 1")
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    index_path = args.output / INDEX_FILENAME
    manifest_path = args.output / MANIFEST_FILENAME
    progress_path = args.output / PROGRESS_FILENAME

    started_at = now_utc()
    started = time.monotonic()
    total_rows = count_jsonl_rows(args.input)
    synonyms = load_synonyms(args.synonyms)
    expand_synonyms = not args.no_synonym_expansion

    print(f"[bm25_index_builder] input: {args.input} ({total_rows} rows)")
    print(f"[bm25_index_builder] output: {index_path}")
    print(f"[bm25_index_builder] synonyms: {args.synonyms} ({len(synonyms)} groups)")
    print(f"[bm25_index_builder] include_provenance: {args.include_provenance}", flush=True)

    payload, stats, chunk_type_counts = build_index(
        input_path=args.input,
        synonyms=synonyms,
        include_provenance=args.include_provenance,
        expand_synonyms=expand_synonyms,
        k1=args.k1,
        b=args.b,
        min_token_len=args.min_token_len,
        total_rows=total_rows,
        progress_path=progress_path,
        started_at=started_at,
        started_monotonic=started,
    )

    tmp_path = index_path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, index_path)

    finished_at = now_utc()
    duration = time.monotonic() - started
    manifest = write_manifest(
        manifest_path=manifest_path,
        index_path=index_path,
        input_path=args.input,
        synonyms_path=args.synonyms,
        stats=stats,
        chunk_type_counts=chunk_type_counts,
        payload=payload,
        started_at=started_at,
        finished_at=finished_at,
        total_rows=total_rows,
        duration_sec=duration,
    )

    print(f"\n[bm25_index_builder] DONE in {fmt_duration(duration)}")
    print(f"[bm25_index_builder] indexed rows: {stats.indexed_rows}")
    print(f"[bm25_index_builder] vocab size:   {manifest['counts']['vocabulary_size']}")
    print(f"[bm25_index_builder] index:        {index_path}")
    print(f"[bm25_index_builder] manifest:     {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
