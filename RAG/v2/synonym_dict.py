#!/usr/bin/env python3
"""Phase 5 synonym and entity alias helpers for RAG v2.

This module keeps the vocabulary layer local and deterministic:
- taxonomy/synonyms.json supplies canonical term aliases
- hero_taxonomy.json supplies hero aliases
- item_taxonomy.json supplies item aliases
- ability_taxonomy.json supplies CC kind aliases

The resolver and decision rules use this as their shared source of truth.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple


DEFAULT_SYNONYMS = Path("RAG/v2/taxonomy/synonyms.json")
DEFAULT_HERO_TAXONOMY = Path("RAG/v2/taxonomy/hero_taxonomy.json")
DEFAULT_ITEM_TAXONOMY = Path("RAG/v2/taxonomy/item_taxonomy.json")
DEFAULT_ABILITY_TAXONOMY = Path("RAG/v2/taxonomy/ability_taxonomy.json")

ALLOWED_SHORT_ALIASES = {"cc", "mr", "cdr", "hp"}
IGNORED_ALIASES = {"a", "an", "as", "i", "ii", "iii", "iv", "v"}


@dataclass(frozen=True)
class AliasMatch:
    kind: str
    canonical: str
    alias: str
    start: int
    end: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "canonical": self.canonical,
            "alias": self.alias,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class EntityEntry:
    entity_id: str
    display_name: str
    aliases: Tuple[str, ...]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "display_name": self.display_name,
            "aliases": list(self.aliases),
            "metadata": self.metadata,
        }


def load_json_object(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return obj


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"([a-z0-9])[''`’]s\b", r"\1 s", text)
    text = re.sub(r"[''`’]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slug_to_display(slug: str) -> str:
    return " ".join(part.capitalize() for part in slug.replace("_", "-").split("-") if part)


def entity_slug(entity_id: str) -> str:
    return entity_id.split(":", 1)[-1]


def alias_variants(*values: Optional[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()

    def add(value: Optional[str]) -> None:
        if not value:
            return
        raw = str(value).strip()
        if not raw:
            return
        candidates = {
            raw,
            raw.replace("-", " "),
            raw.replace("_", " "),
            raw.replace("'", ""),
            raw.replace("'", "s"),
        }
        norm = normalize_text(raw)
        if " s " in f" {norm} ":
            candidates.add(norm.replace(" s ", "s "))
        for candidate in candidates:
            normalized = normalize_text(candidate)
            if is_usable_alias(normalized) and normalized not in seen:
                out.append(normalized)
                seen.add(normalized)

    for value in values:
        add(value)

    # Helpful short form for names like "The Magnificent Sinclair".
    for alias in list(out):
        parts = alias.split()
        if len(parts) > 2:
            tail = parts[-1]
            if is_usable_alias(tail) and tail not in seen:
                out.append(tail)
                seen.add(tail)
    return out


def is_usable_alias(alias: str) -> bool:
    if not alias or alias in IGNORED_ALIASES:
        return False
    compact = alias.replace(" ", "")
    if len(compact) < 3 and alias not in ALLOWED_SHORT_ALIASES:
        return False
    return True


def find_alias_spans(normalized_query: str, alias: str) -> Iterator[Tuple[int, int]]:
    if not alias:
        return
    pattern = r"(?<![a-z0-9])" + r"\s+".join(re.escape(part) for part in alias.split()) + r"(?![a-z0-9])"
    for match in re.finditer(pattern, normalized_query):
        yield match.start(), match.end()


class SynonymDictionary:
    def __init__(
        self,
        *,
        synonyms_path: Path = DEFAULT_SYNONYMS,
        hero_taxonomy_path: Path = DEFAULT_HERO_TAXONOMY,
        item_taxonomy_path: Path = DEFAULT_ITEM_TAXONOMY,
        ability_taxonomy_path: Path = DEFAULT_ABILITY_TAXONOMY,
    ) -> None:
        self.synonyms_path = synonyms_path
        self.hero_taxonomy_path = hero_taxonomy_path
        self.item_taxonomy_path = item_taxonomy_path
        self.ability_taxonomy_path = ability_taxonomy_path

        self.term_aliases: Dict[str, Tuple[str, ...]] = {}
        self.heroes: Dict[str, EntityEntry] = {}
        self.items: Dict[str, EntityEntry] = {}
        self.cc_kinds: Dict[str, EntityEntry] = {}
        self.alias_records: List[Tuple[str, str, str]] = []

        self._load()

    def _load(self) -> None:
        self._load_terms(load_json_object(self.synonyms_path))
        self._load_heroes(load_json_object(self.hero_taxonomy_path))
        self._load_items(load_json_object(self.item_taxonomy_path))
        self._load_cc_kinds(load_json_object(self.ability_taxonomy_path))
        self.alias_records.sort(key=lambda item: len(item[2]), reverse=True)

    def _add_alias_record(self, kind: str, canonical: str, alias: str) -> None:
        if is_usable_alias(alias):
            self.alias_records.append((kind, canonical, alias))

    def _load_terms(self, raw: Dict[str, Any]) -> None:
        for canonical, aliases in raw.items():
            if not isinstance(canonical, str):
                continue
            values = [canonical, canonical.replace("_", " ")]
            if isinstance(aliases, list):
                values.extend(str(value) for value in aliases if isinstance(value, (str, int, float)))
            variants = tuple(alias_variants(*values))
            if not variants:
                continue
            key = normalize_text(canonical).replace(" ", "_")
            self.term_aliases[key] = variants
            for alias in variants:
                self._add_alias_record("term", key, alias)

    def _load_heroes(self, raw: Dict[str, Any]) -> None:
        for hero_id, payload in raw.items():
            if not isinstance(hero_id, str) or not isinstance(payload, dict):
                continue
            slug = entity_slug(hero_id)
            display = str(payload.get("display_name") or slug_to_display(slug))
            extra_aliases = payload.get("aliases") or []
            if not isinstance(extra_aliases, list):
                extra_aliases = []
            aliases = alias_variants(display, slug, slug.replace("-", " "), *[str(alias) for alias in extra_aliases])
            # Canonical data currently has both hero:krill and hero:mo-and-krill.
            if normalize_text(display) in {"krill", "mo and krill"}:
                aliases.extend(alias for alias in alias_variants("mo and krill", "mo krill") if alias not in aliases)
            entry = EntityEntry(hero_id, display, tuple(aliases), payload)
            self.heroes[hero_id] = entry
            for alias in aliases:
                self._add_alias_record("hero", hero_id, alias)

    def _load_items(self, raw: Dict[str, Any]) -> None:
        for item_id, payload in raw.items():
            if not isinstance(item_id, str) or not isinstance(payload, dict):
                continue
            slug = entity_slug(item_id)
            display = str(payload.get("display_name") or slug_to_display(slug))
            aliases = tuple(alias_variants(display, slug, slug.replace("-", " ")))
            entry = EntityEntry(item_id, display, aliases, payload)
            self.items[item_id] = entry
            for alias in aliases:
                self._add_alias_record("item", item_id, alias)

    def _load_cc_kinds(self, raw: Dict[str, Any]) -> None:
        for cc_kind, payload in raw.items():
            if not isinstance(cc_kind, str):
                continue
            metadata = payload if isinstance(payload, dict) else {}
            extra_aliases: List[str] = []
            if cc_kind == "immobilize":
                extra_aliases.extend(["snare", "tether", "binding"])
            elif cc_kind == "stun":
                extra_aliases.extend(["stunned", "stunlock", "hard cc"])
            elif cc_kind == "displacement":
                extra_aliases.extend(["knockback", "knockup", "pull", "throw"])
            aliases = tuple(alias_variants(cc_kind, cc_kind.replace("_", " "), *extra_aliases))
            entry = EntityEntry(f"ability_kind:{cc_kind}", cc_kind, aliases, metadata)
            self.cc_kinds[cc_kind] = entry
            for alias in aliases:
                self._add_alias_record("cc_kind", cc_kind, alias)

    def match(self, query: str, kinds: Optional[Set[str]] = None) -> List[AliasMatch]:
        normalized = normalize_text(query)
        matches: List[AliasMatch] = []
        seen: Set[Tuple[str, str, int, int]] = set()
        for kind, canonical, alias in self.alias_records:
            if kinds is not None and kind not in kinds:
                continue
            for start, end in find_alias_spans(normalized, alias):
                key = (kind, canonical, start, end)
                if key in seen:
                    continue
                matches.append(AliasMatch(kind, canonical, alias, start, end))
                seen.add(key)
        matches.sort(key=lambda item: (item.start, -(item.end - item.start), item.kind, item.canonical))
        return matches

    def expand_query(self, query: str) -> str:
        normalized = normalize_text(query)
        additions: List[str] = []
        seen: Set[str] = set()
        for canonical, aliases in self.term_aliases.items():
            if any(find_alias_spans(normalized, alias) for alias in aliases):
                for alias in aliases:
                    if alias not in seen:
                        additions.append(alias)
                        seen.add(alias)
                pretty = canonical.replace("_", " ")
                if pretty not in seen:
                    additions.append(pretty)
                    seen.add(pretty)
        return query if not additions else query + " " + " ".join(additions)

    def resolve_heroes(self, query: str) -> List[EntityEntry]:
        return self._resolve_entities(query, "hero", self.heroes)

    def resolve_items(self, query: str) -> List[EntityEntry]:
        return self._resolve_entities(query, "item", self.items)

    def resolve_cc_kinds(self, query: str) -> List[str]:
        matches = self.match(query, {"cc_kind"})
        out: List[str] = []
        seen: Set[str] = set()
        for match in matches:
            if match.canonical not in seen:
                out.append(match.canonical)
                seen.add(match.canonical)
        return out

    def _resolve_entities(self, query: str, kind: str, entries: Dict[str, EntityEntry]) -> List[EntityEntry]:
        matches = self.match(query, {kind})
        out: List[EntityEntry] = []
        seen: Set[str] = set()
        for match in matches:
            if match.canonical in seen:
                continue
            entry = entries.get(match.canonical)
            if entry is not None:
                out.append(entry)
                seen.add(match.canonical)
        return out

    def summary(self) -> Dict[str, Any]:
        return {
            "term_groups": len(self.term_aliases),
            "heroes": len(self.heroes),
            "items": len(self.items),
            "cc_kinds": len(self.cc_kinds),
            "alias_records": len(self.alias_records),
            "paths": {
                "synonyms": str(self.synonyms_path.as_posix()),
                "hero_taxonomy": str(self.hero_taxonomy_path.as_posix()),
                "item_taxonomy": str(self.item_taxonomy_path.as_posix()),
                "ability_taxonomy": str(self.ability_taxonomy_path.as_posix()),
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect RAG v2 synonym/entity alias resolution.")
    parser.add_argument("--query", action="append", help="Query to resolve.")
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
    dictionary = SynonymDictionary()
    if not args.query:
        print(json.dumps(dictionary.summary(), ensure_ascii=False, indent=2))
        return 0

    payload = []
    for query in args.query:
        payload.append(
            {
                "query": query,
                "matches": [match.to_dict() for match in dictionary.match(query)],
                "expanded_query": dictionary.expand_query(query),
            }
        )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in payload:
            print(f"\nQuery: {item['query']}")
            print(f"Expanded: {item['expanded_query']}")
            for match in item["matches"]:
                print(f"  {match['kind']}: {match['canonical']} via '{match['alias']}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
