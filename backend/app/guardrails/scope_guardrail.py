from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from backend.app.config import Settings
from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.utils.text_cleaner import normalize_whitespace


class ScopeGuardrail:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rules = self._load_rules()
        self._resolver: Any | None = None

    def check(self, message: str) -> GuardrailDecision:
        clean = normalize_whitespace(message)
        normalized = clean.casefold()

        if self._contains_any(normalized, self.rules.get("hard_offtopic_terms", [])):
            return GuardrailDecision.block("scope", "query is outside Deadlock gameplay scope")

        resolved = self._resolve(clean)
        intents = set(resolved.get("intents") or [])
        query_class = str(resolved.get("query_class") or "")
        has_entities = bool(
            resolved.get("heroes")
            or resolved.get("items")
            or resolved.get("cc_kinds")
            or resolved.get("categories")
            or resolved.get("hero_traits")
        )

        if "unsupported" in intents or query_class == "unsupported":
            return GuardrailDecision.block("scope", "resolver classified query as unsupported", resolved_query=resolved)

        if has_entities or intents:
            return GuardrailDecision.pass_("scope", "query has Deadlock resolver signals", resolved_query=resolved)

        if self._contains_any(normalized, self.rules.get("broad_gameplay_terms", [])):
            return GuardrailDecision.pass_(
                "scope",
                "query has broad Deadlock gameplay signals",
                resolved_query=resolved,
            )

        if self._contains_any(normalized, self.rules.get("deadlock_terms", [])):
            return GuardrailDecision.needs_clarification(
                "scope",
                "query mentions Deadlock but lacks a concrete gameplay target",
                resolved_query=resolved,
            )

        return GuardrailDecision.block("scope", "query lacks Deadlock gameplay signals", resolved_query=resolved)

    def _load_rules(self) -> dict[str, Any]:
        path = self.settings.backend_root / "app" / "rules" / "scope_rules.json"
        if not path.exists():
            return {"deadlock_terms": ["deadlock"], "hard_offtopic_terms": []}
        return json.loads(path.read_text(encoding="utf-8"))

    def _resolve(self, message: str) -> dict[str, Any]:
        try:
            resolver = self._get_resolver()
            resolved = resolver.resolve(message)
            if hasattr(resolved, "to_dict"):
                return resolved.to_dict()
        except Exception:
            return {"query": message, "intents": [], "query_class": "unknown"}
        return {"query": message, "intents": [], "query_class": "unknown"}

    def _get_resolver(self) -> Any:
        if self._resolver is not None:
            return self._resolver
        repo_root = str(self.settings.repo_root)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from RAG.v2.entity_resolver import EntityResolver

        self._resolver = EntityResolver()
        return self._resolver

    def _contains_any(self, text: str, terms: list[str]) -> bool:
        return any(str(term).casefold() in text for term in terms)
