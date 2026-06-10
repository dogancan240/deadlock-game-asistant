from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.app.config import Settings


@dataclass(frozen=True)
class ModerationOutcome:
    flagged: bool
    categories: dict[str, Any] = field(default_factory=dict)
    category_scores: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False
    error: str = ""


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if hasattr(value, "__dict__"):
        return {key: _plain(item) for key, item in vars(value).items() if not key.startswith("_")}
    return str(value)


class OpenAIService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any | None = None

    @property
    def has_api_key(self) -> bool:
        return bool(self.settings.openai_api_key.strip())

    def _get_client(self) -> Any:
        if not self.has_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("The 'openai' package is not installed. Install backend/requirements.txt.") from exc
            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.openai_timeout_seconds,
            )
        return self._client

    def moderate_text(self, text: str) -> ModerationOutcome:
        if not self.settings.enable_openai_moderation:
            return ModerationOutcome(flagged=False, skipped=True, error="moderation disabled")
        if not self.has_api_key:
            return ModerationOutcome(flagged=False, skipped=True, error="OPENAI_API_KEY not configured")

        client = self._get_client()
        response = client.moderations.create(
            model=self.settings.openai_moderation_model,
            input=text,
        )
        results = getattr(response, "results", None) or []
        if not results:
            return ModerationOutcome(flagged=False, error="moderation returned no results")

        first = results[0]
        return ModerationOutcome(
            flagged=bool(getattr(first, "flagged", False)),
            categories=_plain(getattr(first, "categories", {})) or {},
            category_scores=_plain(getattr(first, "category_scores", {})) or {},
        )

    def create_answer(self, *, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        response = client.responses.create(
            model=self.settings.openai_model,
            instructions=system_prompt,
            input=user_prompt,
            max_output_tokens=self.settings.openai_max_output_tokens,
        )
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()
        return self._extract_text_fallback(response).strip()

    def _extract_text_fallback(self, response: Any) -> str:
        chunks: list[str] = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunks)

