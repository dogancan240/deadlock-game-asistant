from __future__ import annotations

import re
from collections import Counter


WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-zA-Z0-9_'-]+")


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text or "").strip()


def lower_tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in TOKEN_RE.finditer(text or "")]


def max_repeated_token_count(text: str) -> int:
    tokens = lower_tokens(text)
    if not tokens:
        return 0
    return Counter(tokens).most_common(1)[0][1]

