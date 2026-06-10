from __future__ import annotations


def approximate_token_count(text: str) -> int:
    clean = " ".join((text or "").split())
    if not clean:
        return 0
    return max(1, len(clean) // 4)

