from __future__ import annotations

import re
import unicodedata

from backend.app.schemas.guardrail_schema import GuardrailDecision
from backend.app.utils.text_cleaner import normalize_whitespace


NON_LATIN_RE = re.compile(r"[\u0400-\u04ff\u0600-\u06ff]")
SPANISH_PUNCT_RE = re.compile(r"[¿¡]")
NON_ENGLISH_CHAR_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻąćęłńóśźżçğğıİöşüÇĞÖŞÜáéíñúÁÉÍÑÚàèùâêîôûÀÈÙÂÊÎÔÛ]")

NON_ENGLISH_PATTERNS = [
    # Turkish
    r"\bmerhaba\b",
    r"\bbu\b.*\biyi\b.*\bmi\b",
    r"\bnedir\b",
    r"\bicin\b",
    r"\bi[cç]in\b",
    r"\bnasil\b",
    r"\bnas[ıi]l\b",
    r"\b(o[eö]ner|onerir|oenerir|önerir)\b",
    r"\bcounterlan",
    r"\bdegisti\b",
    r"\bde[ğg]i[şs]ti\b",
    r"\byapmaliyim\b",
    r"\byapmal[ıi]y[ıi]m\b",
    r"\balmaliyim\b",
    r"\balmal[ıi]y[ıi]m\b",
    r"\bturkce\b",
    r"\bt[üu]rk[cç]e\b",
    r"\btakim\b",
    r"\btak[ıi]m\b",
    r"\bsavas",
    r"\bsava[şs]",
    r"\bdurmaliyim\b",
    r"\bdurmal[ıi]y[ıi]m\b",
    # Polish
    r"\bczym\b",
    r"\bjak\b",
    r"\bjaki\b",
    r"\bkupic\b",
    r"\bkupi[cć]\b",
    r"\bprzeciw\b",
    r"\bczy\b",
    r"\bostatni\b",
    r"\boslabil\b",
    # Spanish
    r"\bque es\b",
    r"\bdame\b",
    r"\buna build\b",
    r"\bpara\b",
    # German/French
    r"\bwas ist\b",
    r"\bcomment jouer\b",
]


class LanguageGuardrail:
    def check(self, message: str) -> GuardrailDecision:
        clean = normalize_whitespace(message)
        if not clean:
            return GuardrailDecision.pass_("language", "empty input is handled by input guard")

        normalized = self._normalize(clean)
        if NON_LATIN_RE.search(clean):
            return GuardrailDecision.block("language", "message is not written fully in English")
        if SPANISH_PUNCT_RE.search(clean):
            return GuardrailDecision.block("language", "message is not written fully in English")
        if NON_ENGLISH_CHAR_RE.search(clean):
            return GuardrailDecision.block("language", "message contains non-English language markers")
        for pattern in NON_ENGLISH_PATTERNS:
            if re.search(pattern, normalized, re.IGNORECASE):
                return GuardrailDecision.block(
                    "language",
                    "message contains non-English or mixed-language terms",
                    pattern=pattern,
                )

        return GuardrailDecision.pass_("language", "message appears to be English")

    def _normalize(self, text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text)
        normalized = "".join(char for char in normalized if not unicodedata.combining(char))
        normalized = normalized.casefold()
        normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()
