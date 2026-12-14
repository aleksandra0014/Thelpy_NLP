"""Długość podsumowania: słowa, zdania, czy przekroczono cel wariantu i czy finał ucięto na limicie tokenów.

Bez sędziego. Cel z generation/summarize.LENGTHS (brief: 80 słów, 3–5 zdań; full: 600 słów). `uciete` = 1, gdy
Ollama zakończyła finał na twardym limicie (done_reason "length") — tekst urywa się w pół zdania;
None dla plików bez tej informacji (np. starsze wyniki qa_demo).
"""
from __future__ import annotations

import re

from ..base import Metric, register
from ..polish import count_words
from ....generation.language_check import clean
from ....generation.summarize import LENGTHS

SENTENCE_END_RE = re.compile(r"[.!?…](?=\s|$)")


@register
class SummaryLength(Metric):
    name = "dlugosc"
    scope = "summary"
    score_keys = ("slowa", "zdania", "ponad_cel", "uciete")

    def applies_to(self, item) -> bool:
        return hasattr(item, "variant") and hasattr(item, "generation")

    def score_item(self, item, judge):
        text = clean(item.answer)
        words = count_words(text)
        uciete = item.generation.get("uciete")
        return {"slowa": words, "zdania": len(SENTENCE_END_RE.findall(text)),
                "ponad_cel": float(words > LENGTHS[item.variant]["words"]),
                "uciete": None if uciete is None else float(uciete),
                "cel_slow": LENGTHS[item.variant]["words"]}
