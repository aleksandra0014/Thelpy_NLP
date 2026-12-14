"""Czas podsumowania w sekundach: generowanie (wspólny map-reduce + finał wariantu), korekta, razem.

Bez sędziego. Czas generowania pochodzi z pliku przebiegu (summaries.<wariant>.seconds), czas korekty z cache korekt
(dla korekty LT to głównie zapytanie do LanguageTool; przy trafieniu w cache LT bliski zeru).
"""
from __future__ import annotations

from ..base import Metric, register


@register
class SummaryTime(Metric):
    name = "czas"
    scope = "summary"
    score_keys = ("generowanie_s", "korekta_s", "razem_s")

    def applies_to(self, item) -> bool:
        return hasattr(item, "variant") and hasattr(item, "timing")

    def score_item(self, item, judge):
        return {k: item.timing.get(k) for k in self.score_keys}
