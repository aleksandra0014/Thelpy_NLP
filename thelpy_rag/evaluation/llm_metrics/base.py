"""Interfejs metryki i rejestr.

Nowa metryka = nowy plik w llm_metrics/metrics/ z klasą oznaczoną @register:

    @register
    class AnswerLength(Metric):
        name = "answer_length"
        score_keys = ("words",)
        def score_item(self, item, judge):
            return {"words": len(item.answer.split())}

Runner, CLI, cache sędziego i zapis wyników działają bez zmian.
"""
from __future__ import annotations

from statistics import mean

from .data import QAItem

METRICS: dict[str, type["Metric"]] = {}


def register(cls: type["Metric"]) -> type["Metric"]:
    if cls.name in METRICS and METRICS[cls.name] is not cls:
        raise ValueError(f"metryka '{cls.name}' jest już zarejestrowana")
    METRICS[cls.name] = cls
    return cls


class Metric:
    name: str = ""
    needs_judge: bool = False
    scope: str = "qa"                        # "qa" (odpowiedzi na pytania) | "summary" (podsumowania sesji)
    types: frozenset[str] | None = None      # typy pytań, których dotyczy; None = wszystkie
    score_keys: tuple[str, ...] = ()         # liczby uśredniane w aggregate (None = pomiń)

    def applies_to(self, item: QAItem) -> bool:
        return self.types is None or item.type in self.types

    def score_item(self, item: QAItem, judge) -> dict:
        """Wynik dla jednego pytania: klucze z score_keys + dowolne szczegóły.
        Pod kluczem "judgments" lista ocen sędziego (trafia do CSV kalibracyjnego)."""
        raise NotImplementedError

    def aggregate(self, rows: list[dict]) -> dict:
        """rows: [{"qid", "type", **wynik score_item}]. Domyślnie średnie ogółem i per typ pytania."""
        def means(rs):
            out = {}
            for k in self.score_keys:
                vals = [r[k] for r in rs if r.get(k) is not None]
                out[k] = round(mean(vals), 4) if vals else None
                out[f"n_{k}"] = len(vals)
            return out
        by_type = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r)
        return {"overall": means(rows), "by_type": {t: means(rs) for t, rs in sorted(by_type.items())}}
