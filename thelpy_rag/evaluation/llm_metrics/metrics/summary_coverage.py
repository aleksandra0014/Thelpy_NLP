"""Pokrycie faktów przez podsumowanie sesji, ważone ważnością faktu (benchmark_summary_*.json).

    Pokrycie_w = Σ importance(f)·s(f) / Σ importance(f),   s ∈ {jest 1, czesciowo 0.5, brak 0, sprzeczne 0}

Zbiór faktów zależy od wariantu: full -> wszystkie fakty, brief -> tylko fakty z in_brief.
Sędzia ocenia jeden fakt na wywołanie (jak FactRecall). Dotyczy tylko SummaryItem (nie pytań QA).
"""
from __future__ import annotations

from ..base import Metric, register

SCORES = {"jest": 1.0, "czesciowo": 0.5, "brak": 0.0, "sprzeczne": 0.0}

SYSTEM = ("Jesteś skrupulatnym i bezstronnym oceniającym podsumowania sesji psychoterapeutycznych. "
          "Oceniasz wyłącznie treść, nie styl ani długość.")

PROMPT = """Sprawdź, czy podsumowanie sesji zawiera podany fakt.

Podsumowanie:
\"\"\"
{summary}
\"\"\"

Fakt do sprawdzenia: {fact}

Skala:
- "jest": podsumowanie przekazuje ten fakt (dowolnymi słowami, parafraza i uogólnienie zachowujące sens się liczą).
- "czesciowo": podsumowanie oddaje tylko część faktu albo ujmuje go tak ogólnikowo, że gubi istotny szczegół.
- "brak": podsumowanie nie wspomina o tym fakcie.
- "sprzeczne": podsumowanie mówi coś sprzecznego z faktem (np. przypisuje wypowiedź złej osobie, zmienia przebieg zdarzeń).

Ignoruj odwołania do tur w nawiasach (np. [tury T023–T027]) i inne informacje w podsumowaniu — oceniasz tylko ten jeden fakt.
Najpierw krótko uzasadnij (1–2 zdania), potem podaj ocenę."""

SCHEMA = {"type": "object",
          "properties": {"uzasadnienie": {"type": "string"},
                         "ocena": {"type": "string", "enum": list(SCORES)}},
          "required": ["uzasadnienie", "ocena"]}


def facts_for(variant: str, facts) -> list:
    """full: wszystkie fakty; brief: tylko in_brief."""
    return [f for f in facts if f.in_brief] if variant == "brief" else list(facts)


def weighted(rows: list[dict]) -> float | None:
    w = sum(r["importance"] for r in rows)
    return sum(r["importance"] * r["s"] for r in rows) / w if w else None


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


@register
class SummaryCoverage(Metric):
    name = "pokrycie"
    scope = "summary"
    needs_judge = True
    score_keys = ("pokrycie_w", "pokrycie", "pokrycie_imp3", "pokrycie_imp2", "pokrycie_imp1",
                  "pokrycie_w_kluczowe", "sprzeczne")

    def applies_to(self, item) -> bool:
        return hasattr(item, "variant") and hasattr(item, "korekta")

    def score_item(self, item, judge):
        facts, judgments = [], []
        for f in facts_for(item.variant, item.facts):
            out = judge.ask(PROMPT.format(summary=item.answer, fact=f.text), SCHEMA, SYSTEM)
            facts.append({"id": f.id, "importance": f.importance, "in_brief": f.in_brief, "ocena": out["ocena"],
                          "s": SCORES[out["ocena"]], "uzasadnienie": out["uzasadnienie"]})
            judgments.append({"metric": self.name, "qid": item.qid, "type": item.type, "item_id": f.id,
                              "question": item.question, "answer": item.answer, "reference": f.text,
                              "dostepny": None, "regula": f"waga {f.importance}", "judge": out["ocena"],
                              "uzasadnienie": out["uzasadnienie"]})
        return {"pokrycie_w": weighted(facts), "pokrycie": _mean([x["s"] for x in facts]),
               **{f"pokrycie_imp{k}": _mean([x["s"] for x in facts if x["importance"] == k]) for k in (3, 2, 1)},
               "pokrycie_w_kluczowe": weighted([x for x in facts if x["in_brief"]]),
               "sprzeczne": sum(x["ocena"] == "sprzeczne" for x in facts),
               "n_faktow": len(facts), "facts": facts, "judgments": judgments}
