"""CiteRecall (fakty): jaka część faktów ma w odpowiedzi cytowanie obejmujące choć jedną turę z ich evidence.

    CiteRecall_fakty(q) = |{f ∈ F_q : ev(f) ∩ (∪C) ≠ ∅}| / |F_q|

C = cytowania z odpowiedzi rozwinięte na pojedyncze tury (cited_turns z qa_demo: [002, T027–T030] → T027…T030).
Liczone na faktach, nie na turach: do faktu z evidence T035, T036, T038 wystarczy zacytować jedną z nich.
Regułowa (bez sędziego), dla wszystkich typów pytań. Fakty bez evidence („w sesji nie ma mowy o …”)
nie dają się zacytować, więc nie wchodzą do mianownika.

Szerokie zakresy (np. T001–T600) zawyżają wynik, dlatego obok jest liczba zacytowanych tur.
Cytowania spoza kontekstu (zmyślenia) mierzy osobna metryka cite_out_ctx.
"""
from __future__ import annotations

from ..base import Metric, register


def cited_turn_set(answer: str) -> set[str]:
    from ...qa_demo import cited_turns
    return set().union(*(turns for _, turns in cited_turns(answer))) if answer else set()


def compact_turns(turns) -> list[str]:
    """['T027', 'T028', 'T029', 'T036'] → ['T027–T029', 'T036'] (czytelny zapis w wynikach)."""
    nums = sorted({(int(t[1:]), len(t) - 1) for t in turns})
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1][0] == nums[j][0] + 1:
            j += 1
        a, b = nums[i], nums[j]
        fmt = lambda n: f"T{n[0]:0{n[1]}d}"
        out.append(fmt(a) if i == j else f"{fmt(a)}–{fmt(b)}")
        i = j + 1
    return out


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


@register
class CiteRecall(Metric):
    name = "cite_recall"
    needs_judge = False
    score_keys = ("cite_recall_fakty", "cite_recall_fakty_dostepne", "cytowane_tury")

    def score_item(self, item, judge=None):
        cited = cited_turn_set(item.answer)
        facts = []
        for f in item.facts:
            if not f.evidence:
                continue
            hit = sorted(set(f.evidence) & cited)
            facts.append({"id": f.id, "zacytowany": bool(hit), "trafione_tury": hit,
                          "dostepny": item.fact_available(f)})
        known = [x for x in facts if x["dostepny"] is not None]
        return {
            "cite_recall_fakty": _mean([float(x["zacytowany"]) for x in facts]),
            # tylko fakty, których evidence było w kontekście: czy LLM cytuje to, co dostał
            "cite_recall_fakty_dostepne": _mean([float(x["zacytowany"]) for x in known if x["dostepny"]]),
            "cytowane_tury": len(cited),
            "facts": facts,
        }
