"""CiteOutCtx: odsetek cytowań wskazujących turę, której LLM nie dostał w fragmentach (zmyślenia źródeł).

    CiteOutCtx(q) = |{c ∈ C : c ⊄ K}| / |C|

C = cytowania w odpowiedzi (każde [002, T027–T030] to jedno cytowanie, niezależnie od szerokości zakresu),
K = tury w kontekście LLM-a. Cytowanie jest zmyślone, jeśli choć jedna jego tura leży poza K — to zawsze
zmyślenie, niezależnie od tego, czy tura jest w gold. Powtórzone cytowanie (ten sam zbiór tur) liczy się raz.
Regułowa (bez sędziego), dla wszystkich typów pytań; None, gdy odpowiedź nie ma cytowań albo K jest nieznane.
Niżej = lepiej.
"""
from __future__ import annotations

from ..base import Metric, register
from .cite_recall import compact_turns


def citations(answer: str) -> list[tuple[str, frozenset[str]]]:
    """Unikalne cytowania odpowiedzi: [(tekst, zbiór tur)], w kolejności wystąpienia."""
    from ...qa_demo import cited_turns
    seen, out = set(), []
    for text, turns in cited_turns(answer or ""):
        key = frozenset(turns)
        if key not in seen:
            seen.add(key)
            out.append((text, key))
    return out


@register
class CiteOutCtx(Metric):
    name = "cite_out_ctx"
    needs_judge = False
    score_keys = ("cite_out_ctx", "cytowania")

    def score_item(self, item, judge=None):
        cits = citations(item.answer)
        if item.context_turns is None:
            return {"cite_out_ctx": None, "cytowania": len(cits), "zmyslone": None}
        bad = [{"cytowanie": text, "tury_poza_kontekstem": compact_turns(turns - item.context_turns)}
               for text, turns in cits if not turns <= item.context_turns]
        return {"cite_out_ctx": len(bad) / len(cits) if cits else None,
                "cytowania": len(cits),
                "zmyslone": bad}
