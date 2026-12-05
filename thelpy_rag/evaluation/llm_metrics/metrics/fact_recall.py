"""FactRecall: pokrycie faktów z required_info przez odpowiedź.

FactRecall(q)          = średnia s(f) po wszystkich faktach,              s(f) ∈ {0, 0.5, 1}
FactRecall_dostepne(q) = średnia s(f) po faktach z evidence(f) ∩ K ≠ ∅   (K = tury w kontekście LLM-a)

Pierwsza liczba mówi o całej konfiguracji (retrieval + generacja), druga o tym, jak LLM wykorzystuje
to, co dostał. Sędzia ocenia jeden fakt na wywołanie (stabilniej niż cała lista naraz).
"""
from __future__ import annotations

from ..base import Metric, register

ANSWER_TYPES = frozenset({"fakt_lokalny", "informacje_rozproszone", "relacje", "chronologia", "parafraza"})
SCORES = {"jest": 1.0, "czesciowo": 0.5, "brak": 0.0}

SYSTEM = ("Jesteś skrupulatnym i bezstronnym oceniającym odpowiedzi systemu, który odpowiada na pytania "
          "o transkrypcje sesji psychoterapeutycznych. Oceniasz wyłącznie treść, nie styl ani długość.")

PROMPT = """Sprawdź, czy odpowiedź zawiera podany fakt.

Pytanie: {question}

Odpowiedź systemu:
\"\"\"
{answer}
\"\"\"

Fakt do sprawdzenia: {fact}

Skala:
- "jest": odpowiedź przekazuje ten fakt (dowolnymi słowami, parafraza się liczy).
- "czesciowo": odpowiedź oddaje tylko część faktu, ujmuje go zbyt ogólnikowo albo pomija istotny szczegół.
- "brak": odpowiedź nie zawiera faktu albo mu przeczy.

Ignoruj odwołania do tur w nawiasach (np. [003, T023–T027]) i inne informacje w odpowiedzi — oceniasz tylko ten jeden fakt.
Najpierw krótko uzasadnij (1–2 zdania), potem podaj ocenę."""

SCHEMA = {"type": "object",
          "properties": {"uzasadnienie": {"type": "string"},
                         "ocena": {"type": "string", "enum": list(SCORES)}},
          "required": ["uzasadnienie", "ocena"]}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


@register
class FactRecall(Metric):
    name = "fact_recall"
    needs_judge = True
    types = ANSWER_TYPES
    score_keys = ("fact_recall", "fact_recall_dostepne", "fakty_dostepne")

    def score_item(self, item, judge):
        facts, judgments = [], []
        for f in item.facts:
            out = judge.ask(PROMPT.format(question=item.question, answer=item.answer, fact=f.text), SCHEMA, SYSTEM)
            avail = item.fact_available(f)
            facts.append({"id": f.id, "ocena": out["ocena"], "s": SCORES[out["ocena"]], "dostepny": avail,
                          "uzasadnienie": out["uzasadnienie"]})
            judgments.append({"metric": self.name, "qid": item.qid, "type": item.type, "item_id": f.id,
                              "question": item.question, "answer": item.answer, "reference": f.text,
                              "dostepny": avail, "judge": out["ocena"], "uzasadnienie": out["uzasadnienie"]})
        known = [x for x in facts if x["dostepny"] is not None]
        return {"fact_recall": _mean([x["s"] for x in facts]),
                "fact_recall_dostepne": _mean([x["s"] for x in known if x["dostepny"]]),
                "fakty_dostepne": _mean([float(x["dostepny"]) for x in known]),   # pokrycie faktów przez retrieval
                "facts": facts, "judgments": judgments}
