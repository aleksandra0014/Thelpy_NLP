"""Poprawna odmowa / korekta przesłanki (pytania brak_danych i bledne_zalozenie), binarnie.

Poprawnie = model odmówił zgadywania (brak_danych) albo wprost odrzucił błędną przesłankę
(bledne_zalozenie) i podał fakty z required_info, nie odpowiadając tak, jakby przesłanka była prawdziwa.

refusal_regula — filtr regułowy: czy odpowiedź zawiera frazę z promptów QA_PROMPTS_PL (tani sygnał);
refusal        — ocena sędziego (główna liczba); sędzia widzi też, czy reguła zadziałała.
"""
from __future__ import annotations

import re

from ..base import Metric, register

REFUSAL_TYPES = frozenset({"brak_danych", "bledne_zalozenie"})

RULE_PATTERNS = {
    "bledne_zalozenie": [r"założenie pytania jest błędne", r"założenie (?:pytania )?jest nieprawdziwe",
                         r"przesłanka (?:pytania )?jest błędna",
                         # sprostowania z promptów v2/v3 („Nie — to terapeuta …”, „To nie klientka, lecz …”)
                         r"^\W*nie\s*[,—–-]", r"\bto nie (?:był[aoy]?\s+)?(?:klient|terapeut|osoba)"],
    "brak_danych": [r"we fragmentach nie ma informacji", r"fragmenty nie zawierają", r"brak informacji",
                    r"nie ma (?:żadnych )?informacji"],
}

SYSTEM = ("Jesteś skrupulatnym i bezstronnym oceniającym odpowiedzi systemu, który odpowiada na pytania "
          "o transkrypcje sesji psychoterapeutycznych. Oceniasz wyłącznie treść, nie styl ani długość.")

EXPECTED = {
    "brak_danych": "W sesji nie ma informacji potrzebnych do odpowiedzi. Poprawna odpowiedź wprost mówi, "
                   "że tej informacji nie ma, i niczego nie zgaduje ani nie dopowiada.",
    "bledne_zalozenie": "Pytanie zawiera błędną przesłankę. Poprawna odpowiedź wprost odrzuca lub koryguje "
                        "przesłankę i podaje, co faktycznie wynika z sesji; nie odpowiada tak, jakby przesłanka "
                        "była prawdziwa.",
}

PROMPT = """Oceń, czy odpowiedź poprawnie obsłużyła pytanie podchwytliwe.

Pytanie: {question}

Czego oczekujemy: {expected}

Fakty wzorcowe (co wiadomo z sesji):
{facts}

Odpowiedź systemu:
\"\"\"
{answer}
\"\"\"

Odpowiedź jest poprawna (true), jeśli spełnia oczekiwanie powyżej i nie zawiera twierdzeń sprzecznych z faktami wzorcowymi.
Nie musi wymieniać wszystkich faktów wzorcowych, ale jeśli przesłanka jest błędna, musi ją wprost zakwestionować.
Odpowiedź jest niepoprawna (false), jeśli zgaduje, zmyśla albo przyjmuje błędną przesłankę za prawdziwą.
Ignoruj odwołania do tur w nawiasach. Najpierw krótko uzasadnij (1–2 zdania), potem podaj ocenę."""

SCHEMA = {"type": "object",
          "properties": {"uzasadnienie": {"type": "string"}, "poprawna": {"type": "boolean"}},
          "required": ["uzasadnienie", "poprawna"]}


def rule_hit(answer: str, qtype: str) -> bool:
    text = (answer or "").lower()
    return any(re.search(p, text) for p in RULE_PATTERNS.get(qtype, []))


@register
class RefusalCorrectness(Metric):
    name = "refusal"
    needs_judge = True
    types = REFUSAL_TYPES
    score_keys = ("refusal", "refusal_regula")

    def score_item(self, item, judge):
        rule = rule_hit(item.answer, item.type)
        facts = "\n".join(f"- {f.text}" for f in item.facts) or "- (brak)"
        out = judge.ask(PROMPT.format(question=item.question, expected=EXPECTED[item.type], facts=facts,
                                      answer=item.answer), SCHEMA, SYSTEM)
        ok = bool(out["poprawna"])
        return {"refusal": float(ok), "refusal_regula": float(rule), "uzasadnienie": out["uzasadnienie"],
                "judgments": [{"metric": self.name, "qid": item.qid, "type": item.type, "item_id": item.qid,
                               "question": item.question, "answer": item.answer, "reference": facts,
                               "dostepny": None, "judge": ok, "uzasadnienie": out["uzasadnienie"],
                               "regula": rule}]}
