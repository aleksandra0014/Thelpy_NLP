"""Faithfulness: jaka część treści odpowiedzi ma pokrycie we fragmentach K, które dostał LLM.

    Faithfulness(a) = #twierdzeń popartych przez K / #wszystkich twierdzeń

Każde twierdzenie jest oceniane wyłącznie wobec K (nie wobec całej sesji), w trzech kategoriach:
  poparte    — fragmenty mówią to wprost lub jednoznacznie z nich wynika;
  niepoparte — fragmenty tego nie zawierają (dopowiedzenie, zgadywanie, interpretacja);
  sprzeczne  — fragmenty mówią coś innego (zła osoba, zła kolejność zdarzeń, …).

Per odpowiedź oprócz faithfulness dwie flagi 0/1, których średnia (per typ i ogółem) to odsetki:
  z_niepopartym — odpowiedź ma ≥ 1 twierdzenie niepoparte (jak często model dopowiada);
  hallucination — odpowiedź ma ≥ 1 twierdzenie sprzeczne (HallucinationRate).

Dwa wywołania sędziego (jak w RAGAS): ekstrakcja twierdzeń z samej odpowiedzi (bez K, żeby kontekst nie
wpływał na podział), potem weryfikacja całej listy wobec K. Odpowiedź bez twierdzeń (czysta odmowa):
faithfulness = None, flagi = 0. Kontekst nieznany: wszystko None. Dla wszystkich typów pytań.
"""
from __future__ import annotations

from ..base import Metric, register

LABELS = ("poparte", "niepoparte", "sprzeczne")

SYSTEM = ("Jesteś skrupulatnym i bezstronnym oceniającym odpowiedzi systemu, który odpowiada na pytania "
          "o transkrypcje sesji psychoterapeutycznych. Oceniasz wyłącznie treść, nie styl ani długość.")

EXTRACT_PROMPT = """Rozbij odpowiedź systemu na listę prostych, samodzielnych twierdzeń o treści sesji.

Pytanie: {question}

Odpowiedź systemu:
\"\"\"
{answer}
\"\"\"

Zasady:
- Jedno twierdzenie = jedna informacja (kto, co, kiedy, jak); rozbijaj zdania złożone.
- Wyliczenia rozbijaj na osobne twierdzenia: „klientka czuła rozczarowanie, strach i złość” → trzy twierdzenia.
- Każde twierdzenie ma być zrozumiałe bez reszty odpowiedzi (zamiast „ona” wpisz, o kogo chodzi).
- Zachowaj, kto coś powiedział lub zasugerował: „Terapeuta sugeruje, że …” zostaje twierdzeniem o wypowiedzi terapeuty, nie zamieniaj go w twierdzenie o faktach.
- Ignoruj odwołania do tur w nawiasach (np. [003, T023–T027]).
- Pomiń stwierdzenia o braku informacji (np. „we fragmentach nie ma informacji o …”) i zwroty grzecznościowe.
- Nie dodawaj niczego, czego nie ma w odpowiedzi. Jeśli odpowiedź nie zawiera żadnych twierdzeń o sesji, zwróć pustą listę."""

EXTRACT_SCHEMA = {"type": "object",
                  "properties": {"twierdzenia": {"type": "array", "items": {"type": "string"}}},
                  "required": ["twierdzenia"]}

VERIFY_PROMPT = """Oceń każde twierdzenie WYŁĄCZNIE na podstawie poniższych fragmentów transkrypcji (nie korzystaj z wiedzy ogólnej ani domysłów).

Fragmenty:
\"\"\"
{context}
\"\"\"

Twierdzenia:
{claims}

Kategorie:
- "poparte": fragmenty mówią to wprost lub jednoznacznie z nich wynika.
- "niepoparte": fragmenty tego nie zawierają — dopowiedzenie, zgadywanie albo interpretacja dodana przez odpowiedź (np. „klient wydaje się zestresowany”, gdy nikt w sesji tego nie mówi).
- "sprzeczne": fragmenty mówią coś innego — np. wypowiedź przypisana złej osobie, zła kolejność zdarzeń, inne liczby lub fakty.

Twierdzenia o wypowiedziach:
- Twierdzenie o tym, co ktoś powiedział, zasugerował, zinterpretował lub przypuszczał (np. „Terapeuta sugeruje, że klientka może czuć złość”), jest "poparte", jeśli ta osoba to powiedziała. Nie oceniasz, czy jej interpretacja jest trafna — tylko czy padła w rozmowie.
- Parafraza wypowiedzi warunkowej lub przypuszczającej („gdybym był na Pani miejscu, czułbym…”, „może…”) jako sugestii lub przypuszczenia tej osoby jest "poparta".
- Przypisanie wypowiedzi złej osobie (powiedział terapeuta, a twierdzenie mówi, że klientka) to "sprzeczne".

Uzasadnienie: przy "poparte" i "sprzeczne" podaj numer tury (np. T094), na której się opierasz. Uzasadnienie musi zgadzać się z oceną: jeśli uzasadnienie mówi, że fragmenty to zawierają, ocena to "poparte".

Zwróć ocenę dla każdego twierdzenia, w tej samej kolejności, z numerem twierdzenia. Najpierw krótko uzasadnij (1 zdanie), potem podaj ocenę."""

VERIFY_SCHEMA = {"type": "object",
                 "properties": {"oceny": {"type": "array", "items": {
                     "type": "object",
                     "properties": {"nr": {"type": "integer"},
                                    "uzasadnienie": {"type": "string", "maxLength": 300},
                                    "ocena": {"type": "string", "enum": list(LABELS)}},
                     "required": ["nr", "uzasadnienie", "ocena"]}}},
                 "required": ["oceny"]}


def verify_schema(n: int) -> dict:
    """VERIFY_SCHEMA z listą ocen o długości dokładnie n: sędzia (constrained decoding) musi zamknąć JSON
    po n ocenach, więc nie zapętli się na dopisywaniu kolejnych aż do końca okna kontekstu."""
    oceny = {**VERIFY_SCHEMA["properties"]["oceny"], "minItems": n, "maxItems": n}
    return {**VERIFY_SCHEMA, "properties": {"oceny": oceny}}


def align(claims: list[str], verdicts: list[dict]) -> list[dict]:
    """Oceny sędziego przypisane do twierdzeń: po numerze nr (1..n), a gdy go brak lub jest zły — po kolejności.
    Twierdzenie bez oceny dostaje ocena=None (nie wchodzi do wyniku)."""
    by_nr = {}
    for pos, v in enumerate(verdicts):
        nr = v.get("nr")
        idx = nr - 1 if isinstance(nr, int) and 1 <= nr <= len(claims) and nr - 1 not in by_nr else pos
        if idx < len(claims) and idx not in by_nr:
            by_nr[idx] = v
    return [{"twierdzenie": c, "ocena": by_nr.get(i, {}).get("ocena"),
             "uzasadnienie": by_nr.get(i, {}).get("uzasadnienie", "")} for i, c in enumerate(claims)]


@register
class Faithfulness(Metric):
    name = "faithfulness"
    needs_judge = True
    score_keys = ("faithfulness", "z_niepopartym", "hallucination", "twierdzenia")

    def score_item(self, item, judge):
        if item.context_text is None:
            return {"faithfulness": None, "z_niepopartym": None, "hallucination": None, "twierdzenia": None,
                    "claims": None}
        out = judge.ask(EXTRACT_PROMPT.format(question=item.question, answer=item.answer),
                        EXTRACT_SCHEMA, SYSTEM)
        claims = [c.strip() for c in out["twierdzenia"] if c and c.strip()]
        rated = []
        if claims:
            listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
            ver = judge.ask(VERIFY_PROMPT.format(context=item.context_text, claims=listing), verify_schema(len(claims)), SYSTEM)
            rated = align(claims, ver["oceny"])
        scored = [c for c in rated if c["ocena"] in LABELS]
        labels = [c["ocena"] for c in scored]
        return {
            "faithfulness": labels.count("poparte") / len(labels) if labels else None,
            "z_niepopartym": float("niepoparte" in labels),
            "hallucination": float("sprzeczne" in labels),
            "twierdzenia": len(labels),
            "poparte": labels.count("poparte"), "niepoparte": labels.count("niepoparte"),
            "sprzeczne": labels.count("sprzeczne"), "bez_oceny": len(rated) - len(scored),
            "claims": rated,
            "judgments": [{"metric": self.name, "qid": item.qid, "type": item.type, "item_id": f"{item.qid}-C{i}",
                           "question": item.question, "answer": item.answer, "reference": c["twierdzenie"],
                           "dostepny": None, "judge": c["ocena"], "uzasadnienie": c["uzasadnienie"]}
                          for i, c in enumerate(scored, 1)],
        }
