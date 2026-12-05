"""Answer relevancy (RAGAS): czy odpowiedź odpowiada na zadane pytanie, a nie na pytanie obok.

Sędzia generuje z samej odpowiedzi N = 3 pytania, na które ona odpowiada (nie widzi oryginalnego pytania);
wynik = średni cosinus embeddingów tych pytań do pytania oryginalnego:

    AnswerRelevancy(a) = 1/N · Σ cos(E(q_i_gen), E(q))

Odpowiedź wymijająca (brak merytorycznej treści, np. samo „we fragmentach nie ma informacji”) dostaje 0,
jak w RAGAS (flaga noncommittal). Tylko 5 typów z odpowiedzią — poprawną odmowę ocenia metryka refusal.

Embeddingi: bi-encoder bge-m3 przypięty na sztywno (nie config.EMBED_MODEL), żeby zmiana embeddera
w retrievalu nie zmieniała miary. Cosinusy bge-m3 są ściśnięte w wąskim zakresie: porównuj różnice między
konfiguracjami, nie poziom bezwzględny. Skalę daje kalibracja (scripts/relevancy_calibration.py):
gdy jest plik data/relevancy_calibration.json dla tego modelu, dochodzi klucz answer_relevancy_norm
(0 = jak inne pytanie z tej sesji, 1 = jak parafraza pytania; wymijająca = 0).
"""
from __future__ import annotations

import os

import numpy as np

from ..base import Metric, register
from ..relevancy_calibration import load_calibration, normalize
from .fact_recall import ANSWER_TYPES
from .refusal import rule_hit

N_QUESTIONS = 3
EMBED_MODEL = os.environ.get("RELEVANCY_EMBED_MODEL", "bge-m3")

SYSTEM = ("Jesteś skrupulatnym i bezstronnym oceniającym odpowiedzi systemu, który odpowiada na pytania "
          "o transkrypcje sesji psychoterapeutycznych.")

PROMPT = """Poniżej jest odpowiedź systemu na pewne pytanie (pytania nie podajemy).

Odpowiedź:
\"\"\"
{answer}
\"\"\"

1. Napisz {n} różne pytania po polsku, na które ta odpowiedź odpowiada. Każde pytanie ma dotyczyć głównej treści odpowiedzi; sformułuj je różnymi słowami. Ignoruj odwołania do tur w nawiasach (np. [003, T023–T027]).
2. Oceń, czy odpowiedź jest wymijająca: true tylko wtedy, gdy nie podaje ŻADNEJ merytorycznej treści na temat pytania (np. wyłącznie „we fragmentach nie ma informacji”, „trudno powiedzieć”). Jeśli odpowiedź zastrzega, że informacji brakuje, ale podaje jakiekolwiek konkrety na temat, to NIE jest wymijająca (false)."""

SCHEMA = {"type": "object",
          "properties": {"pytania": {"type": "array", "items": {"type": "string"},
                                     "minItems": N_QUESTIONS, "maxItems": N_QUESTIONS},
                         "wymijajaca": {"type": "boolean"}},
          "required": ["pytania", "wymijajaca"]}


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@register
class AnswerRelevancy(Metric):
    name = "answer_relevancy"
    needs_judge = True
    types = ANSWER_TYPES
    score_keys = ("answer_relevancy", "answer_relevancy_norm", "cos_mean", "wymijajaca", "wymijajaca_regula")

    def __init__(self, embedder=None, calibration: dict | None = None):
        self.embedder = embedder   # None = OllamaEmbedder(bge-m3) przy pierwszym użyciu
        # None = plik kalibracji (tylko gdy policzony tym samym modelem embeddingów); brak = norm None
        self.calibration = calibration if calibration is not None else \
            load_calibration(embed_model=getattr(embedder, "model", EMBED_MODEL))

    def _embed(self, texts: list[str]) -> list:
        if self.embedder is None:
            from ....embeddings.ollama import OllamaEmbedder
            self.embedder = OllamaEmbedder(model=EMBED_MODEL)
        return self.embedder.embed_documents(texts)   # pytanie–pytanie: ta sama metoda, bez instrukcji

    def score_item(self, item, judge):
        out = judge.ask(PROMPT.format(answer=item.answer, n=N_QUESTIONS), SCHEMA, SYSTEM)
        gen = [q.strip() for q in out["pytania"] if q and q.strip()][:N_QUESTIONS]
        evasive = bool(out["wymijajaca"])
        rule = rule_hit(item.answer, "brak_danych")

        gen_scored, cos_mean = [], None
        if gen:
            vecs = self._embed([item.question, *gen])
            gen_scored = [{"pytanie": q, "cos": round(cosine(v, vecs[0]), 4)} for q, v in zip(gen, vecs[1:])]
            cos_mean = float(np.mean([g["cos"] for g in gen_scored]))
        score = 0.0 if evasive else cos_mean
        norm = normalize(cos_mean, self.calibration)
        norm = 0.0 if evasive and norm is not None else norm

        return {"answer_relevancy": score, "answer_relevancy_norm": norm, "cos_mean": cos_mean, "wymijajaca": float(evasive),
                "wymijajaca_regula": float(rule), "pytania_gen": gen_scored,
                "embed_model": getattr(self.embedder, "model", EMBED_MODEL),
                "judgments": [{"metric": self.name, "qid": item.qid, "type": item.type, "item_id": item.qid,
                               "question": item.question, "answer": item.answer,
                               "reference": "\n".join(gen), "dostepny": None, "judge": evasive,
                               "regula": rule, "uzasadnienie": ""}]}
