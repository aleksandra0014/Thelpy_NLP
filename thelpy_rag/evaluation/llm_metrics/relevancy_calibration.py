"""Kalibracja skali answer relevancy: gdzie dla bge-m3 i tych pytań leży „dno” i „sufit” cosinusa.

Cosinus bge-m3 nie ma naturalnej skali (anizotropia: nawet niezwiązane polskie zdania mają cos > 0),
więc skalę wyznaczamy empirycznie na pytaniach z benchmarków, tym samym modelem co metryka:

  inna_sesja     pytanie vs pytanie z innej sesji              — zupełnie inny temat (dno bezwzględne)
  ta_sama_sesja  pytanie vs inne pytanie z tej samej sesji     — „odpowiedź na pytanie obok” (DNO skali)
  parafrazy      pytanie vs jego parafrazy od sędziego         — wynik idealny (SUFIT skali)

    AR_norm = (cos − mediana ta_sama_sesja) / (mediana parafrazy − mediana ta_sama_sesja)

0 = odpowiada jak na inne pytanie z tej sesji, 1 = jak parafraza pytania. Bez przycinania: < 0 i > 1 są możliwe.

Do tego test „pytania obok” dla gotowych ocen answer relevancy: pytania wygenerowane z odpowiedzi
porównujemy z KAŻDYM pytaniem tej sesji; odpowiedź trafia, gdy jej własne pytanie jest najbliższe (ranga 1).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import median

import numpy as np

from .runner import find_benchmarks

CALIBRATION_PATH = Path(os.environ.get("RELEVANCY_CALIBRATION", "data/relevancy_calibration.json"))
FLOOR_GROUP, CEILING_GROUP = "ta_sama_sesja", "parafrazy"
N_PARAPHRASES = 3

SYSTEM = "Jesteś starannym redaktorem języka polskiego."
PROMPT = """Napisz {n} różne parafrazy poniższego pytania po polsku. Każda parafraza ma pytać dokładnie o to samo (ta sama treść i zakres), ale innymi słowami lub inną konstrukcją zdania. Nie dodawaj ani nie usuwaj szczegółów.

Pytanie: {question}"""
SCHEMA = {"type": "object",
          "properties": {"parafrazy": {"type": "array", "items": {"type": "string"},
                                       "minItems": N_PARAPHRASES, "maxItems": N_PARAPHRASES}},
          "required": ["parafrazy"]}


# --- dane ----------------------------------------------------------------------------------------
def load_questions(bench_dir: Path | str = "data") -> list[dict]:
    """[{session, qid, type, question}] ze wszystkich data/benchmark_*.json."""
    out = []
    for sid, path in find_benchmarks(bench_dir).items():
        for q in json.loads(Path(path).read_text(encoding="utf-8"))["questions"]:
            out.append({"session": sid, "qid": q["id"], "type": q.get("type"), "question": q["question"]})
    return out


def _unit(vecs) -> np.ndarray:
    v = np.asarray(vecs, np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {"n": len(values), "mean": round(float(np.mean(values)), 4), "p5": round(q[0], 4),
            "p25": round(q[1], 4), "median": round(q[2], 4), "p75": round(q[3], 4), "p95": round(q[4], 4),
            "min": round(min(values), 4), "max": round(max(values), 4)}


# --- grupy odniesienia ---------------------------------------------------------------------------
def floor_pairs(questions: list[dict], vecs) -> dict[str, list[float]]:
    """Cosinusy par różnych pytań: z innej sesji i z tej samej sesji (każda para raz)."""
    U = _unit(vecs)
    S = U @ U.T
    out = {"inna_sesja": [], FLOOR_GROUP: []}
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            same = questions[i]["session"] == questions[j]["session"]
            out[FLOOR_GROUP if same else "inna_sesja"].append(float(S[i, j]))
    return out


def ceiling(questions: list[dict], vecs, judge, embedder, log=print) -> tuple[list[float], list[dict]]:
    """Cosinusy pytanie–parafraza (parafrazy od sędziego, cache'owane jak każda ocena)."""
    U = _unit(vecs)
    values, details = [], []
    for n, (q, u) in enumerate(zip(questions, U), 1):
        out = judge.ask(PROMPT.format(n=N_PARAPHRASES, question=q["question"]), SCHEMA, SYSTEM)
        para = [p.strip() for p in out["parafrazy"] if p and p.strip()][:N_PARAPHRASES]
        if not para:
            continue
        cos = (_unit(embedder.embed_documents(para)) @ u).tolist()
        values += cos
        details.append({"session": q["session"], "qid": q["qid"], "question": q["question"],
                        "parafrazy": [{"tekst": p, "cos": round(c, 4)} for p, c in zip(para, cos)]})
        if n % 10 == 0:
            log(f"  parafrazy: {n}/{len(questions)}")
    return values, details


def calibrate(questions: list[dict], judge, embedder, log=print) -> dict:
    vecs = embedder.embed_documents([q["question"] for q in questions])
    groups = floor_pairs(questions, vecs)
    groups[CEILING_GROUP], details = ceiling(questions, vecs, judge, embedder, log)
    floor, ceil = median(groups[FLOOR_GROUP]), median(groups[CEILING_GROUP])
    if ceil <= floor:
        raise ValueError(f"sufit ({ceil:.3f}) nie jest wyżej niż dno ({floor:.3f}) — skala nie ma sensu")
    return {"embed_model": getattr(embedder, "model", "?"), "judge": getattr(judge, "name", "?"),
            "sessions": sorted({q["session"] for q in questions}), "n_questions": len(questions),
            "floor": round(floor, 4), "ceiling": round(ceil, 4),
            "definition": f"AR_norm = (cos - median({FLOOR_GROUP})) / (median({CEILING_GROUP}) - median({FLOOR_GROUP}))",
            "stats": {g: stats(v) for g, v in groups.items()},
            "values": {g: [round(x, 4) for x in v] for g, v in groups.items()},
            "paraphrases": details}


# --- użycie w metryce ----------------------------------------------------------------------------
def normalize(cos: float | None, cal: dict | None) -> float | None:
    if cos is None or not cal:
        return None
    return (cos - cal["floor"]) / (cal["ceiling"] - cal["floor"])


def load_calibration(path: Path | str = CALIBRATION_PATH, embed_model: str | None = None) -> dict | None:
    """Kalibracja z pliku; None, gdy brak pliku albo policzono ją innym modelem embeddingów."""
    path = Path(path)
    if not path.exists():
        return None
    cal = json.loads(path.read_text(encoding="utf-8"))
    if embed_model and cal.get("embed_model", "").split(":")[0] != embed_model.split(":")[0]:
        return None
    return cal


# --- ocena gotowych wyników: rozkład odpowiedzi i test „pytania obok” ----------------------------
def answer_scores(run_dir: Path | str) -> list[dict]:
    """Wpisy answer_relevancy z llm_metrics_<sesja>__<sędzia>.json w katalogu przebiegu."""
    out = []
    for p in sorted(Path(run_dir).glob("llm_metrics_*__*.json")):
        if p.name.startswith("llm_metrics_ALL__"):
            continue
        body = json.loads(p.read_text(encoding="utf-8"))
        sid = p.name[len("llm_metrics_"):].split("__")[0]
        judge = body.get("meta", {}).get("judge")
        for qid, v in body.get("per_question", {}).items():
            ar = v.get("answer_relevancy")
            if ar and ar.get("pytania_gen"):
                out.append({"session": sid, "qid": qid, "judge": judge, "cos_mean": ar["cos_mean"],
                            "wymijajaca": ar["wymijajaca"], "pytania_gen": [g["pytanie"] for g in ar["pytania_gen"]]})
    return out


def neighbor_ranks(entries: list[dict], questions: list[dict], embedder) -> list[dict]:
    """Dla każdej odpowiedzi: ranga własnego pytania wśród pytań tej sesji wg średniego cos pytań
    wygenerowanych z odpowiedzi (1 = własne pytanie najbliższe) i najbliższe cudze pytanie."""
    by_session: dict[str, list[dict]] = {}
    for q in questions:
        by_session.setdefault(q["session"], []).append(q)
    qvecs = {s: _unit(embedder.embed_documents([q["question"] for q in qs])) for s, qs in by_session.items()}
    out = []
    for e in entries:
        qs = by_session.get(e["session"])
        ids = [q["qid"] for q in qs] if qs else []
        if e["qid"] not in ids:
            continue
        sims = (_unit(embedder.embed_documents(e["pytania_gen"])) @ qvecs[e["session"]].T).mean(axis=0)
        own = ids.index(e["qid"])
        rank = 1 + int((sims > sims[own]).sum())
        best_other = max((i for i in range(len(ids)) if i != own), key=lambda i: sims[i])
        out.append({**{k: e[k] for k in ("session", "qid", "judge", "cos_mean", "wymijajaca")},
                    "cos_wlasne": round(float(sims[own]), 4), "ranga": rank,
                    "najblizsze_cudze": ids[best_other], "cos_cudze": round(float(sims[best_other]), 4)})
    return out
