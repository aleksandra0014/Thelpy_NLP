"""Uruchamianie metryk na liście QAItem, zapis wyników i CSV do kalibracji sędziego.

Tryb wielu sesji: find_benchmarks() dobiera benchmark do każdego pliku wyników w katalogu przebiegu,
pool() liczy wynik łączny po wszystkich pytaniach wszystkich sesji (każde pytanie waży tyle samo).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .base import METRICS, Metric
from .data import QAItem

CSV_FIELDS = ["metric", "qid", "type", "item_id", "question", "answer", "reference", "dostepny",
              "regula", "judge", "uzasadnienie", "human"]


def get_metrics(names: list[str] | None = None, scope: str = "qa") -> list[Metric]:
    """Instancje metryk o podanych nazwach; bez nazw — wszystkie metryki danego zakresu (scope)."""
    from . import metrics  # noqa: F401  (rejestracja)
    names = names or [n for n, cls in METRICS.items() if cls.scope == scope]
    unknown = [n for n in names if n not in METRICS]
    if unknown:
        raise KeyError(f"nieznane metryki: {unknown}; dostępne: {sorted(METRICS)}")
    return [METRICS[n]() for n in names]


def run(items: list[QAItem], metrics: list[Metric], judge=None, log=print) -> dict:
    """-> {"per_question": {qid: {metric: wynik}}, "summary": {metric: agregat}, "judgments": [...]}"""
    per_q, summary, judgments = {}, {}, []
    for m in metrics:
        if m.needs_judge and judge is None:
            raise ValueError(f"metryka {m.name} wymaga sędziego")
        todo = [it for it in items if m.applies_to(it)]
        rows = []
        for n, it in enumerate(todo, 1):
            res = m.score_item(it, judge)
            judgments += res.pop("judgments", [])
            per_q.setdefault(it.qid, {"type": it.type})[m.name] = res
            rows.append({"qid": it.qid, "type": it.type, **res})
            log(f"  {m.name} {n}/{len(todo)} {it.qid}")
        summary[m.name] = m.aggregate(rows)
    return {"per_question": per_q, "summary": summary, "judgments": judgments}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def save(result: dict, out_dir: Path | str, session_id: str, meta: dict, prefix: str = "llm") -> tuple[Path, Path]:
    """<prefix>_metrics_<sesja>__<sędzia>.json + <prefix>_judgments_<sesja>__<sędzia>.csv"""
    out_dir = Path(out_dir)
    tag = f"{session_id}__{slug(meta.get('judge') or 'nojudge')}"
    jpath, cpath = out_dir / f"{prefix}_metrics_{tag}.json", out_dir / f"{prefix}_judgments_{tag}.csv"
    body = {"meta": meta, "summary": result["summary"], "per_question": result["per_question"]}
    jpath.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    with cpath.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in result["judgments"]:
            w.writerow({**row, "human": ""})
    return jpath, cpath


def overall_row(summary: dict) -> dict:
    """Płaski słownik metric.klucz -> wartość (do tabeli porównawczej)."""
    return {f"{m}.{k}": v for m, agg in summary.items() for k, v in agg["overall"].items()
            if not k.startswith("n_") and (v is None or isinstance(v, (int, float)))}


# --- tryb wielu sesji ------------------------------------------------------------------------------
def find_benchmarks(bench_dir: Path | str = "data") -> dict[str, Path]:
    """{session_id: plik benchmarku} z data/benchmark_*.json (pole source_session_id)."""
    out = {}
    for p in sorted(Path(bench_dir).glob("benchmark_*.json")):
        if p.name.startswith("benchmark_summary_"):   # benchmarki podsumowań (scripts.summary_metrics)
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        sid = raw.get("source_session_id") if isinstance(raw, dict) else None
        if sid in out:
            raise ValueError(f"dwa benchmarki dla sesji {sid}: {out[sid]} i {p}")
        if sid:
            out[sid] = p
    return out


def session_results(run_dir: Path | str, session_ids) -> list[Path]:
    """Pliki wyników QA w katalogu przebiegu: <session_id>.json dla sesji, które mają benchmark."""
    return [p for p in sorted(Path(run_dir).glob("*.json")) if p.stem in session_ids]


def question_rows(result: dict, metric_name: str) -> list[dict]:
    """Wiersze jak w run() (qid, type, wynik metryki) odtworzone z per_question."""
    return [{"qid": qid, "type": v["type"], **v[metric_name]}
            for qid, v in result["per_question"].items() if metric_name in v]


def pool(results: list[dict], metrics: list[Metric]) -> dict:
    """Wynik łączny kilku sesji: aggregate() na pytaniach ze wszystkich sesji razem."""
    return {m.name: m.aggregate([r for res in results for r in question_rows(res, m.name)]) for m in metrics}


def save_pooled(out_dir: Path | str, meta: dict, summary: dict, by_session: dict, prefix: str = "llm") -> Path:
    """<prefix>_metrics_ALL__<sędzia>.json: wynik łączny + wynik ogólny każdej sesji (do porównania)."""
    path = Path(out_dir) / f"{prefix}_metrics_ALL__{slug(meta.get('judge') or 'nojudge')}.json"
    body = {"meta": meta, "summary": summary,
            "by_session": {sid: {m: agg["overall"] for m, agg in sm.items()} for sid, sm in by_session.items()}}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
