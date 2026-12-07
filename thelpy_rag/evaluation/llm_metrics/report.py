"""Raport HTML jednej sesji do ręcznej walidacji: pytanie, fakty, odpowiedź, kontekst i wszystkie metryki.

Łączy dla każdego przebiegu (pliku wyników QA <run>/<sesja>.json):
  - benchmark (pytanie, typ, fakty z evidence),
  - wyniki QA (odpowiedź, trafienia, czasy, kontekst: zapisany albo odtworzony przez data.load_items),
  - wszystkie pliki llm_metrics_<sesja>__*.json z katalogu przebiegu, których meta.results wskazuje ten plik
    (każdy plik = jeden sędzia; ta sama metryka od dwóch sędziów pokazuje się dwa razy, z podpisem),
  - transkrypcję sesji (tekst tur do podglądu cytowań i evidence).

Wynik: jeden samodzielny plik HTML (dane wbudowane jako JSON, bez zależności zewnętrznych).
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median

from .data import _session_chunks, default_session_path, load_items

TEMPLATE = Path(__file__).with_name("report_template.html")


def _same_path(a: str | Path, b: str | Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def metric_files(results_path: Path, metrics_dir: Path | None = None, log=print) -> list[tuple[Path, dict]]:
    """Pliki llm_metrics_<sesja>__*.json dotyczące danego pliku wyników.

    Plik pasuje, gdy meta.results wskazuje ten plik wyników, albo (katalog przeniesiony / przemianowany,
    więc ścieżka w meta jest nieaktualna) gdy meta.setup jest identyczny z setup pliku wyników."""
    sid = results_path.stem
    setup = json.loads(results_path.read_text(encoding="utf-8")).get("setup", {})
    found = []
    for p in sorted((metrics_dir or results_path.parent).glob(f"llm_metrics_{sid}__*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        meta = body.get("meta", {})
        res = meta.get("results")
        if res and not _same_path(res, results_path):
            if meta.get("setup") != setup:
                log(f"  pomijam {p.name}: policzony dla {res} (inny setup: llm={meta.get('setup', {}).get('llm')})")
                continue
            log(f"  {p.name}: meta.results={res} (nieaktualna ścieżka), ale setup zgodny, więc biorę")
        log(f"  metryki z {p.name}: {', '.join(body.get('summary', {})) or '-'}")
        found.append((p, body))
    return found


# --- retrieval i czasy ---------------------------------------------------------------------------
TIMING_KEYS = ("total_s", "llm_s", "search_ms", "query_embed_ms", "prompt_tokens", "answer_tokens")
RETRIEVAL_KEYS = ("mrr", "evidence_recall", "fact_recall_ret", "hit")


def hit_turns(res: dict, session_path: Path | None, log=print) -> list[list[str]] | None:
    """Tury każdego chunka z rankingu: z hits[].turn_ids albo (starsze wyniki) z ponownego chunkingu sesji,
    z kontrolą, że liczba chunków zgadza się ze stats.chunks (inaczej chunk_index wskazywałby inne fragmenty)."""
    qs = res.get("questions", [])
    if all("turn_ids" in h for q in qs for h in q.get("hits", [])):
        return None   # wszystko zapisane w hits, mapa niepotrzebna
    try:
        chunks = _session_chunks(str(session_path), res["setup"]["strategy"])
    except Exception as e:
        log(f"  uwaga: nie odtworzę chunków do metryk retrievalu ({str(e).splitlines()[0][:200]})")
        return []
    expected = res.get("stats", {}).get("chunks")
    if expected is not None and len(chunks) != expected:
        log(f"  uwaga: chunking dał {len(chunks)} chunków, a wyniki mają {expected}; bez metryk retrievalu")
        return []
    return [list(c["turn_ids"]) for c in chunks]


def retrieval(hits: list[dict], facts: list[dict], chunk_map: list[list[str]] | None) -> dict | None:
    """MRR@k, evidence recall@k (tury), fact recall@k (fakty z ≥ 1 turą evidence w chunkach), hit@k;
    jak w retrieval_eval.score_question. Kolejność hits = ranking. None dla pytań bez evidence."""
    gold = {t for f in facts for t in f["evidence"]}
    if not gold:
        return None
    ranked = []
    for rank, h in enumerate(hits, 1):
        turns = h.get("turn_ids")
        if turns is None:
            if not chunk_map or h["chunk_index"] >= len(chunk_map):
                return None
            turns = chunk_map[h["chunk_index"]]
        ranked.append({"rank": rank, "chunk_index": h.get("chunk_index"), "first": turns[0] if turns else None,
                       "last": turns[-1] if turns else None, "n_turns": len(turns), "ranks": h.get("ranks", {}),
                       "score": h.get("score"), "evidence": sorted(gold & set(turns))})
    covered = {t for r in ranked for t in r["evidence"]}
    facts_ev = [f for f in facts if f["evidence"]]
    first = next((r["rank"] for r in ranked if r["evidence"]), None)
    return {"k": len(ranked), "mrr": 1 / first if first else 0.0, "first_rank": first,
            "evidence_recall": len(covered) / len(gold), "hit": float(bool(covered)),
            "fact_recall_ret": sum(1 for f in facts_ev if set(f["evidence"]) & covered) / len(facts_ev),
            "missing_turns": sorted(gold - covered),
            "missing_facts": [f["id"] for f in facts_ev if not set(f["evidence"]) & covered], "hits": ranked}


def describe(vals: list[tuple[str, float]]) -> dict | None:
    """[(qid, wartość)] -> średnia, mediana, min, max (z qid), suma."""
    vals = [(q, v) for q, v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    xs = [v for _, v in vals]
    lo, hi = min(vals, key=lambda x: x[1]), max(vals, key=lambda x: x[1])
    return {"n": len(xs), "mean": mean(xs), "median": median(xs), "min": lo[1], "min_qid": lo[0],
            "max": hi[1], "max_qid": hi[0], "sum": sum(xs)}


def run_stats(questions: list[dict]) -> dict:
    timing = {k: describe([(q["qid"], q["timing"].get(k)) for q in questions]) for k in TIMING_KEYS}
    rq = [q for q in questions if q["retrieval"]]
    by_type = {}
    for q in rq:
        by_type.setdefault(q["type"], []).append(q)

    def agg(qs):
        return {**{k: mean(q["retrieval"][k] for q in qs) for k in RETRIEVAL_KEYS}, "n": len(qs)}
    return {"timing": {k: v for k, v in timing.items() if v},
            "retrieval": {"overall": agg(rq), "by_type": {t: agg(qs) for t, qs in sorted(by_type.items())}} if rq else None}


def build_run(benchmark: Path, results_path: Path, session_path: Path | None = None,
              metrics_dir: Path | None = None, log=print) -> dict:
    bench = json.loads(benchmark.read_text(encoding="utf-8"))
    res = json.loads(results_path.read_text(encoding="utf-8"))
    try:
        items = load_items(benchmark, results_path, session_path, with_context=True)
    except Exception as e:  # np. zmieniony chunking: raport i tak ma sens, tylko bez kontekstu
        log(f"  uwaga: kontekst nieodtworzony ({str(e).splitlines()[0][:200]}); raport bez kontekstu")
        items = load_items(benchmark, results_path, session_path, with_context=False)
    by_qid = {it.qid: it for it in items}
    raw = {q["id"]: q for q in res.get("questions", [])}
    chunk_map = hit_turns(res, session_path or default_session_path(benchmark), log)

    files = metric_files(results_path, metrics_dir, log)
    if not files:
        log(f"  uwaga: brak plików llm_metrics_{results_path.stem}__*.json dla {results_path}")
    sources = [{"file": p.name, "judge": b.get("meta", {}).get("judge"), "metrics": list(b.get("summary", {}))}
                for p, b in files]

    questions = []
    for q in bench["questions"]:
        it = by_qid.get(q["id"])
        if it is None:
            continue
        metrics = []
        for p, b in files:
            judge = b.get("meta", {}).get("judge")
            for name, val in b.get("per_question", {}).get(q["id"], {}).items():
                # metryki regułowe trafiają do każdego pliku przebiegu: identyczny wynik pokazujemy raz
                if name != "type" and not any(m["metric"] == name and m["result"] == val for m in metrics):
                    metrics.append({"metric": name, "judge": judge, "file": p.name, "result": val})
        r = raw.get(q["id"], {})
        facts = [{"id": f.id, "text": f.text, "evidence": list(f.evidence)} for f in it.facts]
        questions.append({
            "qid": it.qid, "type": it.type, "question": it.question, "answer": it.answer, "facts": facts,
            "retrieval": retrieval(r.get("hits", []), facts, chunk_map),
            "context_turns": sorted(it.context_turns) if it.context_turns is not None else None,
            "context_text": it.context_text,
            "hits": r.get("hits", []), "timing": it.timing, "metrics": metrics,
        })

    summary = []
    for p, b in files:
        for m, agg in b.get("summary", {}).items():
            if not any(s["metric"] == m and s["agg"] == agg for s in summary):
                summary.append({"metric": m, "judge": b.get("meta", {}).get("judge"), "file": p.name, "agg": agg})
    return {"name": results_path.parent.name, "results": str(results_path), "setup": res.get("setup", {}),
            "stats": res.get("stats", {}), "sources": sources, "summary": summary, "questions": questions,
            "run_stats": run_stats(questions)}


def session_turns(session_path: Path) -> dict:
    if not session_path or not Path(session_path).exists():
        return {}
    s = json.loads(Path(session_path).read_text(encoding="utf-8"))
    return {t["turn_id"]: {"role": t.get("speaker_role") or t.get("speaker_id", "?"), "text": t.get("text", ""),
                           "start": t.get("start")} for t in s.get("turns", [])}


def build_report(benchmark: Path, results_paths: list[Path], session_path: Path | None = None,
                 metrics_dir: Path | None = None, log=print) -> dict:
    bench = json.loads(Path(benchmark).read_text(encoding="utf-8"))
    session_path = Path(session_path) if session_path else default_session_path(benchmark)
    runs = []
    for rp in results_paths:
        log(f"{rp}")
        runs.append(build_run(Path(benchmark), Path(rp), session_path, metrics_dir, log))
    return {
        "session_id": bench.get("source_session_id"), "benchmark": str(benchmark),
        "benchmark_notes": bench.get("notes"), "question_types": bench.get("question_types", {}),
        "session_at": bench.get("session_at"), "turns": session_turns(session_path), "runs": runs,
    }


def render(report: dict) -> str:
    blob = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8")
    return (html.replace("__TITLE__", f"Sesja {report.get('session_id') or '?'}: walidacja metryk")
                .replace("/*__DATA__*/null", blob))


def write_report(out: Path | str, benchmark, results_paths, session_path=None, metrics_dir=None, log=print) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(build_report(benchmark, results_paths, session_path, metrics_dir, log)), encoding="utf-8")
    return out
