"""Ocena podsumowań sesji: przygotowanie podsumowań (z pliku albo generowanie) i korekty, potem metryki.

Pliki:
  sesja        data/<nazwa>.json
  benchmark    data/benchmark_summary_<nazwa>.json  (fakty z importance 1–3 i in_brief)
  podsumowania <run>/<session_id>.json -> summaries.<brief|full>.text  (format qa_demo.run_session)

ensure_summaries() generuje brakujące podsumowania (map-reduce, length="all") i dopisuje je do pliku przebiegu;
istniejący plik z odpowiedziami QA (np. przebieg llm_grid) dostaje tylko klucz "summaries".
CLI: python -m scripts.summary_metrics --help
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .. import config
from .llm_metrics.data import SUMMARY_VARIANTS, session_id_of

DEFAULT_STRATEGY = "turnbud512"     # jak qa_demo.SETUP["strategy"]
LANGUAGE = "pl"


def has_summaries(res: dict, variants=SUMMARY_VARIANTS) -> bool:
    s = res.get("summaries") or {}
    return all((s.get(v) or {}).get("text") for v in variants)


def generate_summaries(session_path: str | Path, model: str, strategy: str = DEFAULT_STRATEGY,
                       variants=SUMMARY_VARIANTS, log=print, summarize_fn=None) -> dict:
    """{wariant: {text, seconds, method, levels, llm_calls, prompt_tokens, answer_tokens}} — jeden map-reduce
    i osobny finał dla każdego wariantu. Chunki liczone lokalnie (bez embeddingów i Qdranta)."""
    from .llm_metrics.data import _session_chunks
    if summarize_fn is None:
        from ..generation.summarize import summarize as summarize_fn
    payloads = sorted(_session_chunks(str(session_path), strategy), key=lambda p: p["chunk_index"])
    lengths = ["all"] if set(variants) == set(SUMMARY_VARIANTS) else list(variants)
    out = {}
    for length in lengths:
        t0 = time.perf_counter()
        r = summarize_fn(payloads, model=model, length=length, language=LANGUAGE, log=log)
        run_s = round(time.perf_counter() - t0, 2)
        meta = {k: r.get(k) for k in ("prompt_version", "method", "levels", "llm_calls", "prompt_tokens",
                                      "answer_tokens")}
        t = r.get("timing") or {}
        for v, text in r["summaries"].items():
            if v not in variants:
                continue
            # seconds = czas samego tego wariantu (wspólny map-reduce + jego finał); run_s = cały przebieg
            truncated = bool((t.get("final_truncated") or {}).get(v))
            if truncated:
                log(f"UWAGA: podsumowanie {v} ucięte na limicie tokenów — model przekroczył zadaną długość")
            out[v] = {"text": text, "seconds": (t.get("variant_s") or {}).get(v, run_s), "run_s": run_s,
                      "map_reduce_s": t.get("map_reduce_s"), "final_s": (t.get("final_s") or {}).get(v),
                      "words": len(text.split()), "truncated": truncated,
                      # skracanie (summarize.SHORTEN_*): ile słów miał pierwszy finał i ile wywołań skracających
                      "draft_words": (t.get("draft_words") or {}).get(v),
                      "shorten_passes": (t.get("shorten_passes") or {}).get(v, 0), "warnings": r.get("warnings", []), **meta}
    return out


def warmup(model: str, log=print) -> None:
    """Ładuje model do Ollamy, żeby czas ładowania nie wszedł do pomiaru pierwszego wywołania."""
    from ..generation.llm import chat
    t0 = time.perf_counter()
    chat([{"role": "user", "content": "Odpowiedz jednym słowem: ok"}], model=model, num_predict=5)
    log(f"rozgrzewka {model}: {time.perf_counter() - t0:.1f} s")


def ensure_summaries(session_path: str | Path, run_dir: str | Path, model: str | None = None,
                     strategy: str = DEFAULT_STRATEGY, variants=SUMMARY_VARIANTS, force: bool = False,
                     log=print, summarize_fn=None, warm: bool = True) -> tuple[Path, bool]:
    """(plik przebiegu, czy wygenerowano). Model: podany, albo setup.summary_llm / setup.llm z pliku,
    albo config.SUMMARY_LLM_MODEL."""
    sid = session_id_of(session_path)
    path = Path(run_dir) / f"{sid}.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if res is not None and not force and has_summaries(res, variants):
        return path, False
    setup = (res or {}).get("setup", {})
    model = model or setup.get("summary_llm") or setup.get("llm") or config.SUMMARY_LLM_MODEL
    log(f"generowanie podsumowań {', '.join(variants)}: sesja {sid}, model {model} -> {path}")
    if warm and summarize_fn is None:
        warmup(model, log)
    summaries = generate_summaries(session_path, model, strategy, variants, log, summarize_fn)
    if res is None:
        res = {"setup": {"strategy": strategy, "llm": model, "num_ctx": config.LLM_NUM_CTX, "language": LANGUAGE},
               "stats": {"session_id": sid}, "questions": [], "summaries": {}}
    if res.get("setup", {}).get("llm") not in (None, model):
        res.setdefault("summaries_setup", {})["llm"] = model   # podsumowania innym modelem niż odpowiedzi
    res.setdefault("summaries", {}).update(summaries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return path, True
