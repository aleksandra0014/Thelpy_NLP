"""Ocena podsumowań sesji: poprawność polszczyzny (jezyk) i ważone pokrycie faktów (pokrycie).

Benchmark faktów: data/benchmark_summary_<nazwa>.json dla sesji data/<nazwa>.json. Podsumowania (brief, full)
z <run>/<session_id>.json; brakujące są generowane (map-reduce) i dopisywane do tego pliku.

Przykłady:
  # sesje -> podsumowania (generowane, jeśli ich nie ma) -> metryki; lokalny sędzia
  python -m scripts.summary_metrics data/pl_session_di.json data/pl_session_yt.json \\
      --run results/summaries/qwen3.5-9b --model qwen3.5:9b --judge ollama --judge-model gemma3:12b

  # plus ocena wersji po korekcie językowej: bez LLM (LanguageTool) i korektorem LLM
  python -m scripts.summary_metrics data/pl_session_di.json --run results/qa_demo_pl3 \\
      --corrections lt,llm --corrector-model qwen3.5:9b

  # przebieg llm_grid (podsumowania dogenerowane modelem wariantu z setup.llm)
  python -m scripts.summary_metrics data/pl_session_*.json --run results/llm_grid/runs/qwen3.5-9b__pv1__t0.2

Wyniki w katalogu przebiegu: summary_metrics_<sesja>__<sędzia>.json, summary_judgments_<sesja>__<sędzia>.csv,
summary_metrics_ALL__<sędzia>.json; korekty w cache summary_corrections_<lt|llm_model>.json.
Wiersz wyniku = <wariant>/<korekta>, np. full/brak, full/lt, brief/llm.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from thelpy_rag import config
from thelpy_rag.evaluation.llm_metrics import get_metrics, make_judge, run
from thelpy_rag.evaluation.llm_metrics.correction import correct_cached, mode_key
from thelpy_rag.evaluation.llm_metrics.data import (SUMMARY_VARIANTS, load_summary_items, session_id_of,
                                                    summary_benchmark_for)
from thelpy_rag.evaluation.llm_metrics.judge import DEFAULT_RPM, JudgeError
from thelpy_rag.evaluation.llm_metrics.polish import LanguageToolError
from thelpy_rag.evaluation.llm_metrics.runner import pool, save, save_pooled, slug
from thelpy_rag.evaluation.summary_eval import DEFAULT_STRATEGY, ensure_summaries, warmup

PREFIX = "summary"


def print_table(table):
    cols = sorted({k for *_, row in table for k in row})
    print("\n" + " | ".join(["sesja", "podsumowanie", *cols]))
    for sid, name, row in table:
        print(" | ".join([sid, name, *("-" if row.get(c) is None else f"{row[c]:.3f}" for c in cols)]))


def by_type_rows(summary: dict) -> dict[str, dict]:
    """{wariant/korekta: płaski wiersz metryk} z by_type agregatów."""
    rows = {}
    for m, agg in summary.items():
        for t, vals in agg.get("by_type", {}).items():
            rows.setdefault(t, {}).update({f"{m}.{k}": v for k, v in vals.items() if not k.startswith("n_")
                                           and (v is None or isinstance(v, (int, float)))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="pliki sesji, np. data/pl_session_di.json")
    ap.add_argument("--run", help="katalog przebiegu z <session_id>.json (domyślnie results/summaries/<model>)")
    ap.add_argument("--model", help="model do generowania brakujących podsumowań "
                    "(domyślnie setup.summary_llm / setup.llm z pliku przebiegu, potem SUMMARY_LLM_MODEL)")
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY, help="chunking przy generowaniu")
    ap.add_argument("--regenerate", action="store_true", help="generuj podsumowania od nowa")
    ap.add_argument("--benchmark", help="plik benchmarku (tylko przy jednej sesji; domyślnie z nazwy sesji)")
    ap.add_argument("--variants", default=",".join(SUMMARY_VARIANTS), help="brief,full")
    ap.add_argument("--metrics", default="jezyk,pokrycie,czas,dlugosc", help="lista po przecinku")
    ap.add_argument("--corrections", default="", help="dodatkowo oceń wersje po korekcie: lt (bez LLM), llm")
    ap.add_argument("--corrector-model", help="model Ollamy korektora (wymagany z --corrections llm)")
    ap.add_argument("--recorrect", action="store_true", help="koryguj od nowa (pomiń cache korekt)")
    ap.add_argument("--judge", choices=["gemini", "ollama"], default="gemini")
    ap.add_argument("--judge-model", help="np. gemini-3.5-flash, gemma3:12b")
    ap.add_argument("--rpm", type=float, help="maks. zapytań do sędziego na minutę; 0 = bez limitu")
    a = ap.parse_args(argv)

    variants = [v for v in a.variants.split(",") if v]
    corrections = [c for c in a.corrections.split(",") if c]
    if set(variants) - set(SUMMARY_VARIANTS):
        ap.error(f"warianty: {SUMMARY_VARIANTS}")
    if set(corrections) - {"lt", "llm"}:
        ap.error("--corrections: lt, llm")
    if "llm" in corrections and not a.corrector_model:
        ap.error("--corrections llm wymaga --corrector-model")
    if a.benchmark and len(a.sessions) > 1:
        ap.error("--benchmark tylko przy jednej sesji")
    run_dir = Path(a.run or Path("results/summaries") / slug(a.model or config.SUMMARY_LLM_MODEL))

    # plan przed pierwszym wywołaniem LLM: sesja -> benchmark
    plan = []
    for s in a.sessions:
        bench = Path(a.benchmark) if a.benchmark else summary_benchmark_for(s)
        if not Path(s).exists():
            ap.error(f"brak pliku sesji {s}")
        if not bench.exists():
            ap.error(f"brak benchmarku podsumowania {bench} dla sesji {s}")
        plan.append((Path(s), bench, session_id_of(s)))

    rpm = DEFAULT_RPM.get(a.judge) if a.rpm is None else (a.rpm or None)
    metrics = get_metrics(a.metrics.split(","))
    judge = make_judge(a.judge, a.judge_model, rpm=rpm) if any(m.needs_judge for m in metrics) else None
    print(f"przebieg: {run_dir} | sędzia: {judge.name if judge else '-'} | metryki: "
          f"{', '.join(m.name for m in metrics)} | korekty: {', '.join(corrections) or '-'}")
    for s, bench, sid in plan:
        print(f"  sesja {sid}: {s} | benchmark {bench}")

    results, table = [], []
    try:
        for s, bench, sid in plan:
            res_path, generated = ensure_summaries(s, run_dir, a.model, a.strategy, variants, a.regenerate)
            print(f"\n{res_path}: podsumowania {'wygenerowane' if generated else 'z pliku'}")
            summaries = json.loads(res_path.read_text(encoding="utf-8"))["summaries"]
            texts = {v: summaries[v]["text"] for v in variants}
            for v in variants:
                if summaries[v].get("truncated"):
                    print(f"UWAGA: {v} ucięte na limicie tokenów (tekst urywa się w pół zdania); --regenerate po "
                          "podniesieniu limitu w summarize.LENGTHS")
            corrected = {}
            for mode in corrections:
                key = mode_key(mode, a.corrector_model)
                cache = run_dir / f"{PREFIX}_corrections_{key}.json"
                warm = (lambda: warmup(a.corrector_model)) if mode == "llm" else None
                done = correct_cached({f"{sid}/{v}": t for v, t in texts.items()}, mode, cache,
                                      model=a.corrector_model, force=a.recorrect, before_first=warm)
                corrected[mode] = {k.split("/", 1)[1]: r for k, r in done.items()}
            items = load_summary_items(bench, res_path, sid, variants, corrected)
            result = run(items, metrics, judge)
            for it in items:   # informacje o korekcie obok wyników metryk
                if it.correction is not None:
                    result["per_question"][it.qid]["korekta"] = {
                        k: it.correction.get(k) for k in ("ok", "changed", "n_zmian", "warning", "seconds")}
                    result["per_question"][it.qid]["tekst"] = it.answer
            meta = {"session": str(s), "benchmark": str(bench), "results": str(res_path),
                    "judge": judge.name if judge else None, "corrections": corrections,
                    "corrector_model": a.corrector_model if "llm" in corrections else None,
                    "setup": items[0].setup if items else {}}
            jpath, cpath = save(result, run_dir, sid, meta, prefix=PREFIX)
            print(f"zapisano: {jpath}\n          {cpath}")
            result["meta"] = meta
            results.append((sid, result))
            table += [(sid, t, row) for t, row in by_type_rows(result["summary"]).items()]
        if len(results) > 1:
            summary = pool([r for _, r in results], metrics)
            meta = {"run": str(run_dir), "judge": judge.name if judge else None,
                    "sessions": {sid: r["meta"]["results"] for sid, r in results},
                    "pooling": "po podsumowaniach (każde podsumowanie waży tyle samo)"}
            path = save_pooled(run_dir, meta, summary, {sid: r["summary"] for sid, r in results}, prefix=PREFIX)
            print(f"zapisano wynik łączny: {path}")
            table += [("ŁĄCZNIE", t, row) for t, row in by_type_rows(summary).items()]
    except LanguageToolError as e:
        print(f"\nPRZERWANO: {e}")
        sys.exit(1)
    except JudgeError as e:
        print(f"\nPRZERWANO: {str(e).splitlines()[0][:300]}")
        if re.search(r"per ?day", str(e), re.I):
            print("To dzienny limit API; ponowne uruchomienie zacznie od miejsca przerwania (cache sędziego).")
        sys.exit(1)

    if judge:
        print(f"\nwywołania sędziego: {judge.calls}, z cache: {judge.cache_hits}")
    print_table(table)


if __name__ == "__main__":
    main()
