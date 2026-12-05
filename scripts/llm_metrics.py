"""Metryki LLM dla wyników QA na benchmarku (FactRecall, poprawna odmowa, ... — patrz --list).

Przykłady:
  # wiele sesji naraz: katalogi przebiegów; benchmark dobierany do sesji automatycznie (data/benchmark_*.json)
  python -m scripts.llm_metrics --runs results/qa_demo_pl3 results/qa_demo_bielik

  # jedna sesja, wybrane pliki wyników
  python -m scripts.llm_metrics --benchmark data/benchmark_pl_session_di.json \\
      --results results/qa_demo_pl3/003.json results/qa_demo_bielik/003.json

  # prawdziwe sesje, lokalny sędzia w Ollamie
  python -m scripts.llm_metrics --runs ... --judge ollama --judge-model gemma3:12b

  # zgodność sędziego z ręczną oceną (kolumna "human" w CSV)
  python -m scripts.llm_metrics --kappa results/qa_demo_pl3/llm_judgments_003__gemini_gemini-3.5-flash.csv

Wyniki: obok pliku wyników, llm_metrics_<sesja>__<sędzia>.json i llm_judgments_<sesja>__<sędzia>.csv;
w trybie --runs dodatkowo llm_metrics_ALL__<sędzia>.json z wynikiem łącznym wszystkich sesji przebiegu.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from thelpy_rag.evaluation.llm_metrics import calibration, get_metrics, load_items, make_judge, run, save
from thelpy_rag.evaluation.llm_metrics.base import METRICS
from thelpy_rag.evaluation.llm_metrics.judge import DEFAULT_RPM, JudgeError
from thelpy_rag.evaluation.llm_metrics.polish import LanguageToolError
from thelpy_rag.evaluation.llm_metrics.runner import (find_benchmarks, overall_row, pool, save_pooled,
                                                      session_results)


def out_dir_for(run_dir, a) -> Path:
    """Katalog zapisu: domyślnie katalog przebiegu; z --out-dir podkatalog o nazwie przebiegu,
    żeby wyniki różnych przebiegów (te same nazwy plików) się nie nadpisywały."""
    return Path(a.out_dir) / Path(run_dir).name if a.out_dir else Path(run_dir)


def evaluate(benchmark, res_path, metrics, judge, a) -> dict:
    """Jedna sesja z jednego przebiegu: metryki + zapis plików sesji."""
    items = load_items(benchmark, res_path, a.session, with_context=not a.no_context)
    print(f"\n{res_path}: {len(items)} pytań")
    result = run(items, metrics, judge)
    meta = {"benchmark": str(benchmark), "results": str(res_path), "judge": judge.name if judge else None,
            "setup": items[0].setup if items else {}}
    out = out_dir_for(Path(res_path).parent, a)
    out.mkdir(parents=True, exist_ok=True)
    jpath, cpath = save(result, out, items[0].session_id if items else "x", meta)
    print(f"zapisano: {jpath}\n          {cpath}")
    result["meta"] = meta
    return result


def print_table(table):
    cols = sorted({k for *_, row in table for k in row})
    print("\n" + " | ".join(["wyniki", "llm", *cols]))
    for name, llm, row in table:
        print(" | ".join([name, llm, *("-" if row.get(c) is None else f"{row[c]:.3f}" for c in cols)]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="katalog(i) przebiegów, np. results/qa_demo_pl3 (wszystkie sesje)")
    ap.add_argument("--benchmarks-dir", default="data", help="gdzie szukać benchmark_*.json (tryb --runs)")
    ap.add_argument("--sessions", help="tylko te sesje, po przecinku, np. 002,003 (tryb --runs)")
    ap.add_argument("--benchmark", help="data/benchmark_<nazwa>.json (tryb jednej sesji)")
    ap.add_argument("--results", nargs="+", help="plik(i) wyników QA, np. results/qa_demo_pl3/003.json")
    ap.add_argument("--session", help="plik sesji (domyślnie data/<nazwa>.json z nazwy benchmarku)")
    ap.add_argument("--metrics", help="lista po przecinku (domyślnie wszystkie)")
    ap.add_argument("--judge", choices=["gemini", "ollama"], default="gemini")
    ap.add_argument("--judge-model", help="np. gemini-3.5-flash, gemma3:12b")
    ap.add_argument("--rpm", type=float, help="maks. zapytań do sędziego na minutę; domyślnie dla gemini "
                    f"{DEFAULT_RPM['gemini'] or 'bez limitu'} (darmowy plan: 5), dla ollama bez limitu; 0 = bez limitu")
    ap.add_argument("--no-context", action="store_true", help="nie odtwarzaj kontekstu (bez *_dostepne)")
    ap.add_argument("--out-dir", help="katalog wyników (domyślnie katalog przebiegu); zapis do <out-dir>/<nazwa przebiegu>/")
    ap.add_argument("--list", action="store_true", help="wypisz dostępne metryki")
    ap.add_argument("--kappa", help="CSV z ocenami sędziego i kolumną human -> zgodność i kappa")
    a = ap.parse_args(argv)

    if a.list:
        get_metrics()
        for name, cls in sorted(METRICS.items()):
            doc = cls.__doc__ or sys.modules[cls.__module__].__doc__ or ""
            print(f"{name:15s} {doc.strip().splitlines()[0] if doc.strip() else ''}")
        return
    if a.kappa:
        print(json.dumps(calibration.agreement(a.kappa), ensure_ascii=False, indent=1))
        prec = calibration.precision(a.kappa)
        if prec:
            print("\nprecyzja wykrytych błędów (jezyk):")
            print(json.dumps(prec, ensure_ascii=False, indent=1))
        return
    if a.runs and (a.benchmark or a.results):
        ap.error("--runs albo --benchmark/--results, nie oba naraz")
    if not a.runs and not (a.benchmark and a.results):
        ap.error("potrzebne --runs albo --benchmark i --results")
    if a.runs and a.session:
        ap.error("--session działa tylko z --benchmark (w --runs sesja wynika z benchmarku)")

    # plan: lista (przebieg, [(benchmark, plik wyników), ...])
    if a.runs:
        benches = find_benchmarks(a.benchmarks_dir)
        if a.sessions:
            wanted = set(a.sessions.split(","))
            missing = wanted - set(benches)
            if missing:
                ap.error(f"brak benchmarku dla sesji {sorted(missing)}; są: {sorted(benches)}")
            benches = {s: p for s, p in benches.items() if s in wanted}
        plan = []
        for run_dir in a.runs:
            files = session_results(run_dir, benches)
            if not files:
                ap.error(f"{run_dir}: brak plików wyników dla sesji z benchmarkiem {sorted(benches)}")
            plan.append((run_dir, [(benches[f.stem], f) for f in files]))
    else:
        plan = [(None, [(a.benchmark, r) for r in a.results])]

    rpm = DEFAULT_RPM.get(a.judge) if a.rpm is None else (a.rpm or None)
    metrics = get_metrics(a.metrics.split(",") if a.metrics else None)
    judge = make_judge(a.judge, a.judge_model, rpm=rpm) if any(m.needs_judge for m in metrics) else None
    print(f"sędzia: {judge.name if judge else '-'} (limit: {f'{rpm:g}/min' if rpm else 'brak'}) | "
          f"metryki: {', '.join(m.name for m in metrics)}")
    if a.runs:
        for run_dir, pairs in plan:
            print(f"  {run_dir}: sesje {', '.join(Path(r).stem for _, r in pairs)}")

    table = []
    try:
        for run_dir, pairs in plan:
            results = [evaluate(b, r, metrics, judge, a) for b, r in pairs]
            for res in results:
                table.append((res["meta"]["results"], res["meta"]["setup"].get("llm", "?"),
                              overall_row(res["summary"])))
            if run_dir is not None:
                by_session = {Path(res["meta"]["results"]).stem: res["summary"] for res in results}
                summary = pool(results, metrics)
                meta = {"run": str(run_dir), "judge": judge.name if judge else None,
                        "sessions": {s: {"benchmark": res["meta"]["benchmark"], "results": res["meta"]["results"]}
                                     for s, res in zip(by_session, results)},
                        "setup": results[0]["meta"]["setup"], "pooling": "po pytaniach (każde pytanie waży tyle samo)"}
                path = save_pooled(out_dir_for(run_dir, a), meta, summary, by_session)
                print(f"zapisano wynik łączny: {path}")
                table.append((f"{run_dir} [ŁĄCZNIE, sesji: {len(results)}]", meta["setup"].get("llm", "?"),
                              overall_row(summary)))
    except LanguageToolError as e:
        print(f"\nPRZERWANO: {e}")
        sys.exit(1)
    except JudgeError as e:
        print(f"\nPRZERWANO: {str(e).splitlines()[0][:300]}")
        if re.search(r"per ?day", str(e), re.I):
            print("To dzienny limit API. Pula odnowi się za:",
                  (re.search(r"retry in (\S+?)\.?$", str(e), re.M) or [None, "?"])[1])
        print(f"Ocen zapisanych w cache w tym przebiegu: {judge.calls}. Ponowne uruchomienie tej samej "
              "komendy zacznie od miejsca przerwania.\n"
              "Inne opcje: --judge ollama (lokalnie) albo billing w AI Studio (wtedy JUDGE_GEMINI_RPM=0).")
        sys.exit(1)

    if judge:
        print(f"\nwywołania sędziego: {judge.calls}, z cache: {judge.cache_hits}")
    print_table(table)


if __name__ == "__main__":
    main()
