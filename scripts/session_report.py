"""Raport HTML jednej sesji do ręcznej walidacji metryk: pytanie, fakty, odpowiedź (z podświetlonymi błędami
językowymi i klikalnymi cytowaniami tur), kontekst i wyniki wszystkich metryk ze wszystkich sędziów.

Przykłady:
  # sesja 003 z dwóch przebiegów w jednym raporcie (przełącznik + porównanie odpowiedzi obok siebie)
  python -m scripts.session_report --runs results/qa_demo_pl3 results/qa_demo_bielik --sessions 003

  # wszystkie sesje z benchmarkiem: jeden plik na sesję
  python -m scripts.session_report --runs results/qa_demo_pl3 results/qa_demo_bielik

  # konkretne pliki wyników
  python -m scripts.session_report --benchmark data/benchmark_pl_session_di.json \\
      --results results/qa_demo_pl3/003.json -o results/reports/003.html

Metryki czytane są z llm_metrics_<sesja>__*.json obok pliku wyników (albo z --metrics-dir), więc najpierw
uruchom scripts.llm_metrics. Oceny ręczne z raportu (przycisk „Eksport ocen”) zapisują się w przeglądarce.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from thelpy_rag.evaluation.llm_metrics.report import write_report
from thelpy_rag.evaluation.llm_metrics.runner import find_benchmarks, session_results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="katalog(i) przebiegów, np. results/qa_demo_pl3")
    ap.add_argument("--sessions", help="tylko te sesje, po przecinku (tryb --runs)")
    ap.add_argument("--benchmarks-dir", default="data")
    ap.add_argument("--benchmark", help="plik benchmarku (tryb --results)")
    ap.add_argument("--results", nargs="+", help="plik(i) wyników QA tej samej sesji")
    ap.add_argument("--session", help="plik transkrypcji (domyślnie z nazwy benchmarku)")
    ap.add_argument("--metrics-dir", help="gdzie szukać llm_metrics_*.json (domyślnie obok pliku wyników)")
    ap.add_argument("-o", "--out", help="plik HTML (tryb --results) albo katalog (tryb --runs)")
    a = ap.parse_args(argv)

    if bool(a.runs) == bool(a.results):
        ap.error("potrzebne --runs albo --benchmark i --results")
    md = Path(a.metrics_dir) if a.metrics_dir else None

    if a.results:
        if not a.benchmark:
            ap.error("--results wymaga --benchmark")
        sid = Path(a.results[0]).stem
        out = Path(a.out or Path(a.results[0]).parent / f"report_{sid}.html")
        print(f"zapisano: {write_report(out, Path(a.benchmark), [Path(r) for r in a.results], a.session, md)}")
        return

    benches = find_benchmarks(a.benchmarks_dir)
    if a.sessions:
        wanted = set(a.sessions.split(","))
        if wanted - set(benches):
            ap.error(f"brak benchmarku dla sesji {sorted(wanted - set(benches))}; są: {sorted(benches)}")
        benches = {s: p for s, p in benches.items() if s in wanted}
    out_dir = Path(a.out or "results/reports")
    for sid, bench in sorted(benches.items()):
        files = [f for r in a.runs for f in session_results(r, {sid})]
        if not files:
            continue
        out = write_report(out_dir / f"report_{sid}.html", bench, files, a.session, md)
        print(f"zapisano: {out}")


if __name__ == "__main__":
    main()
