"""Kalibracja skali answer relevancy (dno i sufit cosinusa bge-m3) + wykres rozkładów.

Przykłady:
  # kalibracja: pary pytań z benchmarków (dno) i parafrazy od sędziego (sufit) -> data/relevancy_calibration.json
  python -m scripts.relevancy_calibration --judge ollama --judge-model qwen3.5:4b

  # do tego rozkład gotowych ocen answer relevancy z przebiegów i test „pytania obok”
  python -m scripts.relevancy_calibration --runs results/qa_demo_pl3 results/qa_demo_bielik --judge ollama

Metryka answer_relevancy sama wczyta plik kalibracji i doda klucz answer_relevancy_norm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from thelpy_rag.evaluation.llm_metrics import make_judge
from thelpy_rag.evaluation.llm_metrics import relevancy_calibration as RC
from thelpy_rag.evaluation.llm_metrics.judge import DEFAULT_RPM
from thelpy_rag.evaluation.llm_metrics.metrics.answer_relevancy import EMBED_MODEL

GRAY, AQUA = "#9c9c9c", "#00b894"
SERIES = ["#257de0", "#f47230", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17"]
LABELS = {"inna_sesja": "pytanie z innej sesji", "ta_sama_sesja": "inne pytanie z tej sesji (dno)",
          "parafrazy": "parafraza pytania (sufit)"}


def plot(cal: dict, answers: dict[str, list[float]], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    groups = [(LABELS[g], cal["values"][g], GRAY if g != "parafrazy" else AQUA) for g in LABELS]
    groups += [(f"odpowiedzi: {name}", v, SERIES[i % len(SERIES)]) for i, (name, v) in enumerate(answers.items())]
    fig, ax = plt.subplots(figsize=(9, 1.0 + 0.75 * len(groups)))
    rng = np.random.default_rng(0)
    for y, (_, vals, color) in enumerate(groups):
        ax.boxplot([vals], positions=[y], orientation="horizontal", widths=0.5, showfliers=False,
                   medianprops={"color": "#191919", "linewidth": 2}, boxprops={"color": "#666666"},
                   whiskerprops={"color": "#666666"}, capprops={"color": "#666666"})
        ax.scatter(vals, y + rng.uniform(-0.18, 0.18, len(vals)), s=10, color=color, alpha=0.5,
                   linewidths=0, zorder=3)
        ax.text(1.005, y, f"n={len(vals)}  med={np.median(vals):.3f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color="#666666")
    for x, txt in ((cal["floor"], "dno"), (cal["ceiling"], "sufit")):
        ax.axvline(x, color="#666666", linestyle="--", linewidth=1)
        ax.text(x, -0.62, f"{txt} {x:.3f}", ha="center", va="bottom", fontsize=8, color="#191919")
    ax.set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=9)
    ax.set_ylim(len(groups) - 0.5, -0.8)
    ax.set_xlabel(f"cosinus ({cal['embed_model']})")
    ax.set_title("Skala answer relevancy: gdzie wypadają odpowiedzi między dnem a sufitem", fontsize=10, loc="left", pad=14)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks-dir", default="data")
    ap.add_argument("--judge", choices=["gemini", "ollama"], default="gemini", help="kto pisze parafrazy")
    ap.add_argument("--judge-model")
    ap.add_argument("--rpm", type=float)
    ap.add_argument("--out", default=str(RC.CALIBRATION_PATH), help="plik kalibracji (czyta go metryka)")
    ap.add_argument("--plot", default="results/relevancy_calibration.png")
    ap.add_argument("--runs", nargs="*", default=[], help="katalogi przebiegów z policzonym answer_relevancy")
    a = ap.parse_args(argv)

    from thelpy_rag.embeddings.ollama import OllamaEmbedder
    embedder = OllamaEmbedder(model=EMBED_MODEL)
    rpm = DEFAULT_RPM.get(a.judge) if a.rpm is None else (a.rpm or None)
    judge = make_judge(a.judge, a.judge_model, rpm=rpm)
    questions = RC.load_questions(a.benchmarks_dir)
    print(f"pytań: {len(questions)} z sesji {sorted({q['session'] for q in questions})} | "
          f"embeddingi: {EMBED_MODEL} | parafrazy: {judge.name}")

    cal = RC.calibrate(questions, judge, embedder)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    answers, neighbors = {}, {}
    for run_dir in a.runs:
        entries = RC.answer_scores(run_dir)
        if not entries:
            print(f"{run_dir}: brak ocen answer_relevancy (policz: scripts.llm_metrics --metrics answer_relevancy)")
            continue
        for judge_name in sorted({e["judge"] for e in entries}):
            es = [e for e in entries if e["judge"] == judge_name and not e["wymijajaca"]]
            name = Path(run_dir).name + (f" [{judge_name}]" if len({e['judge'] for e in entries}) > 1 else "")
            answers[name] = [e["cos_mean"] for e in es]
            ranks = RC.neighbor_ranks(es, questions, embedder)
            neighbors[name] = {"trafione_rang1": round(sum(r["ranga"] == 1 for r in ranks) / len(ranks), 4),
                               "n": len(ranks), "pytania": ranks}
    if answers:
        cal["answers"] = {n: {**RC.stats(v), "median_norm": round(RC.normalize(RC.stats(v)["median"], cal), 4)}
                          for n, v in answers.items()}
        cal["neighbor_test"] = neighbors
    out.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nzapisano: {out}")
    for g, s in cal["stats"].items():
        print(f"  {LABELS[g]:32s} n={s['n']:5d}  p5={s['p5']:.3f}  mediana={s['median']:.3f}  p95={s['p95']:.3f}")
    print(f"  dno = {cal['floor']:.3f}   sufit = {cal['ceiling']:.3f}")
    for n, s in cal.get("answers", {}).items():
        print(f"  odpowiedzi {n:30s} n={s['n']:4d}  mediana={s['median']:.3f}  (norm {s['median_norm']:.2f})  "
              f"własne pytanie najbliższe: {neighbors[n]['trafione_rang1']:.0%}")
    if a.plot:
        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        plot(cal, answers, Path(a.plot))
        print(f"wykres: {a.plot}")
    print(f"\nwywołania sędziego: {judge.calls}, z cache: {judge.cache_hits}")


if __name__ == "__main__":
    main()
