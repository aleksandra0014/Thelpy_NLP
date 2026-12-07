"""Eksperyment porównawczy LLM-a w QA: zmieniasz jeden wymiar (--vary), pozostałe są stałe.

Etapy (przykład):
  # A: modele przy stałym prompcie i temperaturze
  python -m scripts.llm_grid run --vary model \\
      --values qwen3.5:9b qwen3.5:4b SpeakLeash/bielik-11b-v3.1-instruct:Q4_K_M \\
      --prompt v1 --temperature 0.2 --sessions 002,003 --name A_modele

  # B: prompty dla najlepszego modelu
  python -m scripts.llm_grid run --vary prompt --values v1 v2 v3 \\
      --model qwen3.5:9b --temperature 0.2 --sessions 002,003 --name B_prompty

  # C: temperatury dla najlepszego modelu i promptu
  python -m scripts.llm_grid run --vary temperature --values 0 0.1 0.2 \\
      --model qwen3.5:9b --prompt v2 --sessions 002,003 --name C_temperatury

  # metryki (scripts.llm_metrics --runs na katalogach wariantów); albo od razu: run ... --eval --judge ...
  python -m scripts.llm_grid eval results/llm_grid/A_modele --judge ollama --judge-model gemma3:12b

  # strona rankingu ręcznego (tworzona też przez run)
  python -m scripts.llm_grid ranking results/llm_grid/A_modele

Niepodany wymiar stały = wartość domyślna: model z .env (LLM_MODEL), prompt v1, temperatura LLM_TEMPERATURE.
Odpowiedzi: <root>/runs/<wariant>/<sesja>.json — wariant liczony raz, nawet jeśli jest w kilku etapach.
Retrieval liczony raz na sesję (<root>/_retrieval/), więc warianty różnią się tylko LLM-em.
Podsumowanie: notebooks/llm_grid.ipynb (metryki ogółem i per typ, czasy, tokeny, ranking ręczny).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from thelpy_rag.evaluation import llm_grid as G


def add_eval_args(ap):
    g = ap.add_argument_group("metryki (jak w scripts.llm_metrics)")
    g.add_argument("--judge", choices=["gemini", "ollama"], default="gemini")
    g.add_argument("--judge-model", help="np. gemini-3.5-flash, gemma3:12b")
    g.add_argument("--metrics", help="lista po przecinku (domyślnie wszystkie)")
    g.add_argument("--rpm", help="limit zapytań do sędziego na minutę; 0 = bez limitu")


def run_metrics(exp: dict, a) -> None:
    from scripts import llm_metrics
    dirs = [d for d in G.run_dirs(exp) if any(Path(d).glob("*.json"))]
    argv = ["--runs", *dirs, "--sessions", ",".join(exp["sessions"]), "--judge", a.judge]
    for flag, val in (("--judge-model", a.judge_model), ("--metrics", a.metrics), ("--rpm", a.rpm)):
        if val:
            argv += [flag, val]
    print("\npython -m scripts.llm_metrics " + " ".join(argv))
    llm_metrics.main(argv)


def cmd_run(a):
    fixed = {"model": a.model, "prompt": a.prompt, "temperature": a.temperature}
    try:
        variants = G.plan(a.vary, a.values, fixed)
        sessions = G.select_sessions(a.sessions.split(",") if a.sessions else None, a.benchmarks_dir)
    except ValueError as e:
        sys.exit(f"błąd: {e}")
    name = a.name or G.default_name(a.vary, variants)
    root = Path(a.root)

    todo = G.pending(variants, sessions, root)
    print(f"eksperyment: {root / name} | zmieniam: {a.vary} | sesje: {', '.join(sessions)} | seed: {a.seed}")
    for v in variants:
        missing = [sid for vv, sid in todo if vv == v]
        state = ("do zrobienia" if len(missing) == len(sessions) else
                 "gotowy" if not missing else f"brakuje sesji {', '.join(missing)}")
        if a.force:
            state = "od nowa (--force)"
        print(f"  {v.label(a.vary):45s} model={v.model}  prompt={v.prompt}  temp={v.temperature:g}  [{state}]")
        print(f"  {'':45s} -> {G.run_dir(v, root)}")
    n_q = {sid: len(json.loads(Path(b).read_text(encoding="utf-8"))["questions"]) for sid, b in sessions.items()}
    pairs = [(v, sid) for v in variants for sid in sessions] if a.force else todo
    print(f"odpowiedzi do wygenerowania: {sum(n_q[sid] for _, sid in pairs)} "
          f"({len(pairs)} par wariant × sesja; pytań w sesjach: {n_q})")
    if a.dry_run:
        return

    models = [v.model for v in variants if a.force or any(vv == v for vv, _ in todo)]
    try:
        missing = G.missing_models(models)
    except Exception as e:   # Ollama nie odpowiada
        sys.exit(f"Ollama nie odpowiada ({e}); uruchom ją (make up) albo sprawdź OLLAMA_URL")
    if missing:
        sys.exit("brak modeli w Ollamie: " + ", ".join(missing) + "\npobierz: " +
                 " && ".join(f"ollama pull {m}" for m in missing))

    exp = G.run_experiment(name, a.vary, variants, sessions, root, a.seed, a.force, a.force_retrieval)
    print(f"\nstrona rankingu: {G.write_ranking_html(exp)}")
    if a.eval:
        run_metrics(exp, a)
    else:
        print(f"metryki:         python -m scripts.llm_grid eval {root / name} --judge ...")
    print(f"podsumowanie:    notebooks/llm_grid.ipynb, EXPERIMENT = \"{root / name}\"")


def cmd_eval(a):
    run_metrics(G.load_experiment(a.experiment), a)


def cmd_ranking(a):
    print(f"zapisano: {G.write_ranking_html(G.load_experiment(a.experiment), a.out)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="wygeneruj odpowiedzi wariantów (gotowe pomija)",
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    r.add_argument("--vary", required=True, choices=G.DIMS, help="co porównujesz")
    r.add_argument("--values", required=True, nargs="+", help="wartości zmienianego wymiaru")
    r.add_argument("--model", help="stały model (gdy --vary nie jest model)")
    r.add_argument("--prompt", help="stały wariant promptu: v1, v2, v3 (gdy --vary nie jest prompt)")
    r.add_argument("--temperature", type=float, help="stała temperatura (gdy --vary nie jest temperature)")
    r.add_argument("--sessions", help="ID sesji po przecinku, np. 002,003 (domyślnie wszystkie z benchmarkiem)")
    r.add_argument("--name", help="nazwa eksperymentu = katalog w --root (domyślnie z wymiaru i stałych)")
    r.add_argument("--seed", type=int, default=G.DEFAULT_SEED, help="ziarno Ollamy (powtarzalność przy temp > 0)")
    r.add_argument("--root", default=str(G.DEFAULT_ROOT), help="katalog wyników (domyślnie results/llm_grid)")
    r.add_argument("--benchmarks-dir", default="data")
    r.add_argument("--force", action="store_true", help="generuj od nowa także gotowe odpowiedzi")
    r.add_argument("--force-retrieval", action="store_true", help="policz retrieval od nowa")
    r.add_argument("--dry-run", action="store_true", help="tylko pokaż warianty i stan (bez Ollamy)")
    r.add_argument("--eval", action="store_true", help="po generowaniu policz metryki")
    add_eval_args(r)
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("eval", help="metryki LLM dla eksperymentu")
    e.add_argument("experiment", help="katalog eksperymentu, np. results/llm_grid/A_modele")
    add_eval_args(e)
    e.set_defaults(fn=cmd_eval)

    k = sub.add_parser("ranking", help="(od)twórz stronę rankingu ręcznego")
    k.add_argument("experiment")
    k.add_argument("-o", "--out", help="plik HTML (domyślnie <eksperyment>/ranking.html)")
    k.set_defaults(fn=cmd_ranking)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
