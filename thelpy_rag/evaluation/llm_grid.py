"""Eksperymenty porównawcze LLM-a w QA: zmieniamy JEDEN wymiar (model, prompt albo temperatura), resztę trzymamy stałą.

Układ plików (domyślnie results/llm_grid/):
  _retrieval/<sesja>.json         retrieval policzony raz na sesję: te same fragmenty dla każdego wariantu
  runs/<wariant>/<sesja>.json     odpowiedzi jednego wariantu (format jak qa_demo.run_session, więc
                                  scripts.llm_metrics --runs i scripts.session_report działają bez zmian)
  <eksperyment>/experiment.json   co zmieniano, co było stałe, warianty, sesje
  <eksperyment>/ranking.html      ręczny ranking odpowiedzi (na ślepo, obok siebie)
  <eksperyment>/rankings/*.json   eksporty z ranking.html (jeden plik = jeden oceniający)

Wariant (model, prompt, temperatura) ma jeden katalog niezależnie od eksperymentu: ten sam wariant w etapie
„modele” i „prompty” liczy się raz, a oceny sędziego i tak są w cache.

Ranking ręczny -> metryka „preferencja”: pozycje w pytaniu zamieniane na rangi średnie (remisy dozwolone),
potem score = (N - ranga) / (N - 1): 1 = najlepsza, 0 = najgorsza, 0.5 = środek; średnia po pytaniach.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .. import config
from .llm_metrics.runner import find_benchmarks, slug

DIMS = ("model", "prompt", "temperature")
DEFAULT_ROOT = Path("results/llm_grid")
DEFAULT_SEED = 42
RETRIEVAL_KEYS = ("strategy", "embedder", "analyzer", "rrf_k", "w_bm25", "prefetch", "top_k")


@dataclass(frozen=True)
class Variant:
    model: str
    prompt: str
    temperature: float

    @property
    def slug(self) -> str:
        return slug(f"{self.model}__p{self.prompt}__t{self.temperature:g}".replace(":", "-"))

    def label(self, dim: str) -> str:
        v = getattr(self, dim)
        return f"t={v:g}" if dim == "temperature" else str(v)


def plan(vary: str, values: list, fixed: dict | None = None) -> list[Variant]:
    """Warianty: `vary` przyjmuje kolejne `values`, pozostałe wymiary z `fixed`
    (brak = model z .env, prompt v1, temperatura z .env)."""
    from ..generation.llm import QA_PROMPTS_PL

    if vary not in DIMS:
        raise ValueError(f"vary={vary!r}; możliwe: {', '.join(DIMS)}")
    if not values:
        raise ValueError("podaj co najmniej jedną wartość")
    fixed = {k: v for k, v in (fixed or {}).items() if v is not None}
    if vary in fixed:
        raise ValueError(f"{vary} jest wymiarem zmienianym; jego wartości podaj w values, nie jako stałą")
    base = {"model": config.LLM_MODEL, "prompt": "v1", "temperature": config.LLM_TEMPERATURE, **fixed}
    out = []
    for v in values:
        d = {**base, vary: v}
        var = Variant(str(d["model"]), str(d["prompt"]), float(d["temperature"]))
        if var.prompt not in QA_PROMPTS_PL:
            raise ValueError(f"nieznany prompt {var.prompt!r}; dostępne: {', '.join(QA_PROMPTS_PL)} "
                             "(thelpy_rag/config/prompts.yaml)")
        if var not in out:
            out.append(var)
    return out


def default_name(vary: str, variants: list[Variant]) -> str:
    """np. model__pv1_t0.2, prompt__qwen3.5-9b_t0.2, temperature__qwen3.5-9b_pv2."""
    v = variants[0]
    fixed = {"model": slug(v.model.replace(":", "-")), "prompt": f"p{v.prompt}", "temperature": f"t{v.temperature:g}"}
    return f"{vary}__" + "_".join(fixed[d] for d in DIMS if d != vary)


def select_sessions(sessions: list[str] | None, bench_dir: str | Path = "data") -> dict[str, Path]:
    """{session_id: benchmark}; sessions = None -> wszystkie sesje z benchmarkiem."""
    benches = find_benchmarks(bench_dir)
    if not sessions:
        return benches
    missing = set(sessions) - set(benches)
    if missing:
        raise ValueError(f"brak benchmarku dla sesji {sorted(missing)}; są: {sorted(benches)}")
    return {s: benches[s] for s in sessions}


def missing_models(models, url: str = config.OLLAMA_URL) -> list[str]:
    """Modele, których nie ma w Ollamie (GET /api/tags). Nazwa bez tagu = :latest."""
    import requests
    r = requests.get(f"{url.rstrip('/')}/api/tags", timeout=10)
    r.raise_for_status()
    have = {m["name"] for m in r.json().get("models", [])}
    return [m for m in dict.fromkeys(models) if m not in have and f"{m}:latest" not in have]


# --- retrieval raz na sesję ----------------------------------------------------------------------
def _retrieval_key(session_path: Path, benchmark: Path) -> str:
    from . import qa_demo as Q
    h = hashlib.sha256(json.dumps({k: Q.SETUP[k] for k in RETRIEVAL_KEYS}, sort_keys=True).encode())
    h.update(Path(session_path).read_bytes())
    questions = json.loads(Path(benchmark).read_text(encoding="utf-8"))["questions"]
    h.update(json.dumps([(q["id"], q["question"]) for q in questions], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def retrieval_for(sid: str, benchmark: Path, root: Path = DEFAULT_ROOT, force: bool = False, log=print) -> dict:
    """Trafienia i kontekst dla każdego pytania benchmarku (cache w <root>/_retrieval/<sid>.json).
    Cache jest liczony od nowa, gdy zmieni się plik sesji, pytania albo ustawienia wyszukiwania."""
    from . import qa_demo as Q
    from . import retrieval_eval as R
    from .llm_metrics.data import default_session_path
    from ..retrieval.search import build_context

    session_path = default_session_path(benchmark)
    key = _retrieval_key(session_path, benchmark)
    path = Path(root) / "_retrieval" / f"{sid}.json"
    if path.exists() and not force:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return cached
        log(f"{path}: zmieniła się sesja, benchmark albo ustawienia wyszukiwania; liczę od nowa")
    log(f"sesja {sid}: indeksowanie i retrieval ({session_path})")
    idx = Q.SessionIndex(str(session_path))
    questions = []
    for q in R.load_benchmark(benchmark):
        hits, t = idx.search(q["question"])
        questions.append({"id": q["id"], "question": q["question"], "hits": Q.hits_to_json(hits),
                          "ctx": build_context(hits), "timing": t})
    out = {"key": key, "session_id": sid, "benchmark": str(benchmark), "session": str(session_path),
           "setup": {k: Q.SETUP[k] for k in RETRIEVAL_KEYS}, "stats": idx.stats(),
           "index_timings": idx.timings, "questions": questions}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Q.dumps(out), encoding="utf-8")
    return out


# --- generowanie --------------------------------------------------------------------------------
def run_dir(v: Variant, root: Path = DEFAULT_ROOT) -> Path:
    return Path(root) / "runs" / v.slug


def warmup(model: str, log=print) -> None:
    """Ładuje model do Ollamy, żeby czas ładowania nie wszedł do pomiaru pierwszego pytania."""
    from ..generation.llm import chat
    t0 = time.perf_counter()
    chat([{"role": "user", "content": "Odpowiedz jednym słowem: ok"}], model=model, num_predict=5)
    log(f"rozgrzewka {model}: {time.perf_counter() - t0:.1f} s")


def run_variant_session(v: Variant, ret: dict, seed: int = DEFAULT_SEED, log=print) -> dict:
    """Odpowiedzi jednego wariantu na pytania jednej sesji (kontekst z cache retrievalu, bez wyszukiwania)."""
    from . import qa_demo as Q
    setup = {**Q.SETUP, "llm": v.model, "temperature": v.temperature, "qa_prompt": v.prompt, "seed": seed,
             "variant": v.slug}
    out = {"setup": setup, "stats": ret["stats"], "index_timings": ret["index_timings"], "questions": [],
           "summaries": {}}
    n = len(ret["questions"])
    for i, q in enumerate(ret["questions"], 1):
        pre_s = (q["timing"].get("query_embed_ms", 0) + q["timing"].get("search_ms", 0)) / 1000
        rec = Q.answer_question(q["id"], q["question"], q["hits"], q["ctx"], q["timing"], pre_s=pre_s,
                                model=v.model, temperature=v.temperature, prompt_variant=v.prompt, seed=seed)
        out["questions"].append(rec)
        log(f"  [{v.slug}] {ret['session_id']} {i}/{n} {q['id']}: {rec['timing']['llm_s']:.1f} s, "
            f"{rec['timing']['answer_tokens']} tok{' (UCIĘTA)' if rec.get('truncated') else ''}")
    return out


def pending(variants: list[Variant], sessions, root: Path = DEFAULT_ROOT) -> list[tuple[Variant, str]]:
    """(wariant, sesja) bez pliku wyników."""
    return [(v, sid) for v in variants for sid in sessions if not (run_dir(v, root) / f"{sid}.json").exists()]


def run_experiment(name: str, vary: str, variants: list[Variant], sessions: dict[str, Path],
                   root: Path = DEFAULT_ROOT, seed: int = DEFAULT_SEED, force: bool = False,
                   force_retrieval: bool = False, log=print) -> dict:
    """Generuje brakujące odpowiedzi i zapisuje manifest eksperymentu. Wznawialne: gotowe pliki są pomijane."""
    from . import qa_demo as Q
    root = Path(root)
    write_manifest(name, vary, variants, sessions, root, seed)
    todo = [(v, sid) for v in variants for sid in sessions] if force else pending(variants, sessions, root)
    if not todo:
        log("wszystkie odpowiedzi już są")
        return load_experiment(root / name)
    rets = {sid: retrieval_for(sid, sessions[sid], root, force_retrieval, log)
            for sid in dict.fromkeys(sid for _, sid in todo)}
    # warianty tego samego modelu po kolei: jedna rozgrzewka, Ollama nie przeładowuje modelu
    for model in dict.fromkeys(v.model for v, _ in todo):
        warmup(model, log)
        for v, sid in [(v, s) for v, s in todo if v.model == model]:
            res = run_variant_session(v, rets[sid], seed, log)
            d = run_dir(v, root)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{sid}.json").write_text(Q.dumps(res), encoding="utf-8")
            log(f"zapisano {d / f'{sid}.json'}")
    return load_experiment(root / name)


def write_manifest(name: str, vary: str, variants: list[Variant], sessions: dict[str, Path],
                   root: Path = DEFAULT_ROOT, seed: int = DEFAULT_SEED) -> Path:
    d = Path(root) / name
    (d / "rankings").mkdir(parents=True, exist_ok=True)
    exp = {"name": name, "vary": vary, "fixed": {k: getattr(variants[0], k) for k in DIMS if k != vary},
           "seed": seed, "root": str(root), "sessions": {sid: str(b) for sid, b in sessions.items()},
           "variants": [{**asdict(v), "slug": v.slug, "label": v.label(vary), "dir": str(run_dir(v, root))}
                        for v in variants]}
    path = d / "experiment.json"
    path.write_text(json.dumps(exp, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_experiment(path: str | Path) -> dict:
    """Katalog eksperymentu albo jego experiment.json."""
    p = Path(path)
    p = p / "experiment.json" if p.is_dir() else p
    exp = json.loads(p.read_text(encoding="utf-8"))
    exp["dir"] = str(p.parent)
    return exp


def run_dirs(exp: dict) -> list[str]:
    return [v["dir"] for v in exp["variants"]]


def labels(exp: dict) -> list[str]:
    return [v["label"] for v in exp["variants"]]


def _bench_types(bpath) -> dict[str, str]:
    return {q["id"]: q["type"] for q in json.loads(Path(bpath).read_text(encoding="utf-8"))["questions"]}


# --- analiza: czasy, tokeny, długość ---------------------------------------------------------------
TIMING_COLS = ["LLM [s]", "razem [s]", "prompt [tok]", "odp. [tok]", "tok/s", "słowa"]


def question_frame(exp: dict):
    """Jeden wiersz = (wariant, sesja, pytanie): typ, czasy, tokeny, długość odpowiedzi."""
    import pandas as pd
    rows = []
    for sid, bpath in exp["sessions"].items():
        types = _bench_types(bpath)
        for v in exp["variants"]:
            p = Path(v["dir"]) / f"{sid}.json"
            if not p.exists():
                continue
            for q in json.loads(p.read_text(encoding="utf-8"))["questions"]:
                t = q["timing"]
                rows.append({"wariant": v["label"], "slug": v["slug"], "sesja": sid, "qid": q["id"],
                             "typ": types.get(q["id"]), "LLM [s]": t["llm_s"], "razem [s]": t["total_s"],
                             "prompt [tok]": t["prompt_tokens"], "odp. [tok]": t["answer_tokens"],
                             "tok/s": t["answer_tokens"] / t["llm_s"] if t["llm_s"] else None,
                             "słowa": len(q["answer"].split()), "ucięta": bool(q.get("truncated"))})
    return pd.DataFrame(rows)


def timing_tables(qf, order: list[str] | None = None):
    """(ogółem, per typ): średnie czasów, tokenów i długości; ogółem także suma LLM, p90, ucięte, n."""
    overall = qf.groupby("wariant").agg(**{c: (c, "mean") for c in TIMING_COLS},
                                        **{"p90 LLM [s]": ("LLM [s]", lambda s: s.quantile(.9)),
                                           "LLM łącznie [s]": ("LLM [s]", "sum"),
                                           "ucięte": ("ucięta", "sum"), "n": ("qid", "size")})
    by_type = qf.groupby(["typ", "wariant"]).agg(**{c: (c, "mean") for c in TIMING_COLS}, n=("qid", "size"))
    if order:
        overall = overall.reindex([o for o in order if o in overall.index])
        by_type = _order_by_type(by_type, order)
    return overall, by_type


def _order_by_type(df, order):
    import pandas as pd
    if df.empty:
        return df
    types = sorted(df.index.get_level_values(0).unique())
    idx = pd.MultiIndex.from_tuples([(t, o) for t in types for o in order if (t, o) in df.index])
    return df.reindex(idx)


# --- analiza: metryki LLM, łącznie dla sesji eksperymentu -----------------------------------------
def _metric_files(run_dir: Path, sid: str, judge: str | None) -> list[dict]:
    """Pliki llm_metrics_<sid>__*.json: nojudge (metryki regułowe) + pliki sędziego, którego nazwa zawiera `judge`
    (judge=None -> wszystkie). Pierwszy plik z daną metryką wygrywa."""
    out = []
    for p in sorted(Path(run_dir).glob(f"llm_metrics_{sid}__*.json")):
        tag = p.stem.split("__", 1)[1]
        if judge is None or tag == "nojudge" or judge in tag:
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def judges_available(exp: dict) -> list[str]:
    """Sędziowie (końcówki nazw plików llm_metrics_<sesja>__<sędzia>.json) w katalogach wariantów."""
    return sorted({p.stem.split("__", 1)[1] for d in run_dirs(exp) for p in Path(d).glob("llm_metrics_*__*.json")
                   if not p.stem.startswith("llm_metrics_ALL")})


def pooled_metrics(exp: dict, judge: str | None = None, log=print) -> dict[str, dict]:
    """{etykieta wariantu: {metryka: aggregate()}}; każde pytanie wszystkich sesji eksperymentu waży tyle samo.
    To samo co llm_metrics_ALL (aggregate() każdej metryki, więc i sumy w `jezyk`), ale zawsze dokładnie
    dla sesji z manifestu."""
    from .llm_metrics.runner import get_metrics, question_rows
    out = {}
    for v in exp["variants"]:
        per_q, missing = {}, []
        for sid in exp["sessions"]:
            files = _metric_files(Path(v["dir"]), sid, judge)
            if not files:
                missing.append(sid)
            for body in files:
                for qid, res in body.get("per_question", {}).items():
                    cur = per_q.setdefault(f"{sid}/{qid}", {"type": res["type"]})
                    for m, val in res.items():
                        cur.setdefault(m, val)
        if missing:
            log(f"uwaga: {v['label']}: brak metryk dla sesji {missing} (python -m scripts.llm_grid eval ...)")
        names = sorted({m for r in per_q.values() for m in r if m != "type"})
        out[v["label"]] = {m.name: m.aggregate(question_rows({"per_question": per_q}, m.name))
                           for m in (get_metrics(names) if names else [])}
    return out


def _flat(agg: dict) -> dict:
    return {k: v for k, v in agg.items() if not k.startswith("n_") and not isinstance(v, bool)
            and (v is None or isinstance(v, (int, float)))}


def metric_tables(pooled: dict[str, dict], keys: list[str] | None = None):
    """(ogółem, per typ): kolumny „metryka.klucz”; wiersze = warianty, per typ indeks (typ, wariant).
    keys: tylko te kolumny, w tej kolejności (np. ["fact_recall.fact_recall", "faithfulness.faithfulness"])."""
    import pandas as pd
    overall = pd.DataFrame({lab: {f"{m}.{k}": v for m, agg in ms.items() for k, v in _flat(agg["overall"]).items()}
                            for lab, ms in pooled.items()}).T
    rows = {}
    for lab, ms in pooled.items():
        for m, agg in ms.items():
            for t, row in agg["by_type"].items():
                rows.setdefault((t, lab), {}).update({f"{m}.{k}": v for k, v in _flat(row).items()})
    by_type = _order_by_type(pd.DataFrame(rows).T, list(pooled)) if rows else pd.DataFrame()
    if keys:
        overall = overall.reindex(columns=[k for k in keys if k in overall.columns])
        by_type = by_type.reindex(columns=[k for k in keys if k in by_type.columns])
    return overall.astype(float), by_type.astype(float)


# --- ranking ręczny ------------------------------------------------------------------------------
RANKING_TEMPLATE = Path(__file__).with_name("llm_grid_ranking.html")


def ranking_data(exp: dict) -> dict:
    """Dane do ranking.html: sesje -> pytania (fakty, kontekst wspólny dla wariantów) -> odpowiedzi wariantów
    w kolejności losowej, ale stałej dla pytania (ślepa ocena nie zależy od kolejności wariantów)."""
    sessions = []
    for sid, bpath in exp["sessions"].items():
        bench = json.loads(Path(bpath).read_text(encoding="utf-8"))
        answers = {}
        for v in exp["variants"]:
            p = Path(v["dir"]) / f"{sid}.json"
            if p.exists():
                for q in json.loads(p.read_text(encoding="utf-8"))["questions"]:
                    answers.setdefault(q["id"], {})[v["slug"]] = q
        questions = []
        for q in bench["questions"]:
            ans = answers.get(q["id"])
            if not ans:
                continue
            order = [v["slug"] for v in exp["variants"] if v["slug"] in ans]
            random.Random(f"{exp['name']}/{sid}/{q['id']}").shuffle(order)
            questions.append({
                "qid": q["id"], "type": q["type"], "question": q["question"],
                "facts": [{"id": f.get("id"), "text": f.get("fakt"), "evidence": f.get("evidence", [])}
                          for f in q.get("required_info", []) if isinstance(f, dict)],
                "context": next(iter(ans.values())).get("context"),
                "answers": [{"slug": s, "text": ans[s]["answer"], "words": len(ans[s]["answer"].split()),
                             "tokens": ans[s]["timing"]["answer_tokens"], "llm_s": ans[s]["timing"]["llm_s"]}
                            for s in order]})
        sessions.append({"session_id": sid, "benchmark": str(bpath), "question_types": bench.get("question_types", {}),
                         "questions": questions})
    return {"experiment": exp["name"], "vary": exp["vary"], "fixed": exp["fixed"],
            "variants": [{"slug": v["slug"], "label": v["label"]} for v in exp["variants"]], "sessions": sessions}


def write_ranking_html(exp: dict, out: str | Path | None = None) -> Path:
    data = json.dumps(ranking_data(exp), ensure_ascii=False).replace("</", "<\\/")
    html = RANKING_TEMPLATE.read_text(encoding="utf-8")
    out = Path(out or Path(exp["dir"]) / "ranking.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("__TITLE__", f"Ranking: {exp['name']}").replace("/*__DATA__*/null", data),
                   encoding="utf-8")
    return out


def avg_ranks(ranks: dict[str, float]) -> dict[str, float]:
    """Pozycje wpisane przez oceniającego (1 = najlepsza, remis = ta sama liczba) -> rangi średnie 1..N,
    np. {a: 1, b: 1, c: 3} -> {a: 1.5, b: 1.5, c: 3}; {a: 1, b: 1, c: 2} -> to samo."""
    items = sorted(ranks.items(), key=lambda kv: kv[1])
    out, i = {}, 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        for k in range(i, j + 1):
            out[items[k][0]] = (i + j) / 2 + 1
        i = j + 1
    return out


def preference_scores(ranks: dict[str, float]) -> dict[str, float]:
    """{wariant: pozycja} -> {wariant: (N - ranga) / (N - 1)} ∈ [0, 1]; 1 = najlepsza, 0 = najgorsza."""
    n = len(ranks)
    if n < 2:
        return {}
    return {s: (n - r) / (n - 1) for s, r in avg_ranks(ranks).items()}


def load_rankings(exp: dict, files: list[str | Path] | None = None):
    """Eksporty z ranking.html (domyślnie <eksperyment>/rankings/*.json) -> DataFrame:
    oceniający, sesja, qid, typ, wariant, pozycja, ranga, preferencja, wygrana (1 = pierwsze miejsce, też ex aequo),
    notatka. Liczą się tylko pytania z pozycją dla każdej pokazanej odpowiedzi."""
    import pandas as pd
    files = files if files is not None else sorted((Path(exp["dir"]) / "rankings").glob("*.json"))
    lab = {v["slug"]: v["label"] for v in exp["variants"]}
    rows = []
    for f in files:
        body = json.loads(Path(f).read_text(encoding="utf-8"))
        rater = body.get("rater") or Path(f).stem
        for r in body.get("rankings", []):
            shown = [s for s in r.get("shown", list(lab)) if s in lab]
            ranks = {s: r.get("ranks", {}).get(s) for s in shown}
            if len(shown) < 2 or any(p is None for p in ranks.values()):
                continue
            avg, score = avg_ranks(ranks), preference_scores(ranks)
            best = min(avg.values())
            for s in shown:
                rows.append({"oceniający": rater, "sesja": r["session"], "qid": r["qid"], "typ": r.get("type"),
                             "wariant": lab[s], "pozycja": ranks[s], "ranga": avg[s], "preferencja": score[s],
                             "wygrana": float(avg[s] == best), "notatka": r.get("note", "")})
    cols = ["oceniający", "sesja", "qid", "typ", "wariant", "pozycja", "ranga", "preferencja", "wygrana", "notatka"]
    return pd.DataFrame(rows, columns=cols)


def preference_tables(rk, order: list[str] | None = None):
    """(ogółem, per typ, per sesja): preferencja, ranga śr., odsetek 1. miejsc, liczba ocen."""
    agg = {"preferencja": ("preferencja", "mean"), "ranga śr.": ("ranga", "mean"),
           "1. miejsce": ("wygrana", "mean"), "n": ("qid", "size")}
    overall = rk.groupby("wariant").agg(**agg)
    by_type = rk.groupby(["typ", "wariant"]).agg(**agg)
    by_session = rk.groupby(["sesja", "wariant"]).agg(**agg)
    if order:
        overall = overall.reindex([o for o in order if o in overall.index])
        by_type, by_session = _order_by_type(by_type, order), _order_by_type(by_session, order)
    return overall, by_type, by_session


def pairwise_wins(rk, order: list[str] | None = None):
    """Odsetek ocenionych pytań, w których wariant z wiersza był wyżej niż wariant z kolumny (remis = 0.5)."""
    import pandas as pd
    piv = rk.pivot_table(index=["oceniający", "sesja", "qid"], columns="wariant", values="ranga")
    names = [n for n in (order or list(piv.columns)) if n in piv.columns]
    m = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            if a != b:
                d = (piv[b] - piv[a]).dropna()
                m.loc[a, b] = ((d > 0) + 0.5 * (d == 0)).mean() if len(d) else float("nan")
    return m
