"""Ewaluacja retrievalu dense: chunking × embedder × wariant (plain / late / contextual).

Benchmark (JSON, sekcja "questions"):
  {"id": "Q01", "type": "fakt_lokalny", "question": "...",
   "required_info": [{"id": "Q01_F1", "fakt": "...", "evidence": ["T023"]}, ...]}

Złoty standard jest na poziomie TUR (evidence), więc ten sam benchmark działa dla każdej strategii.
Gold pytania = suma evidence wszystkich faktów; pytania bez evidence są pomijane w metrykach.
Wyszukiwanie: dokładne cosine w pamięci (numpy) — przy jednej sesji tożsame z Qdrantem.

Metryki per pytanie (k = ks, budżety tokenów = tok_budgets):
  hit@k, recall@k (tury), fact_recall@k, all_facts@k, precision@k (chunki z gold / k),
  tok_precision@k, ctx_tokens@k, ctx_share@k, recall_per_1k_tok@k, mrr, ndcg@10,
  recall@{B}tok, fact_recall@{B}tok (chunki z rankingu, dopóki suma n_tokens <= B; tokeny bge-m3),
  recall@{B}prompt, fact_recall@{B}prompt, chunks@{B}prompt — to samo, ale koszt chunka = tokeny
  promptu LLM-a (tokenizer Qwena, nagłówek fragmentu + separator), czyli to, co naprawdę trafia do LLM-a.
  Metryka główna do decyzji: fact_recall@2048prompt / recall@2048prompt.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .. import config
from ..ingest.chunking import (chunk_session, get_llm_tokenizer, get_tokenizer, render_session, render_turn,
                       turn_main_topics)
from ..ingest.loader import load_session

KS = (3, 5, 10, 20)
TOK_BUDGETS = (512, 1024, 2048, 4096)
PROMPT_BUDGETS = (1024, 2048, 4096)
MAIN_METRIC = "recall@2048prompt"
FRAGMENT_SEP = "\n\n---\n\n"   # jak llm.format_context
DEPTH = 50
VARIANTS = ("plain", "late", "late1024", "contextual")
# "late" = late chunking z oknem 4096 tokenów; "late<N>" = okno N tokenów


def late_window(variant: str) -> int | None:
    if variant == "late":
        return 4096
    if variant.startswith("late") and variant[4:].isdigit():
        return int(variant[4:])
    return None
# typy, dla których evidence jest częściowe (odpowiedź = odmowa / korekta przesłanki)
UNANSWERABLE = {"brak_danych", "bledne_zalozenie", "unanswerable", "false_premise"}


# --- dane ----------------------------------------------------------------------
def load_benchmark(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for q in data["questions"]:
        facts = [{"id": f.get("id"), "text": f.get("fakt") or f.get("text"), "evidence": set(f.get("evidence") or [])}
                 for f in q.get("required_info", []) if isinstance(f, dict)]
        gold = set().union(*(f["evidence"] for f in facts)) if facts else set()
        out.append({"id": q["id"], "type": q.get("type"), "question": q["question"], "facts": facts,
                    "gold": gold, "answerable": q.get("type") not in UNANSWERABLE})
    return out


def prepare_session(session_path: str | Path) -> dict:
    raw = json.loads(Path(session_path).read_text(encoding="utf-8"))
    session = load_session(session_path)
    full_text, _ = render_session(session)
    tok = get_tokenizer()
    turn_tokens = {t.turn_id: tok.count(render_turn(t)) + 1 for t in session.turns}
    return {"session": session, "turn_main": turn_main_topics(raw), "full_text": full_text,
            "turn_tokens": turn_tokens, "total_tokens": sum(turn_tokens.values())}


def chunker_parts(strategy: str) -> dict:
    cfg = config.STRATEGIES[strategy]
    budget = cfg.get("max_tokens") or cfg.get("size")
    kind = {"fixed_tokens": "fixed", "turn_budget": "turnbud", "topic_segments": "topic",
            "turn_window": "turns"}[cfg["type"]]
    overlap = bool(cfg.get("overlap") or cfg.get("overlap_tokens") or cfg.get("overlap_turns"))
    return {"chunker": kind, "budget": budget, "overlap": overlap}


def prompt_costs(chunks: list, session) -> list[int]:
    """Koszt każdego chunka w prompcie LLM-a: tokeny Qwena nagłówka (z linią rankingu) + tekstu + separatora."""
    from ..generation.llm import fragment_header
    tok = get_llm_tokenizer()
    sep = tok.count(FRAGMENT_SEP)
    out = []
    for c in chunks:
        p = {**c.payload(), **session.payload(), "retrieval_rank": 1, "retrieval_k": 5, "retrieval_score": 0.5}
        out.append(tok.count(fragment_header(p) + "\n" + c.text) + sep)
    return out


def _take_budget(order: list[int], costs: list[int], budget: int) -> list[int]:
    """Chunki z rankingu (całe), dopóki suma kosztów <= budget."""
    idx, used = [], 0
    for i in order:
        if used + costs[i] > budget:
            break
        idx.append(i)
        used += costs[i]
    return idx


# --- metryki -------------------------------------------------------------------
def score_question(order: list[int], chunk_turns: list[set], chunk_tokens: list[int], q: dict,
                   turn_tokens: dict, total_tokens: int, ks=KS, tok_budgets=TOK_BUDGETS,
                   prompt_tokens: list[int] | None = None, prompt_budgets=PROMPT_BUDGETS) -> dict:
    """order: indeksy chunków od najlepszego (głębokość >= max(ks)).
    prompt_tokens: koszt chunków w prompcie LLM-a (prompt_costs); None = bez metryk @{B}prompt."""
    gold, facts = q["gold"], [f for f in q["facts"] if f["evidence"]]
    rel = [bool(gold & chunk_turns[i]) for i in order]
    m: dict = {}

    def coverage(idx):
        covered = set().union(*(chunk_turns[i] for i in idx)) if idx else set()
        found = gold & covered
        facts_hit = [f for f in facts if f["evidence"] & covered]
        return covered, found, facts_hit

    for k in ks:
        top = order[:k]
        covered, found, facts_hit = coverage(top)
        ctx = sum(chunk_tokens[i] for i in top)
        uniq_tok = sum(turn_tokens.get(t, 0) for t in covered)
        m[f"hit@{k}"] = float(bool(found))
        m[f"recall@{k}"] = len(found) / len(gold)
        m[f"fact_recall@{k}"] = len(facts_hit) / len(facts) if facts else np.nan
        m[f"all_facts@{k}"] = float(len(facts_hit) == len(facts)) if facts else np.nan
        m[f"precision@{k}"] = sum(rel[:k]) / k
        m[f"tok_precision@{k}"] = sum(turn_tokens.get(t, 0) for t in found) / uniq_tok if uniq_tok else 0.0
        m[f"ctx_tokens@{k}"] = ctx
        m[f"ctx_share@{k}"] = uniq_tok / total_tokens
        m[f"recall_per_1k_tok@{k}"] = m[f"recall@{k}"] / (ctx / 1000) if ctx else 0.0
        if k == 5:
            m["missing_turns@5"] = ", ".join(sorted(gold - found))
            m["missing_facts@5"] = ", ".join(f["id"] for f in facts if not (f["evidence"] & covered))

    first = next((r for r, ok in enumerate(rel, 1) if ok), None)
    m["mrr"] = 1.0 / first if first else 0.0
    m["first_rank"] = first or np.nan
    dcg = sum(1 / math.log2(r + 1) for r, ok in enumerate(rel[:10], 1) if ok)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(sum(bool(gold & t) for t in chunk_turns), 10) + 1))
    m["ndcg@10"] = dcg / ideal if ideal else 0.0

    for b in tok_budgets:
        _, found, facts_hit = coverage(_take_budget(order, chunk_tokens, b))
        m[f"recall@{b}tok"] = len(found) / len(gold)
        m[f"fact_recall@{b}tok"] = len(facts_hit) / len(facts) if facts else np.nan
    for b in (prompt_budgets if prompt_tokens is not None else ()):
        idx = _take_budget(order, prompt_tokens, b)
        _, found, facts_hit = coverage(idx)
        m[f"recall@{b}prompt"] = len(found) / len(gold)
        m[f"fact_recall@{b}prompt"] = len(facts_hit) / len(facts) if facts else np.nan
        m[f"chunks@{b}prompt"] = len(idx)
        m[f"ctx_share@{b}prompt"] = sum(turn_tokens.get(t, 0) for t in set().union(
            *(chunk_turns[i] for i in idx))) / total_tokens if idx else 0.0
    return m


def metric_columns(df: pd.DataFrame) -> list[str]:
    skip = {"missing_turns@5", "missing_facts@5"}  # tekstowe
    return [c for c in df.columns if ("@" in c or c in ("mrr", "first_rank")) and c not in skip]


# --- siatka --------------------------------------------------------------------
def unload_ollama(model: str = config.LLM_MODEL) -> None:
    """Zwalnia VRAM po LLM-ie (keep_alive=0), zanim załadujemy embedder HF."""
    try:
        requests.post(f"{config.OLLAMA_URL.rstrip('/')}/api/generate",
                      json={"model": model, "keep_alive": 0}, timeout=60)
    except requests.RequestException:
        pass


def _timer():
    from ..embeddings.hf import _sync
    _sync()
    return time.perf_counter()


def run_grid(sessions: list[tuple[str, str]], strategies: list[str] | None = None,
             embedders: list[str] | None = None, variants: list[str] = VARIANTS,
             contextual_strategies: list[str] | None = None, ks=KS, tok_budgets=TOK_BUDGETS,
             prompt_budgets=PROMPT_BUDGETS,
             llm_model: str = config.LLM_MODEL, out_dir: str | Path | None = None,
             log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """sessions: [(plik_sesji.json, plik_benchmarku.json), ...].
    contextual_strategies: na których strategiach liczyć wariant contextual (domyślnie: bez overlapu).
    Zwraca (per_question, timings); przy out_dir zapisuje je razem z config.json."""
    from ..embeddings.hf import MODELS, HFEmbedder

    strategies = strategies or list(config.EVAL_STRATEGIES)
    embedders = embedders or list(MODELS)
    if contextual_strategies is None:
        contextual_strategies = [s for s in strategies if not chunker_parts(s)["overlap"]]
    log = log or (lambda _m: None)

    # 1. dane, chunking (raz — wszystkie modele dostają te same chunki)
    data = []
    for spath, bpath in sessions:
        prep = prepare_session(spath)
        questions = [q for q in load_benchmark(bpath)]
        sid = prep["session"].session_id
        chunks, chunk_s, p_costs = {}, {}, {}
        for st in strategies:
            t0 = time.perf_counter()
            chunks[st] = chunk_session(prep["session"], st, prep["turn_main"])
            chunk_s[st] = time.perf_counter() - t0
            p_costs[st] = prompt_costs(chunks[st], prep["session"])
        data.append({"sid": sid, "prep": prep, "questions": questions, "chunks": chunks, "chunk_s": chunk_s,
                     "prompt_costs": p_costs,
                     "contexts": {}, "ctx_stats": {}})
        log(f"sesja {sid}: {len(questions)} pytań, {len(prep['session'].turns)} tur, "
            f"{prep['total_tokens']} tokenów; {len(strategies)} strategii")

    # 2. contextual: konteksty LLM (przed załadowaniem embedderów — VRAM)
    if "contextual" in variants:
        from ..ingest.contextual import contextualize, session_summary
        for d in data:
            base = next((s for s in ("turnbud512", "fixed512") if s in config.STRATEGIES), strategies[0])
            base_chunks = d["chunks"].get(base) or chunk_session(d["prep"]["session"], base, d["prep"]["turn_main"])
            summ = session_summary(d["prep"]["session"], base_chunks, llm_model, log=log)
            d["summary"] = summ
            for st in contextual_strategies:
                log(f"contextual {d['sid']} {st}")
                d["contexts"][st], d["ctx_stats"][st] = contextualize(d["chunks"][st], d["prep"]["session"],
                                                                     summ["summary"], llm_model, log=log)
        unload_ollama(llm_model)

    # 3. embeddery
    rows, timings = [], []
    for emb_name in embedders:
        log(f"\n=== {emb_name} ===")
        emb = HFEmbedder(emb_name)
        emb.embed_documents(["rozgrzewka"] * 4)   # warmup (kernels CUDA)
        for d in data:
            prep, sid, questions = d["prep"], d["sid"], d["questions"]
            q_ms, q_vecs = [], []
            for q in questions:                     # latencja zapytania: pojedynczo
                t0 = _timer()
                q_vecs.append(emb.embed_query(q["question"]))
                q_ms.append((_timer() - t0) * 1000)
            Q = np.stack(q_vecs)
            for st in strategies:
                chunks = d["chunks"][st]
                chunk_turns = [set(c.turn_ids) for c in chunks]
                chunk_tokens = [c.n_tokens for c in chunks]
                for var in variants:
                    if var == "contextual" and st not in d["contexts"]:
                        continue
                    t0 = _timer()
                    if var == "plain":
                        D = emb.embed_documents([c.text for c in chunks])
                        embedded_tokens = sum(chunk_tokens)
                    elif late_window(var):
                        from ..ingest.late_chunking import late_chunk_embeddings
                        D = late_chunk_embeddings(emb, prep["full_text"], chunks, window_tokens=late_window(var))
                        embedded_tokens = prep["total_tokens"]
                    elif var == "contextual":
                        from ..ingest.contextual import contextual_texts
                        texts = contextual_texts(chunks, d["contexts"][st])
                        D = emb.embed_documents(texts)
                        embedded_tokens = sum(get_tokenizer().count(t) for t in texts)
                    else:
                        raise ValueError(f"Nieznany wariant '{var}' — plain, late, late<N>, contextual")
                    embed_s = _timer() - t0

                    t0 = time.perf_counter()
                    S = Q @ D.T
                    orders = np.argsort(-S, axis=1)[:, :DEPTH]
                    search_ms = (time.perf_counter() - t0) * 1000 / len(questions)

                    meta = {"session": sid, "strategy": st, **chunker_parts(st), "embedder": emb_name,
                            "variant": var, "config": f"{st}|{emb_name}|{var}"}
                    for q, order in zip(questions, orders):
                        if not q["gold"]:
                            continue
                        rows.append({**meta, "qid": q["id"], "type": q["type"], "answerable": q["answerable"],
                                     "n_gold_turns": len(q["gold"]), "n_facts": len(q["facts"]),
                                     **score_question(order.tolist(), chunk_turns, chunk_tokens, q,
                                                      prep["turn_tokens"], prep["total_tokens"], ks, tok_budgets,
                                                      d["prompt_costs"][st], prompt_budgets)})
                    ctx_s = d["ctx_stats"].get(st, {}).get("context_llm_s", 0.0) if var == "contextual" else 0.0
                    timings.append({**meta, "n_chunks": len(chunks), "mean_tokens": float(np.mean(chunk_tokens)),
                                    "mean_prompt_tokens": float(np.mean(d["prompt_costs"][st])),
                                    "max_tokens": int(max(chunk_tokens)), "model_load_s": emb.load_seconds,
                                    "chunking_s": d["chunk_s"][st], "context_llm_s": ctx_s, "embed_s": embed_s,
                                    "index_total_s": d["chunk_s"][st] + ctx_s + embed_s,
                                    "embedded_tokens": embedded_tokens,
                                    "chunks_per_s": len(chunks) / embed_s if embed_s else np.nan,
                                    "embed_ms_per_1k_tok": embed_s * 1000 / (embedded_tokens / 1000),
                                    "query_embed_ms_mean": float(np.mean(q_ms)),
                                    "query_embed_ms_p95": float(np.percentile(q_ms, 95)),
                                    "search_ms": search_ms,
                                    "late_note": emb.spec.late_note if late_window(var) else ""})
                    r = [x for x in rows if x["config"] == meta["config"] and x["session"] == sid]
                    log(f"{st:14s} {var:10s} n={len(chunks):3d} embed={embed_s:5.2f}s  "
                        f"recall@5={np.mean([x['recall@5'] for x in r]):.3f}  "
                        f"{MAIN_METRIC}={np.mean([x[MAIN_METRIC] for x in r if MAIN_METRIC in x] or [np.nan]):.3f}  "
                        f"mrr={np.mean([x['mrr'] for x in r]):.3f}")
        emb.close()

    per_q, tim = pd.DataFrame(rows), pd.DataFrame(timings)
    if out_dir:
        save_results(out_dir, per_q, tim, {
            "sessions": sessions, "strategies": strategies, "embedders": embedders, "variants": list(variants),
            "contextual_strategies": contextual_strategies, "ks": list(ks), "tok_budgets": list(tok_budgets),
            "prompt_budgets": list(prompt_budgets), "main_metric": MAIN_METRIC,
            "llm_model": llm_model, "tokenizer": config.TOKENIZER_NAME,
            "strategy_cfg": {s: config.STRATEGIES[s] for s in strategies},
            "summaries": {d["sid"]: d.get("summary", {}).get("summary") for d in data},
            "run_at": datetime.now().isoformat(timespec="seconds")})
    return per_q, tim


# --- agregacja i zapis ---------------------------------------------------------
CONFIG_COLS = ["strategy", "chunker", "budget", "overlap", "embedder", "variant", "config"]


def aggregate(per_q: pd.DataFrame, by: list[str] | None = None, metrics: list[str] | None = None,
              answerable_only: bool = False) -> pd.DataFrame:
    """Średnie metryk per konfiguracja (+ by, np. ["type"] albo ["session"])."""
    df = per_q[per_q["answerable"]] if answerable_only else per_q
    metrics = metrics or metric_columns(df)
    keys = CONFIG_COLS + (by or [])
    out = df.groupby(keys, dropna=False)[metrics].mean()
    out.insert(0, "n_questions", df.groupby(keys, dropna=False)["qid"].count())
    return out.reset_index()


def by_type(per_q: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Per typ pytania + wiersze ALL_answerable i ALL."""
    t = aggregate(per_q, ["type"], metrics)
    a = aggregate(per_q, None, metrics, answerable_only=True).assign(type="ALL_answerable")
    b = aggregate(per_q, None, metrics).assign(type="ALL")
    return pd.concat([t, a, b], ignore_index=True)


def by_session(per_q: pd.DataFrame, metrics: list[str] | None = None, answerable_only: bool = True) -> pd.DataFrame:
    return aggregate(per_q, ["session"], metrics, answerable_only=answerable_only)


def save_results(out_dir: str | Path, per_q: pd.DataFrame, timings: pd.DataFrame, cfg: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_q.to_csv(out / "per_question.csv", index=False)
    timings.to_csv(out / "timings.csv", index=False)
    by_type(per_q).to_csv(out / "by_type.csv", index=False)
    by_session(per_q).to_csv(out / "by_session.csv", index=False)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out


def load_results(out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    out = Path(out_dir)
    per_q = pd.read_csv(out / "per_question.csv", dtype={"session": str})
    tim = pd.read_csv(out / "timings.csv", dtype={"session": str})
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    return per_q, tim, cfg
