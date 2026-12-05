"""Ewaluacja hybrydy dense + BM25: RRF z różnym k i wagami (+ fuzja wyników min-max jako punkt odniesienia).

Ten sam benchmark, chunki i metryki co retrieval_eval (dense) i bm25_eval — wyniki porównywalne 1:1.

Fuzja (jak search.rrf_fuse w produkcji, rangi od 1, kandydaci = top-`prefetch` z każdej gałęzi):
  rrf     score = (1 - w) / (k + rank_dense) + w / (k + rank_bm25)      w = waga BM25; w = 0.5 ≙ zwykłe RRF
  convex  score = (1 - w) * minmax(dense) + w * minmax(bm25)            min-max w obrębie kandydatów gałęzi
Chunk spoza top-`prefetch` gałęzi nie dostaje od niej nic. w = 0 / w = 1 to pojedyncze gałęzie (dense / BM25).

Najdroższe są embeddingi dense — macierze wyników zapytanie × chunk liczymy raz i zapisujemy (scores.pkl).
"""
from __future__ import annotations

import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import bm25_eval as B
from .. import config
from . import retrieval_eval as R
from ..ingest.chunking import chunk_session

KS_RRF = (1, 5, 10, 20, 40, 60, 100, 200)
WEIGHTS = tuple(round(w, 1) for w in np.arange(0, 1.01, 0.1))
PREFETCH = 50
METRICS = ["recall@2048prompt", "fact_recall@2048prompt", "recall@1024prompt", "recall@4096prompt",
           "mrr", "ndcg@10", "hit@3", "hit@5", "recall@5", "precision@5"]


# --- wyniki gałęzi -------------------------------------------------------------
def compute_scores(sessions: list[tuple[str, str]], strategies: list[str], embedders: list[str],
                   analyzers: list[str], bm25_params: dict | None = None, cache: str | Path | None = None,
                   log=print) -> dict:
    """{'data': {sid: {...}}, 'dense': {(sid, st, emb): Q×D}, 'bm25': {(sid, st, an): Q×D}}."""
    log = log or (lambda _m: None)
    if cache and Path(cache).exists():
        with open(cache, "rb") as f:
            out = pickle.load(f)
        log(f"wczytano wyniki gałęzi z {cache}")
        return out
    p = bm25_params or {"k1": config.BM25_K1, "b": config.BM25_B}
    data, dense, bm25, tim = {}, {}, {}, []
    for spath, bpath in sessions:
        prep = R.prepare_session(spath)
        sid = prep["session"].session_id
        qs = [q for q in R.load_benchmark(bpath) if q["gold"]]
        chunks = {st: chunk_session(prep["session"], st, prep["turn_main"]) for st in strategies}
        data[sid] = {"questions": qs, "turn_tokens": prep["turn_tokens"], "total_tokens": prep["total_tokens"],
                     "chunk_turns": {st: [set(c.turn_ids) for c in ch] for st, ch in chunks.items()},
                     "chunk_tokens": {st: [c.n_tokens for c in ch] for st, ch in chunks.items()},
                     "prompt_costs": {st: R.prompt_costs(ch, prep["session"]) for st, ch in chunks.items()},
                     "texts": {st: [c.text for c in ch] for st, ch in chunks.items()}}
        for an_name in analyzers:
            an = B.Analyzer(an_name)
            q_terms = [an(q["question"])[0] for q in qs]
            for st, ch in chunks.items():
                a = [an(c.text) for c in ch]
                idx = B.BM25Index([x[0] for x in a], [x[1] for x in a])
                bm25[(sid, st, an_name)] = np.stack([idx.scores(t, p["k1"], p["b"], idx.real_avg) for t in q_terms])
        log(f"BM25 {sid}: gotowe")
    from ..embeddings.hf import HFEmbedder
    for emb_name in embedders:
        emb = HFEmbedder(emb_name)
        emb.embed_documents(["rozgrzewka"] * 4)
        for sid, d in data.items():
            Q = emb.embed_queries([q["question"] for q in d["questions"]])
            for st in strategies:
                t0 = time.perf_counter()
                D = emb.embed_documents(d["texts"][st])
                tim.append({"session": sid, "strategy": st, "embedder": emb_name,
                            "embed_s": time.perf_counter() - t0})
                dense[(sid, st, emb_name)] = Q @ D.T
        log(f"dense {emb_name}: gotowe")
        emb.close()
    out = {"data": data, "dense": dense, "bm25": bm25, "timings": tim}
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(out, f)
    return out


# --- fuzja -----------------------------------------------------------------------
def _top(s: np.ndarray, n: int) -> np.ndarray:
    return np.lexsort((np.arange(len(s)), -s))[:n]


def fuse(sd: np.ndarray, sb: np.ndarray, method: str, w: float, k: float = 60,
         prefetch: int = PREFETCH, depth: int = R.DEPTH) -> list[int]:
    """Ranking chunków po fuzji wyników jednego zapytania (sd: dense, sb: BM25)."""
    n = len(sd)
    fused = np.zeros(n)
    td, tb = _top(sd, prefetch), _top(sb, prefetch)
    if method == "rrf":
        fused[td] += (1 - w) / (k + np.arange(1, len(td) + 1))
        fused[tb] += w / (k + np.arange(1, len(tb) + 1))
    elif method == "convex":
        for t, s, ww in ((td, sd, 1 - w), (tb, sb, w)):
            v = s[t]
            rng = v.max() - v.min()
            fused[t] += ww * ((v - v.min()) / rng if rng > 0 else np.ones_like(v))
    else:
        raise ValueError(method)
    # kandydaci najpierw (wg fuzji, remis → ranking dense), reszta za nimi wg dense
    cand = np.zeros(n, bool)
    cand[td] = cand[tb] = True
    rank_d = np.empty(n)
    rank_d[np.argsort(-sd, kind="stable")] = np.arange(n)
    return np.lexsort((rank_d, -fused, ~cand))[:depth].tolist()


def fusion_grid(ks=KS_RRF, weights=WEIGHTS, prefetches=(10, 20)) -> list[dict]:
    g = [{"method": "rrf", "k": k, "w": w, "prefetch": PREFETCH} for k in ks for w in weights]
    g += [{"method": "rrf", "k": k, "w": 0.5, "prefetch": p} for k in ks for p in prefetches]
    g += [{"method": "convex", "k": 0, "w": w, "prefetch": PREFETCH} for w in weights]
    return g


def run_hybrid_grid(scores: dict, strategies: list[str], embedders: list[str], analyzers: list[str],
                    grid: list[dict] | None = None, metrics: list[str] = METRICS,
                    out_dir: str | Path | None = None) -> pd.DataFrame:
    grid = grid or fusion_grid()
    rows = []
    for sid, d in scores["data"].items():
        for st in strategies:
            args = (d["chunk_turns"][st], d["chunk_tokens"][st])
            for emb in embedders:
                SD = scores["dense"][(sid, st, emb)]
                for an in analyzers:
                    SB = scores["bm25"][(sid, st, an)]
                    for g in grid:
                        meta = {"session": sid, "strategy": st, **R.chunker_parts(st), "embedder": emb,
                                "analyzer": an, **g,
                                "config": f"{st}|{emb}|{an}|{g['method']}|k={g['k']}|w={g['w']}|pf={g['prefetch']}"}
                        for qi, q in enumerate(d["questions"]):
                            order = fuse(SD[qi], SB[qi], g["method"], g["w"], g["k"], g["prefetch"])
                            m = R.score_question(order, *args, q, d["turn_tokens"], d["total_tokens"],
                                                 prompt_tokens=d["prompt_costs"][st])
                            rows.append({**meta, "qid": q["id"], "type": q["type"], "answerable": q["answerable"],
                                         **{c: m[c] for c in metrics}})
    df = pd.DataFrame(rows)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "per_question.csv", index=False)
        (out / "config.json").write_text(json.dumps({
            "strategies": strategies, "embedders": embedders, "analyzers": analyzers, "grid": grid,
            "metrics": metrics, "main_metric": R.MAIN_METRIC, "run_at": datetime.now().isoformat(timespec="seconds")},
            ensure_ascii=False, indent=1), encoding="utf-8")
    return df
