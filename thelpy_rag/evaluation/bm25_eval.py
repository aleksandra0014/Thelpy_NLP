"""Ewaluacja BM25 dla polskiego: chunking × preprocessing (analizator) × parametry BM25.

Ten sam benchmark, chunki i metryki co retrieval_eval (dense) — wyniki są porównywalne 1:1.
BM25 liczony w pamięci dokładnie tak jak w produkcji (sparse.py + Qdrant):
  waga termu w dokumencie = tf*(k1+1) / (tf + k1*(1-b+b*len/avg_len))       (po naszej stronie)
  idf = ln(1 + (N - n + 0.5) / (n + 0.5))                                    (Qdrant, modifier=IDF)
  score = Σ_{unikalne termy zapytania} waga * idf                            (zapytanie: waga 1.0)
N, n liczone w obrębie jednej sesji (jak kolekcja z jedną sesją). Termy to stringi zamiast crc32
(kolizje 31-bitowego hasha przy kilku tysiącach termów są pomijalne).

Analizatory (preprocessing) — wszystkie: lower → regex \\w+ → odrzuć tokeny < 2 znaki i same cyfry, potem:
  raw            nic więcej (bez stopwords)
  stop           + polskie stopwords (lista z sparse.py)
  en_prod        angielskie stopwords + angielski Snowball (OBECNE ustawienie .env!)
  prefix5/6      stop + obcięcie do 5/6 znaków (BM25_STEM_PREFIX)
  snowball       stop + Snowball polish (BM25_STEMMER=polish)
  stempel        stop + Stempel (pystempel, tablica polimorf — w praktyce zwraca lematy)
  simplemma      stop + lemat simplemma (słownikowy, bez kontekstu)
  morfeusz       stop + WSZYSTKIE lematy Morfeusza2 (bez ujednoznaczniania; aglt pomijane, ign → forma)
  morfeusz1      stop + tylko pierwszy lemat Morfeusza2
  spacy_sm/lg    stop + lemat spaCy pl_core_news_* (kontekstowy: tagger + lematyzator regułowy)
Stopwords filtrujemy po formie (przed stemmingiem/lematyzacją), a w lematyzatorach dodatkowo
po lemacie (LEMMA_STOP: być, mieć, ten, …), żeby „będę”, „miałam” nie wchodziły do indeksu.
Sufiks "+nolab" = usunięcie etykiet mówcy („Therapist:” / „Client:”) przed analizą.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from . import retrieval_eval as R
from ..ingest.chunking import chunk_session, render_turn
from ..embeddings.sparse import ENGLISH_STOPWORDS, POLISH_STOPWORDS, TOKEN_RE

ANALYZERS = ["raw", "stop", "en_prod", "prefix5", "prefix6", "snowball", "stempel", "simplemma",
             "morfeusz", "morfeusz1", "spacy_sm", "spacy_lg"]
LABEL_RE = re.compile(r"^(Therapist|Client|Terapeuta|Klient|Speaker\s*\w*):\s*", re.M)
# lematy słów funkcyjnych (formy z POLISH_STOPWORDS sprowadzone do hasła + częste odmiany)
LEMMA_STOP = set("""
a aby ale albo ani aż bardzo bez bo być ci co coś czy czyli dla do gdy gdzie i ile ja jak jaki
jako już kiedy kto który ku lub mieć my na nad nawet nie nic no o od on ona ono oni one oraz pan
po pod podczas przez przy się siebie ta tak taki także tam ten też to tu tylko ty u w więc wszystko
z za że żeby mój twój swój nasz wasz jego jej ich mhm um yyy eee
""".split())


# --- analizatory ---------------------------------------------------------------
def _base_tokens(text: str, min_len: int = 2) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) >= min_len and not t.isdigit()]


@lru_cache(maxsize=None)
def _snowball(lang: str):
    import snowballstemmer
    return snowballstemmer.stemmer(lang)


@lru_cache(maxsize=None)
def _stempel():
    # pystempel 2.0 importuje typy usunięte z importlib.resources w Pythonie 3.13+ — podstawiamy je
    import importlib.resources as ir
    for name in ("Package", "Resource"):
        if not hasattr(ir, name):
            setattr(ir, name, object)
    import pystempel.data.polimorf as res
    from pystempel import Stemmer
    return Stemmer.from_file(Path(res.__file__).parent / "stemmer_polimorf.tbl.gz")


@lru_cache(maxsize=None)
def _morfeusz():
    import morfeusz2
    return morfeusz2.Morfeusz(generate=False, expand_tags=False)


@lru_cache(maxsize=None)
def _spacy(size: str):
    import spacy
    return spacy.load(f"pl_core_news_{size}", disable=["ner", "parser"])


@lru_cache(maxsize=500_000)
def morfeusz_lemmas(tok: str) -> tuple[str, ...]:
    """Wszystkie lematy w kolejności Morfeusza; aglt pomijane, nieznane słowo (ign) → forma."""
    out: list[str] = []
    for _, _, (_orth, lemma, tag, *_rest) in _morfeusz().analyse(tok):
        pos = tag.split(":")[0]
        if pos == "aglt" or pos == "interp":
            continue
        if pos == "ign":
            return (tok,)
        lem = lemma.split(":")[0].lower()
        if lem not in out:
            out.append(lem)
    return tuple(out) or (tok,)


@lru_cache(maxsize=500_000)
def _stempel_word(tok: str) -> str:
    return _stempel()(tok) or tok


@lru_cache(maxsize=500_000)
def _simplemma_word(tok: str) -> str:
    import simplemma
    return simplemma.lemmatize(tok, lang="pl").lower()


class Analyzer:
    """__call__(text) -> (termy, liczba słów do długości dokumentu)."""

    def __init__(self, name: str):
        self.name = name
        base, _, mod = name.partition("+")
        self.base, self.nolab = base, mod == "nolab"
        if base not in ANALYZERS:
            raise ValueError(f"Nieznany analizator {base!r}: {ANALYZERS}")
        self.stop = (ENGLISH_STOPWORDS if base == "en_prod" else set() if base == "raw" else POLISH_STOPWORDS)

    def __call__(self, text: str) -> tuple[list[str], int]:
        if self.nolab:
            text = LABEL_RE.sub("", text)
        b = self.base
        if b.startswith("spacy"):
            return self._spacy(text)
        toks = [t for t in _base_tokens(text) if t not in self.stop]
        n = len(toks)
        if b in ("raw", "stop"):
            return toks, n
        if b == "en_prod":
            return _snowball("english").stemWords(toks), n
        if b.startswith("prefix"):
            p = int(b[6:])
            return [t[:p] for t in toks], n
        if b == "snowball":
            return _snowball("polish").stemWords(toks), n
        if b in ("stempel", "simplemma"):          # oba zwracają w praktyce lematy → filtr LEMMA_STOP
            fn = _stempel_word if b == "stempel" else _simplemma_word
            out = [fn(t) for t in toks]
            out = [t for t in out if t not in LEMMA_STOP]
            return out, len(out)
        if b in ("morfeusz", "morfeusz1"):
            out, n = [], 0
            for t in toks:
                lems = morfeusz_lemmas(t)
                if any(lem in LEMMA_STOP for lem in lems):   # „mam” → mieć/mama: odrzuć całość
                    continue
                n += 1
                out.extend(lems if b == "morfeusz" else lems[:1])
            return out, n
        raise AssertionError(b)

    def _spacy(self, text: str) -> tuple[list[str], int]:
        nlp = _spacy(self.base.split("_")[1])
        out, n = [], 0
        for t in nlp(text):
            low = t.text.lower()
            if len(low) < 2 or low.isdigit() or not TOKEN_RE.fullmatch(low) or low in self.stop:
                continue
            # lemat bywa wielowyrazowy („spałam” → „spać być”): każda część to osobny term
            lems = [x for x in (t.lemma_ or low).lower().split() if x not in LEMMA_STOP]
            if lems:
                out.extend(lems)
                n += 1
        return out, n


# --- BM25 ------------------------------------------------------------------------
class BM25Index:
    def __init__(self, docs: list[list[str]], doc_lens: list[int]):
        self.tf = [Counter(d) for d in docs]
        self.lens = np.asarray(doc_lens, float)
        self.N = len(docs)
        df = Counter(t for c in self.tf for t in c)
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.real_avg = float(self.lens.mean()) if self.N else 1.0

    def scores(self, q_terms: list[str], k1: float, b: float, avg_len: float) -> np.ndarray:
        norm = k1 * (1 - b + b * self.lens / avg_len)
        s = np.zeros(self.N)
        for t in set(q_terms):
            idf = self.idf.get(t)
            if idf is None:
                continue
            tf = np.array([c.get(t, 0) for c in self.tf], float)
            s += idf * tf * (k1 + 1) / (tf + norm)
        return s


def rank(scores: np.ndarray, depth: int = R.DEPTH) -> list[int]:
    # remisy (np. same zera) rozstrzygamy kolejnością chunków — deterministycznie
    return np.lexsort((np.arange(len(scores)), -scores))[:depth].tolist()


# --- siatka ----------------------------------------------------------------------
def default_params() -> list[dict]:
    return [{"k1": config.BM25_K1, "b": config.BM25_B, "avg": "150"},
            {"k1": config.BM25_K1, "b": config.BM25_B, "avg": "real"}]


def param_grid(k1s=(0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 3.0), bs=(0.0, 0.25, 0.5, 0.75, 1.0),
               avgs=("real",)) -> list[dict]:
    return [{"k1": k, "b": b, "avg": a} for k in k1s for b in bs for a in avgs]


def run_bm25_grid(sessions: list[tuple[str, str]], strategies: list[str] | None = None,
                  analyzers: list[str] | None = None, params: list[dict] | None = None,
                  metrics: list[str] | None = None, out_dir: str | Path | None = None,
                  log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zwraca (per_question, timings). metrics: podzbiór kolumn do zapisania (None = wszystkie)."""
    strategies = strategies or list(config.EVAL_STRATEGIES)
    analyzers = analyzers or list(ANALYZERS)
    params = params or default_params()
    log = log or (lambda _m: None)
    rows, timings = [], []
    for spath, bpath in sessions:
        prep = R.prepare_session(spath)
        sid = prep["session"].session_id
        questions = [q for q in R.load_benchmark(bpath) if q["gold"]]
        chunks = {st: chunk_session(prep["session"], st, prep["turn_main"]) for st in strategies}
        costs = {st: R.prompt_costs(chunks[st], prep["session"]) for st in strategies}
        turn_text = {t.turn_id: render_turn(t) for t in prep["session"].turns}
        for an_name in analyzers:
            an = Analyzer(an_name)
            an(prep["full_text"][:200])                       # rozgrzewka (ładowanie modeli)
            t0 = time.perf_counter()
            q_terms = [an(q["question"])[0] for q in questions]
            q_ms = (time.perf_counter() - t0) * 1000 / len(questions)
            # diagnostyka mechanizmu: jaka część termów zapytania występuje w turach gold
            gold_terms = [set().union(*(set(an(turn_text[t])[0]) for t in q["gold"] if t in turn_text))
                          for q in questions]
            for st in strategies:
                ch = chunks[st]
                t0 = time.perf_counter()
                analyzed = [an(c.text) for c in ch]
                analyze_s = time.perf_counter() - t0
                idx = BM25Index([a[0] for a in analyzed], [a[1] for a in analyzed])
                words = sum(len(_base_tokens(c.text)) for c in ch)
                timings.append({"session": sid, "strategy": st, "analyzer": an_name, "n_chunks": len(ch),
                                "vocab": len(idx.idf), "avg_len_real": idx.real_avg,
                                "analyze_s": analyze_s, "ms_per_1k_words": analyze_s * 1e6 / max(words, 1),
                                "query_analyze_ms": q_ms})
                for p in params:
                    avg = idx.real_avg if p["avg"] == "real" else float(p["avg"])
                    meta = {"session": sid, "strategy": st, **R.chunker_parts(st), "analyzer": an_name,
                            "k1": p["k1"], "b": p["b"], "avg": p["avg"],
                            "config": f"{st}|{an_name}|k1={p['k1']}|b={p['b']}|avg={p['avg']}"}
                    t0 = time.perf_counter()
                    orders = [rank(idx.scores(qt, p["k1"], p["b"], avg)) for qt in q_terms]
                    search_ms = (time.perf_counter() - t0) * 1000 / len(questions)
                    for q, qt, gt, order in zip(questions, q_terms, gold_terms, orders):
                        uq = set(qt)
                        m = R.score_question(order, [set(c.turn_ids) for c in ch], [c.n_tokens for c in ch], q,
                                             prep["turn_tokens"], prep["total_tokens"],
                                             prompt_tokens=costs[st])
                        if metrics:
                            m = {k: v for k, v in m.items() if k in metrics}
                        rows.append({**meta, "qid": q["id"], "type": q["type"], "answerable": q["answerable"],
                                     "n_gold_turns": len(q["gold"]), "n_q_terms": len(uq),
                                     "q_term_in_gold": len(uq & gt) / len(uq) if uq else 0.0,
                                     "q_term_in_index": len(uq & idx.idf.keys()) / len(uq) if uq else 0.0,
                                     "search_ms": search_ms, **m})
            log(f"{sid} {an_name:14s} gotowe ({len(rows)} wierszy)")
    per_q, tim = pd.DataFrame(rows), pd.DataFrame(timings)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        per_q.to_csv(out / "per_question.csv", index=False)
        tim.to_csv(out / "timings.csv", index=False)
        import json
        (out / "config.json").write_text(json.dumps({
            "sessions": sessions, "strategies": strategies, "analyzers": analyzers, "params": params,
            "main_metric": R.MAIN_METRIC, "run_at": datetime.now().isoformat(timespec="seconds")},
            ensure_ascii=False, indent=1), encoding="utf-8")
    return per_q, tim


def load_results(out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(out_dir)
    return (pd.read_csv(out / "per_question.csv", dtype={"session": str}),
            pd.read_csv(out / "timings.csv", dtype={"session": str}))
