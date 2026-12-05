"""Dane wejściowe metryk: benchmark (pytania + fakty) połączony z plikiem wyników QA.

Benchmark:  data/benchmark_<nazwa>.json  (questions[].required_info[].{id, fakt, evidence})
Wyniki:     results/<run>/<session_id>.json  (setup, questions[].{id, answer, hits[].chunk_index})
Sesja:      data/<nazwa>.json  (domyślnie wyprowadzana z nazwy benchmarku)

Kontekst K (tury, które trafiły do LLM-a) i jego tekst:
  - nowe wyniki (run_session z hits[].turn_ids i questions[].context) — brane wprost z pliku wyników;
  - starsze wyniki (tylko hits[].chunk_index) — odtwarzane: sesja jest chunkowana ponownie tą samą
    strategią co w wynikach (bez embeddingów, więc bez Ollamy).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    evidence: tuple[str, ...]


@dataclass
class QAItem:
    session_id: str
    qid: str
    type: str
    question: str
    facts: list[Fact]
    answer: str
    context_turns: set[str] | None = None    # None = kontekst nieznany (np. --no-context)
    context_text: str | None = None
    setup: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)

    def fact_available(self, f: Fact) -> bool | None:
        """Czy evidence faktu trafiło do kontekstu (evidence ∩ K ≠ ∅); None, gdy K nieznane."""
        if self.context_turns is None:
            return None
        return bool(set(f.evidence) & self.context_turns)


def default_session_path(benchmark_path: str | Path) -> Path:
    p = Path(benchmark_path)
    name = p.name.removeprefix("benchmark_")
    return p.with_name(name)


@lru_cache(maxsize=8)
def _session_chunks(session_path: str, strategy: str) -> list[dict]:
    """Payloady chunków sesji (z turn_ids), w kolejności chunk_index."""
    from ..retrieval_eval import prepare_session
    from ...ingest.chunking import chunk_session

    prep = prepare_session(session_path)
    session = prep["session"]
    chunks = chunk_session(session, strategy, prep["turn_main"])
    return [{**c.payload(), **session.payload()} for c in chunks]


def rebuild_context(session_path: str | Path, strategy: str, hits: list[dict],
                    expected_chunks: int | None = None) -> tuple[set[str], str]:
    """(tury w kontekście, tekst kontekstu w formacie promptu QA) dla zapisanych trafień."""
    from ...generation.llm import format_context_turns
    from ...retrieval.search import Hit, build_context

    payloads = _session_chunks(str(session_path), strategy)
    if expected_chunks is not None and expected_chunks != len(payloads):
        raise ValueError(f"{session_path}: chunking '{strategy}' daje {len(payloads)} chunków, "
                         f"a wyniki zapisano dla {expected_chunks}; chunk_index się nie zgadzają")
    hs = [Hit(id=payloads[h["chunk_index"]]["chunk_id"], score=h.get("score", 0.0),
              payload=payloads[h["chunk_index"]], ranks=h.get("ranks")) for h in hits]
    ctx = build_context(hs)
    turns = {t for p in ctx for t in p["turn_ids"]}
    return turns, format_context_turns(ctx)


def saved_context(r: dict) -> tuple[set[str] | None, str | None]:
    """(tury, tekst) zapisane w wynikach przy generowaniu; None dla tego, czego plik nie zawiera."""
    hits = r.get("hits", [])
    turns = {t for h in hits for t in h["turn_ids"]} if hits and all("turn_ids" in h for h in hits) else None
    return turns, r.get("context")


def load_items(benchmark_path: str | Path, results_path: str | Path,
               session_path: str | Path | None = None, with_context: bool = True) -> list[QAItem]:
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    res = json.loads(Path(results_path).read_text(encoding="utf-8"))
    setup = res.get("setup", {})
    sid = bench.get("source_session_id") or res.get("stats", {}).get("session_id", "")
    res_sid = res.get("stats", {}).get("session_id")
    if res_sid and sid and res_sid != sid:
        raise ValueError(f"benchmark dotyczy sesji {sid}, a wyniki {results_path} sesji {res_sid}")
    answers = {q["id"]: q for q in res["questions"]}
    session_path = session_path or default_session_path(benchmark_path)

    items = []
    for q in bench["questions"]:
        r = answers.get(q["id"])
        if r is None:
            continue
        facts = [Fact(f["id"], f["fakt"], tuple(f.get("evidence", []))) for f in q.get("required_info", [])]
        turns = text = None
        if with_context and "hits" in r:
            turns, text = saved_context(r)
            if turns is None or text is None:   # starsze wyniki: odtwarzamy z sesji
                rt, rx = rebuild_context(session_path, setup["strategy"], r["hits"],
                                         res.get("stats", {}).get("chunks"))
                turns = rt if turns is None else turns
                text = rx if text is None else text
        items.append(QAItem(session_id=sid, qid=q["id"], type=q["type"], question=q["question"], facts=facts,
                            answer=r.get("answer", ""), context_turns=turns, context_text=text,
                            setup=setup, timing=r.get("timing", {})))
    return items
