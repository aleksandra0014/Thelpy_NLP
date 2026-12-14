"""Demo pełnego pipeline'u na sesji: hybryda (bge-m3 + BM25 simplemma, ważone RRF) → odpowiedź LLM + podsumowania.

Konfiguracja wybrana w notebooks/hybrid_eval.ipynb (wersja z otwartą licencją):
  chunking turnbud512, dense bge-m3 (Ollama, jak w produkcji), BM25 simplemma (k1=1.2, b=0.75, avg_len = średnia),
  RRF k=10, waga BM25 0.3 / dense 0.7, prefetch 50, top-k = 5 fragmentów do LLM-a.
Wszystko w pamięci (bez Qdranta) — przy jednej sesji wynik jest tożsamy z kolekcją.
"""
from __future__ import annotations

import html
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

from . import bm25_eval as B
from .. import config
from . import hybrid_eval as H
from . import retrieval_eval as R
from ..ingest.chunking import chunk_session, get_llm_tokenizer, get_tokenizer
from ..embeddings.ollama import OllamaEmbedder
from ..retrieval.search import Hit, build_context

SETUP = {"strategy": "turnbud512", "embedder": f"{config.EMBED_MODEL} (Ollama)", "analyzer": "simplemma",
         "rrf_k": 10, "w_bm25": 0.3, "prefetch": 50, "top_k": 5, "llm": config.LLM_MODEL,
         "num_ctx": config.LLM_NUM_CTX, "language": "pl", "qa_prompt": "v1"}


@dataclass
class SessionIndex:
    session_path: str
    strategy: str = SETUP["strategy"]
    analyzer: str = SETUP["analyzer"]
    embedder: OllamaEmbedder = field(default_factory=OllamaEmbedder)
    timings: dict = field(default_factory=dict)

    def __post_init__(self):
        prep = R.prepare_session(self.session_path)
        self.prep, self.session = prep, prep["session"]
        self.turns = {t.turn_id: t for t in self.session.turns}
        t0 = time.perf_counter()
        self.chunks = chunk_session(self.session, self.strategy, prep["turn_main"])
        self.timings["chunking_s"] = time.perf_counter() - t0
        self.payloads = [{**c.payload(), **self.session.payload()} for c in self.chunks]
        t0 = time.perf_counter()
        self.D = np.asarray(self.embedder.embed_documents([c.text for c in self.chunks]), np.float32)
        self.D /= np.linalg.norm(self.D, axis=1, keepdims=True)
        self.timings["embed_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.an = B.Analyzer(self.analyzer)
        a = [self.an(c.text) for c in self.chunks]
        self.bm25 = B.BM25Index([x[0] for x in a], [x[1] for x in a])
        self.timings["bm25_index_s"] = time.perf_counter() - t0

    # --- statystyki sesji ---------------------------------------------------------
    def stats(self) -> dict:
        s = self.session
        dur = s.duration_seconds or max((t.end or 0) for t in s.turns)
        text = "\n".join(c.text for c in self.chunks)
        return {"session_id": s.session_id, "turns": len(s.turns), "chunks": len(self.chunks),
                "minutes": dur / 60, "words": len(text.split()),
                "tokens_bge": self.prep["total_tokens"], "tokens_llm": get_llm_tokenizer().count(text)}

    # --- wyszukiwanie -------------------------------------------------------------
    def search(self, question: str, k: int = SETUP["top_k"], rrf_k: float = SETUP["rrf_k"],
               w_bm25: float = SETUP["w_bm25"], prefetch: int = SETUP["prefetch"]) -> tuple[list[Hit], dict]:
        t = {}
        t0 = time.perf_counter()
        q = np.asarray(self.embedder.embed_query(question), np.float32)
        t["query_embed_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sd = self.D @ (q / np.linalg.norm(q))
        sb = self.bm25.scores(self.an(question)[0], config.BM25_K1, config.BM25_B, self.bm25.real_avg)
        order = H.fuse(sd, sb, "rrf", w_bm25, rrf_k, prefetch)[:k]
        rd = {i: r for r, i in enumerate(np.argsort(-sd, kind="stable"), 1)}
        rb = {i: r for r, i in enumerate(B.rank(sb, len(sb)), 1)}
        hits = []
        for i in order:
            score = (1 - w_bm25) / (rrf_k + rd[i]) * (rd[i] <= prefetch) + \
                    w_bm25 / (rrf_k + rb[i]) * (rb[i] <= prefetch and sb[i] > 0)
            hits.append(Hit(id=self.payloads[i]["chunk_id"], score=float(score), payload=self.payloads[i],
                            ranks={"dense": rd[i], "bm25": rb[i] if sb[i] > 0 else None}))
        t["search_ms"] = (time.perf_counter() - t0) * 1000
        return hits, t


# --- cytowania w odpowiedzi -------------------------------------------------------------
TURN_RE = re.compile(r"T(\d{3,4})(?:\s*[–\-—]\s*T?(\d{3,4}))?")


def cited_turns(answer: str, width: int = 3) -> list[tuple[str, set[str]]]:
    """[(tekst cytowania, zbiór tur)], np. 'T023–T027' → {T023, …, T027}."""
    out = []
    for m in TURN_RE.finditer(answer or ""):
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        w = max(width, len(m.group(1)))
        out.append((m.group(0), {f"T{n:0{w}d}" for n in range(min(a, b), max(a, b) + 1)}))
    return out


# --- HTML -------------------------------------------------------------------------------
CSS = """<style>
.qa{background:#1e1f22!important;color:#e4e4e4!important;padding:10px 12px;border-radius:6px}
.qa *{color:#e4e4e4!important}
.qa table{border-collapse:collapse;width:100%;font-size:12.5px;table-layout:fixed}
.qa tr,.qa tr:nth-child(odd),.qa tr:nth-child(even){background:transparent!important}
.qa th,.qa td{border:1px solid #4a4d52!important;padding:4px 6px;vertical-align:top;text-align:left;background:transparent!important}
.qa th{background:#2e3035!important}
.qa .txt{white-space:pre-wrap;word-break:break-word}
.qa tr.hitrow{background:#1f3324!important}
.qa .gold{background:#2c5a34!important}
.qa .cg{background:#9be59b!important;color:#111!important;font-weight:600;border-radius:3px;padding:0 2px}
.qa .cb{background:#ffd2a6!important;color:#111!important;font-weight:600;border-radius:3px;padding:0 2px}
.qa .cr{background:#ffb3b3!important;color:#111!important;font-weight:600;border-radius:3px;padding:0 2px;text-decoration:underline wavy #c00}
.qa .ans{white-space:pre-wrap;border-left:4px solid #6a9;padding:8px 12px;background:#26282c!important;font-size:13.5px}
.qa .muted{color:#9a9da3!important;font-size:12px}
.qa .tag{display:inline-block;background:#3a3f6b!important;border-radius:3px;padding:1px 6px;margin-right:6px;font-size:12px}
</style>"""


def _e(s) -> str:
    return html.escape(str(s))


def question_header(q: dict, n: int, total: int) -> str:
    facts = "".join(
        f"<tr><td>{_e(f['id'])}</td><td>{_e(f['text'])}</td><td>{_e(', '.join(sorted(f['evidence'])) or '—')}</td></tr>"
        for f in q["facts"])
    return (f"{CSS}<div class='qa'><h3>{n}/{total} · {_e(q['id'])} "
            f"<span class='tag'>{_e(q['type'])}</span></h3>"
            f"<p style='font-size:15px'><b>{_e(q['question'])}</b></p>"
            f"<b>Required info</b><table><colgroup><col style='width:9%'><col style='width:76%'><col style='width:15%'>"
            f"</colgroup><tr><th>fakt</th><th>treść</th><th>evidence</th></tr>{facts}</table></div>")


def retrieval_table(hits: list[Hit], idx: SessionIndex, gold: set[str]) -> str:
    rows = []
    for r, h in enumerate(hits, 1):
        p = h.payload
        lines = []
        for tid in p["turn_ids"]:
            t = idx.turns[tid]
            role = {"therapist": "Therapist", "client": "Client"}.get((t.speaker_role or "").lower(), t.speaker_role)
            cls = " class='gold'" if tid in gold else ""
            lines.append(f"<div{cls}><span class='muted'>{tid}</span> <b>{_e(role)}:</b> {_e(t.text)}</div>")
        g = sorted(gold & set(p["turn_ids"]))
        rows.append(
            f"<tr class='{'hitrow' if g else ''}'><td>{r}</td><td>#{p['chunk_index']}<br>{_e(p['turn_range'])}</td>"
            f"<td>{h.ranks['dense']}</td><td>{h.ranks['bm25'] or '—'}</td><td>{h.score:.4f}</td>"
            f"<td>{'✅ ' + ', '.join(g) if g else '—'}</td><td class='txt'>{''.join(lines)}</td></tr>")
    return (f"{CSS}<div class='qa'><b>Retrieval</b> <span class='muted'>(zielone tło = tury gold z required_info)</span>"
            f"<table><colgroup><col style='width:3%'><col style='width:8%'><col style='width:4.5%'><col style='width:4.5%'>"
            f"<col style='width:6%'><col style='width:12%'><col></colgroup>"
            f"<tr><th>#</th><th>chunk / tury</th><th>rank dense</th><th>rank BM25</th><th>RRF</th><th>tury gold</th>"
            f"<th>tekst</th></tr>{''.join(rows)}</table></div>")


def answer_html(answer: str, gold: set[str], context_turns: set[str], timing: dict) -> str:
    """Odpowiedź z podświetlonymi cytowaniami: zielone = zakres zawiera turę gold, pomarańczowe = nie,
    czerwone = cytowane tury spoza fragmentów przekazanych LLM-owi (zmyślony numer)."""
    parts, last = [], 0
    for m in TURN_RE.finditer(answer or ""):
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        w = len(m.group(1))
        turns = {f"T{n:0{w}d}" for n in range(min(a, b), max(a, b) + 1)}
        cls = "cr" if not turns <= context_turns else "cg" if turns & gold else "cb"
        parts += [_e(answer[last:m.start()]), f"<span class='{cls}' title='{_e(', '.join(sorted(turns & gold)))}'>"
                  f"{_e(m.group(0))}</span>"]
        last = m.end()
    parts.append(_e((answer or "")[last:]))
    cites = cited_turns(answer)
    cited = set().union(*(c[1] for c in cites)) if cites else set()
    info = (f"cytowania: {len(cites)} (z turą gold: {sum(bool(c[1] & gold) for c in cites)}, "
            f"spoza kontekstu: {sum(not c[1] <= context_turns for c in cites)}) · "
            f"tury gold w kontekście: {len(gold & context_turns)}/{len(gold)} · "
            f"tury gold w cytowanych zakresach: {len(gold & cited)}/{len(gold)} · "
            f"⏱ embed {timing['query_embed_ms']:.0f} ms · retrieval {timing['search_ms']:.1f} ms · "
            f"LLM {timing['llm_s']:.1f} s · razem {timing['total_s']:.1f} s · "
            f"prompt {timing['prompt_tokens']} tok · odpowiedź {timing['answer_tokens']} tok")
    return (f"{CSS}<div class='qa'><b>Odpowiedź</b> <span class='muted'>(zielone = cytowany zakres zawiera turę gold, "
            f"pomarańczowe = nie, czerwone = tury spoza kontekstu)</span><div class='ans'>{''.join(parts)}</div><p class='muted'>{info}</p></div>")


def corrected_html(answer: str, corr: dict | None) -> str:
    """Odpowiedź po korekcie językowej (language_check.correct) ze zmianami: przekreślone = usunięte, zielone = dodane."""
    from ..generation.language_check import diff_html
    if not corr:
        return ""
    style = ("<style>.qa del{background:#5a2a2a!important;color:#ffb3b3!important;text-decoration:line-through}"
             ".qa ins{background:#244d2c!important;color:#b9f5c1!important;text-decoration:none}</style>")
    t = f"{corr['seconds']:.1f} s"
    if not corr["ok"]:
        body, info = _e(answer), f"korekta odrzucona ({_e(corr.get('warning', ''))}) — pokazano oryginał · {t}"
    elif not corr["changed"]:
        body, info = _e(answer), f"bez zmian · {t}"
    else:
        body, info = diff_html(answer, corr["text"]), f"zmiany: przekreślone = usunięte, zielone = dodane · {t}"
    return (f"{CSS}{style}<div class='qa'><b>Odpowiedź po korekcie językowej</b> <span class='muted'>({info})</span>"
            f"<div class='ans'>{body}</div></div>")


def summary_turns_html(summary: str, idx: SessionIndex, max_turns: int = 8) -> str:
    """Tury, do których odwołuje się podsumowanie: każde cytowanie z tekstem tur (najwyżej max_turns na
    cytowanie; dłuższe zakresy skrócone). Czerwone = tury, których nie ma w sesji (zmyślony numer)."""
    cites = cited_turns(summary)
    if not cites:
        return f"{CSS}<div class='qa'><p class='muted'>Podsumowanie nie odwołuje się do tur.</p></div>"
    order = list(idx.turns)
    rows = []
    for text, turns in cites:
        known = sorted((t for t in turns if t in idx.turns), key=order.index)
        missing = sorted(turns - set(known))
        lines = []
        for tid in known[:max_turns]:
            t = idx.turns[tid]
            role = {"therapist": "Therapist", "client": "Client"}.get((t.speaker_role or "").lower(), t.speaker_role)
            lines.append(f"<div><span class='muted'>{tid}</span> <b>{_e(role)}:</b> {_e(t.text)}</div>")
        if len(known) > max_turns:
            lines.append(f"<div class='muted'>… i jeszcze {len(known) - max_turns} tur (do {known[-1]})</div>")
        if missing:
            lines.append(f"<div><span class='cr'>brak w sesji: {_e(', '.join(missing))}</span></div>")
        rows.append(f"<tr><td><span class='{'cr' if missing else 'cg'}'>{_e(text)}</span><br>"
                    f"<span class='muted'>{len(turns)} tur</span></td><td class='txt'>{''.join(lines)}</td></tr>")
    widths = [len(t) for _, t in cites]
    info = (f"odwołania: {len(cites)} · średnio {sum(widths) / len(widths):.1f} tur na odwołanie · "
            f"najszersze: {max(widths)} tur · odwołania do nieistniejących tur: "
            f"{sum(any(t not in idx.turns for t in ts) for _, ts in cites)}")
    return (f"{CSS}<div class='qa'><b>Tury, do których odwołuje się podsumowanie</b> "
            f"<span class='muted'>({info})</span><table><colgroup><col style='width:14%'><col></colgroup>"
            f"<tr><th>odwołanie</th><th>tekst tur</th></tr>{''.join(rows)}</table></div>")


# --- uruchomienie sesji -------------------------------------------------------------------
def hits_to_json(hits: list[Hit]) -> list[dict]:
    """Trafienia do zapisu; hits[].turn_ids = dokładnie to, co dostał LLM (metryki nie odtwarzają chunkingu)."""
    return [{"chunk_index": h.payload["chunk_index"], "chunk_id": h.payload["chunk_id"],
             "turn_ids": h.payload["turn_ids"], "score": h.score, "ranks": h.ranks} for h in hits]


def answer_question(qid: str, question: str, hits: list[dict], ctx: list[dict], timing: dict,
                    pre_s: float = 0.0, **gen) -> dict:
    """Odpowiedź LLM-a na gotowym kontekście -> rekord questions[] pliku wyników.
    hits: trafienia w formacie hits_to_json; ctx: payloady z build_context; timing: czasy wyszukiwania;
    pre_s: sekundy przed wywołaniem LLM-a (wliczane do total_s); gen: argumenty generate()
    (model, temperature, prompt_variant, seed, ...)."""
    from ..generation.llm import format_context_turns, generate

    t = dict(timing)
    t0 = time.perf_counter()
    g = generate(question, ctx, formatter=format_context_turns, language=SETUP["language"], **gen)
    t["llm_s"] = time.perf_counter() - t0
    t["total_s"] = pre_s + t["llm_s"]
    t.update(prompt_tokens=g["prompt_tokens"], answer_tokens=g["answer_tokens"])
    rec = {"id": qid, "answer": g["answer"], "timing": t, "hits": hits, "context": format_context_turns(ctx)}
    if g.get("truncated"):
        rec["truncated"] = True
    return rec


def run_session(idx: SessionIndex, questions: list[dict], summaries=("brief", "full"), log=print,
                qa_prompt: str = SETUP["qa_prompt"], summary_model: str = config.SUMMARY_LLM_MODEL) -> dict:
    """Pytania (retrieval + LLM) i podsumowania z pomiarem czasów; wynik gotowy do zapisu JSON.
    qa_prompt: wariant polskiego promptu QA ("v1"–"v4" — config/prompts.yaml); zapisywany w setup."""
    from ..generation.summarize import summarize

    out = {"setup": {**SETUP, "qa_prompt": qa_prompt, "summary_llm": summary_model}, "stats": idx.stats(), "index_timings": idx.timings, "questions": [], "summaries": {}}
    for n, q in enumerate(questions, 1):
        t_all = time.perf_counter()
        hits, t = idx.search(q["question"])
        ctx = build_context(hits)
        rec = answer_question(q["id"], q["question"], hits_to_json(hits), ctx, t,
                              pre_s=time.perf_counter() - t_all, prompt_variant=qa_prompt)
        out["questions"].append(rec)
        log(f"{n}/{len(questions)} {q['id']}: LLM {rec['timing']['llm_s']:.1f} s")
    chrono = sorted(idx.payloads, key=lambda p: p["chunk_index"])
    for length in summaries:
        t0 = time.perf_counter()
        r = summarize(chrono, model=summary_model, length=length, language=SETUP["language"])
        out["summaries"][length] = {"text": r["summary"], "seconds": time.perf_counter() - t0,
                                    **{k: r.get(k) for k in ("method", "levels", "llm_calls", "prompt_tokens",
                                                             "answer_tokens")}}
        log(f"podsumowanie {length}: {out['summaries'][length]['seconds']:.1f} s")
    return out


def hits_from_saved(idx: SessionIndex, saved: list[dict]) -> list[Hit]:
    return [Hit(id=idx.payloads[h["chunk_index"]]["chunk_id"], score=h["score"],
                payload=idx.payloads[h["chunk_index"]], ranks=h["ranks"]) for h in saved]


def to_jsonable(o):
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, Hit):
        return {"id": o.id, "score": o.score, "ranks": o.ranks}
    raise TypeError(type(o))


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, default=to_jsonable)
