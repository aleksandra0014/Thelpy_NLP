"""Contextual retrieval (Anthropic, 2024): LLM dopisuje do chunka 1–2 zdania sytuujące go w sesji.

Do embeddingu idzie `kontekst + "\\n\\n" + chunk.text`; tekst chunka dla LLM-a odpowiadającego
na pytania zostaje bez zmian. Cała sesja (~10.7k tokenów Qwena) nie mieści się w num_ctx=8192,
więc LLM dostaje: streszczenie sesji (raz na sesję) + okno ±`window_tokens` sąsiednich tur + chunk.

Wyniki są cache'owane w data/context_cache/ (kontekst nie zależy od modelu embeddingów).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

from .. import config
from .chunking import get_tokenizer, render_turn
from ..generation.llm import chat, check_prompt_fits
from ..schema import Chunk, Session
from ..generation.summarize import summarize

CACHE_DIR = config.PROJECT_ROOT / "data" / "context_cache"

SYSTEM = ("Jesteś asystentem przygotowującym fragmenty transkrypcji sesji psychoterapeutycznej "
          "do wyszukiwania semantycznego. Piszesz zwięźle, po polsku, wyłącznie na podstawie podanego tekstu.")

TASK = """<streszczenie_sesji>
{summary}
</streszczenie_sesji>

<otoczenie_fragmentu>
{before}
[[FRAGMENT]]
{after}
</otoczenie_fragmentu>

<fragment>
{chunk}
</fragment>

Napisz 1–2 zdania kontekstu, które sytuują ten fragment w całej sesji: o czym w tym miejscu jest rozmowa, \
kogo lub czego dotyczą wypowiedzi, do czego nawiązują (wcześniejsze lub późniejsze wątki). \
Kontekst posłuży do lepszego wyszukiwania fragmentu. Nie streszczaj samego fragmentu słowo w słowo \
i nie dodawaj informacji spoza tekstu. Odpowiedz wyłącznie tym kontekstem."""


def _cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _safe(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def session_summary(session: Session, chunks: list[Chunk], model: str = config.LLM_MODEL,
                    log=None) -> dict:
    """Streszczenie sesji (summarize.summarize, po polsku) — raz na sesję i model LLM, z cache."""
    path = _cache_path(f"{session.session_id}_summary_{_safe(model)}")
    cached = _load(path)
    if cached.get("summary"):
        return cached
    payloads = [{**c.payload(), **session.payload()} for c in chunks]
    t0 = time.perf_counter()
    res = summarize(payloads, model=model, language="pl", length="full", log=log)
    out = {"summary": res["summary"], "seconds": round(time.perf_counter() - t0, 2), "model": model}
    _save(path, out)
    return out


def _window_text(session: Session, chunk: Chunk, window_tokens: int) -> tuple[str, str]:
    """Tury przed i po chunku, każda strona do ~window_tokens tokenów."""
    tok = get_tokenizer()
    idx = {t.turn_id: i for i, t in enumerate(session.turns)}
    first, last = idx[chunk.turn_ids[0]], idx[chunk.turn_ids[-1]]
    before, n = [], 0
    for t in reversed(session.turns[:first]):
        s = render_turn(t)
        n += tok.count(s) + 1
        if n > window_tokens:
            break
        before.append(s)
    after, n = [], 0
    for t in session.turns[last + 1:]:
        s = render_turn(t)
        n += tok.count(s) + 1
        if n > window_tokens:
            break
        after.append(s)
    return "\n".join(reversed(before)) or "(początek sesji)", "\n".join(after) or "(koniec sesji)"


def contextualize(chunks: list[Chunk], session: Session, summary: str, model: str = config.LLM_MODEL,
                  window_tokens: int = 1500, log=None) -> tuple[list[str], dict]:
    """Zwraca (konteksty w kolejności chunków, statystyki {llm_seconds, n_llm_calls, n_cached})."""
    strategy = chunks[0].strategy if chunks else "none"
    path = _cache_path(f"{session.session_id}_{strategy}_{_safe(model)}")
    cache = _load(path)
    contexts, keys, calls = [], [], 0
    for i, c in enumerate(chunks):
        key = f"{c.chunk_id}:{hashlib.sha1((summary + c.text).encode()).hexdigest()[:12]}"
        if key not in cache:
            before, after = _window_text(session, c, window_tokens)
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": TASK.format(summary=summary, before=before,
                                                                after=after, chunk=c.text)}]
            check_prompt_fits(messages, config.LLM_NUM_CTX, reserve=256)
            t0 = time.perf_counter()
            for attempt in range(4):   # Ollama potrafi sporadycznie zwrócić 500 — ponawiamy
                try:
                    res = chat(messages, model=model, num_predict=200, think=False)
                    break
                except requests.RequestException as e:
                    if attempt == 3:
                        raise
                    log and log(f"  [{strategy}] błąd LLM ({e}); ponawiam za {5 * (attempt + 1)}s")
                    time.sleep(5 * (attempt + 1))
            dt = time.perf_counter() - t0
            cache[key] = {"context": res["answer"].strip(), "seconds": round(dt, 2)}
            calls += 1
            _save(path, cache)
            if log and (calls % 20 == 0 or i == len(chunks) - 1):
                log(f"  [{strategy}] kontekst {i + 1}/{len(chunks)} ({dt:.1f}s)")
        contexts.append(cache[key]["context"])
        keys.append(key)
    # czas LLM liczony z cache (także dla kontekstów wygenerowanych wcześniej) — koszt indeksowania
    return contexts, {"context_llm_s": round(sum(cache[k]["seconds"] for k in keys), 2), "n_llm_calls": calls,
                      "n_cached": len(chunks) - calls}


def contextual_texts(chunks: list[Chunk], contexts: list[str]) -> list[str]:
    return [f"{ctx}\n\n{c.text}" for ctx, c in zip(contexts, chunks)]
