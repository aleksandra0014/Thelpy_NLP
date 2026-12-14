"""Answer generation from retrieved fragments (Ollama /api/chat)."""
from __future__ import annotations

import warnings

import requests

from .. import config
from ..ingest.chunking import get_llm_tokenizer
from ..prompts import prompts

_P = prompts("qa")
SYSTEM_PROMPT = _P["system"]
# Prompt QA po polsku (language="pl"): zamiast SYSTEM_PROMPT + language_note. Celuje w błędy z qa_demo:
# kalki z angielskiego i złą odmianę/rodzaj, zmyślane wąskie zakresy tur i słowo "session" zamiast ID sesji,
# pomijanie informacji z fragmentów o niższej pozycji w rankingu.
SYSTEM_PROMPT_PL = _P["system_pl"]
# warianty promptu PL do porównań metryk: v1 = system_pl (domyślny), v2/v3/v4 = system_pl_v2/_v3/_v4 w config/prompts.yaml
QA_PROMPTS_PL = {"v1": SYSTEM_PROMPT_PL, "v2": _P["system_pl_v2"], "v3": _P["system_pl_v3"],
                 "v4": _P["system_pl_v4"], "v5": _P["system_pl_v5"],
                 "v6": _P["system_pl_v6"]}
# przypomnienie doklejane na końcu wiadomości użytkownika (po pytaniu) — małe modele lepiej słuchają instrukcji na końcu
# (reminder_pl_<wariant> w config/prompts.yaml; brak klucza = wariant bez przypomnienia)
QA_REMINDERS_PL = {v: _P[f"reminder_pl_{v}"] for v in QA_PROMPTS_PL if f"reminder_pl_{v}" in _P}
LANGUAGE_NOTE = " " + _P["language_note"]

# kody języków -> nazwy dla promptu; inne wartości (np. "Polish", "polski") trafiają do promptu bez zmian
LANGUAGES = {"pl": "Polish", "en": "English", "de": "German", "fr": "French", "es": "Spanish",
             "it": "Italian", "uk": "Ukrainian", "ru": "Russian", "cs": "Czech"}


def language_name(language: str | None) -> str | None:
    """"pl" -> "Polish"; pełna nazwa bez zmian; None / pusty -> None (bez instrukcji języka)."""
    if not language or not language.strip():
        return None
    language = language.strip()
    return LANGUAGES.get(language.lower(), language)


def language_note(language: str | None) -> str:
    """Dopisek do promptu systemowego: w jakim języku pisać odpowiedź ("" = bez wymuszania)."""
    name = language_name(language)
    if not name:
        return ""
    return LANGUAGE_NOTE.format(name=name)


def is_polish(language: str | None) -> bool:
    """Czy język odpowiedzi to polski ("pl", "Polish", "polski") — wtedy idą polskie prompty QA (QA_PROMPTS_PL)."""
    return (language_name(language) or "").lower() in ("polish", "polski")


def system_prompt(base: str, language: str | None = None) -> str:
    return base + language_note(language)


# chat template overhead (role tags, special tokens) not covered by the plain token count
TEMPLATE_OVERHEAD = 64


class PromptTooLongError(ValueError):
    """The prompt does not fit into num_ctx — Ollama would silently truncate it."""


def fragment_header(p: dict) -> str:
    """[session, turns, date] + linia z rankingiem, jeśli payload przeszedł przez search.build_context."""
    header = f"[{p['session_id']}, {p.get('turn_range')}, session date: {p.get('session_at')}]"
    if "retrieval_rank" in p:
        header += (f"\n(retrieval rank: {p['retrieval_rank']}/{p['retrieval_k']}, "
                   f"score: {p['retrieval_score']:.4f})")
    elif p.get("retrieval_neighbor"):
        header += "\n(neighbouring context, not retrieved)"
    return header


def fragment_text(p: dict, turn_ids: bool = False) -> str:
    """Tekst fragmentu; turn_ids=True dopisuje ID tury na początku każdej linii ("T041 Client: …"),
    żeby LLM mógł cytować konkretne tury. Gdy liczba linii nie zgadza się z turn_ids — tekst bez zmian."""
    lines, ids = p["text"].split("\n"), p.get("turn_ids") or []
    if not turn_ids or len(lines) != len(ids):
        return p["text"]
    return "\n".join(f"{t} {line}" for t, line in zip(ids, lines))


def format_context(payloads: list[dict], turn_ids: bool = False) -> str:
    return "\n\n---\n\n".join(f"{fragment_header(p)}\n{fragment_text(p, turn_ids)}" for p in payloads)


def format_context_turns(payloads: list[dict]) -> str:
    """Domyślny formatter QA: fragmenty z ID tury przy każdej linii."""
    return format_context(payloads, turn_ids=True)


def build_messages(question: str, payloads: list[dict], formatter=None, language: str | None = None,
                   prompt_variant: str = "v1") -> list[dict]:
    """formatter: optional payloads -> context text (default: format_context, e.g. with topics).
    language: język odpowiedzi ("pl", "en", "Polish", ...); None = bez wymuszania (zwykle język pytania).
    prompt_variant: wariant polskiego promptu z QA_PROMPTS_PL ("v1"–"v4"); dla innych języków ignorowany.
    Dla wariantów z QA_REMINDERS_PL (v4) przypomnienie trafia na koniec wiadomości użytkownika, po pytaniu."""
    context = (formatter or format_context_turns)(payloads)
    reminder = ""
    if is_polish(language):
        if prompt_variant not in QA_PROMPTS_PL:
            raise ValueError(f"prompt_variant={prompt_variant!r}; dostępne: {', '.join(QA_PROMPTS_PL)}")
        system, labels = QA_PROMPTS_PL[prompt_variant], ("Fragmenty", "Pytanie")
        if prompt_variant in QA_REMINDERS_PL:
            reminder = f"\n\n{QA_REMINDERS_PL[prompt_variant]}"
    else:
        system, labels = system_prompt(SYSTEM_PROMPT, language), ("Fragments", "Question")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{labels[0]}:\n\n{context}\n\n{labels[1]}: {question}{reminder}"},
    ]


def count_prompt_tokens(messages: list[dict]) -> int:
    tok = get_llm_tokenizer()
    return sum(tok.count(m["content"]) for m in messages) + TEMPLATE_OVERHEAD


def check_prompt_fits(messages: list[dict], num_ctx: int, reserve: int = config.LLM_ANSWER_RESERVE) -> int:
    """Raises PromptTooLongError if prompt + answer reserve exceeds num_ctx; returns the token estimate."""
    n = count_prompt_tokens(messages)
    if n + reserve > num_ctx:
        raise PromptTooLongError(
            f"Prompt ~{n} tokens + {reserve} reserved for the answer > num_ctx={num_ctx}. "
            f"Reduce k / neighbors or increase LLM_NUM_CTX.")
    return n


def chat(messages: list[dict], model: str = config.LLM_MODEL, url: str = config.OLLAMA_URL,
         temperature: float = config.LLM_TEMPERATURE, num_ctx: int = config.LLM_NUM_CTX,
         num_predict: int | None = None, think: bool = False, format: dict | str | None = None,
         seed: int | None = None) -> dict:
    """Single Ollama /api/chat call -> {answer, thinking, prompt_tokens, answer_tokens}. No prompt-size check.
    think: tryb rozumowania (qwen3); tokeny myślenia wliczają się do answer_tokens i do num_predict.
    format: structured output Ollamy ("json" albo JSON Schema) — odpowiedź ograniczona do tego schematu.
    seed: ziarno losowania Ollamy (powtarzalne odpowiedzi przy temperature > 0)."""
    options = {"temperature": temperature, "num_ctx": num_ctx}
    if seed is not None:
        options["seed"] = seed
    if num_predict:
        options["num_predict"] = num_predict
    body = {
        "model": model,
        "stream": False,
        "think": think,   # qwen3: tryb rozumowania (domyślnie wyłączony)
        "options": options,
        "messages": messages,
    }
    if format is not None:
        body["format"] = format
    r = requests.post(f"{url.rstrip('/')}/api/chat", timeout=600, json=body)
    r.raise_for_status()
    data = r.json()

    # post-check on Ollama's own count: a truncated prompt fills the whole window
    prompt_tokens = data.get("prompt_eval_count") or 0
    if prompt_tokens >= num_ctx:
        warnings.warn(f"Ollama evaluated {prompt_tokens} prompt tokens = num_ctx={num_ctx}; "
                      f"the prompt was probably truncated.")
    if data.get("done_reason") == "length":
        warnings.warn(f"Answer hit the length limit (num_ctx={num_ctx}, num_predict={num_predict}) "
                      f"and is cut off.")
    return {
        "answer": data["message"]["content"],
        "thinking": data["message"].get("thinking") or None,   # tylko przy think=True
        "prompt_tokens": prompt_tokens,              # Ollama: whole prompt (system + fragments + question)
        "answer_tokens": data.get("eval_count") or 0,
        "truncated": data.get("done_reason") == "length",
    }


def generate(question: str, payloads: list[dict], model: str = config.LLM_MODEL,
             url: str = config.OLLAMA_URL, temperature: float = config.LLM_TEMPERATURE,
             num_ctx: int = config.LLM_NUM_CTX, formatter=None, language: str | None = None,
             think: bool = False, prompt_variant: str = "v1", seed: int | None = None) -> dict:
    """Like answer(), but also returns the messages and Ollama's token counts.
    think: włącza rozumowanie qwena; rezerwa na odpowiedź rośnie o LLM_THINK_RESERVE."""
    messages = build_messages(question, payloads, formatter, language, prompt_variant)
    check_prompt_fits(messages, num_ctx, reserve=config.LLM_ANSWER_RESERVE + (config.LLM_THINK_RESERVE if think else 0))
    return {"model": model, "messages": messages, "think": think,
            **chat(messages, model=model, url=url, temperature=temperature, num_ctx=num_ctx, think=think,
                   seed=seed)}


def answer(question: str, payloads: list[dict], **kw) -> str:
    return generate(question, payloads, **kw)["answer"]
