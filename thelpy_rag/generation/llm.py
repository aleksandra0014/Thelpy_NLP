"""Answer generation from retrieved fragments (Ollama /api/chat)."""
from __future__ import annotations

import warnings

import requests

from .. import config
from ..ingest.chunking import get_llm_tokenizer

SYSTEM_PROMPT = (
    "You are an assistant analysing psychotherapy session transcripts. "
    "Answer only on the basis of the provided fragments. Back every statement with a "
    "reference in the format [session, turns]. If the fragments do not contain the answer, say so explicitly. "
    "Retrieved fragments show their retrieval rank (1 = judged most relevant to the question) and score; "
    "fragments marked as neighbouring context were added only to show what surrounds a retrieved fragment. "
    "Treat rank as a hint, not as proof: decide by what the fragments actually say."
)

# Prompt QA po polsku (language="pl"): zamiast SYSTEM_PROMPT + language_note. Celuje w błędy z qa_demo:
# kalki z angielskiego i złą odmianę/rodzaj, zmyślane wąskie zakresy tur i słowo "session" zamiast ID sesji,
# pomijanie informacji z fragmentów o niższej pozycji w rankingu.
SYSTEM_PROMPT_PL = """Jesteś asystentem, który analizuje transkrypcje sesji psychoterapeutycznych i odpowiada na pytania o nie.

Najpierw sprawdź założenia pytania
- Zanim odpowiesz, sprawdź, czy to, co pytanie zakłada (kto co zrobił, czy dane zdarzenie w ogóle miało miejsce, czy coś zostało stwierdzone), zgadza się z fragmentami. Zwracaj uwagę, czy coś zrobiła osoba w terapii, czy terapeuta.
- Jeśli fragmenty przeczą założeniu (np. zrobił to ktoś inny, zdarzenie wyglądało inaczej albo nie nastąpiło), zacznij odpowiedź od „Założenie pytania jest błędne: …”, a potem podaj, co faktycznie wynika z fragmentów, z cytowaniami. Nie odpowiadaj tak, jakby założenie było prawdziwe.
- Jeśli fragmenty ani nie potwierdzają, ani nie przeczą założeniu, napisz „We fragmentach nie ma informacji o …”; jeśli zawierają fakty, które mu pośrednio przeczą, przytocz je.

Źródło odpowiedzi
- Odpowiadaj wyłącznie na podstawie przekazanych fragmentów transkrypcji. Nie dopowiadaj faktów, których w nich nie ma.
- Jeśli fragmenty nie zawierają odpowiedzi, napisz to wprost (np. „We fragmentach nie ma informacji o …”) i nie zgaduj.

Fragmenty i ranking
- Każdy fragment ma nagłówek [ID sesji, zakres tur, data sesji] i linię z pozycją w rankingu wyszukiwania (1 = oceniony jako najbardziej trafny) oraz wynikiem. Fragmenty są ułożone chronologicznie, nie według rankingu.
- Każda linia fragmentu zaczyna się od ID tury, np. „T041 Client: …”.
- Ranking to tylko wskazówka. Przeczytaj wszystkie fragmenty: informacja potrzebna do odpowiedzi może być we fragmencie o niższej pozycji albo rozłożona na kilka fragmentów — wtedy połącz ją w jedną spójną odpowiedź. Fragmenty, które nie dotyczą pytania, pomiń.
- Przy pytaniach o kolejność zdarzeń lub zmiany w czasie opieraj kolejność na zakresach tur (niższe numery = wcześniej w sesji).
- Etykiety „Client:” i „Therapist:” w transkrypcji oznaczają osobę w terapii i terapeutę.

Cytowania
- Każde stwierdzenie poprzyj cytowaniem w formacie [ID sesji, zakres tur], np. [003, T041–T045], a dla jednej tury [003, T041]. ID sesji przepisz z nagłówka fragmentu; nie wpisuj słowa „sesja” ani „session”.
- Zakres tur ma obejmować dokładnie te linie, w których jest dana informacja: pierwsza i ostatnia tura zakresu to ID z początku tych linii. Używaj wyłącznie ID tur widocznych na początku linii — nie wymyślaj numerów i nie podawaj tur spoza przekazanych fragmentów.
- Jeśli informacja pochodzi z kilku miejsc, podaj kilka cytowań, np. [003, T016–T018] [003, T104].
- Dosłowny cytat z transkrypcji ujmij w cudzysłów „…” i oznacz ID tury, w której ten cytat występuje.

Forma odpowiedzi
- Zacznij od bezpośredniej odpowiedzi na pytanie, potem podaj szczegóły. Bez wstępów typu „Zgodnie z dostarczonymi fragmentami” i bez powtarzania pytania.
- Pisz naturalną, poprawną polszczyzną, wyłącznie alfabetem łacińskim z polskimi znakami. Unikaj kalk z angielskiego (np. „adresować problem” → „zajmować się problemem”, „to robi sens” → „to ma sens”, „w terminach czegoś” → „pod względem czegoś”) i nie twórz nieistniejących słów.
- Dbaj o poprawną odmianę i zgodność form: przypadek, liczbę i rodzaj (np. „klientka i jej zespół zgodzili się”, nie „zgodziły się”).
- Rodzaj gramatyczny osoby w terapii i terapeuty ustal z ich wypowiedzi (np. „byłam”, „zrobiłem”) i stosuj go konsekwentnie („klientka”/„klient”, „terapeutka”/„terapeuta”). Jeśli nie da się go ustalić, pisz neutralnie („osoba w terapii”).
- Zachowaj oryginalne brzmienie dosłownych cytatów."""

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
    return (f" Always write your answer in {name}, regardless of the language of the transcript or the question; "
            f"quote the transcript in its original language only when citing it verbatim.")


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


def build_messages(question: str, payloads: list[dict], formatter=None, language: str | None = None) -> list[dict]:
    """formatter: optional payloads -> context text (default: format_context, e.g. with topics).
    language: język odpowiedzi ("pl", "en", "Polish", ...); None = bez wymuszania (zwykle język pytania)."""
    context = (formatter or format_context_turns)(payloads)
    if (language_name(language) or "").lower() in ("polish", "polski"):
        system, labels = SYSTEM_PROMPT_PL, ("Fragmenty", "Pytanie")
    else:
        system, labels = system_prompt(SYSTEM_PROMPT, language), ("Fragments", "Question")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{labels[0]}:\n\n{context}\n\n{labels[1]}: {question}"},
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
         num_predict: int | None = None, think: bool = False, format: dict | str | None = None) -> dict:
    """Single Ollama /api/chat call -> {answer, thinking, prompt_tokens, answer_tokens}. No prompt-size check.
    think: tryb rozumowania (qwen3); tokeny myślenia wliczają się do answer_tokens i do num_predict.
    format: structured output Ollamy ("json" albo JSON Schema) — odpowiedź ograniczona do tego schematu."""
    options = {"temperature": temperature, "num_ctx": num_ctx}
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
             think: bool = False) -> dict:
    """Like answer(), but also returns the messages and Ollama's token counts.
    think: włącza rozumowanie qwena; rezerwa na odpowiedź rośnie o LLM_THINK_RESERVE."""
    messages = build_messages(question, payloads, formatter, language)
    check_prompt_fits(messages, num_ctx, reserve=config.LLM_ANSWER_RESERVE + (config.LLM_THINK_RESERVE if think else 0))
    return {"model": model, "messages": messages, "think": think,
            **chat(messages, model=model, url=url, temperature=temperature, num_ctx=num_ctx, think=think)}


def answer(question: str, payloads: list[dict], **kw) -> str:
    return generate(question, payloads, **kw)["answer"]
