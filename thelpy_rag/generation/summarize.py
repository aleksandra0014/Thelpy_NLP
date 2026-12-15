"""Podsumowanie całej sesji metodą map-reduce (tree summarize).

Chunki nie są wyszukiwane wektorowo — pobieramy wszystkie chunki sesji po metadanych
(session_id, opcjonalnie temat) i układamy po chunk_index.

1. stuff  — cała sesja mieści się w oknie kontekstu: jedno wywołanie LLM.
2. map    — sąsiednie chunki grupowane w bloki mieszczące się w oknie, każdy blok streszczany.
3. reduce — streszczenia cząstkowe łączone; jeśli dalej się nie mieszczą, grupowane i streszczane
            ponownie (kolejny poziom), aż zmieszczą się w jednym, końcowym wywołaniu.
"""
from __future__ import annotations

import time

from qdrant_client import QdrantClient

from .. import config
from ..ingest.chunking import get_llm_tokenizer
from .llm import TEMPLATE_OVERHEAD, chat, check_prompt_fits, format_context, language_name, system_prompt

SEPARATOR = "\n\n---\n\n"
PROMPT_VERSION = "v3"         # v2: brief z kolejnością treści zdań + przypomnienie o długości na końcu wiadomości finału
                             # v3: brief ponad cel -> osobne wywołanie skracające (SHORTEN)
MAX_LEVELS = 6               # bezpiecznik dla reduce hierarchicznego
# długość streszczeń cząstkowych jest proporcjonalna do wejścia (prompt podaje cel w słowach,
# num_predict to tylko bezpiecznik z zapasem — długością steruje prompt, nie ucinanie)
MAP_RATIO = 0.20             # map: streszczenie ~20% tokenów bloku transkryptu
REDUCE_RATIO = 0.50          # reduce: łączy już skrócone streszczenia, więc ściska mniej
MIN_WORDS, MAX_WORDS = 120, 500
TOKENS_PER_WORD = 1.4        # angielski, tokenizer Qwena (przybliżenie)
TOKENS_PER_WORD_OTHER = 2.2  # inne języki (np. polski) - dłuższe słowa, więcej tokenów na słowo
HARD_LIMIT_FACTOR = 2.0      # num_predict = cel × 2 (model nie trzyma się limitów słów dokładnie)
PROMPT_MARGIN = 32           # zapas na rozbieżności tokenizera
MIN_BLOCK_TOKENS = 600       # mniejszy blok nie mieści nawet 3 najkrótszych streszczeń -> reduce nie zbiega

SYSTEM_PROMPT = (
    "You are an assistant summarising psychotherapy session transcripts. "
    "Use only the information in the provided text; do not invent facts or interpret beyond it. "
    "Refer to the source turns in the format [turns X–Y]."
)
# z wymuszonym językiem: nagłówki sekcji i "Not discussed." też mają być przetłumaczone
TRANSLATE_NOTE = " Translate the section headings and fixed phrases given in the instructions into that language too."

MAP_TASK = (
    "Summarise this part of the session (turns {range}) in at most {words} words, as bullet points. Cover: "
    "(1) concrete facts the client shares, (2) their feelings and attitudes, (3) what the therapist does — "
    "questions, reflections, summaries, suggestions, (4) anything agreed or planned. Add turn references."
)
REDUCE_TASK = (
    "Below are chronological partial summaries of consecutive parts of one session (turns {range}). "
    "Merge them into one coherent chronological summary of at most {words} words, without repetition, "
    "keeping the client's facts and feelings, the therapist's interventions, agreements and turn references."
)
FROM_CHUNKS = "Below is the transcript of a psychotherapy session (turns {range}). "
FROM_SUMMARIES = "Below are chronological partial summaries of one psychotherapy session (turns {range}). "
FOCUS_NOTE = "\nPay particular attention to: {focus}."

# nagłówki sekcji wariantu "full" i fraza dla pustej sekcji, per język (wynik language_name);
# język spoza słownika: angielskie nagłówki + TRANSLATE_NOTE (model tłumaczy sam)
SECTIONS = {
    "English": (["Reason for the session", "Main topics", "Client's state and emotions",
                 "Therapist's interventions", "Agreements and next steps"], "Not discussed."),
    "Polish": (["Powód sesji", "Główne tematy", "Stan i emocje klienta",
                "Interwencje terapeuty", "Ustalenia i kolejne kroki"], "Nie poruszono."),
}


def is_polish(lang: str | None) -> bool:
    return (lang or "").lower() in ("polish", "polski")


def final_task(variant: str, lang: str | None) -> str:
    """Instrukcja finału dla wariantu z nagłówkami w danym języku (placeholdery {range}/{words} zostają)."""
    key = "Polish" if is_polish(lang) else (lang if lang in SECTIONS else "English")
    headings, not_discussed = SECTIONS[key]
    task = PL["lengths"][variant] if is_polish(lang) else LENGTHS[variant]["task"]
    return (task.replace("<HEADINGS>", "\n".join(f"## {h}" for h in headings))
            .replace("<NOT_DISCUSSED>", not_discussed))


def final_reminder(variant: str, lang: str | None) -> str:
    """Przypomnienie o długości i formie doklejane na końcu wiadomości finału (po tekście wejściowym)."""
    text = PL["reminders"][variant] if is_polish(lang) else LENGTHS[variant]["reminder"]
    return text.format(words=LENGTHS[variant]["words"])


# warianty końcowego podsumowania: words = cel w prompcie, tokens = twardy limit odpowiedzi (num_predict)
LENGTHS = {
    "full": {
        "words": 600,
        "tokens": max(config.LLM_ANSWER_RESERVE, 1536),
        "task": ("Write the final summary of the session in Markdown, at most {words} words, with these sections "
                 "(use these headings exactly as written):\n<HEADINGS>\n"
                 "Keep turn references. If a section has no information, write '<NOT_DISCUSSED>'"),
        "reminder": "Remember: at most {words} words in total, exactly the five sections with the given headings.",
    },
    "brief": {
        "words": 80,
        # tylko bezpiecznik, nie sterowanie długością: Bielik przekraczał 80 słów tak mocno, że ucinało go i na 400,
        # i na 640 tok (~3 tok/słowo). Ucięty tekst psuje ocenę, za długi mierzy metryka dlugosc (ponad_cel).
        # Tyle co full, więc przy length="all" nie zmniejsza budżetu bloku.
        "tokens": max(config.LLM_ANSWER_RESERVE, 1536),
        "task": ("Write a brief summary of the whole session in 4-5 sentences, at most {words} words in total, as "
                 "plain prose: no headings, no bullet points, no bold text, no turn references. Each sentence covers "
                 "something different: (1) what the client came with and their situation; (2) their main feelings "
                 "and attitude; (3) the most important thread the therapist took up with them and what came of it; "
                 "(4) how the session ended: what was agreed, or that nothing was agreed. Be concise: combine facts "
                 "within a sentence and leave out details and the step-by-step course of the conversation."),
        "reminder": "Remember: at most 5 sentences and {words} words in total, plain prose without headings or lists.",
        "shorten": True,
    },
}

# Skracanie: model czytający całą sesję słabo trzyma się limitu słów (Bielik pisał brief 2–3× za długi),
# a skrócenie krótkiego tekstu do zadanej długości robi dobrze. Wariant z "shorten" ponad cel × tolerancja
# dostaje dodatkowe wywołanie (wejście = jego własny tekst), maks. SHORTEN_MAX_PASSES razy.
SHORTEN_TOLERANCE = 1.2      # brief 80 słów: skracamy dopiero powyżej 96
SHORTEN_MAX_PASSES = 2
SHORTEN_TASK = (
    "Below is a summary of a psychotherapy session (turns {range}). It is too long. Shorten it to at most {words} "
    "words in 4-5 sentences of plain prose: keep why the client came, their main feelings, the most important "
    "thread taken up with the therapist and how the session ended; drop details, examples and repetitions. "
    "Do not add anything that is not in the summary. Output only the shortened summary."
)
SHORTEN_REMINDER = "Remember: at most {words} words and 5 sentences in total. Output only the shortened summary."

# Prompty po polsku (language="pl"): tłumaczenie 1:1 promptów angielskich powyżej (+ language_note),
# używane zamiast nich; logika map-reduce bez zmian.
PL = {
    "system": ("Jesteś asystentem streszczającym transkrypcje sesji psychoterapeutycznych. "
               "Korzystaj wyłącznie z informacji zawartych w przekazanym tekście; nie wymyślaj faktów i nie "
               "interpretuj ponad to, co w nim jest. Odwołuj się do tur źródłowych w formacie [tury X–Y]. "
               "Zawsze pisz po polsku, niezależnie od języka transkrypcji; w oryginalnym języku cytuj transkrypcję "
               "tylko wtedy, gdy przytaczasz ją dosłownie. "
               "Pisz poprawną, naturalną polszczyzną: dbaj o ortografię, polskie znaki, odmianę i składnię; "
               "unikaj kalek z angielskiego i angielskich wtrętów. Nie przepisuj etykiet mówców z transkrypcji "
               "(Therapist:, Client:) — pisz „terapeuta”, „klient”."),
    "map": ("Streść tę część sesji (tury {range}) w maksymalnie {words} słowach, w punktach. Uwzględnij: "
            "(1) konkretne fakty, które przekazuje klient, (2) uczucia i postawy klienta, (3) co robi terapeuta — "
            "pytania, odzwierciedlenia, podsumowania, sugestie, (4) wszystko, co ustalono lub zaplanowano. "
            "Dodaj odwołania do tur."),
    "reduce": ("Poniżej znajdują się chronologiczne streszczenia cząstkowe kolejnych części jednej sesji (tury {range}). "
               "Połącz je w jedno spójne, chronologiczne streszczenie o długości maksymalnie {words} słów, bez powtórzeń, "
               "zachowując fakty i uczucia klienta, interwencje terapeuty, ustalenia oraz odwołania do tur."),
    "from_chunks": "Poniżej znajduje się transkrypcja sesji psychoterapeutycznej (tury {range}). ",
    "from_summaries": "Poniżej znajdują się chronologiczne streszczenia cząstkowe jednej sesji psychoterapeutycznej (tury {range}). ",
    "focus": "\nZwróć szczególną uwagę na: {focus}.",
    "turns_label": "tury",
    "lengths": {
        "full": ("Napisz końcowe podsumowanie sesji w Markdownie, maksymalnie {words} słów, z następującymi sekcjami "
                 "(użyj nagłówków dokładnie w tej postaci):\n<HEADINGS>\n"
                 "Zachowaj odwołania do tur. Jeśli w sekcji nie ma informacji, napisz '<NOT_DISCUSSED>'"),
        "brief": ("Napisz krótkie podsumowanie całej sesji: 4–5 zdań, łącznie maksymalnie {words} słów, zwykłą prozą — "
                  "bez nagłówków, wypunktowań, pogrubień i odwołań do tur. Każde zdanie mówi o czymś innym: "
                  "(1) z czym klient przyszedł i w jakiej jest sytuacji; (2) jego najważniejsze uczucia i postawa; "
                  "(3) najważniejszy wątek, który podjął z nim terapeuta, i co z niego wynikło; (4) jak sesja się "
                  "skończyła: co ustalono albo że niczego nie ustalono. Pisz zwięźle: łącz fakty w jednym zdaniu, "
                  "pomijaj szczegóły i przebieg rozmowy krok po kroku."),
    },
    # przypomnienie doklejane NA KOŃCU wiadomości (po transkrypcji/streszczeniach): małe modele słuchają
    # instrukcji z końca promptu lepiej niż z początku, a długi tekst w środku „zasłania” limit długości
    "reminders": {
        "full": "Pamiętaj: łącznie maksymalnie {words} słów, dokładnie pięć sekcji z podanymi nagłówkami.",
        "brief": "Pamiętaj: maksymalnie 5 zdań i łącznie {words} słów, zwykła proza bez nagłówków i list.",
    },
    "shorten": ("Poniżej znajduje się podsumowanie sesji psychoterapeutycznej (tury {range}). Jest za długie. Skróć je "
                "do maksymalnie {words} słów, w 4–5 zdaniach zwykłej prozy: zachowaj, z czym klient przyszedł, jego "
                "najważniejsze uczucia, najważniejszy wątek podjęty z terapeutą i jak sesja się skończyła; pomiń "
                "szczegóły, przykłady i powtórzenia. Nie dodawaj niczego, czego nie ma w podsumowaniu. "
                "Zwróć wyłącznie skrócone podsumowanie."),
    "shorten_reminder": "Pamiętaj: łącznie maksymalnie {words} słów i 5 zdań. Zwróć wyłącznie skrócone podsumowanie.",
}


# --- pobranie chunków ---------------------------------------------------------
def fetch_chunks(client: QdrantClient, collection: str, flt, page: int = 256,
                 with_vectors: bool = False) -> list[dict]:
    """Wszystkie chunki pasujące do filtra (np. build_filter(session_id=...)), po chunk_index.
    with_vectors: dołącza wektor dense chunka pod kluczem "_dense" (np. do keywordów)."""
    out, offset = [], None
    while True:
        points, offset = client.scroll(collection, scroll_filter=flt, limit=page, offset=offset, with_payload=True,
                                       with_vectors=[config.DENSE_VECTOR] if with_vectors else False)
        for p in points:
            out.append({**p.payload, "_dense": p.vector[config.DENSE_VECTOR]} if with_vectors else p.payload)
        if offset is None:
            break
    return sorted(out, key=lambda p: p["chunk_index"])


# --- pomocnicze ----------------------------------------------------------------
def _turn_bounds(p: dict) -> tuple[str, str]:
    ids = p.get("turn_ids") or [str(p.get("chunk_index"))]
    return str(ids[0]), str(ids[-1])


def _range(items: list[dict]) -> str:
    return f"{items[0]['first']}–{items[-1]['last']}"


def pack(items: list[dict], budget: int) -> list[list[dict]]:
    """Grupuje SĄSIEDNIE elementy w bloki o łącznej liczbie tokenów <= budget, o możliwie równych
    rozmiarach (np. 17+16 zamiast 28+5). Element większy niż budget trafia do osobnego bloku."""
    greedy = _pack_greedy(items, budget)
    biggest = max(it["tokens"] for it in items)
    if len(greedy) < 2 or biggest > budget:
        return greedy
    # najmniejszy limit bloku, przy którym liczba bloków się nie zwiększa (wyszukiwanie binarne)
    lo, hi = biggest, budget
    while lo < hi:
        mid = (lo + hi) // 2
        if len(_pack_greedy(items, mid)) <= len(greedy):
            hi = mid
        else:
            lo = mid + 1
    return _pack_greedy(items, lo)


def _pack_greedy(items: list[dict], budget: int) -> list[list[dict]]:
    groups, cur, used = [], [], 0
    for it in items:
        if cur and used + it["tokens"] > budget:
            groups.append(cur)
            cur, used = [], 0
        cur.append(it)
        used += it["tokens"]
    if cur:
        groups.append(cur)
    return groups


def overlap_warnings(payloads: list[dict]) -> list[str]:
    seen, dup = set(), 0
    for p in payloads:
        for t in p.get("turn_ids") or []:
            dup += t in seen
            seen.add(t)
    return [f"{dup} tur występuje w kilku chunkach (overlap) — streszczenie może je powtarzać; "
            f"użyj strategii bez overlapu"] if dup else []


# --- map-reduce ------------------------------------------------------------------
def summarize(payloads: list[dict], model: str = config.SUMMARY_LLM_MODEL, formatter=None, focus: str | None = None,
              max_block_tokens: int | None = None, num_ctx: int = config.LLM_NUM_CTX,
              length: str = "full", language: str | None = None, think: bool = False, log=None) -> dict:
    """payloads: chunki jednej sesji w kolejności chronologicznej.
    length: "full" (Markdown w sekcjach, ~600 słów), "brief" (3-5 zdań) — patrz LENGTHS — albo "all":
            wspólny map-reduce i osobny finał dla każdego wariantu (wynik w "summaries").
    formatter: payloads -> tekst (domyślnie llm.format_context; z tematami: integration.format_context_with_topics).
    max_block_tokens: zmniejsza budżet bloku (np. żeby wymusić map-reduce do testów).
    language: język streszczeń ("pl", "en", "Polish", ...) — wszystkie kroki map/reduce i finał;
              None = bez wymuszania (model zwykle pisze po angielsku, bo instrukcje są po angielsku).
    think: rozumowanie qwena w każdym wywołaniu; każdy limit odpowiedzi rośnie o LLM_THINK_RESERVE
           (o tyle też maleje budżet bloku), myślenie z kroków trafia do steps[*]["thinking"] / "thinking".
    log: opcjonalna funkcja str -> None (np. print, logger.info) — postęp kolejnych kroków."""
    if not payloads:
        raise ValueError("Brak chunków do podsumowania")
    log = log or (lambda _msg: None)
    t_start = time.perf_counter()
    tok = get_llm_tokenizer()
    fmt = formatter or format_context
    lang = language_name(language)
    pl = is_polish(lang)
    focus_note = (PL["focus"] if pl else FOCUS_NOTE).format(focus=focus) if focus else ""
    if pl:
        system = PL["system"]
        map_task, reduce_task, from_chunks, from_summaries = PL["map"], PL["reduce"], PL["from_chunks"], PL["from_summaries"]
        turns_label = PL["turns_label"]
        shorten_task, shorten_reminder = PL["shorten"], PL["shorten_reminder"]
    else:
        system = system_prompt(SYSTEM_PROMPT, language) + (TRANSLATE_NOTE if lang and lang not in SECTIONS else "")
        map_task, reduce_task, from_chunks, from_summaries = MAP_TASK, REDUCE_TASK, FROM_CHUNKS, FROM_SUMMARIES
        turns_label = "turns"
        shorten_task, shorten_reminder = SHORTEN_TASK, SHORTEN_REMINDER
    tokens_per_word = TOKENS_PER_WORD if lang in (None, "English") else TOKENS_PER_WORD_OTHER
    part_tokens = int(MAX_WORDS * tokens_per_word * HARD_LIMIT_FACTOR) + 64   # maks. limit kroku map/reduce
    think_extra = config.LLM_THINK_RESERVE if think else 0
    finals_cfg = {v: {**cfg, "tokens": max(cfg["tokens"], int(cfg["words"] * tokens_per_word * HARD_LIMIT_FACTOR))}
                  for v, cfg in LENGTHS.items()}

    if length != "all" and length not in LENGTHS:
        raise ValueError(f"Nieznana długość '{length}' — dostępne: {', '.join(LENGTHS)}, all")
    variants = list(LENGTHS) if length == "all" else [length]
    final_tokens = max(finals_cfg[v]["tokens"] for v in variants)

    # budżet na tekst w jednym wywołaniu: okno - najdłuższa odpowiedź (finał albo map/reduce)
    # - prompt systemowy - najdłuższa instrukcja (po wszystkich wariantach finału)
    final_tasks = [prefix + final_task(v, lang) for v in variants for prefix in (from_summaries, from_chunks)]
    longest_task = max((map_task, reduce_task, *final_tasks), key=lambda t: tok.count(t))
    longest_reminder = max((final_reminder(v, lang) for v in variants), key=tok.count)
    overhead = (tok.count(system) + tok.count(longest_task + focus_note) + tok.count("\n\n" + longest_reminder)
                + TEMPLATE_OVERHEAD + PROMPT_MARGIN)
    budget = num_ctx - max(final_tokens, part_tokens) - think_extra - overhead
    if max_block_tokens:
        budget = min(budget, max_block_tokens)
    if budget < MIN_BLOCK_TOKENS:
        raise ValueError(f"Budżet bloku {budget} tokenów jest za mały — minimum {MIN_BLOCK_TOKENS}, żeby blok "
                         f"zmieścił kilka streszczeń (każde ≥ {MIN_WORDS} słów) i reduce zbiegał "
                         f"(num_ctx={num_ctx}, max_block_tokens={max_block_tokens}, think={think})")
    sep = tok.count(SEPARATOR)

    def target(items: list[dict], ratio: float) -> tuple[int, int]:
        """(docelowa liczba słów, twardy limit tokenów odpowiedzi) dla bloku wejść."""
        words = int(sum(it["tokens"] for it in items) * ratio / tokens_per_word)
        words = max(MIN_WORDS, min(MAX_WORDS, words))
        return words, min(part_tokens, int(words * tokens_per_word * HARD_LIMIT_FACTOR) + 64)

    stats = {"llm_calls": 0, "prompt_tokens": 0, "answer_tokens": 0}
    steps: list[dict] = []
    timing = {"last_s": 0.0, "last_truncated": False, "final_s": {}, "final_truncated": {}, "shorten_passes": {},
              "draft_words": {}}   # czasy wywołań LLM: map/reduce w steps[*]["seconds"], finały per wariant

    def call(task: str, items: list[dict], num_predict: int, label: str, words: int,
             reminder: str = "") -> tuple[str, str | None]:
        text = SEPARATOR.join(it["text"] for it in items)
        instruction = task.format(range=_range(items), words=words)
        tail = f"\n\n{reminder}" if reminder else ""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": f"{instruction}{focus_note}\n\n{text}{tail}"}]
        num_predict += think_extra
        est = check_prompt_fits(messages, num_ctx, reserve=num_predict)
        log(f"  {label}: tury {_range(items)}, {len(items)} wejść, ~{est} tok promptu "
            f"(cel ~{words} słów, limit odpowiedzi {num_predict} tok) …")
        t0 = time.perf_counter()
        r = chat(messages, model=model, num_ctx=num_ctx, num_predict=num_predict, think=think)
        timing["last_s"] = time.perf_counter() - t0
        timing["last_truncated"] = bool(r.get("truncated"))
        stats["llm_calls"] += 1
        stats["prompt_tokens"] += r["prompt_tokens"]
        stats["answer_tokens"] += r["answer_tokens"]
        log(f"    gotowe w {time.perf_counter() - t0:.1f} s: prompt {r['prompt_tokens']} tok, "
            f"odpowiedź {r['answer_tokens']} tok / {len(r['answer'].split())} słów"
            + ("  [OBCIĘTA]" if r.get("truncated") else ""))
        if r.get("truncated"):
            out["warnings"].append(f"Odpowiedź dla tur {_range(items)} obcięta na limicie {num_predict} tokenów")
        return r["answer"].strip(), r.get("thinking")

    def finals(prefix: str, items: list[dict]) -> dict[str, str]:
        """Finał dla każdego wariantu z tych samych wejść (całego transkryptu albo streszczeń)."""
        res = {}
        for v in variants:
            res[v], thinking = call(prefix + final_task(v, lang), items, finals_cfg[v]["tokens"], f"finał ({v})",
                                    LENGTHS[v]["words"], reminder=final_reminder(v, lang))
            final_s = timing["last_s"]
            target_words = LENGTHS[v]["words"]
            timing["draft_words"][v] = len(res[v].split())
            passes = 0
            # skracanie: wejście = sam szkic, zakres tur jak całej sesji
            while (LENGTHS[v].get("shorten") and passes < SHORTEN_MAX_PASSES
                   and len(res[v].split()) > target_words * SHORTEN_TOLERANCE):
                passes += 1
                log(f"  {v}: {len(res[v].split())} słów > cel {target_words} — skracanie ({passes}/{SHORTEN_MAX_PASSES})")
                draft = {"text": res[v], "first": items[0]["first"], "last": items[-1]["last"]}
                res[v], _ = call(shorten_task, [draft], finals_cfg[v]["tokens"], f"skracanie ({v})", target_words,
                                 reminder=shorten_reminder.format(words=target_words))
                final_s += timing["last_s"]
            timing["shorten_passes"][v] = passes
            timing["final_s"][v] = round(final_s, 2)   # finał + skracanie
            timing["final_truncated"][v] = timing["last_truncated"]
            if thinking:
                out["thinking"][v] = thinking
        return res

    def done(method: str, levels: int, summaries: dict[str, str]) -> dict:
        log(f"Gotowe: {method}, poziomy={levels}, wywołania LLM={stats['llm_calls']}, "
            f"tokeny prompt/odpowiedź={stats['prompt_tokens']}/{stats['answer_tokens']}, "
            f"czas {time.perf_counter() - t_start:.1f} s")
        summary = summaries[variants[0]] if len(variants) == 1 else None
        map_reduce_s = round(sum(st["seconds"] for st in steps), 2)
        return {**out, "method": method, "levels": levels, **stats, "summary": summary,
                "summaries": summaries, "steps": steps,
                # czas wariantu osobno = wspólny map-reduce + jego finał (tyle trwałoby zapytanie o sam ten wariant)
                "timing": {"total_s": round(time.perf_counter() - t_start, 2), "map_reduce_s": map_reduce_s,
                           "final_s": timing["final_s"], "final_truncated": timing["final_truncated"],
                           "shorten_passes": timing["shorten_passes"], "draft_words": timing["draft_words"],
                           "variant_s": {v: round(map_reduce_s + f, 2) for v, f in timing["final_s"].items()}}}

    def item(text: str, first: str, last: str) -> dict:
        return {"text": text, "first": first, "last": last, "tokens": tok.count(text) + sep}

    items = [item(fmt([p]), *_turn_bounds(p)) for p in payloads]
    out = {"model": model, "prompt_version": PROMPT_VERSION, "length": length, "language": lang, "think": think, "thinking": {}, "n_chunks": len(payloads), "turn_range": _range(items),
           "block_budget": budget, "warnings": overlap_warnings(payloads)}

    total = sum(it["tokens"] for it in items)
    log(f"Podsumowanie: {len(items)} chunków (tury {out['turn_range']}), ~{total} tok tekstu, "
        f"budżet bloku {budget} tok, model {model}")
    for w in out["warnings"]:
        log(f"  UWAGA: {w}")

    # 1. stuff: wszystko w jednym oknie
    if total <= budget:
        log("Tryb stuff: cała sesja mieści się w jednym wywołaniu")
        return done("stuff", 0, finals(from_chunks, items))

    # 2-3. map, potem reduce hierarchiczny
    level = 0
    while True:
        groups = pack(items, budget)
        if level > 0 and len(groups) == 1:
            break
        if level > 0 and len(items) <= 2:   # nie mieszczą się w budżecie bloku, ale finał i tak je połączy
            break                           # (check_prompt_fits pilnuje okna num_ctx)
        if level > 0 and len(groups) == len(items):     # brak postępu: łącz parami
            groups = [items[i:i + 2] for i in range(0, len(items), 2)]
        if level >= MAX_LEVELS:
            raise ValueError(f"Reduce nie zbiegł po {MAX_LEVELS} poziomach — zwiększ max_block_tokens")
        task, name, ratio = (map_task, "map", MAP_RATIO) if level == 0 else (reduce_task, "reduce", REDUCE_RATIO)
        log(f"Poziom {level} ({name}): {len(items)} wejść -> {len(groups)} bloków "
            f"[{', '.join(str(len(g)) for g in groups)}]")
        new = []
        for i, g in enumerate(groups, 1):
            words, limit = target(g, ratio)
            s, thinking = call(task, g, limit, f"{name} {i}/{len(groups)}", words)
            rng = _range(g)
            steps.append({"level": level, "turn_range": rng, "n_inputs": len(g), "target_words": words,
                          "words": len(s.split()), "seconds": round(timing["last_s"], 2), "summary": s, **({"thinking": thinking} if thinking else {})})
            new.append(item(f"[{turns_label} {rng}]\n{s}", g[0]["first"], g[-1]["last"]))
        items, level = new, level + 1

    log(f"Finał: łączenie {len(items)} streszczeń (~{sum(it['tokens'] for it in items)} tok)")
    return done("map_reduce", level, finals(from_summaries, items))
