"""Strategie chunkingu.

1. fixed_tokens  — baseline: cały transkrypt sklejony w jeden tekst i cięty co `size`
   tokenów (z opcjonalnym overlapem). Granice tur i mówiących są ignorowane, ale
   metadane (turn_ids, mówiący, czasy) są odtwarzane z pozycji znaków.
2. turn_window   — okno N kolejnych tur; żadna wypowiedź nie jest przecinana.
3. turn_budget   — całe tury doklejane, dopóki chunk mieści się w `max_tokens`
   (opcjonalny overlap: cofnięcie o całe tury sumujące się do ~`overlap_tokens`).
4. topic_segments — ciągi tur o tym samym temacie `main` (z pola `topics` w pliku sesji);
   segmenty < `min_tokens` łączone z krótszym sąsiadem, > `max_tokens` dzielone po turach.

Każdy chunk ma w `extra["char_span"]` pozycję swojego tekstu w `render_session(session)[0]`
(potrzebne do late chunkingu).
"""
from __future__ import annotations

import re
import warnings
from functools import lru_cache

from .. import config
from ..schema import Chunk, Session, Turn

ROLE_LABELS = {"therapist": "Therapist", "client": "Client", "patient": "Client"}


def render_turn(turn: Turn) -> str:
    label = ROLE_LABELS.get((turn.speaker_role or "").lower(), turn.speaker_role or turn.speaker_id)
    return f"{label}: {turn.text}"
# Każda wypowiedź dostaje przed sobą etykietę mówiącego: Therapist: How do you react to those calls from your mum?



# --- tokenizer ---------------------------------------------------------------
class Tokenizer:
    """Tokenizer modelu (HF `tokenizers`) z fallbackiem na podział regexem."""

    def __init__(self, name: str):
        self.name = name
        self._tok = None
        try:
            from tokenizers import Tokenizer as HFTokenizer
            self._tok = HFTokenizer.from_pretrained(name)
        except Exception as e:  # brak sieci / pakietu
            warnings.warn(f"Nie wczytano tokenizera {name} ({e}); liczę tokeny regexem — "
                          f"rozmiary chunków będą przybliżone.")

    @property
    def exact(self) -> bool:
        return self._tok is not None

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Pozycje znakowe kolejnych tokenów."""
        if self._tok is not None:
            return list(self._tok.encode(text, add_special_tokens=False).offsets)
        return [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]

    # tekst:   "Klient: nie śpię"
    # tokeny:  [Kl][ient][:][ nie][ ś][pi][ę]
    # offsets: [(0,2),(2,6),(6,7),(7,11),(11,13),(13,15),(15,16)]

    def count(self, text: str) -> int:
        return len(self.offsets(text))


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    return Tokenizer(config.TOKENIZER_NAME)


@lru_cache(maxsize=None)
def get_llm_tokenizer() -> Tokenizer:
    """Tokenizer modelu LLM (LLM_TOKENIZER_NAME) — do liczenia promptu względem num_ctx."""
    return Tokenizer(config.LLM_TOKENIZER_NAME)


# --- wspólne -----------------------------------------------------------------
def _unique(seq):
    return list(dict.fromkeys(x for x in seq if x))


def render_session(session: Session) -> tuple[str, list[tuple[int, int]]]:
    """Cały transkrypt jako tekst (tury rozdzielone "\n") + pozycje znakowe każdej tury."""
    parts, spans, pos = [], [], 0
    for t in session.turns:
        s = render_turn(t)
        parts.append(s)
        spans.append((pos, pos + len(s)))
        pos += len(s) + 1  # +1 za "\n"
    return "\n".join(parts), spans


def _make_chunk(session: Session, strategy: str, index: int, text: str,
                turns: list[Turn], n_tokens: int, char_span: tuple[int, int] | None = None) -> Chunk:
    starts = [t.start for t in turns if t.start is not None]
    ends = [t.end for t in turns if t.end is not None]
    return Chunk(
        chunk_id=f"{session.session_id}::{strategy}::{index:04d}",
        session_id=session.session_id,
        chunk_index=index,
        strategy=strategy,
        text=text,
        turn_ids=[t.turn_id for t in turns],
        speaker_ids=_unique(t.speaker_id for t in turns),
        speaker_roles=_unique(t.speaker_role for t in turns),
        start_seconds=min(starts) if starts else None,
        end_seconds=max(ends) if ends else None,
        n_tokens=n_tokens,
        extra={"char_span": list(char_span)} if char_span else {},
    )


def _turn_chunk(session: Session, strategy: str, index: int, turns: list[Turn],
                spans: list[tuple[int, int]], i0: int, i1: int, tok: "Tokenizer") -> Chunk:
    """Chunk z tur [i0, i1) — tekst = wycinek render_session, więc char_span jest dokładny."""
    window = turns[i0:i1]
    text = "\n".join(render_turn(t) for t in window)
    return _make_chunk(session, strategy, index, text, window, tok.count(text),
                       (spans[i0][0], spans[i1 - 1][1]))


# --- 1. stały rozmiar tokenów -------------------------------------------------
def chunk_fixed_tokens(session: Session, strategy: str, size: int, overlap: int = 0) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap musi być w przedziale [0, size)")
    tok = get_tokenizer()

    # sklejamy tury i zapamiętujemy, gdzie w tekście leży każda z nich
    full, spans = render_session(session)

    offs = tok.offsets(full)
    step = size - overlap
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(offs), step)):
        window = offs[start:start + size]
        c0, c1 = window[0][0], window[-1][1]
        raw = full[c0:c1]
        c0 += len(raw) - len(raw.lstrip())
        c1 -= len(raw) - len(raw.rstrip())
        text = full[c0:c1]
        turns = [t for t, (a, b) in zip(session.turns, spans) if a < c1 and b > c0]
        chunks.append(_make_chunk(session, strategy, i, text, turns, len(window), (c0, c1)))
        if start + size >= len(offs):
            break
    return chunks


# --- 2. okno N tur --------------------------------------------------------------
def chunk_turn_window(session: Session, strategy: str, n_turns: int, overlap_turns: int = 0) -> list[Chunk]:
    if not 0 <= overlap_turns < n_turns:
        raise ValueError("overlap_turns musi być w przedziale [0, n_turns)")
    tok = get_tokenizer()
    step = n_turns - overlap_turns
    turns = session.turns
    _, spans = render_session(session)
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(turns), step)):
        end = min(start + n_turns, len(turns))
        chunks.append(_turn_chunk(session, strategy, i, turns, spans, start, end, tok))
        if start + n_turns >= len(turns):
            break
    return chunks


# --- 3. całe tury do budżetu tokenów -------------------------------------------------
def _turn_costs(turns: list[Turn], tok: "Tokenizer") -> list[int]:
    """Tokeny każdej tury (+1 za "\n" łączący tury), żeby suma nie zaniżała długości chunka."""
    return [tok.count(render_turn(t)) + 1 for t in turns]


def _pack(costs: list[int], max_tokens: int, overlap_tokens: int = 0) -> list[tuple[int, int]]:
    """Zakresy [i0, i1) tur: dokładamy tury, dopóki suma <= max_tokens (tura > max_tokens = osobny chunk).
    Overlap: następny chunk zaczyna się od najwcześniejszej tury, od której ogon poprzedniego
    sumuje się do <= overlap_tokens (zawsze z postępem o co najmniej jedną turę)."""
    ranges, start, n = [], 0, len(costs)
    while start < n:
        end, total = start, 0
        while end < n and (end == start or total + costs[end] <= max_tokens):
            total += costs[end]
            end += 1
        ranges.append((start, end))
        if end >= n:
            break
        nxt, tail = end, 0
        while overlap_tokens and nxt - 1 > start and tail + costs[nxt - 1] <= overlap_tokens:
            nxt -= 1
            tail += costs[nxt]
        start = nxt
    return ranges


def chunk_turn_budget(session: Session, strategy: str, max_tokens: int, overlap_tokens: int = 0) -> list[Chunk]:
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens musi być w przedziale [0, max_tokens)")
    tok = get_tokenizer()
    turns = session.turns
    _, spans = render_session(session)
    ranges = _pack(_turn_costs(turns, tok), max_tokens, overlap_tokens)
    return [_turn_chunk(session, strategy, i, turns, spans, a, b, tok) for i, (a, b) in enumerate(ranges)]


# --- 4. segmenty tematyczne ------------------------------------------------------------
def turn_main_topics(raw_session: dict) -> dict[str, str]:
    """{turn_id: main} z pola "topics" tur w pliku sesji; przy kilku częściach — main części z największym "words"."""
    out = {}
    for i, t in enumerate(raw_session.get("turns", [])):
        parts = t.get("topics") or []
        if parts:
            best = max(parts, key=lambda p: p.get("words") or 0)
            out[t.get("turn_id") or f"T{i + 1:03d}"] = best.get("main") or "none"
    return out


def _split_even(costs: list[int], max_tokens: int) -> list[tuple[int, int]]:
    """Dzieli ciąg tur na ceil(suma/max) możliwie równych części, każda <= max_tokens (o ile tura się mieści)."""
    total = sum(costs)
    if total <= max_tokens:
        return [(0, len(costs))]
    parts = -(-total // max_tokens)
    target = total / parts
    ranges, start, acc, cum = [], 0, 0, 0
    for i, c in enumerate(costs):
        # granica przed turą i, gdy jej środek wypada za kolejnym celem (j * target) albo brakuje miejsca
        goal = target * (len(ranges) + 1)
        if i > start and (acc + c > max_tokens or (cum + c / 2 > goal and len(ranges) < parts - 1)):
            ranges.append((start, i))
            start, acc = i, 0
        acc += c
        cum += c
    ranges.append((start, len(costs)))
    return ranges


def topic_segments(turns: list[Turn], costs: list[int], turn_main: dict[str, str],
                   min_tokens: int) -> list[list]:
    """Segmenty [i0, i1, tokeny, [tematy]] po zmianie tematu main; krótkie (< min_tokens) łączone z krótszym sąsiadem."""
    segs: list[list] = []
    for i, (t, c) in enumerate(zip(turns, costs)):
        main = turn_main.get(t.turn_id, "none")
        if segs and segs[-1][3][-1] == main:
            segs[-1][1] = i + 1
            segs[-1][2] += c
        else:
            segs.append([i, i + 1, c, [main]])
    while len(segs) > 1:
        j = min(range(len(segs)), key=lambda x: segs[x][2])
        if segs[j][2] >= min_tokens:
            break
        if j == 0:
            o = 1
        elif j == len(segs) - 1:
            o = j - 1
        else:
            o = j - 1 if segs[j - 1][2] <= segs[j + 1][2] else j + 1
        a, b = sorted((j, o))
        merged = [segs[a][0], segs[b][1], segs[a][2] + segs[b][2], segs[a][3] + segs[b][3]]
        segs[a:b + 1] = [merged]
    return segs


def chunk_topic_segments(session: Session, strategy: str, max_tokens: int, min_tokens: int,
                         turn_main: dict[str, str] | None) -> list[Chunk]:
    if not turn_main:
        raise ValueError(f"Strategia {strategy} wymaga tematów tur (pole 'topics' w pliku sesji)")
    tok = get_tokenizer()
    turns = session.turns
    _, spans = render_session(session)
    costs = _turn_costs(turns, tok)
    chunks: list[Chunk] = []
    for s0, s1, _, mains in topic_segments(turns, costs, turn_main, min_tokens):
        label = max(set(mains), key=lambda m: sum(costs[i] for i in range(s0, s1)
                                                  if turn_main.get(turns[i].turn_id, "none") == m))
        for a, b in _split_even(costs[s0:s1], max_tokens):
            c = _turn_chunk(session, strategy, len(chunks), turns, spans, s0 + a, s0 + b, tok)
            c.extra["segment_topic"] = label
            chunks.append(c)
    return chunks


# --- dispatcher --------------------------------------------------------------------
def chunk_session(session: Session, strategy: str, turn_main: dict[str, str] | None = None) -> list[Chunk]:
    """turn_main ({turn_id: main}) potrzebne tylko dla strategii topic_segments."""
    cfg = dict(config.STRATEGIES[strategy])
    kind = cfg.pop("type")
    if kind == "fixed_tokens":
        return chunk_fixed_tokens(session, strategy, **cfg)
    if kind == "turn_window":
        return chunk_turn_window(session, strategy, **cfg)
    if kind == "turn_budget":
        return chunk_turn_budget(session, strategy, **cfg)
    if kind == "topic_segments":
        return chunk_topic_segments(session, strategy, turn_main=turn_main, **cfg)
    raise ValueError(f"Nieznany typ strategii: {kind}")
