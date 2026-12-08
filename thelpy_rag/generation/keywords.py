"""Keywordy sesji bez LLM — dwie metody, obie na wektorach chunków już zapisanych w Qdrant.

A. Słownik (data/keywords.yaml): dla każdego hasła dwa sygnały
   1. leksykalny  — czy hasło/alias pada dosłownie (po stemmingu: "drinks" == "drink"),
   2. znaczeniowy — cosinus embeddingu hasła z embeddingiem każdego chunka, znormalizowany
                    (patrz semantic_scores), agregowany po najlepszych chunkach.
B. Wolne frazy (KeyBERT-style): n-gramy z wypowiedzi klienta, ranking po podobieństwie do
   wektora sesji (średnia wektorów chunków) + MMR dla różnorodności.
C. (opcjonalnie, llm=True) hybryda: kandydaci z A i B z cytatami i turami -> LLM wybiera do N tematów,
   scala odmiany/duplikaty i nadaje etykiety; temat bez numerów kandydatów z listy jest odrzucany,
   a tury i liczby wystąpień liczy kod, nie LLM.

Język sesji (language="pl" / "en" / None = wykryj) wybiera stemmer, stopwords, wtrącenia i tekst
hasła do embeddingu (patrz LANGS).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
import yaml

from .. import config
from ..prompts import prompts
from .llm import PromptTooLongError, chat, check_prompt_fits
from ..embeddings.sparse import ENGLISH_STOPWORDS, POLISH_STOPWORDS, TOKEN_RE, detect_language, get_stemmer

# wtrącenia rozmowy, które nie są keywordami (dokładane do stopwords przy wolnych frazach)
FILLERS_EN = set("""
yes yeah yep nope no okay ok alright right well um uh huh mm hmm mhm oh ah eh
suppose guess kinda sorta dunno gonna wanna gotta cause cos stuff thing things something anything
everything nothing maybe quite pretty actually obviously basically really just like know think mean
kind sort said say saying says tell told got get getting go going goes went come coming want lot
bit little bad good sure probably definitely exactly totally crosstalk inaudible laughs laughing
sounds sound way time times day today people person doesn don didn isn wasn aren ll ve re
""".split())
FILLERS_PL = set("""
tak nie no noo dobrze okej ok aha acha mhm yhm hmm eee yyy ehm właśnie jakby znaczy wiesz wie pan pani
pewnie chyba może raczej trochę bardzo naprawdę faktycznie generalnie ogólnie jakoś jakiś jakaś jakieś
coś cośtam czegoś czymś nic niczego wszystko wszystkiego wszyscy ktoś kogoś zawsze nigdy czasem czasami
teraz wtedy potem później tutaj tam taki taka takie takiego tego temu tym tych mój moja moje mojego mnie
mówię mówi mówisz mówił mówiła powiedział powiedziała powiedzieć wiem wiesz wiedzieć myślę myśli myślisz
mieć miał miała mają mamy macie robię robi zrobić robić idzie było będzie byłem byłam jestem jesteś są
dzień dni czas razy raz ludzie człowiek rzecz rzeczy sprawa sprawy sposób kurczę śmiech niezrozumiałe
prostu jednak jeśli jeżeli sobie siebie niego niej nim nią jemu wiele więcej mniej coraz kiedyś zawsze
gdzieś dlatego bo bym byś było by może można trzeba musi muszę chcę chce chciał chciała zaczął zaczęła
też także jeszcze już tylko nawet ponieważ chociaż albo czyli właściwie naprawdę ten ta to ci te tamten
""".split())


@dataclass(frozen=True)
class Lang:
    code: str
    stemmer: str                 # nazwa algorytmu Snowball
    stopwords: frozenset
    template: str                # dodatkowy tekst hasła — kontekst zdania stabilizuje embedding
    use_key: bool                # nazwa hasła do embeddingu: klucz z YAML (po polsku) zamiast label (po angielsku)


LANGS = {
    "en": Lang("en", "english", frozenset(ENGLISH_STOPWORDS | FILLERS_EN), "The client talks about {}.", False),
    "pl": Lang("pl", "polish", frozenset(POLISH_STOPWORDS | FILLERS_PL), "Klient mówi o temacie: {}.", True),
}
LANG_ALIASES = {"english": "en", "angielski": "en", "polish": "pl", "polski": "pl"}
DEFAULT_LANG = "en"


def resolve_lang(language: str | None, texts: list[str] | None = None) -> Lang:
    """"pl" / "Polish" / "polski" -> LANGS["pl"]; None -> wykrycie z texts (albo DEFAULT_LANG)."""
    if language and language.strip():
        code = language.strip().lower()
        code = LANG_ALIASES.get(code, code)
        if code not in LANGS:
            raise ValueError(f"Keywordy: nieobsługiwany język {language!r}, dostępne: {', '.join(LANGS)}")
        return LANGS[code]
    return LANGS[detect_language(texts) if texts else DEFAULT_LANG]


CLIENT_ROLES = ("Client:", "Patient:")
LINE_RE = re.compile(r"^([A-Z][\w ]{0,20}):\s?", re.MULTILINE)


@dataclass
class Keyword:
    key: str
    category: str
    label: str
    aliases: list[str] = field(default_factory=list)
    desc: str | None = None

    def texts(self, lang: Lang = LANGS[DEFAULT_LANG]) -> list[str]:
        """Teksty, których embeddingi uśredniamy w jeden wektor hasła (nazwa w języku sesji)."""
        name = self.key if lang.use_key else self.label
        out = [name, lang.template.format(name), *self.aliases]
        return out + ([self.desc] if self.desc else [])


# --- słownik ----------------------------------------------------------------------
def load_vocab(path: str | Path = config.KEYWORDS_FILE) -> list[Keyword]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    vocab = []
    for category, items in data.items():
        for key, v in (items or {}).items():
            v = v or {}
            vocab.append(Keyword(key=str(key), category=str(category), label=str(v.get("label") or key),
                                 aliases=[str(a) for a in v.get("aliases") or []], desc=v.get("desc")))
    if not vocab:
        raise ValueError(f"Słownik {path} jest pusty")
    return vocab


_stemmers: dict[str, object] = {}


def terms(text: str, lang: Lang = LANGS[DEFAULT_LANG]) -> list[str]:
    """Tokeny po stemmingu języka sesji, BEZ usuwania stopwords (żeby frazy typu "split up" dało się dopasować)."""
    if lang.stemmer not in _stemmers:
        _stemmers[lang.stemmer] = get_stemmer(lang.stemmer)
    stemmer, toks = _stemmers[lang.stemmer], TOKEN_RE.findall(text.lower())
    return stemmer.stemWords(toks) if stemmer else toks


def count_phrase(tokens: list[str], phrase: tuple[str, ...]) -> int:
    n = len(phrase)
    return sum(tuple(tokens[i:i + n]) == phrase for i in range(len(tokens) - n + 1)) if n else 0


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


_vocab_cache: dict[str, np.ndarray] = {}


def vocab_matrix(vocab: list[Keyword], embedder, lang: Lang = LANGS[DEFAULT_LANG]) -> np.ndarray:
    """Macierz K×D: wektor hasła = znormalizowana średnia embeddingów jego tekstów.
    Cache w pamięci i na dysku (data/keyword_cache/), klucz = treść słownika (w wersji języka) + model."""
    texts = [k.texts(lang) for k in vocab]
    key = hashlib.md5((repr(texts) + embedder.model).encode()).hexdigest()[:12]
    if key in _vocab_cache:
        return _vocab_cache[key]
    path = config.PROJECT_ROOT / "data" / "keyword_cache" / f"vocab_{key}.npy"
    if path.exists():
        mat = np.load(path)
    else:
        flat = [t for ts in texts for t in ts]
        emb = _normalize(np.array(embedder.embed_documents(flat), dtype=np.float32))
        rows, i = [], 0
        for ts in texts:
            rows.append(emb[i:i + len(ts)].mean(axis=0))
            i += len(ts)
        mat = _normalize(np.stack(rows))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, mat)
    _vocab_cache[key] = mat
    return mat


# --- pomocnicze: chunki ------------------------------------------------------------
def chunk_vectors(payloads: list[dict]) -> np.ndarray:
    if any("_dense" not in p for p in payloads):
        raise ValueError("Chunki bez wektorów — pobierz je przez fetch_chunks(..., with_vectors=True)")
    return _normalize(np.array([p["_dense"] for p in payloads], dtype=np.float32))


def turn_ranges(payloads: list[dict]) -> list[str]:
    """Zakresy tur sąsiednich chunków sklejone: [T001–T008, T009–T016] -> T001–T016."""
    out: list[list] = []
    for p in payloads:
        ids = p.get("turn_ids") or [str(p["chunk_index"])]
        if out and out[-1][2] == p["chunk_index"] - 1:
            out[-1][1], out[-1][2] = ids[-1], p["chunk_index"]
        else:
            out.append([ids[0], ids[-1], p["chunk_index"]])
    return [a if a == b else f"{a}–{b}" for a, b, _ in out]


def speaker_text(payload: dict, roles: tuple[str, ...] | None) -> str:
    """Tekst chunka; z roles tylko wypowiedzi tych mówiących (linie "Client: ...")."""
    text = payload["text"]
    if not roles:
        return LINE_RE.sub("", text)
    parts, keep = [], False
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if m:
            keep = f"{m.group(1)}:" in roles
            line = line[m.end():]
        if keep:
            parts.append(line)
    return "\n".join(parts)


def background_vectors(client, collection: str, limit: int = 2000) -> np.ndarray:
    """Wektory dense do `limit` chunków całej kolekcji (wszystkie sesje) — tło do normalizacji."""
    vecs, offset = [], None
    while len(vecs) < limit:
        points, offset = client.scroll(collection, limit=min(256, limit - len(vecs)), offset=offset,
                                       with_payload=False, with_vectors=[config.DENSE_VECTOR])
        vecs.extend(p.vector[config.DENSE_VECTOR] for p in points)
        if offset is None:
            break
    return _normalize(np.array(vecs, dtype=np.float32)) if vecs else np.zeros((0, 0), dtype=np.float32)


# --- A. słownik ----------------------------------------------------------------------
MIN_STEM = 4    # krótszy rdzeń jednowyrazowego aliasu -> tylko dosłownie (pl: "wine"->"win" łapałby "wina")


def alias_phrases(aliases: list[str], lang: Lang) -> set[tuple[str, tuple[str, ...]]]:
    """Aliasy -> {("stem" | "raw", tokeny)}. Aliasy złożone z samych stopwords języka sesji są pomijane
    (pl: "ma", "mam" to „mieć”, nie „mama”); krótki rdzeń jednego słowa porównujemy bez stemmingu."""
    out = set()
    for a in aliases:
        raw = tuple(TOKEN_RE.findall(a.lower()))
        if not raw or all(t in lang.stopwords for t in raw):
            continue
        stem = tuple(terms(a, lang))
        out.add(("raw", raw) if len(stem) == 1 and len(stem[0]) < MIN_STEM else ("stem", stem))
    return out


def semantic_scores(chunk_vecs: np.ndarray, vocab_vecs: np.ndarray,
                    background: np.ndarray | None = None) -> np.ndarray:
    """Macierz n×K "jak bardzo chunk i jest o haśle k", w jednostkach odchylenia standardowego.

    Surowy cosinus jest mało czytelny: wszystkie hasła mają 0.40–0.60, a niektóre ("anxiety")
    są wysoko przy KAŻDYM chunku terapii. Dlatego normalizacja dwustopniowa:
    1. w wierszu (chunk): z-score po wszystkich hasłach — które hasła wyróżniają się dla tego chunka,
    2. w kolumnie (hasło): odjęcie średniej tego hasła na tle (background = chunki całej kolekcji),
       czyli „ile bardziej niż zwykle”. Bez tła (None) krok 2 jest pomijany."""
    def row_z(s):
        return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)

    z = row_z(chunk_vecs @ vocab_vecs.T)
    if background is not None and len(background):
        z = z - row_z(background @ vocab_vecs.T).mean(axis=0, keepdims=True)
    return z


def score_vocab(payloads: list[dict], vocab: list[Keyword], vocab_vecs: np.ndarray,
                background: np.ndarray | None = None, top_n: int = 10, top_frac: float = 0.15,
                chunk_threshold: float = config.KW_CHUNK_Z, lex_weight: float = config.KW_LEX_WEIGHT,
                min_score: float = 0.0, lang: Lang = LANGS[DEFAULT_LANG]) -> list[dict]:
    """Ranking haseł słownika dla jednej sesji (payloads z "_dense", po chunk_index)."""
    z = semantic_scores(chunk_vectors(payloads), vocab_vecs, background)          # n × K
    m = max(1, math.ceil(top_frac * len(payloads)))
    semantic = np.sort(z, axis=0)[-m:].mean(axis=0)                                # średnia z m najlepszych chunków

    texts = [speaker_text(p, None) for p in payloads]                   # bez etykiet "Therapist:" / "Client:"
    chunk_terms = {"stem": [terms(t, lang) for t in texts], "raw": [TOKEN_RE.findall(t.lower()) for t in texts]}
    out = []
    for k, kw in enumerate(vocab):
        phrases = alias_phrases(kw.aliases + [kw.label, kw.key], lang)
        per_chunk = [sum(count_phrase(chunk_terms[mode][i], ph) for mode, ph in phrases) for i in range(len(texts))]
        hits = sum(per_chunk)
        score = float(semantic[k]) + lex_weight * math.log1p(hits)
        present = [p for p, h, s in zip(payloads, per_chunk, z[:, k]) if h or s >= chunk_threshold]
        out.append({"keyword": kw.key, "label": kw.label, "category": kw.category, "score": round(score, 3),
                    "semantic": round(float(semantic[k]), 3), "lexical_hits": hits,
                    "coverage": round(len(present) / len(payloads), 3), "turns": turn_ranges(present)})
    out.sort(key=lambda r: r["score"], reverse=True)
    return [r for r in out if r["score"] >= min_score][:top_n]


# --- B. wolne frazy (KeyBERT-style) ---------------------------------------------------
def candidate_phrases(texts: list[str], ngram_range=(1, 3), max_candidates: int = 300,
                      min_count: int = 2, lang: Lang = LANGS[DEFAULT_LANG]) -> list[tuple[str, int]]:
    """N-gramy bez stopwords języka sesji (sklearn CountVectorizer) z liczbą wystąpień, najczęstsze pierwsze."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    stop = set(lang.stopwords) | (set(ENGLISH_STOP_WORDS) if lang.code == "en" else set())
    # litery Unicode (także ą, ę, ł, ...), min. 3 znaki, bez cyfr i "_"
    vec = CountVectorizer(ngram_range=ngram_range, stop_words=sorted(stop), token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    try:
        counts = vec.fit_transform(texts).sum(axis=0).A1
    except ValueError:      # pusty słownik (np. sesja bez wypowiedzi klienta)
        return []
    pairs = [(w, int(c)) for w, c in zip(vec.get_feature_names_out(), counts) if c >= min_count]
    pairs.sort(key=lambda x: (-x[1], x[0]))
    return pairs[:max_candidates]


def mmr_rel(rel: np.ndarray, cands: np.ndarray, top_n: int, diversity: float) -> list[int]:
    """Maximal Marginal Relevance: kolejno fraza najtrafniejsza (rel), ale daleka od już wybranych.
    diversity=0 -> czysty ranking trafności, 1 -> maksymalna różnorodność."""
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)      # trafność i podobieństwo w podobnej skali
    chosen = [int(rel.argmax())]
    sim = cands @ cands.T
    while len(chosen) < min(top_n, len(cands)):
        rest = [i for i in range(len(cands)) if i not in chosen]
        mmr_score = (1 - diversity) * rel[rest] - diversity * sim[np.ix_(rest, chosen)].max(axis=1)
        chosen.append(rest[int(mmr_score.argmax())])
    return chosen


def extract_free(payloads: list[dict], embedder, top_n: int = 10, diversity: float = 0.5,
                 client_only: bool = True, max_candidates: int = 300,
                 background: np.ndarray | None = None, lang: Lang = LANGS[DEFAULT_LANG]) -> list[dict]:
    """background: wektory chunków całej kolekcji; jeśli są w niej też inne sesje, trafność frazy to
    cos(fraza, sesja) − cos(fraza, tło) — fraza typowa dla KAŻDEJ rozmowy terapeutycznej spada."""
    roles = CLIENT_ROLES if client_only else None
    texts = [speaker_text(p, roles) for p in payloads]
    cands = candidate_phrases(texts, max_candidates=max_candidates, lang=lang)
    if not cands:
        return []
    doc = _normalize(chunk_vectors(payloads).mean(axis=0))                     # wektor całej sesji
    emb = _normalize(np.array(embedder.embed_documents([c for c, _ in cands]), dtype=np.float32))
    rel = emb @ doc
    if background is not None and len(background) > len(payloads):
        rel = rel - emb @ _normalize(background.mean(axis=0))
    out = []
    for i in mmr_rel(rel, emb, top_n, diversity):
        out.append({"phrase": cands[i][0], "count": cands[i][1], "relevance": round(float(rel[i]), 3)})
    return out


# --- C. hybryda: LLM wybiera i nazywa tematy spośród kandydatów ------------------------
def utterances(payload: dict, roles: tuple[str, ...] | None) -> list[tuple[str, str]]:
    """(ID tury, tekst) wypowiedzi mówiących `roles` (None = wszystkich) z chunka. ID z turn_ids, gdy linie
    z etykietą odpowiadają turom 1:1 (strategia "turns"); inaczej zakres tur całego chunka."""
    lines: list[tuple[str, list[str]]] = []
    for line in payload["text"].splitlines():
        m = LINE_RE.match(line)
        if m:
            lines.append((f"{m.group(1)}:", [line[m.end():]]))
        elif lines:
            lines[-1][1].append(line)
    ids = payload.get("turn_ids") or []
    fallback = turn_ranges([payload])[0]
    aligned = len(lines) == len(ids)
    return [(ids[i] if aligned else fallback, " ".join(parts).strip())
            for i, (label, parts) in enumerate(lines) if roles is None or label in roles]


def _turn_key(turn: str) -> tuple[int, str]:
    m = re.search(r"\d+", turn)
    return (int(m.group()) if m else 0, turn)


def _quote(text: str, want: set[str], lang: Lang, max_words: int) -> str:
    """Wycinek ~max_words słów wokół pierwszego słowa frazy."""
    words = text.split()
    if len(words) <= max_words:
        return text
    hit = next((i for i, w in enumerate(words) if want & set(terms(w, lang))), 0)
    start = max(0, min(hit - max_words // 3, len(words) - max_words))
    cut = " ".join(words[start:start + max_words])
    return ("… " if start else "") + cut + (" …" if start + max_words < len(words) else "")


def candidate_evidence(phrase: str, lines: list[tuple[str, str]], lang: Lang,
                       max_quotes: int = 2, max_words: int = 25) -> dict:
    """Tury z wypowiedziami zawierającymi wszystkie słowa frazy (po stemmingu) + do max_quotes cytatów."""
    want = set(terms(phrase, lang))
    turns, quotes = [], []
    for tid, text in lines:
        if want and want <= set(terms(text, lang)):
            if tid not in turns:
                turns.append(tid)
            if len(quotes) < max_quotes:
                quotes.append({"turn": tid, "text": _quote(text, want, lang, max_words)})
    return {"turns": turns, "quotes": quotes}


def build_candidates(payloads: list[dict], free: list[dict], vocab_rows: list[dict], lang: Lang,
                     client_only: bool = True) -> list[dict]:
    """Lista kandydatów dla LLM (numeracja od 1 = pozycja na liście): wolne frazy z cytatami + hasła słownika."""
    roles = CLIENT_ROLES if client_only else None
    lines = [u for p in payloads for u in utterances(p, roles)]
    cands = []
    for r in free:
        ev = candidate_evidence(r["phrase"], lines, lang)
        cands.append({"phrase": r["phrase"], "source": "free", "count": r["count"], **ev})
    for r in vocab_rows:
        cands.append({"phrase": r["keyword"] if lang.use_key else r["label"], "source": "vocab",
                      "count": r["lexical_hits"], "turns": r["turns"], "quotes": [], "category": r["category"]})
    return cands


def format_candidates(cands: list[dict], lang: Lang) -> str:
    pl = lang.code == "pl"
    head = "Kandydaci:" if pl else "Candidates:"
    rows = []
    for i, c in enumerate(cands, 1):
        if c["source"] == "vocab":
            where = ", ".join(c["turns"][:3]) or "-"
            rows.append(f"[{i}] ({'hasło ze słownika' if pl else 'dictionary topic'}, {c['category']}) {c['phrase']} "
                        f"— {'tury' if pl else 'turns'} {where}")
        else:
            quotes = "; ".join(f"„{q['text']}” ({q['turn']})" for q in c["quotes"])
            rows.append(f"[{i}] {c['phrase']} ×{c['count']}" + (f" — {quotes}" if quotes else ""))
    return head + "\n" + "\n".join(rows)


def topics_schema(top_n: int) -> dict:
    return {"type": "object", "required": ["topics"], "properties": {"topics": {
        "type": "array", "maxItems": top_n, "items": {
            "type": "object", "required": ["label", "candidates", "reason"],
            "properties": {"label": {"type": "string"},
                           "candidates": {"type": "array", "items": {"type": "integer"}},
                           "reason": {"type": "string"}}}}}}


def validate_topics(raw, cands: list[dict], top_n: int) -> tuple[list[dict], dict]:
    """Ugruntowanie odpowiedzi LLM: numery spoza listy są odrzucane, temat bez poprawnego numeru też.
    Tury i liczby wystąpień tematu liczone z kandydatów, nie brane od LLM."""
    topics, bad_ids, bad_topics = [], 0, 0
    for t in raw if isinstance(raw, list) else []:
        t = t if isinstance(t, dict) else {}
        label = str(t.get("label") or "").strip()
        ids = []
        for i in t.get("candidates") or []:
            if isinstance(i, int) and not isinstance(i, bool) and 1 <= i <= len(cands):
                if i not in ids:
                    ids.append(i)
            else:
                bad_ids += 1
        if not label or not ids:
            bad_topics += 1
            continue
        members = [cands[i - 1] for i in ids]
        turns = sorted({tid for m in members for tid in m["turns"]}, key=_turn_key)
        topics.append({"label": label, "candidates": [m["phrase"] for m in members],
                       "sources": sorted({m["source"] for m in members}), "turns": turns,
                       "count": sum(m["count"] for m in members), "reason": str(t.get("reason") or "").strip()})
        if len(topics) == top_n:
            break
    return topics, {"dropped_ids": bad_ids, "dropped_topics": bad_topics}


def llm_topics(cands: list[dict], lang: Lang, top_n: int = 10, model: str = config.LLM_MODEL,
               url: str = config.OLLAMA_URL, num_ctx: int = config.LLM_NUM_CTX, seed: int | None = 0) -> dict:
    """Jedno wywołanie LLM (structured output) -> {topics, topics_meta}. Błąd LLM nie przerywa wyniku:
    topics = [] i topics_meta["error"] (wolne frazy i hasła słownika zostają w odpowiedzi)."""
    meta = {"model": model, "n_candidates": len(cands)}
    if not cands:
        return {"topics": [], "topics_meta": {**meta, "error": "brak kandydatów"}}
    messages = [{"role": "system", "content": prompts("keywords")[f"system_{lang.code}"].format(n=top_n)},
                {"role": "user", "content": format_candidates(cands, lang)}]
    try:
        check_prompt_fits(messages, num_ctx)
        r = chat(messages, model=model, url=url, temperature=0.0, num_ctx=num_ctx, num_predict=1024,
                 format=topics_schema(top_n), seed=seed)
        raw = json.loads(r["answer"])["topics"]
    except (PromptTooLongError, requests.RequestException, json.JSONDecodeError, KeyError, TypeError) as e:
        return {"topics": [], "topics_meta": {**meta, "error": f"{type(e).__name__}: {e}"[:300]}}
    topics, dropped = validate_topics(raw, cands, top_n)
    meta.update(dropped, prompt_tokens=r["prompt_tokens"], answer_tokens=r["answer_tokens"])
    if not topics:
        meta["error"] = "LLM nie zwrócił tematów opartych na kandydatach z listy"
    return {"topics": topics, "topics_meta": meta}


# --- całość ------------------------------------------------------------------------------
def session_keywords(payloads: list[dict], embedder, vocab: list[Keyword] | None = None,
                     background: np.ndarray | None = None, top_n: int = 10, free_top_n: int = 10,
                     diversity: float = 0.5, client_only: bool = True, language: str | None = None,
                     llm: bool = False, llm_top_n: int = 10, llm_candidates: int = 30,
                     llm_vocab: int = 10, model: str = config.LLM_MODEL) -> dict:
    """language: język SESJI ("pl", "en", "Polish", ...); None = wykryj z tekstu chunków.
    llm=True: dodatkowo `topics` — do llm_top_n tematów wybranych przez LLM spośród llm_candidates wolnych fraz
    (szerzej, diversity 0.3) i llm_vocab najlepszych haseł słownika. llm=False: wynik bez zmian, bez LLM."""
    vocab = vocab or load_vocab()
    lang = resolve_lang(language, [p["text"] for p in payloads])
    vocab_vecs = vocab_matrix(vocab, embedder, lang)
    vocab_rows = score_vocab(payloads, vocab, vocab_vecs, background, top_n=max(top_n, llm_vocab if llm else 0),
                             lang=lang)
    out = {"language": lang.code, "language_detected": not (language and language.strip()),
           "vocab": vocab_rows[:top_n],
           "free": extract_free(payloads, embedder, top_n=free_top_n, diversity=diversity,
                                client_only=client_only, background=background, lang=lang) if free_top_n else [],
           "vocab_size": len(vocab), "background_chunks": 0 if background is None else len(background)}
    if llm:
        free = extract_free(payloads, embedder, top_n=llm_candidates, diversity=0.3, client_only=client_only,
                            background=background, lang=lang) if llm_candidates else []
        cands = build_candidates(payloads, free, [r for r in vocab_rows[:llm_vocab] if r["score"] > 0], lang,
                                 client_only=client_only)
        out.update(llm_topics(cands, lang, top_n=llm_top_n, model=model))
    return out
