"""Keywordy sesji bez LLM — dwie metody, obie na wektorach chunków już zapisanych w Qdrant.

A. Słownik (data/keywords.yaml): dla każdego hasła dwa sygnały
   1. leksykalny  — czy hasło/alias pada dosłownie (po stemmingu: "drinks" == "drink"),
   2. znaczeniowy — cosinus embeddingu hasła z embeddingiem każdego chunka, znormalizowany
                    (patrz semantic_scores), agregowany po najlepszych chunkach.
B. Wolne frazy (KeyBERT-style): n-gramy z wypowiedzi klienta, ranking po podobieństwie do
   wektora sesji (średnia wektorów chunków) + MMR dla różnorodności.

Język sesji (language="pl" / "en" / None = wykryj) wybiera stemmer, stopwords, wtrącenia i tekst
hasła do embeddingu (patrz LANGS).
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .. import config
from ..embeddings.sparse import ENGLISH_STOPWORDS, POLISH_STOPWORDS, TOKEN_RE, get_stemmer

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


def detect_language(texts: list[str]) -> str:
    """Prosta heurystyka: który zestaw stopwords pokrywa więcej tokenów (+ polskie znaki diakrytyczne)."""
    toks = TOKEN_RE.findall(" ".join(texts).lower())
    pl = sum(t in POLISH_STOPWORDS for t in toks) + sum(any(c in "ąćęłńóśźż" for c in t) for t in toks)
    en = sum(t in ENGLISH_STOPWORDS for t in toks)
    return "pl" if pl > en else "en"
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


# --- całość ------------------------------------------------------------------------------
def session_keywords(payloads: list[dict], embedder, vocab: list[Keyword] | None = None,
                     background: np.ndarray | None = None, top_n: int = 10, free_top_n: int = 10,
                     diversity: float = 0.5, client_only: bool = True, language: str | None = None) -> dict:
    """language: język SESJI ("pl", "en", "Polish", ...); None = wykryj z tekstu chunków."""
    vocab = vocab or load_vocab()
    lang = resolve_lang(language, [p["text"] for p in payloads])
    vocab_vecs = vocab_matrix(vocab, embedder, lang)
    return {"language": lang.code, "language_detected": not (language and language.strip()),
            "vocab": score_vocab(payloads, vocab, vocab_vecs, background, top_n=top_n, lang=lang),
            "free": extract_free(payloads, embedder, top_n=free_top_n, diversity=diversity,
                                 client_only=client_only, background=background, lang=lang) if free_top_n else [],
            "vocab_size": len(vocab), "background_chunks": 0 if background is None else len(background)}
