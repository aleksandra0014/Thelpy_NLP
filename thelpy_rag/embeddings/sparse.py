"""BM25 jako wektor rzadki w Qdrancie.

Podział pracy:
- po stronie dokumentu liczymy składnik TF z BM25:  tf*(k1+1) / (tf + k1*(1-b+b*len/avg_len))
- IDF dolicza Qdrant (kolekcja ma `modifier=IDF`), więc zawsze jest aktualny dla całej kolekcji
- zapytanie to po prostu waga 1.0 dla każdego unikalnego termu

Indeksy termów to hash crc32 słowa, więc nie trzeba przechowywać słownika.
Tokeny przechodzą przez stemmer Snowball (BM25_STEMMER: english, polish, ... | none),
a dodatkowo można je obciąć do prefiksu (BM25_STEM_PREFIX).
Lista stopwords wybierana jest przez BM25_STOPWORDS (english | polish | none, domyślnie english).
Stopwords są filtrowane przed stemmingiem, więc listy zawierają pełne formy słów.

Analizatory (cały tor: stopwords + normalizacja słów):
  simplemma  [pl] polskie stopwords + lemat simplemma + filtr lematów słów funkcyjnych (LEMMA_STOP);
             najlepszy wariant z notebooks/bm25_eval.ipynb
  english    [en] angielskie stopwords + angielski Snowball
  snowball   stopwords BM25_STOPWORDS + stemmer BM25_STEMMER (+ BM25_STEM_PREFIX) z .env — dotychczasowe
             zachowanie; tak traktowane są punkty wgrane bez pola bm25_analyzer

BM25_ANALYZER=auto (domyślnie) wybiera analizator według języka sesji (podanego albo wykrytego z tekstu):
pl -> simplemma, en -> english. Każdy chunk zapisuje swój analizator w payloadzie (bm25_analyzer), więc jedna
kolekcja może mieć sesje w różnych językach; zapytanie jest kodowane osobno dla każdego analizatora.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter
from functools import lru_cache

import snowballstemmer
from qdrant_client import models

from .. import config

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

POLISH_STOPWORDS = set("""
a aby ale albo ani aż bardzo bez bo być był była było były będzie będą ci co coś czy czyli
dla do gdy gdzie go i ich ile im ja jak jaki jakie jako je jego jej jest jestem jesteś jeszcze
już ją ją kiedy kto która które którego który ku lub ma mam mi mnie mną mu my na nad nam nas
nawet nie nic nich nim no o od on ona one oni ono oraz pan pani po pod podczas przez przy
się są ta tak takie także tam te tego tej ten też to tu tylko tym u w we więc wszystko z za
ze że żeby um mhm yyy eee no tak
""".split())

ENGLISH_STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
don doesn didn isn wasn aren weren ve ll re im
um uh mhm hmm yeah oh okay ok like
""".split())

# lematy słów funkcyjnych (formy z POLISH_STOPWORDS sprowadzone do hasła + częste odmiany)
LEMMA_STOP = set("""
a aby ale albo ani aż bardzo bez bo być ci co coś czy czyli dla do gdy gdzie i ile ja jak jaki
jako już kiedy kto który ku lub mieć my na nad nawet nie nic no o od on ona ono oni one oraz pan
po pod podczas przez przy się siebie ta tak taki także tam ten też to tu tylko ty u w więc wszystko
z za że żeby mój twój swój nasz wasz jego jej ich mhm um yyy eee
""".split())

ANALYZERS = ("simplemma", "english", "snowball")
LEGACY_ANALYZER = "snowball"   # punkty bez pola bm25_analyzer (wgrane przed jego wprowadzeniem)
LANGUAGE_ANALYZERS = {"pl": "simplemma", "en": "english"}
LANGUAGE_ALIASES = {"english": "en", "angielski": "en", "polish": "pl", "polski": "pl"}

STOPWORDS = {"english": ENGLISH_STOPWORDS, "polish": POLISH_STOPWORDS, "none": set()}


def get_stopwords(name: str = config.BM25_STOPWORDS) -> set[str]:
    try:
        return STOPWORDS[name]
    except KeyError:
        raise ValueError(f"Nieznane BM25_STOPWORDS={name!r}, dostępne: {', '.join(STOPWORDS)}") from None


def get_stemmer(name: str = config.BM25_STEMMER):
    """Stemmer Snowball dla danego języka albo None dla 'none'."""
    if name == "none":
        return None
    if name not in snowballstemmer.algorithms():
        raise ValueError(f"Nieznane BM25_STEMMER={name!r}, dostępne: none, "
                         f"{', '.join(snowballstemmer.algorithms())}")
    return snowballstemmer.stemmer(name)

@lru_cache(maxsize=500_000)
def simplemma_lemma(tok: str) -> str:
    import simplemma
    return simplemma.lemmatize(tok, lang="pl").lower()


def check_analyzer(name: str) -> str:
    if name not in ANALYZERS:
        raise ValueError(f"Nieznany analizator BM25 {name!r}, dostępne: auto, {', '.join(ANALYZERS)}")
    return name


def normalize_language(language: str | None) -> str | None:
    """ "pl" / "Polish" / "polski" -> "pl"; puste -> None; nieobsługiwany -> ValueError."""
    if not language or not language.strip():
        return None
    code = language.strip().lower()
    code = LANGUAGE_ALIASES.get(code, code)
    if code not in LANGUAGE_ANALYZERS:
        raise ValueError(f"Nieobsługiwany język sesji {language!r}, dostępne: {', '.join(LANGUAGE_ANALYZERS)}")
    return code


def detect_language(texts: list[str]) -> str:
    """Prosta heurystyka: który zestaw stopwords pokrywa więcej tokenów (+ polskie znaki diakrytyczne)."""
    toks = TOKEN_RE.findall(" ".join(texts).lower())
    pl = sum(t in POLISH_STOPWORDS for t in toks) + sum(any(c in "ąćęłńóśźż" for c in t) for t in toks)
    en = sum(t in ENGLISH_STOPWORDS for t in toks)
    return "pl" if pl > en else "en"


def choose_analyzer(texts: list[str], analyzer: str | None = None, language: str | None = None) -> tuple[str, str | None]:
    """(analizator, język sesji) do wgrania sesji.

    analyzer podany (nie "auto") > BM25_ANALYZER z .env (jeśli nie "auto") > język: language albo wykryty z texts.
    Język zwracany jest zawsze, gdy analizator wybrano według niego (inaczej None).
    """
    name = (analyzer or "").strip().lower() or config.BM25_ANALYZER
    if name != "auto":
        return check_analyzer(name), normalize_language(language)
    lang = normalize_language(language) or detect_language(texts)
    return LANGUAGE_ANALYZERS[lang], lang


@lru_cache(maxsize=None)
def get_encoder(analyzer: str, k1: float = config.BM25_K1, b: float = config.BM25_B,
                avg_len: float = config.BM25_AVG_LEN) -> "BM25Encoder":
    return BM25Encoder(k1=k1, b=b, avg_len=avg_len, analyzer=analyzer)

# tf (term frequency): ile razy słowo występuje we fragmencie.
# IDF (inverse document frequency): jak rzadkie jest słowo w całej kolekcji. Słowo obecne w niewielu fragmentach („bezsenność”) jest ważne, a słowo obecne wszędzie („praca”) mało mówi.
# k1 (1.2) odpowiada za nasycenie. Słowo powtórzone 10 razy nie jest 10 razy ważniejsze niż jedno wystąpienie. Wkład rośnie coraz wolniej i nigdy nie przekroczy k1+1 = 2.2.
# b (0.75) odpowiada za karę za długość. W długim fragmencie łatwiej przypadkiem trafić słowo, więc jego wkład jest pomniejszany. b=0 wyłącza karę, b=1 stosuje ją w pełni.
# avg_len (150) to typowa długość fragmentu. Fragment dłuższy niż średnia jest karany, krótszy nagradzany.


class BM25Encoder:
    def __init__(self, k1: float = config.BM25_K1, b: float = config.BM25_B,
                 avg_len: float = config.BM25_AVG_LEN, stem_prefix: int | None = config.BM25_STEM_PREFIX,
                 stopwords: set[str] | None = None, stemmer: str = config.BM25_STEMMER,
                 min_len: int = 2, analyzer: str | None = None):
        """analyzer: simplemma | english | snowball; None = BM25_ANALYZER, a przy "auto" — snowball (.env)."""
        if analyzer is None:
            analyzer = LEGACY_ANALYZER if config.BM25_ANALYZER == "auto" else config.BM25_ANALYZER
        self.analyzer = check_analyzer(analyzer)
        self.k1, self.b, self.avg_len = k1, b, avg_len
        self.min_len = min_len
        if analyzer == "simplemma":
            self.stopwords = POLISH_STOPWORDS if stopwords is None else stopwords
            self.stemmer, self.stem_prefix = None, None
        elif analyzer == "english":
            self.stopwords = ENGLISH_STOPWORDS if stopwords is None else stopwords
            self.stemmer, self.stem_prefix = get_stemmer("english"), None
        else:
            self.stopwords = get_stopwords() if stopwords is None else stopwords
            self.stemmer = get_stemmer(stemmer)
            self.stem_prefix = stem_prefix

    def tokenize(self, text: str) -> list[str]:
        toks = [t for t in TOKEN_RE.findall(text.lower())
                if len(t) >= self.min_len and t not in self.stopwords and not t.isdigit()]
        if self.analyzer == "simplemma":    # jak Analyzer("simplemma") w evaluation/bm25_eval.py
            lemmas = (simplemma_lemma(t) for t in toks)
            return [t for t in lemmas if t not in LEMMA_STOP]
        if self.stemmer:
            toks = self.stemmer.stemWords(toks)
        if self.stem_prefix:
            toks = [t[: self.stem_prefix] for t in toks]
        return toks

    @staticmethod
    def _index(term: str) -> int:
        return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF

    @staticmethod
    def _to_sparse(weights: dict[int, float]) -> models.SparseVector:
        idx = sorted(weights)
        return models.SparseVector(indices=idx, values=[float(weights[i]) for i in idx])

    def encode_document(self, text: str) -> models.SparseVector:
        toks = self.tokenize(text)
        doc_len = len(toks)
        norm = self.k1 * (1 - self.b + self.b * doc_len / self.avg_len)
        weights: dict[int, float] = {}
        for term, tf in Counter(toks).items():
            i = self._index(term)
            weights[i] = weights.get(i, 0.0) + tf * (self.k1 + 1) / (tf + norm)
        return self._to_sparse(weights)

    def encode_query(self, text: str) -> models.SparseVector:
        return self._to_sparse({self._index(t): 1.0 for t in set(self.tokenize(text))})
