"""Modele zapytań i odpowiedzi API (odpowiedniki argumentów ze scripts/)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from thelpy_rag import config

Mode = Literal["dense", "bm25", "hybrid"]
Fusion = Literal["client", "server"]
Analyzer = Literal["auto", "simplemma", "english", "snowball"]
PromptVariant = Literal["v1", "v2", "v3", "v4", "v5", "v6"]     # klucze QA_PROMPTS_PL w thelpy_rag/generation/llm.py

STRATEGY_HELP = (f"nazwa strategii: {', '.join(config.STRATEGIES)} "
                 f"albo własna w formacie turnsN[_ovM] / fixedN[_ovM]")
ANALYZER_HELP = ("analizator BM25 przy wgrywaniu: auto = według języka sesji (pl -> simplemma: polskie stopwords + "
                 "lematy; en -> english: angielskie stopwords + Snowball), simplemma, english albo snowball "
                 "(BM25_STOPWORDS + BM25_STEMMER z .env); puste = BM25_ANALYZER z .env (domyślnie auto). "
                 "Każda sesja pamięta swój analizator, zapytania kodowane są analizatorami sesji w zakresie filtra.")
SESSION_LANGUAGE_HELP = ('język transkrypcji sesji: "pl" / "en" (albo "polski", "English"); wybiera analizator BM25 '
                         "przy bm25_analyzer=auto; puste = wykryj z tekstu sesji")
TOPIC_HELP = ("szukaj tylko w chunkach z tym tematem albo podtematem (klucz z thelpy_topics/taxonomy.py, "
              "np. social, friends, alcohol; kolekcja musi być wgrana z topics=true)")


# --- kolekcje ----------------------------------------------------------------
class CreateCollectionsRequest(BaseModel):
    """scripts/create_collections.py"""
    strategies: list[str] = Field(default_factory=lambda: list(config.STRATEGIES), description=STRATEGY_HELP)
    recreate: bool = Field(False, description="UWAGA: usuwa i tworzy kolekcje od nowa (kasuje dane)")
    dim: Optional[int] = Field(None, description="wymiar wektora (domyślnie odczytany z modelu)")


# --- ingest ------------------------------------------------------------------
class IngestRequest(BaseModel):
    """scripts/ingest.py — sesje jako ścieżki na serwerze i/lub JSON-y wprost w zapytaniu."""
    paths: list[str] = Field(default_factory=list, description="pliki .json lub katalogi na serwerze")
    sessions: list[dict[str, Any]] = Field(default_factory=list,
                                           description="sesje w formacie thelpy_rag/ingest/loader.py")
    strategies: list[str] = Field(default_factory=lambda: list(config.STRATEGIES), description=STRATEGY_HELP)
    bm25_analyzer: Optional[Analyzer] = Field(None, description=ANALYZER_HELP)
    session_language: Optional[str] = Field(None, description=SESSION_LANGUAGE_HELP)
    dry_run: bool = Field(False, description="tylko statystyki chunków, bez zapisu")
    show: int = Field(0, ge=0, description="przy dry_run: zwróć N pierwszych chunków każdej strategii")
    topics: bool = Field(False, description="dodaj tematy do chunków (tematy muszą być w turach pliku sesji; Thelpy ich nie liczy, tylko agreguje)")

    @field_validator("bm25_analyzer", "session_language", mode="before")
    @classmethod
    def _blank_analyzer(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _need_input(self):
        if not self.paths and not self.sessions:
            raise ValueError("Podaj paths albo sessions")
        return self


# --- search / ask ------------------------------------------------------------
def _blank_to_none(v):
    """Swagger (/docs) wysyła puste "" i {} dla nieużywanych pól — traktuj je jak niepodane."""
    return None if v in ("", {}) or (isinstance(v, str) and not v.strip()) else v


class HybridParams(BaseModel):
    """Parametry fuzji dla mode=hybrid (w innych trybach ignorowane); puste = wartości z .env.
    Ustawienie z ewaluacji (notebooks/hybrid_eval.ipynb): rrf_k=10, w_bm25=0.3, prefetch=50."""
    fusion: Fusion = Field("client", description="hybrid: RRF liczone lokalnie (ważone RRF z ewaluacji) albo w "
                                                 "Qdrancie (jedno zapytanie, tylko zwykłe RRF: w_bm25 musi być 0.5)")
    rrf_k: Optional[float] = Field(None, gt=0, description=f"stała k w RRF (domyślnie RRF_K={config.RRF_K}; "
                                                         "przy fusion=server musi być całkowita)")
    w_bm25: Optional[float] = Field(None, ge=0, le=1,
                                    description="waga gałęzi BM25 w ważonym RRF, dense dostaje 1 - w_bm25; "
                                                f"0.5 = zwykłe RRF (domyślnie RRF_W_BM25={config.RRF_W_BM25})")
    prefetch: Optional[int] = Field(None, ge=1, le=1000, description="kandydaci z każdej gałęzi przed fuzją "
                                                                     f"(domyślnie PREFETCH_LIMIT={config.PREFETCH_LIMIT})")

    @field_validator("rrf_k", "w_bm25", "prefetch", mode="before")
    @classmethod
    def _blank_param(cls, v):
        return _blank_to_none(v)

    def hybrid_kw(self) -> dict:
        return {"fusion": self.fusion, "rrf_k": self.rrf_k, "w_bm25": self.w_bm25, "prefetch_limit": self.prefetch}


class SearchRequest(HybridParams):
    """scripts/search.py"""
    query: str
    strategy: str = Field("turns4", description=STRATEGY_HELP)
    mode: Mode = "hybrid"
    k: int = Field(5, ge=1, le=100)
    session: Optional[str] = None
    client: Optional[str] = None
    role: Optional[str] = None
    date_from: Optional[str] = Field(None, description="ISO data/czas, filtr session_at >=")
    date_to: Optional[str] = Field(None, description="ISO data/czas, filtr session_at <=")
    neighbors: int = Field(0, ge=0, description="dołącz N sąsiednich chunków z każdej strony")
    topic: Optional[str] = Field(None, description=TOPIC_HELP)


THINK_HELP = ("tryb rozumowania qwena (think): zwykle lepsze odpowiedzi, ale wolniej i więcej tokenów; "
              "rezerwa odpowiedzi rośnie o LLM_THINK_RESERVE, myślenie zwracane w polu thinking")
LANGUAGE_HELP = ('język odpowiedzi: kod ("pl", "en", "de", ...) albo nazwa ("Polish"); puste = bez wymuszania '
                 '(model zwykle odpowiada w języku pytania / instrukcji)')
PROMPT_VARIANT_HELP = ("wariant polskiego promptu QA (config/prompts.yaml): v1 = system_pl (domyślny), "
                       "v2/v3/v4 = system_pl_v2/_v3/_v4 (v4 dokleja przypomnienie po pytaniu); działa tylko przy "
                       "language=pl — dla innych języków i pustego language zawsze idzie angielski qa.system")


class SessionSource(BaseModel):
    """Wspólne wejście sesji dla /ask, /summarize-session i /session-keywords.

    - file albo session + skip_ingest=false (domyślnie): sesja jest wgrywana do kolekcji strategii,
      a jej session_id staje się filtrem,
    - skip_ingest=true albo brak file/session: nic nie jest wgrywane, praca po filtrach (session_id, ...).
    """
    file: Optional[str] = Field(None, description="ścieżka pliku .json sesji na serwerze")
    session: Optional[dict[str, Any]] = Field(None, description="sesja JSON wprost w zapytaniu")
    skip_ingest: bool = Field(False, description="true = nie wgrywaj file / session, pracuj na tym, co już jest "
                                                 "w kolekcji (session_id brany z pliku)")
    session_id: Optional[str] = Field(None, description="filtr: jedna sesja (przy file / session brany z pliku)")
    strategy: str = Field("turns8", description=STRATEGY_HELP)
    topics: bool = Field(False, description="wgraj sesję z tematami i pokaż tematy LLM-owi")
    bm25_analyzer: Optional[Analyzer] = Field(None, description=ANALYZER_HELP)
    session_language: Optional[str] = Field(None, description=SESSION_LANGUAGE_HELP)
    topic: Optional[str] = Field(None, description=TOPIC_HELP + "; włącza topics")

    @field_validator("file", "session", "session_id", "topic", "bm25_analyzer", "session_language", mode="before")
    @classmethod
    def _empty_is_none(cls, v):
        return _blank_to_none(v)

    @model_validator(mode="after")
    def _one_source(self):
        if self.file and self.session:
            raise ValueError("Podaj file albo session, nie oba")
        return self

    @property
    def has_source(self) -> bool:
        return bool(self.file or self.session)


class SingleSessionSource(SessionSource):
    """Operacje na jednej sesji (podsumowanie, keywordy): potrzebne session_id albo file / session."""

    @model_validator(mode="after")
    def _need_session(self):
        if not (self.has_source or self.session_id):
            raise ValueError("Podaj session_id (sesja już wgrana) albo file / session")
        return self


class AskRequest(SessionSource, HybridParams):
    """Pytanie + odpowiedź LLM ze źródłami: opcjonalne wgranie sesji, potem wyszukanie po filtrach."""
    question: str
    client_id: Optional[str] = Field(None, description="filtr: wszystkie sesje jednego klienta")
    role: Optional[str] = Field(None, description="filtr: chunki z wypowiedzią tej roli (np. client)")
    date_from: Optional[str] = Field(None, description="ISO data/czas, filtr session_at >=")
    date_to: Optional[str] = Field(None, description="ISO data/czas, filtr session_at <=")
    mode: Mode = "dense"
    k: int = Field(5, ge=1, le=100, description="liczba trafień (fragmentów) przekazanych do LLM")
    neighbors: int = Field(0, ge=0, description="dołącz N sąsiednich chunków z każdej strony trafienia")
    model: str = config.LLM_MODEL
    language: Optional[str] = Field(None, description=LANGUAGE_HELP)
    prompt_variant: PromptVariant = Field("v1", description=PROMPT_VARIANT_HELP)
    think: bool = Field(False, description=THINK_HELP)
    include_prompt: bool = Field(False, description="zwróć pełny prompt (messages)")

    @field_validator("client_id", "role", "date_from", "date_to", "language", mode="before")
    @classmethod
    def _empty_filter(cls, v):
        return _blank_to_none(v)


class SummarizeSessionRequest(SingleSessionSource):
    """scripts/summarize_session.py — podsumowanie całej sesji (map-reduce po chunkach w kolejności)."""
    model: str = Field(config.SUMMARY_LLM_MODEL, description="model Ollamy; domyślnie SUMMARY_LLM_MODEL "
                                                             "(bez tej zmiennej: LLM_MODEL)")
    length: Literal["full", "brief", "all"] = Field(
        "full", description="full: Markdown w 5 sekcjach (~600 słów) z odwołaniami do tur; brief: 3-5 zdań "
                            "(~80 słów); all: oba — map-reduce raz, osobny finał na wariant (pole summaries)")
    focus: Optional[str] = Field(None, description="na czym skupić podsumowanie, np. \"client's motivation\"")
    language: Optional[str] = Field(None, description=LANGUAGE_HELP)
    think: bool = Field(False, description=THINK_HELP)
    max_block_tokens: Optional[int] = Field(None, ge=600, description="zmniejsza blok map (wymusza map-reduce); "
                                            "zwykle zostaw puste, do testów np. 1500")
    include_steps: bool = Field(True, description="zwróć streszczenia cząstkowe z każdego poziomu")

    @field_validator("focus", "language", mode="before")
    @classmethod
    def _empty_focus(cls, v):
        return None if isinstance(v, str) and not v.strip() else v


class SessionKeywordsRequest(SingleSessionSource):
    """scripts/session_keywords.py — keywordy sesji: hasła ze słownika + wolne frazy (KeyBERT-style),
    opcjonalnie (llm=true) tematy wybrane i nazwane przez LLM spośród tych kandydatów."""
    top_n: int = Field(10, ge=1, le=200, description="ile haseł ze słownika zwrócić")
    free_top_n: int = Field(10, ge=0, le=100, description="ile wolnych fraz zwrócić (0 = pomiń, szybciej)")
    diversity: float = Field(0.5, ge=0.0, le=1.0, description="MMR dla wolnych fraz: 0 = sama trafność, "
                                                                "1 = maksymalna różnorodność")
    client_only: bool = Field(True, description="wolne frazy tylko z wypowiedzi klienta")
    vocab_file: Optional[str] = Field(None, description="własny słownik .yaml na serwerze "
                                                        "(domyślnie KEYWORDS_FILE = data/keywords.yaml)")
    background: bool = Field(True, description="normalizuj na tle chunków całej kolekcji (inne sesje) — "
                                               "obniża hasła i frazy typowe dla każdej rozmowy")
    language: Optional[str] = Field(None, description='język SESJI: "pl" / "en" (albo "Polish", "polski"); '
                                    "wybiera stemmer, stopwords i nazwy haseł do embeddingu; puste = wykryj z tekstu")
    llm: bool = Field(False, description="hybryda KeyBERT + LLM: dodatkowo `topics` — LLM wybiera, scala i nazywa tematy "
                                         "spośród kandydatów (każdy temat musi wskazać kandydatów z listy); "
                                         "false = bez LLM, wynik jak dotąd")
    llm_top_n: int = Field(10, ge=1, le=30, description="(llm) ile tematów najwyżej")
    llm_candidates: int = Field(30, ge=0, le=80, description="(llm) ile wolnych fraz KeyBERT dać LLM-owi jako kandydatów")

    @field_validator("vocab_file", "language", mode="before")
    @classmethod
    def _empty_vocab(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def session_language_fallback(self) -> Optional[str]:
        """Tu language to język sesji — użyj go też do wyboru analizatora BM25 przy wgrywaniu."""
        return self.language


# --- benchmark / evaluate ----------------------------------------------------
class BenchmarkRequest(HybridParams):
    """scripts/benchmark_session.py"""
    session: str = Field(..., description="session_id w Qdrancie, np. 64")
    benchmark_path: Optional[str] = Field(None, description="plik JSON benchmarku na serwerze")
    benchmark: Optional[dict[str, Any]] = Field(None, description="benchmark JSON (sekcja 'questions')")
    strategy: str = Field("turns8", description=STRATEGY_HELP)
    mode: Mode = "dense"
    k: int = Field(5, ge=1, le=100)
    context_order: Literal["score", "chrono"] = "score"
    model: str = config.LLM_MODEL
    topics: bool = Field(False, description="pokaż LLM-owi tematy każdego fragmentu")
    topic: Optional[str] = Field(None, description=TOPIC_HELP + "; włącza topics")
    out: Optional[str] = Field(None, description="zapisz też Excela na serwerze pod tą ścieżką")
    xlsx: bool = Field(False, description="zamiast JSON-a zwróć plik .xlsx do pobrania")

    @model_validator(mode="after")
    def _need_benchmark(self):
        if not self.benchmark_path and not self.benchmark:
            raise ValueError("Podaj benchmark_path albo benchmark")
        return self


class EvaluateRequest(HybridParams):
    """scripts/evaluate.py"""
    queries_path: Optional[str] = Field(None, description="plik JSONL z pytaniami na serwerze")
    queries: list[dict[str, Any]] = Field(default_factory=list,
                                          description='[{"qid", "query", "session_id", "relevant_turn_ids"}]')
    strategies: list[str] = Field(default_factory=lambda: list(config.STRATEGIES), description=STRATEGY_HELP)
    modes: list[Mode] = Field(default_factory=lambda: ["dense", "bm25", "hybrid"])
    k: int = Field(5, ge=1, le=100)
    scope: Literal["all", "session", "client"] = "all"

    @model_validator(mode="after")
    def _need_queries(self):
        if not self.queries_path and not self.queries:
            raise ValueError("Podaj queries_path albo queries")
        return self
