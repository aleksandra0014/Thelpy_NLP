"""Centralna konfiguracja.

Wartości są czytane z pliku .env w katalogu projektu.
Kolejność ważności: zmienna ustawiona w terminalu > .env > wartość domyślna poniżej.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")   # wczytuje .env; nie nadpisuje zmiennych z terminala


def _env(name: str, default: str) -> str:
    """Zwraca zmienną środowiskową; pusta wartość w .env = wartość domyślna."""
    value = os.getenv(name)
    return value if value not in (None, "") else default


# --- usługi -----------------------------------------------------------------
QDRANT_URL = _env("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

OLLAMA_URL = _env("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = _env("EMBED_MODEL", "bge-m3")
LANGUAGETOOL_URL = _env("LANGUAGETOOL_URL", "http://localhost:8010")   # docker compose up -d languagetool
LLM_MODEL = _env("LLM_MODEL", "qwen3.5:4b")             # odpowiedzi na pytania (/ask, QA)
SUMMARY_LLM_MODEL = _env("SUMMARY_LLM_MODEL", LLM_MODEL)  # podsumowania sesji (/summarize-session); domyślnie jak LLM_MODEL
LLM_NUM_CTX = int(_env("LLM_NUM_CTX", "8192"))          # okno kontekstu Ollamy (prompt + odpowiedź)
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.2"))
LLM_ANSWER_RESERVE = int(_env("LLM_ANSWER_RESERVE", "1024"))  # tokeny zostawione na odpowiedź
LLM_THINK_RESERVE = int(_env("LLM_THINK_RESERVE", "2048"))    # dodatkowe tokeny na rozumowanie przy think=true
# sędzia LLM w metrykach (llm_metrics): okno kontekstu Ollamy; prompt faithfulness ~4300 tokenów + oceny
JUDGE_OLLAMA_NUM_CTX = int(_env("JUDGE_OLLAMA_NUM_CTX", "8192"))

TOKENIZER_NAME = _env("TOKENIZER_NAME", "BAAI/bge-m3")             # chunkowanie (tokeny modelu embeddingów)
# liczenie promptu LLM-a: tokenizer TEGO modelu (Qwen tnie polski i cyfry drobniej niż bge-m3 — ~1.27×)
LLM_TOKENIZER_NAME = _env("LLM_TOKENIZER_NAME", "Qwen/Qwen3.5-4B")

QUERY_INSTRUCTION = _env(
    "QUERY_INSTRUCTION",
    "Given a question about a psychotherapy session, retrieve transcript fragments that answer it",
)

# --- nazwy wektorów w kolekcji ----------------------------------------------
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"

# --- BM25 -------------------------------------------------------------------
BM25_K1 = float(_env("BM25_K1", "1.2"))
BM25_B = float(_env("BM25_B", "0.75"))
BM25_AVG_LEN = float(_env("BM25_AVG_LEN", "150"))
BM25_STEM_PREFIX = int(_env("BM25_STEM_PREFIX", "0")) or None   # 0 = wyłączone
BM25_STOPWORDS = _env("BM25_STOPWORDS", "english").lower()        # english | polish | none
BM25_STEMMER = _env("BM25_STEMMER", "english").lower()            # język Snowball (english, polish, ...) | none
# auto: według języka sesji (pl -> simplemma, en -> english) | simplemma | english
# | snowball (BM25_STOPWORDS + BM25_STEMMER powyżej — używane tylko przez ten analizator i stare kolekcje)
BM25_ANALYZER = _env("BM25_ANALYZER", "auto").lower()

# --- RRF ----------------------------------------------------------------------
RRF_K = int(_env("RRF_K", "60"))
PREFETCH_LIMIT = int(_env("PREFETCH_LIMIT", "50"))
# ważone RRF: score = (1 - w) / (k + rank_dense) + w / (k + rank_bm25); 0.5 = zwykłe RRF (ranking bez zmian)
RRF_W_BM25 = float(_env("RRF_W_BM25", "0.5"))

# --- keywordy sesji (thelpy_rag/generation/keywords.py) ----------------------------------
KEYWORDS_FILE = Path(_env("KEYWORDS_FILE", str(PROJECT_ROOT / "data" / "keywords.yaml")))
KW_CHUNK_Z = float(_env("KW_CHUNK_Z", "1.5"))         # chunk "zawiera" hasło od tylu odchyleń std (semantycznie)
KW_LEX_WEIGHT = float(_env("KW_LEX_WEIGHT", "0.5"))   # waga dosłownych trafień: score += w * ln(1 + trafienia)

# --- strategie chunkingu (jedna strategia = jedna kolekcja) -----------------
COLLECTION_PREFIX = _env("COLLECTION_PREFIX", "thelpy")

STRATEGIES = {
    "fixed256":       {"type": "fixed_tokens", "size": 256, "overlap": 0},
    "fixed256_ov64":  {"type": "fixed_tokens", "size": 256, "overlap": 64},
    "fixed512":       {"type": "fixed_tokens", "size": 512, "overlap": 0},
    "fixed512_ov128": {"type": "fixed_tokens", "size": 512, "overlap": 128},
    "turns4":         {"type": "turn_window", "n_turns": 4, "overlap_turns": 0},
    "turns8":         {"type": "turn_window", "n_turns": 8, "overlap_turns": 0},
}

# --- strategie do ewaluacji dense (notebooks/dense_eval.ipynb) ---------------
# budżet B w tokenach bge-m3; overlap ~25% B; topic: segmenty < B/4 łączone z sąsiadem
EVAL_BUDGETS = (128, 256, 512)
for _b in EVAL_BUDGETS:
    STRATEGIES.setdefault(f"fixed{_b}", {"type": "fixed_tokens", "size": _b, "overlap": 0})
    STRATEGIES[f"fixed{_b}_ov"] = {"type": "fixed_tokens", "size": _b, "overlap": _b // 4}
    STRATEGIES[f"turnbud{_b}"] = {"type": "turn_budget", "max_tokens": _b, "overlap_tokens": 0}
    STRATEGIES[f"turnbud{_b}_ov"] = {"type": "turn_budget", "max_tokens": _b, "overlap_tokens": _b // 4}
    STRATEGIES[f"topic{_b}"] = {"type": "topic_segments", "max_tokens": _b, "min_tokens": _b // 4}
EVAL_STRATEGIES = [f"{kind}{b}{ov}" for kind, ov in (("fixed", ""), ("fixed", "_ov"), ("turnbud", ""),
                                                      ("turnbud", "_ov"), ("topic", ""))
                   for b in EVAL_BUDGETS]


def collection_name(strategy: str) -> str:
    return f"{COLLECTION_PREFIX}_{strategy}"


def summary() -> str:
    """Podgląd aktywnej konfiguracji (bez klucza API)."""
    return (f"Qdrant: {QDRANT_URL} (klucz: {'tak' if QDRANT_API_KEY else 'nie'}) | "
            f"Ollama: {OLLAMA_URL} | embed: {EMBED_MODEL} | llm: {LLM_MODEL} "
            f"(num_ctx={LLM_NUM_CTX}, temp={LLM_TEMPERATURE}) | "
            f"BM25 k1={BM25_K1} b={BM25_B} avg_len={BM25_AVG_LEN} stem={BM25_STEM_PREFIX} stopwords={BM25_STOPWORDS} stemmer={BM25_STEMMER} "
            f"analyzer={BM25_ANALYZER} | RRF k={RRF_K} w_bm25={RRF_W_BM25} prefetch={PREFETCH_LIMIT}")