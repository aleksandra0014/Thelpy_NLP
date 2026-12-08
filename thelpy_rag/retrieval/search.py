"""Wyszukiwanie: dense, bm25, hybrid (RRF) + dołączanie sąsiednich chunków."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from qdrant_client import QdrantClient, models

from .. import config
from ..embeddings.ollama import OllamaEmbedder
from ..embeddings.sparse import BM25Encoder, get_encoder
from .store import analyzer_filter, analyzers_in, and_filter

Mode = Literal["dense", "bm25", "hybrid"]


@dataclass
class Hit:
    id: str
    score: float
    payload: dict
    ranks: Optional[dict] = None   # przy hybrid: pozycja w każdej gałęzi (do analizy)


def build_filter(session_id: str | None = None, client_id: str | None = None,
                 speaker_role: str | None = None, date_from: str | None = None,
                 date_to: str | None = None) -> models.Filter | None:
    must = []
    if session_id:
        must.append(models.FieldCondition(key="session_id", match=models.MatchValue(value=session_id)))
    if client_id:
        must.append(models.FieldCondition(key="client_id", match=models.MatchValue(value=client_id)))
    if speaker_role:
        must.append(models.FieldCondition(key="speaker_roles", match=models.MatchValue(value=speaker_role)))
    if date_from or date_to:
        must.append(models.FieldCondition(key="session_at", range=models.DatetimeRange(gte=date_from, lte=date_to)))
    return models.Filter(must=must) if must else None


def build_context(hits: list[Hit], neighbors_fn=None, order: str = "chrono") -> list[dict]:
    """Trafienia -> payloady dla LLM (kopie) z informacją o rankingu.

    Każde trafienie dostaje retrieval_rank (1 = najlepsze), retrieval_score i retrieval_k.
    neighbors_fn: opcjonalnie Hit -> list[payload] (np. sąsiedzi); dołożone chunki, które same
    nie są trafieniami, dostają retrieval_neighbor=True. Duplikaty (po chunk_id) są usuwane.
    order: "chrono" (sesja, chunk_index) albo "score" (kolejność rankingu).
    """
    ranked = {h.payload["chunk_id"]: (rank, h.score) for rank, h in enumerate(hits, 1)}
    seen, ctx = set(), []
    for h in hits:
        for p in (neighbors_fn(h) if neighbors_fn else [h.payload]):
            cid = p["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            p = dict(p)
            if cid in ranked:
                p["retrieval_rank"], p["retrieval_score"] = ranked[cid]
                p["retrieval_k"] = len(hits)
            else:
                p["retrieval_neighbor"] = True
            ctx.append(p)
    if order == "chrono":
        ctx.sort(key=lambda p: (p.get("session_at") or "", p["session_id"], p["chunk_index"]))
    elif order != "score":
        raise ValueError(f"Nieznana kolejność kontekstu: {order} (chrono | score)")
    return ctx


def _to_hits(points) -> list[Hit]:
    return [Hit(id=str(p.id), score=p.score, payload=p.payload or {}) for p in points]


def rrf_fuse(rankings: dict[str, list[Hit]], k: float = config.RRF_K, limit: int = 10,
             weights: dict[str, float] | None = None) -> list[Hit]:
    """(Ważone) Reciprocal Rank Fusion: score = Σ w_gałęzi / (k + rank), rank liczony od 1.
    Bez weights każda gałąź ma wagę 1. Remisy: kolejność wstawienia (pierwsza gałąź, czyli dense)."""
    fused: dict[str, Hit] = {}
    for branch, hits in rankings.items():
        w = 1.0 if weights is None else weights.get(branch, 1.0)
        for rank, h in enumerate(hits, start=1):
            if h.id not in fused:
                fused[h.id] = Hit(id=h.id, score=0.0, payload=h.payload, ranks={})
            fused[h.id].score += w / (k + rank)
            fused[h.id].ranks[branch] = rank
    return sorted(fused.values(), key=lambda h: h.score, reverse=True)[:limit]


class Retriever:
    def __init__(self, client: QdrantClient, embedder: OllamaEmbedder | None = None,
                 bm25: BM25Encoder | None = None):
        self.client = client
        self.embedder = embedder or OllamaEmbedder()
        self.bm25 = bm25 or BM25Encoder()

    def encoder(self, analyzer: str) -> BM25Encoder:
        """Enkoder BM25 dla danego analizatora (parametry k1/b/avg_len jak w self.bm25)."""
        if analyzer == self.bm25.analyzer:
            return self.bm25
        b = self.bm25
        return get_encoder(analyzer, b.k1, b.b, b.avg_len)

    def analyzers(self, collection: str, flt=None) -> list[str]:
        """Analizatory BM25 punktów w zakresie filtra — zapytanie trzeba zakodować każdym z nich."""
        return analyzers_in(self.client, collection, flt)

    def dense(self, collection: str, query: str, limit: int, flt=None) -> list[Hit]:
        res = self.client.query_points(collection, query=self.embedder.embed_query(query),
                                       using=config.DENSE_VECTOR, query_filter=flt,
                                       limit=limit, with_payload=True)
        return _to_hits(res.points)

    def sparse_queries(self, collection: str, query: str, flt=None) -> list[tuple[models.SparseVector, object]]:
        """[(wektor zapytania, filtr)] — po jednym na analizator obecny w zakresie flt.
        Przy jednym analizatorze filtr zostaje bez zmian; zapytania z samych stopwords są pomijane."""
        names = self.analyzers(collection, flt)
        out = []
        for a in names:
            vec = self.encoder(a).encode_query(query)
            if vec.indices:
                out.append((vec, flt if len(names) == 1 else and_filter(flt, analyzer_filter(a))))
        return out

    def sparse(self, collection: str, query: str, limit: int, flt=None) -> list[Hit]:
        """BM25. Kolekcja z sesjami wgranymi różnymi analizatorami (np. pl + en): osobne zapytanie dla
        każdego (jedno wywołanie batch), wyniki łączone po score (IDF wspólny dla całej kolekcji)."""
        queries = self.sparse_queries(collection, query, flt)
        if not queries:
            return []
        if len(queries) == 1:
            vec, f = queries[0]
            res = self.client.query_points(collection, query=vec, using=config.SPARSE_VECTOR,
                                           query_filter=f, limit=limit, with_payload=True)
            return _to_hits(res.points)
        batch = self.client.query_batch_points(collection, requests=[
            models.QueryRequest(query=vec, using=config.SPARSE_VECTOR, filter=f, limit=limit, with_payload=True)
            for vec, f in queries])
        hits = [h for r in batch for h in _to_hits(r.points)]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:limit]

    def hybrid(self, collection: str, query: str, limit: int, flt=None,
               fusion: Literal["client", "server"] = "client",
               prefetch_limit: int | None = None, rrf_k: float | None = None,
               w_bm25: float | None = None) -> list[Hit]:
        """Ważone RRF: score = (1 - w_bm25) / (k + rank_dense) + w_bm25 / (k + rank_bm25), rank od 1;
        None = wartości z config (RRF_K, RRF_W_BM25, PREFETCH_LIMIT).

        fusion="client": fuzja w Pythonie (widoczne rangi gałęzi) — dokładnie wzór z evaluation/hybrid_eval.py.
        fusion="server": jedno zapytanie (Query API z prefetch), ale tylko zwykłe RRF (w_bm25 = 0.5):
        wagi Qdranta działają inaczej — score = Σ 1 / (k - 1 + rank / w) (waga skaluje rangę, nie licznik),
        więc nie da się nimi odtworzyć ważonego RRF z ewaluacji. Qdrant liczy rangi od 0, stąd k + 1."""
        prefetch_limit = prefetch_limit or config.PREFETCH_LIMIT
        rrf_k = config.RRF_K if rrf_k is None else rrf_k
        w = config.RRF_W_BM25 if w_bm25 is None else w_bm25
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"w_bm25 musi być w [0, 1], podano {w}")
        weights = {"dense": 1.0 - w, "bm25": w}
        if fusion == "client":
            return rrf_fuse({"dense": self.dense(collection, query, prefetch_limit, flt),
                             "bm25": self.sparse(collection, query, prefetch_limit, flt)},
                            k=rrf_k, limit=limit, weights=weights)
        # client (domyślny): pobieramy od Qdranta po 50 kandydatów z każdej gałęzi, a RRF liczymy sami w Pythonie. Kontrolujesz k z .env i widzisz ranks w wynikach.
        # server: jedno zapytanie, w którym Qdrant sam pobiera kandydatów z obu gałęzi i łączy je RRF-em.

        if w != 0.5:
            raise ValueError(f"fusion='server' liczy tylko zwykłe RRF (w_bm25=0.5), podano w_bm25={w}; "
                             "ważone RRF z ewaluacji: fusion='client'")
        if rrf_k != int(rrf_k):
            raise ValueError(f"fusion='server' wymaga całkowitego rrf_k, podano {rrf_k}")
        prefetch = [models.Prefetch(query=self.embedder.embed_query(query), using=config.DENSE_VECTOR,
                                    filter=flt, limit=prefetch_limit)]
        queries = self.sparse_queries(collection, query, flt)
        if len(queries) > 1:
            raise ValueError("fusion='server': w zakresie filtra są sesje wgrane różnymi analizatorami BM25 "
                             f"({', '.join(self.analyzers(collection, flt))}) — użyj fusion='client' "
                             "albo zawęź filtr (np. session_id)")
        for sparse_vec, f in queries:       # brak = zapytanie z samych stopwords -> tylko gałąź dense
            prefetch.append(models.Prefetch(query=sparse_vec, using=config.SPARSE_VECTOR,
                                            filter=f, limit=prefetch_limit))
        res = self.client.query_points(
            collection,
            prefetch=prefetch,
            query=models.RrfQuery(rrf=models.Rrf(k=int(rrf_k) + 1)),   # rangi Qdranta od 0 -> k + 1
            query_filter=flt, limit=limit, with_payload=True,
        )
        return _to_hits(res.points)

    def search(self, collection: str, query: str, mode: Mode = "hybrid", limit: int = 5,
               flt=None, **kw) -> list[Hit]:
        """kw (fusion, rrf_k, w_bm25, prefetch_limit) dotyczą tylko hybrid; w innych trybach są ignorowane."""
        if mode == "dense":
            return self.dense(collection, query, limit, flt)
        if mode == "bm25":
            return self.sparse(collection, query, limit, flt)
        if mode == "hybrid":
            return self.hybrid(collection, query, limit, flt, **kw)
        raise ValueError(f"Nieznany tryb: {mode}")

    # --- kontekst sąsiadów -------------------------------------------------------
    def neighbors(self, collection: str, hit: Hit, window: int = 1) -> list[dict]:
        """Zwraca payloady chunków [i-window, i+window] z tej samej sesji, posortowane.
        Dla znalezionego fragmentu pobiera chunki o numerach od i − window do i + window z tej samej sesji. Dla fragmentu nr 15 i window=1 dostajesz 14, 15, 16."""
        i = hit.payload["chunk_index"]
        flt = models.Filter(must=[
            models.FieldCondition(key="session_id", match=models.MatchValue(value=hit.payload["session_id"])),
            models.FieldCondition(key="chunk_index", range=models.Range(gte=i - window, lte=i + window)),
        ])
        points, _ = self.client.scroll(collection, scroll_filter=flt, limit=2 * window + 1,
                                       with_payload=True, with_vectors=False)
        return sorted((p.payload for p in points), key=lambda p: p["chunk_index"])
