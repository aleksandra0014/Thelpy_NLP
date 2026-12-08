"""Ważone RRF (search.rrf_fuse) i analizator simplemma w BM25Encoder — zgodność z ewaluacją."""
import numpy as np
import pytest

from thelpy_rag.retrieval.search import Hit, rrf_fuse


def hits(ids):
    return [Hit(id=i, score=0.0, payload={"chunk_id": i}) for i in ids]


def test_weighted_rrf_matches_eval_formula():
    from thelpy_rag.evaluation.hybrid_eval import fuse

    sd = np.array([0.9, 0.8, 0.7, 0.6, 0.5])      # dense: 0,1,2,3,4
    sb = np.array([1.0, 2.0, 3.0, 4.0, 5.0])      # bm25: 4,3,2,1,0 (wszystkie > 0 jak w Qdrancie)
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):
        for k in (1, 10, 60):
            ref = fuse(sd, sb, "rrf", w, k, prefetch=5)
            got = rrf_fuse({"dense": hits(["0", "1", "2", "3", "4"]), "bm25": hits(["4", "3", "2", "1", "0"])},
                           k=k, limit=5, weights={"dense": 1 - w, "bm25": w})
            assert [int(h.id) for h in got] == ref, (w, k)


def test_rrf_without_weights_unchanged():
    got = rrf_fuse({"dense": hits(["a", "b"]), "bm25": hits(["b", "c"])}, k=60, limit=3)
    assert [h.id for h in got] == ["b", "a", "c"]
    assert got[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert got[0].ranks == {"dense": 2, "bm25": 1}


def test_simplemma_encoder_matches_eval_analyzer():
    pytest.importorskip("simplemma")
    from thelpy_rag.embeddings.sparse import BM25Encoder
    from thelpy_rag.evaluation.bm25_eval import Analyzer

    text = "Klientka mówiła, że od miesięcy nie może spać i boi się, że straci pracę. Mam 3 dzieci."
    enc = BM25Encoder(analyzer="simplemma")
    assert enc.tokenize(text) == Analyzer("simplemma")(text)[0]
    assert "spać" in enc.tokenize(text) and "być" not in enc.tokenize(text)


def test_unknown_analyzer():
    from thelpy_rag.embeddings.sparse import BM25Encoder

    with pytest.raises(ValueError):
        BM25Encoder(analyzer="morfeusz")


def test_choose_analyzer_by_language(monkeypatch):
    from thelpy_rag import config
    from thelpy_rag.embeddings import sparse

    monkeypatch.setattr(config, "BM25_ANALYZER", "auto")
    pl = ["Jak się Pani czuje? Nie mogę spać, bo ciągle myślę o pracy."]
    en = ["How are you feeling? I can't sleep because I keep thinking about work."]
    assert sparse.choose_analyzer(pl) == ("simplemma", "pl")
    assert sparse.choose_analyzer(en) == ("english", "en")
    assert sparse.choose_analyzer(pl, language="English") == ("english", "en")   # język podany > wykryty
    assert sparse.choose_analyzer(en, analyzer="simplemma") == ("simplemma", None)  # analizator podany > język
    with pytest.raises(ValueError):
        sparse.choose_analyzer(pl, language="de")
    monkeypatch.setattr(config, "BM25_ANALYZER", "simplemma")
    assert sparse.choose_analyzer(en)[0] == "simplemma"                         # .env bez auto wygrywa
    assert sparse.choose_analyzer(en, analyzer="auto")[0] == "english"          # chyba że podano auto


def test_english_analyzer_independent_of_env():
    from thelpy_rag.embeddings.sparse import BM25Encoder

    assert BM25Encoder(analyzer="english").tokenize("I was sleeping badly") == ["sleep", "bad"]
