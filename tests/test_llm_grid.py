import json

import pytest

from thelpy_rag.evaluation import llm_grid as G
from thelpy_rag.evaluation import qa_demo as Q
from thelpy_rag.evaluation.llm_metrics.runner import get_metrics, pool
from thelpy_rag.generation import llm


# --- plan wariantów -------------------------------------------------------------------------------
def test_plan_varies_one_dimension_and_keeps_fixed():
    vs = G.plan("model", ["a:9b", "b:4b", "a:9b"], {"prompt": "v2", "temperature": 0.1})
    assert [v.model for v in vs] == ["a:9b", "b:4b"]          # duplikat usunięty
    assert {(v.prompt, v.temperature) for v in vs} == {("v2", 0.1)}


def test_plan_defaults_and_float_temperature():
    vs = G.plan("temperature", ["0", "0.1", 0.2])
    assert [v.temperature for v in vs] == [0.0, 0.1, 0.2]
    assert {v.prompt for v in vs} == {"v1"}
    assert {v.model for v in vs} == {G.config.LLM_MODEL}


def test_plan_rejects_bad_input():
    with pytest.raises(ValueError):
        G.plan("prompt", ["v1", "nie_ma"])
    with pytest.raises(ValueError):
        G.plan("model", ["x"], {"model": "y"})                 # stała dla wymiaru zmienianego
    with pytest.raises(ValueError):
        G.plan("top_k", [1])


def test_slug_and_labels():
    v = G.Variant("SpeakLeash/bielik-11b-v3.1-instruct:Q4_K_M", "v1", 0.2)
    assert ":" not in v.slug and "/" not in v.slug
    assert v.slug.endswith("__pv1__t0.2")
    assert G.Variant("m", "v1", 0.0).label("temperature") == "t=0"
    assert G.default_name("prompt", [G.Variant("qwen3.5:9b", "v1", 0.2)]) == "prompt__qwen3.5-9b_t0.2"


# --- normalizacja rankingu --------------------------------------------------------------------------
def test_preference_scores():
    assert G.preference_scores({"a": 1, "b": 2, "c": 3}) == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert G.preference_scores({"a": 1, "b": 1, "c": 3}) == {"a": 0.75, "b": 0.75, "c": 0.0}
    assert G.preference_scores({"a": 1, "b": 1, "c": 2}) == {"a": 0.75, "b": 0.75, "c": 0.0}   # to samo co wyżej
    assert G.preference_scores({"a": 2, "b": 1}) == {"a": 0.0, "b": 1.0}
    assert G.preference_scores({"a": 1}) == {}
    s = G.preference_scores({"a": 1, "b": 2, "c": 2, "d": 4})
    assert sum(s.values()) == pytest.approx(2.0)             # średnio 0.5 na wariant


def _exp(tmp_path, variants=("m1", "m2", "m3")):
    bench = tmp_path / "benchmark_x.json"
    bench.write_text(json.dumps({"source_session_id": "001", "questions": [
        {"id": "Q01", "type": "fakt", "question": "?", "required_info": []},
        {"id": "Q02", "type": "brak", "question": "?", "required_info": []}]}))
    vs = [G.Variant(m, "v1", 0.2) for m in variants]
    G.write_manifest("e", "model", vs, {"001": bench}, tmp_path)
    return G.load_experiment(tmp_path / "e"), vs


def test_load_rankings_and_tables(tmp_path):
    exp, vs = _exp(tmp_path)
    s1, s2, s3 = (v.slug for v in vs)
    body = {"rater": "ola", "rankings": [
        {"session": "001", "qid": "Q01", "type": "fakt", "shown": [s1, s2, s3], "ranks": {s1: 1, s2: 2, s3: 3}},
        {"session": "001", "qid": "Q02", "type": "brak", "shown": [s1, s2, s3], "ranks": {s1: 2, s2: 1, s3: 1}},
        {"session": "001", "qid": "Q03", "type": "brak", "shown": [s1, s2, s3], "ranks": {s1: 1}},   # niepełne
    ]}
    (tmp_path / "e" / "rankings" / "ola.json").write_text(json.dumps(body))
    rk = G.load_rankings(exp)
    assert len(rk) == 6 and set(rk["qid"]) == {"Q01", "Q02"}
    overall, by_type, by_session = G.preference_tables(rk, G.labels(exp))
    assert list(overall.index) == ["m1", "m2", "m3"]
    assert overall.loc["m1", "preferencja"] == pytest.approx((1.0 + 0.0) / 2)
    assert overall.loc["m2", "preferencja"] == pytest.approx((0.5 + 0.75) / 2)
    assert overall.loc["m3", "1. miejsce"] == pytest.approx(0.5)   # remis o 1. miejsce w Q02 też się liczy
    assert by_type.loc[("brak", "m1"), "preferencja"] == 0.0
    pw = G.pairwise_wins(rk, G.labels(exp))
    assert pw.loc["m2", "m3"] == pytest.approx((1 + 0.5) / 2)
    assert pw.loc["m2", "m3"] + pw.loc["m3", "m2"] == pytest.approx(1.0)


def test_load_rankings_empty(tmp_path):
    exp, _ = _exp(tmp_path)
    rk = G.load_rankings(exp)
    assert rk.empty and "preferencja" in rk.columns


# --- metryki łącznie dla sesji ----------------------------------------------------------------------
def _metrics_file(d, sid, per_q):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"llm_metrics_{sid}__nojudge.json").write_text(json.dumps({"per_question": per_q}))


def test_pooled_metrics_matches_runner_pool(tmp_path):
    bench2 = tmp_path / "benchmark_y.json"
    bench2.write_text(json.dumps({"source_session_id": "002", "questions": []}))
    exp, vs = _exp(tmp_path, ("m1",))
    exp["sessions"]["002"] = str(bench2)
    d = tmp_path / "runs" / vs[0].slug
    r1 = {"Q01": {"type": "fakt", "cite_out_ctx": {"cite_out_ctx": 0.0, "cytowania": 2}},
          "Q02": {"type": "brak", "cite_out_ctx": {"cite_out_ctx": 1.0, "cytowania": 1}}}
    r2 = {"Q01": {"type": "fakt", "cite_out_ctx": {"cite_out_ctx": 0.5, "cytowania": 4}}}
    _metrics_file(d, "001", r1)
    _metrics_file(d, "002", r2)
    pooled = G.pooled_metrics(exp, log=lambda *a: None)
    expected = pool([{"per_question": r1}, {"per_question": r2}], get_metrics(["cite_out_ctx"]))
    assert pooled["m1"] == expected
    overall, by_type = G.metric_tables(pooled, ["cite_out_ctx.cite_out_ctx"])
    assert overall.loc["m1", "cite_out_ctx.cite_out_ctx"] == pytest.approx(0.5)
    assert by_type.loc[("fakt", "m1"), "cite_out_ctx.cite_out_ctx"] == pytest.approx(0.25)


# --- generowanie z cache retrievalu (atrapa LLM-a) ----------------------------------------------------
def fake_generate(calls):
    def gen(question, payloads, **kw):
        calls.append(kw)
        return {"answer": f"odp na {question} [T001]", "prompt_tokens": 100, "answer_tokens": 7, "truncated": False}
    return gen


def _ret():
    ctx = [{"session_id": "001", "turn_range": "T001–T002", "session_at": None, "text": "Client: a\nTherapist: b",
            "turn_ids": ["T001", "T002"], "chunk_index": 0, "chunk_id": "c0", "retrieval_rank": 1,
            "retrieval_score": 0.5, "retrieval_k": 1}]
    return {"session_id": "001", "stats": {"session_id": "001", "chunks": 1}, "index_timings": {},
            "questions": [{"id": "Q01", "question": "pyt", "ctx": ctx, "timing": {"query_embed_ms": 50, "search_ms": 5},
                           "hits": [{"chunk_index": 0, "chunk_id": "c0", "turn_ids": ["T001", "T002"],
                                     "score": 0.5, "ranks": {}}]}]}


def test_run_variant_session_uses_cached_context(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "generate", fake_generate(calls))
    monkeypatch.setattr(Q.SessionIndex, "search", lambda *a, **k: pytest.fail("nie powinno wyszukiwać"))
    v = G.Variant("bielik:11b", "v2", 0.1)
    out = G.run_variant_session(v, _ret(), seed=7, log=lambda *a: None)
    s = out["setup"]
    assert (s["llm"], s["qa_prompt"], s["temperature"], s["seed"], s["variant"]) == ("bielik:11b", "v2", 0.1, 7, v.slug)
    assert calls == [{"formatter": llm.format_context_turns, "language": "pl", "model": "bielik:11b",
                      "temperature": 0.1, "prompt_variant": "v2", "seed": 7}]
    q = out["questions"][0]
    assert set(q) == {"id", "answer", "timing", "hits", "context"}
    assert q["context"].startswith("[001, T001–T002") and "T001 Client: a" in q["context"]
    assert q["timing"]["total_s"] == pytest.approx(0.055 + q["timing"]["llm_s"])
    assert q["timing"]["answer_tokens"] == 7


def test_run_experiment_skips_done_and_reuses_variant(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "generate", fake_generate(calls))
    monkeypatch.setattr(G, "warmup", lambda *a, **k: None)
    monkeypatch.setattr(G, "retrieval_for", lambda *a, **k: _ret())
    bench = tmp_path / "benchmark_x.json"
    bench.write_text(json.dumps({"source_session_id": "001", "questions": []}))
    a = G.plan("model", ["m1", "m2"], {"prompt": "v1", "temperature": 0.2})
    G.run_experiment("A", "model", a, {"001": bench}, tmp_path, log=lambda *x: None)
    assert len(calls) == 2
    b = G.plan("prompt", ["v1", "v2"], {"model": "m1", "temperature": 0.2})   # m1+v1+0.2 już jest
    exp = G.run_experiment("B", "prompt", b, {"001": bench}, tmp_path, log=lambda *x: None)
    assert len(calls) == 3
    assert [v["label"] for v in exp["variants"]] == ["v1", "v2"]
    assert json.loads((tmp_path / "runs" / b[1].slug / "001.json").read_text())["setup"]["qa_prompt"] == "v2"
    qf = G.question_frame(exp)
    assert list(qf["wariant"]) == ["v1", "v2"] and list(qf["odp. [tok]"]) == [7, 7]
    overall, _ = G.timing_tables(qf, G.labels(exp))
    assert list(overall.index) == ["v1", "v2"] and overall["n"].tolist() == [1, 1]


def test_run_session_record_unchanged(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "generate", fake_generate(calls))
    ret = _ret()
    payload = ret["questions"][0]["ctx"][0]
    payload = {k: v for k, v in payload.items() if not k.startswith("retrieval_")}

    class FakeIdx:
        timings, payloads = {"embed_s": 1.0}, [payload]

        def stats(self):
            return {"session_id": "001"}

        def search(self, question):
            return [Q.Hit(id="c0", score=0.5, payload=payload, ranks={"dense": 1, "bm25": None})], \
                   {"query_embed_ms": 1.0, "search_ms": 1.0}

    out = Q.run_session(FakeIdx(), [{"id": "Q01", "question": "pyt"}], summaries=(), log=lambda *a: None,
                        qa_prompt="v3")
    assert out["setup"]["qa_prompt"] == "v3" and calls[0]["prompt_variant"] == "v3"
    q = out["questions"][0]
    assert set(q) == {"id", "answer", "timing", "hits", "context"}
    assert q["hits"] == [{"chunk_index": 0, "chunk_id": "c0", "turn_ids": ["T001", "T002"], "score": 0.5,
                          "ranks": {"dense": 1, "bm25": None}}]
    assert set(q["timing"]) == {"query_embed_ms", "search_ms", "llm_s", "total_s", "prompt_tokens", "answer_tokens"}
    assert q["timing"]["total_s"] >= q["timing"]["llm_s"]
