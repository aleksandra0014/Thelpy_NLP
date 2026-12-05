"""Testy metryk i chunkingu do ewaluacji dense (pytest albo: python -m tests.test_retrieval_eval)."""
from thelpy_rag.ingest.chunking import _pack, _split_even, topic_segments
from thelpy_rag.evaluation.retrieval_eval import score_question
from thelpy_rag.schema import Turn


def question(facts):
    facts = [{"id": f"F{i}", "text": "", "evidence": set(ev)} for i, ev in enumerate(facts, 1)]
    return {"id": "Q", "type": "t", "facts": facts, "gold": set().union(*(f["evidence"] for f in facts)),
            "answerable": True}


# chunki: 0 = {T1, T2}, 1 = {T3}, 2 = {T4, T5}; tury po 10 tokenów
CHUNKS = [{"T1", "T2"}, {"T3"}, {"T4", "T5"}]
TOKENS = [20, 10, 20]
TURN_TOK = {f"T{i}": 10 for i in range(1, 6)}


def test_metrics_hand_example():
    q = question([["T3"], ["T5", "T1"]])          # gold = {T1, T3, T5}, 2 fakty
    m = score_question([2, 0, 1], CHUNKS, TOKENS, q, TURN_TOK, 50, ks=(1, 2, 3), tok_budgets=(20, 40))
    assert m["hit@1"] == 1.0                       # chunk 2 zawiera T5
    assert m["recall@1"] == 1 / 3
    assert m["fact_recall@1"] == 0.5               # F2 (T5) tak, F1 (T3) nie
    assert m["all_facts@1"] == 0.0
    assert m["precision@2"] == 1.0
    assert m["recall@2"] == 2 / 3
    assert m["recall@3"] == 1.0 and m["all_facts@3"] == 1.0
    assert m["precision@3"] == 1.0
    assert m["tok_precision@1"] == 0.5            # T5 z {T4, T5}
    assert m["ctx_tokens@2"] == 40 and m["ctx_share@2"] == 40 / 50
    assert m["mrr"] == 1.0
    assert m["recall@20tok"] == 1 / 3              # mieści się tylko chunk 2
    assert m["recall@40tok"] == 2 / 3              # chunk 2 + chunk 0


def test_prompt_budget_uses_prompt_costs():
    q = question([["T3"], ["T5", "T1"]])
    prompt = [60, 30, 50]                          # koszt w prompcie (z nagłówkami) ≠ n_tokens
    m = score_question([2, 0, 1], CHUNKS, TOKENS, q, TURN_TOK, 50, ks=(1,), tok_budgets=(),
                       prompt_tokens=prompt, prompt_budgets=(100, 140))
    assert m["chunks@100prompt"] == 1 and m["recall@100prompt"] == 1 / 3   # 50 + 60 > 100
    assert m["chunks@140prompt"] == 3 and m["recall@140prompt"] == 1.0     # 50 + 60 + 30
    assert m["fact_recall@140prompt"] == 1.0


def test_mrr_and_ndcg_when_first_hit_is_second():
    q = question([["T3"]])
    m = score_question([0, 1, 2], CHUNKS, TOKENS, q, TURN_TOK, 50, ks=(1, 3), tok_budgets=())
    assert m["mrr"] == 0.5 and m["hit@1"] == 0.0 and m["hit@3"] == 1.0
    assert abs(m["ndcg@10"] - 1 / 1.5849625007211562) < 1e-9
    assert m["precision@3"] == 1 / 3


def test_pack_with_overlap_progresses_and_respects_budget():
    costs = [10] * 10
    assert _pack(costs, 30) == [(0, 3), (3, 6), (6, 9), (9, 10)]
    ranges = _pack(costs, 30, overlap_tokens=10)
    assert ranges[:2] == [(0, 3), (2, 5)]
    assert ranges[-1][1] == 10 and all(sum(costs[a:b]) <= 30 for a, b in ranges)
    assert _pack([50, 5], 30) == [(0, 1), (1, 2)]   # za długa tura = osobny chunk


def test_split_even_and_topic_merge():
    assert _split_even([10] * 10, 40) == [(0, 3), (3, 7), (7, 10)]   # 30/40/30, nie 40/40/20
    assert _split_even([10] * 3, 40) == [(0, 3)]
    turns = [Turn(f"T{i}", "S", "x") for i in range(6)]
    main = {"T0": "a", "T1": "a", "T2": "b", "T3": "c", "T4": "c", "T5": "c"}
    segs = topic_segments(turns, [10] * 6, main, min_tokens=15)
    assert [(s[0], s[1]) for s in segs] == [(0, 3), (3, 6)]   # "b" (10 tok) dołączone do krótszego sąsiada "a"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
