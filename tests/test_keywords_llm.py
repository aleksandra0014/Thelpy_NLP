import json

from thelpy_rag.generation import keywords as kw

PL = kw.LANGS["pl"]
EN = kw.LANGS["en"]

CHUNK = {"chunk_index": 0, "turn_ids": ["T001", "T002", "T003"],
         "text": "Therapist: Jak się czujesz?\nClient: Matka znowu dzwoniła i krzyczała.\n"
                 "Client: Z matką ciągle się kłócę, potem piję wino."}


def test_utterances_client_only_with_turn_ids():
    assert kw.utterances(CHUNK, kw.CLIENT_ROLES) == [
        ("T002", "Matka znowu dzwoniła i krzyczała."), ("T003", "Z matką ciągle się kłócę, potem piję wino.")]


def test_utterances_fallback_range_when_not_aligned():
    p = {**CHUNK, "turn_ids": ["T001", "T002"]}
    assert {tid for tid, _ in kw.utterances(p, None)} == {"T001–T002"}


def test_candidate_evidence_matches_inflections():
    lines = kw.utterances(CHUNK, kw.CLIENT_ROLES)
    ev = kw.candidate_evidence("matka", lines, PL)
    assert ev["turns"] == ["T002", "T003"]
    assert len(ev["quotes"]) == 2


def test_quote_is_shortened():
    text = " ".join(f"w{i}" for i in range(100)) + " drinking " + " ".join(f"x{i}" for i in range(100))
    q = kw._quote(text, set(kw.terms("drinking", EN)), EN, 10)
    assert "drinking" in q and q.startswith("…") and q.endswith("…")


CANDS = [{"phrase": "matka", "source": "free", "count": 3, "turns": ["T010", "T002"], "quotes": []},
         {"phrase": "matki", "source": "free", "count": 2, "turns": ["T005"], "quotes": []},
         {"phrase": "alkohol", "source": "vocab", "count": 0, "turns": ["T001–T008"], "quotes": [],
          "category": "uzależnienia"}]


def test_validate_drops_ungrounded():
    raw = [{"label": "konflikt z matką", "candidates": [1, 2, 2, 99], "reason": "r"},
           {"label": "zmyślony", "candidates": [42], "reason": "r"},
           {"label": "", "candidates": [3], "reason": "r"},
           {"label": "alkohol", "candidates": [3, True], "reason": "r"}]
    topics, dropped = kw.validate_topics(raw, CANDS, 10)
    assert [t["label"] for t in topics] == ["konflikt z matką", "alkohol"]
    assert topics[0]["candidates"] == ["matka", "matki"]
    assert topics[0]["turns"] == ["T002", "T005", "T010"]
    assert topics[0]["count"] == 5
    assert dropped == {"dropped_ids": 3, "dropped_topics": 2}


def test_validate_respects_top_n():
    raw = [{"label": f"t{i}", "candidates": [1], "reason": ""} for i in range(5)]
    assert len(kw.validate_topics(raw, CANDS, 2)[0]) == 2


def _patch(monkeypatch, answer):
    monkeypatch.setattr(kw, "check_prompt_fits", lambda messages, num_ctx: 100)
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        return {"answer": answer, "prompt_tokens": 100, "answer_tokens": 20}
    monkeypatch.setattr(kw, "chat", fake_chat)
    return calls


def test_llm_topics_ok(monkeypatch):
    calls = _patch(monkeypatch, json.dumps({"topics": [{"label": "konflikt z matką", "candidates": [1, 2],
                                                         "reason": "r"}]}))
    out = kw.llm_topics(CANDS, PL, top_n=5)
    assert out["topics"][0]["label"] == "konflikt z matką"
    assert "error" not in out["topics_meta"]
    messages, kwargs = calls[0]
    assert "[1] matka ×3" in messages[1]["content"] and "[3] (hasło ze słownika" in messages[1]["content"]
    assert "najwyżej 5 tematów" in messages[0]["content"]
    assert kwargs["format"]["properties"]["topics"]["maxItems"] == 5


def test_llm_topics_bad_json_falls_back(monkeypatch):
    _patch(monkeypatch, "to nie JSON")
    out = kw.llm_topics(CANDS, EN)
    assert out["topics"] == [] and "JSONDecodeError" in out["topics_meta"]["error"]


def test_llm_topics_all_ungrounded(monkeypatch):
    _patch(monkeypatch, json.dumps({"topics": [{"label": "x", "candidates": [77], "reason": ""}]}))
    out = kw.llm_topics(CANDS, PL)
    assert out["topics"] == [] and out["topics_meta"]["dropped_topics"] == 1 and out["topics_meta"]["error"]
