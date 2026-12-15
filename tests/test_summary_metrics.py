import json

from thelpy_rag.evaluation.llm_metrics import get_metrics, run
from thelpy_rag.evaluation.llm_metrics.correction import correct_cached, correct_lt
from thelpy_rag.evaluation.llm_metrics.data import (SummaryFact, SummaryItem, load_summary_items,
                                                    summary_benchmark_for)
from thelpy_rag.evaluation.llm_metrics.runner import find_benchmarks
from thelpy_rag.evaluation.summary_eval import ensure_summaries

from test_llm_metrics import FakeLingua, LangJudge


class CoverageJudge:
    """Ocena faktu = słowo po 'OCENA:' w tekście faktu."""
    name = "fake:cov"

    def __init__(self):
        self.prompts = []

    def ask(self, prompt, schema, system=None):
        self.prompts.append(prompt)
        return {"ocena": prompt.split("OCENA:")[1].split()[0], "uzasadnienie": "test"}


FACTS = [SummaryFact("F1", "a OCENA:jest", 3, True), SummaryFact("F2", "b OCENA:czesciowo", 2, False),
         SummaryFact("F3", "c OCENA:brak", 1, False), SummaryFact("F4", "d OCENA:sprzeczne", 2, True)]


def sitem(variant, korekta="brak", text="Podsumowanie sesji.", facts=FACTS):
    return SummaryItem("003", variant, korekta, text, facts)


def test_weighted_coverage_full_and_brief_fact_sets():
    judge = CoverageJudge()
    res = run([sitem("full"), sitem("brief")], get_metrics(["pokrycie"]), judge, log=lambda *_: None)
    full = res["per_question"]["full/brak"]["pokrycie"]
    assert full["pokrycie_w"] == (3 + 1 + 0 + 0) / 8          # wagi 3, 2, 1, 2
    assert full["pokrycie"] == 1.5 / 4
    assert full["pokrycie_imp3"] == 1.0 and full["pokrycie_imp2"] == 0.25 and full["pokrycie_imp1"] == 0.0
    assert full["pokrycie_w_kluczowe"] == 3 / 5                 # F1 (3) + F4 (2), in_brief
    assert full["sprzeczne"] == 1 and full["n_faktow"] == 4
    brief = res["per_question"]["brief/brak"]["pokrycie"]
    assert brief["n_faktow"] == 2 and brief["pokrycie_w"] == 3 / 5   # brief: tylko in_brief
    assert len(judge.prompts) == 6 and len(res["judgments"]) == 6
    assert set(res["summary"]["pokrycie"]["by_type"]) == {"full/brak", "brief/brak"}


def test_summary_metric_skips_qa_items_and_is_not_qa_default():
    from test_llm_metrics import item
    res = run([item("Q01", "fakt_lokalny", [])], get_metrics(["pokrycie"]), CoverageJudge(), log=lambda *_: None)
    assert res["per_question"] == {}
    assert "pokrycie" not in [m.name for m in get_metrics()]
    assert sorted(m.name for m in get_metrics(scope="summary")) == ["czas", "dlugosc", "pokrycie"]


def test_language_metric_runs_on_summary_item():
    from thelpy_rag.evaluation.llm_metrics.metrics.language_quality import LanguageQuality
    m = LanguageQuality(validators=("alfabet", "reguly", "morfeusz", "llm"), lingua=FakeLingua())
    it = sitem("full", text="## Powód sesji\nKlientka opowiada o rozmowe z mamą [tury T001–T008].")
    res = run([it], [m], LangJudge([]), log=lambda *_: None)
    r = res["per_question"]["full/brak"]["jezyk"]
    assert r["bledy"] == 1 and r["errors"][0]["fragment"] == "rozmowe"


def lt(masked, word, fix, cat="TYPOS"):
    i = masked.index(word)
    fixes = fix if isinstance(fix, list) else [fix] if fix is not None else []
    return {"offset": i, "length": len(word), "replacements": [{"value": f} for f in fixes],
            "rule": {"id": "R", "category": {"id": cat}}}


def test_correct_lt_applies_and_protects():
    from thelpy_rag.generation.language_check import protect
    text = ("Klientka opowiada o rozmowe [003, T010] i mówi „rozmowe jest ok” oraz Kowalsky przyszedł , wiec "
            "na materasie niemości.")
    masked, _ = protect(text)
    matches = [lt(masked, "rozmowe", "rozmowie"),                       # zastosowana (pierwsze wystąpienie)
               {**lt(masked, "⟦1⟧", "x"), "offset": masked.index("⟦1⟧")},    # znacznik cytowania
               {**lt(masked, "rozmowe jest", "rozmowa jest"), "offset": masked.index("„") + 1},  # w cytacie
               lt(masked, "Kowalsky", "Kowalski"),                      # nazwa własna
               lt(masked, " ,", ",", "PUNCTUATION"),
               lt(masked, "wiec", None),                                # brak sugestii
               lt(masked, "opowiada", "mówi", "STYLE"),                 # kategoria spoza mapy
               lt(masked, "materasie", ["Matrasie", "materacu"]),       # pierwsza sugestia: wielka litera
               lt(masked, "niemości", ["nie mości"])]                    # jedyna sugestia rozbija słowo
    r = correct_lt(text, matches=matches)
    assert r["text"] == ("Klientka opowiada o rozmowie [003, T010] i mówi „rozmowe jest ok” oraz Kowalsky przyszedł, "
                         "wiec na materacu niemości.")
    assert r["changed"] and r["n_zmian"] == 3
    assert {s["powod"] for s in r["skipped"]} == {"cytowanie/cytat", "nazwa własna", "brak sugestii", "kategoria"}


def test_correct_cached_reuses_results(tmp_path):
    calls = []

    def fake_llm(text, model):
        calls.append(text)
        return {"text": text.upper(), "ok": True, "changed": True, "n_zmian": 1}
    path = tmp_path / "c.json"
    a = correct_cached({"003/full": "abc"}, "llm", path, model="m", llm=fake_llm, log=lambda *_: None)
    b = correct_cached({"003/full": "abc"}, "llm", path, model="m", llm=fake_llm, log=lambda *_: None)
    assert a == b and a["003/full"]["text"] == "ABC" and len(calls) == 1 and "seconds" in a["003/full"]
    correct_cached({"003/full": "abd"}, "llm", path, model="m", llm=fake_llm, log=lambda *_: None)
    assert len(calls) == 2                                       # zmieniony tekst źródłowy -> nowa korekta


def test_load_summary_items_with_corrections(tmp_path):
    bench = tmp_path / "benchmark_summary_s.json"
    bench.write_text(json.dumps([{"id": "F1", "importance": 3, "in_brief": True, "fact": "x"}]))
    res = tmp_path / "003.json"
    res.write_text(json.dumps({"stats": {"session_id": "003"}, "setup": {"llm": "m"},
                               "summaries": {"brief": {"text": "B"}, "full": {"text": "F"}}}))
    res.write_text(json.dumps({"stats": {"session_id": "003"}, "setup": {"llm": "m"},
                               "summaries": {"brief": {"text": "B", "seconds": 10.0},
                                             "full": {"text": "F", "seconds": 20.0}}}))
    items = load_summary_items(bench, res, "003",
                               corrected={"lt": {"full": {"text": "F2", "changed": True, "seconds": 1.5}}})
    assert [(i.qid, i.answer) for i in items] == [("brief/brak", "B"), ("full/brak", "F"), ("full/lt", "F2")]
    t = run(items, get_metrics(["czas"]), None, log=lambda *_: None)["per_question"]
    assert t["full/brak"]["czas"] == {"generowanie_s": 20.0, "korekta_s": 0.0, "razem_s": 20.0}
    assert t["full/lt"]["czas"] == {"generowanie_s": 20.0, "korekta_s": 1.5, "razem_s": 21.5}
    assert summary_benchmark_for("data/pl_session_di.json").as_posix() == "data/benchmark_summary_pl_session_di.json"


def test_find_benchmarks_ignores_summary_benchmarks(tmp_path):
    (tmp_path / "benchmark_s.json").write_text(json.dumps({"source_session_id": "003", "questions": []}))
    (tmp_path / "benchmark_summary_s.json").write_text(json.dumps([{"id": "F1"}]))
    (tmp_path / "benchmark_list.json").write_text(json.dumps([]))
    assert list(find_benchmarks(tmp_path)) == ["003"]


def test_ensure_summaries_generates_only_missing(tmp_path, monkeypatch):
    from thelpy_rag.evaluation.llm_metrics import data
    monkeypatch.setattr(data, "_session_chunks", lambda path, strategy: [{"chunk_index": 1}, {"chunk_index": 0}])
    session = tmp_path / "s.json"
    session.write_text(json.dumps({"session_id": "003"}))
    calls = []

    def fake_summarize(payloads, model, length, language, log):
        calls.append((model, length, [p["chunk_index"] for p in payloads]))
        return {"summaries": {"brief": "B", "full": "F"}, "method": "map_reduce", "levels": 1, "llm_calls": 4,
                "timing": {"total_s": 70.0, "map_reduce_s": 50.0, "final_s": {"brief": 5.0, "full": 15.0},
                           "final_truncated": {"brief": True, "full": False},
                           "variant_s": {"brief": 55.0, "full": 65.0}}}

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "003.json").write_text(json.dumps({"setup": {"llm": "qa-model"}, "stats": {"session_id": "003"},
                                                  "questions": [{"id": "Q01"}], "summaries": {}}))
    path, gen = ensure_summaries(session, run_dir, log=lambda *_: None, summarize_fn=fake_summarize)
    saved = json.loads(path.read_text())
    assert gen and calls == [("qa-model", "all", [0, 1])]
    assert saved["questions"] == [{"id": "Q01"}] and saved["summaries"]["full"]["text"] == "F"
    assert saved["summaries"]["brief"]["seconds"] == 55.0 and saved["summaries"]["full"]["seconds"] == 65.0
    assert saved["summaries"]["brief"]["truncated"] and not saved["summaries"]["full"]["truncated"]
    _, gen2 = ensure_summaries(session, run_dir, log=lambda *_: None, summarize_fn=fake_summarize)
    assert not gen2 and len(calls) == 1


def test_length_metric_flags_truncation_and_target():
    brief = SummaryItem("003", "brief", "brak", "Raz dwa trzy. " * 30 + "Terapeuta pod", FACTS,
                        generation={"uciete": True})
    full = SummaryItem("003", "full", "brak", "## Powód sesji\nKrótko [tury T001–T008].", FACTS)
    r = run([brief, full], get_metrics(["dlugosc"]), None, log=lambda *_: None)["per_question"]
    assert r["brief/brak"]["dlugosc"]["slowa"] == 92 and r["brief/brak"]["dlugosc"]["zdania"] == 30
    assert r["brief/brak"]["dlugosc"]["ponad_cel"] == 1.0 and r["brief/brak"]["dlugosc"]["uciete"] == 1.0
    assert r["full/brak"]["dlugosc"]["slowa"] == 3 and r["full/brak"]["dlugosc"]["uciete"] is None


def test_brief_over_target_is_shortened(monkeypatch):
    from thelpy_rag.generation import summarize as S
    prompts = []

    def fake_chat(messages, **kw):
        u = messages[-1]["content"]
        prompts.append(u)
        n = 60 if "Skróć" in u else (200 if "krótkie podsumowanie" in u else 300)
        return {"answer": "słowo " * n, "prompt_tokens": 1, "answer_tokens": 1, "truncated": False}

    monkeypatch.setattr(S, "chat", fake_chat)
    payloads = [{"chunk_index": i, "turn_ids": [f"T{i}"], "text": "Klient: tekst."} for i in range(3)]
    r = S.summarize(payloads, model="m", length="all", language="pl", formatter=lambda ps: ps[0]["text"])
    assert len(r["summaries"]["brief"].split()) == 60 and len(r["summaries"]["full"].split()) == 300
    assert r["timing"]["shorten_passes"] == {"full": 0, "brief": 1}
    assert r["timing"]["draft_words"]["brief"] == 200 and r["llm_calls"] == 3
    assert ("słowo " * 200).strip() in prompts[-1]         # skracany jest szkic briefu, nie transkrypt
