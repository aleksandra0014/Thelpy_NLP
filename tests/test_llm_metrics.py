import csv

from thelpy_rag.evaluation.llm_metrics import Fact, QAItem, get_metrics, run, save
from thelpy_rag.evaluation.llm_metrics.base import METRICS, Metric, register
from thelpy_rag.evaluation.llm_metrics.calibration import agreement, cohen_kappa
from thelpy_rag.evaluation.llm_metrics.judge import Judge
from thelpy_rag.evaluation.llm_metrics.metrics.refusal import rule_hit


class FakeJudge:
    """Ocena faktu = słowo z tekstu faktu po 'OCENA:'; odmowa = czy odpowiedź zawiera 'błędne'."""
    name = "fake:test"

    def ask(self, prompt, schema, system=None):
        if "pytania" in schema["properties"]:   # answer_relevancy: pytania = słowa odpowiedzi
            answer = prompt.split('"""')[1].strip()
            return {"pytania": answer.split()[:3], "wymijajaca": "nie ma informacji" in answer}
        if "twierdzenia" in schema["properties"]:   # faithfulness: twierdzenia = odpowiedź rozcięta po ';'
            answer = prompt.split('"""')[1].strip()
            return {"twierdzenia": [c for c in answer.split(";") if c.strip()]}
        if "oceny" in schema["properties"]:         # faithfulness: ocena = słowo po 'OCENA:' w twierdzeniu
            lines = prompt.split("Twierdzenia:\n")[1].split("\n\n")[0].splitlines()
            return {"oceny": [{"nr": int(ln.split(".")[0]), "ocena": ln.split("OCENA:")[1].split()[0],
                               "uzasadnienie": "test"} for ln in lines]}
        if "ocena" in schema["properties"]:
            return {"ocena": prompt.split("OCENA:")[1].split()[0], "uzasadnienie": "test"}
        return {"poprawna": "błędne" in prompt.split("Odpowiedź systemu:")[1], "uzasadnienie": "test"}


def item(qid, qtype, facts, answer="odp", context=None):
    return QAItem(session_id="003", qid=qid, type=qtype, question="pytanie?", facts=facts, answer=answer,
                  context_turns=context)


def test_fact_recall_full_and_available():
    facts = [Fact("F1", "a OCENA:jest", ("T001",)), Fact("F2", "b OCENA:czesciowo", ("T002",)),
             Fact("F3", "c OCENA:brak", ("T009",))]
    res = run([item("Q01", "fakt_lokalny", facts, context={"T001", "T002"})],
              get_metrics(["fact_recall"]), FakeJudge(), log=lambda *_: None)
    q = res["per_question"]["Q01"]["fact_recall"]
    assert q["fact_recall"] == 0.5                     # (1 + 0.5 + 0) / 3
    assert q["fact_recall_dostepne"] == 0.75           # F3 poza kontekstem
    assert abs(q["fakty_dostepne"] - 2 / 3) < 1e-9
    assert len(res["judgments"]) == 3


def test_fact_recall_without_context_or_available_facts():
    facts = [Fact("F1", "a OCENA:jest", ("T001",))]
    res = run([item("Q01", "relacje", facts, context=None), item("Q02", "relacje", facts, context={"T500"})],
              get_metrics(["fact_recall"]), FakeJudge(), log=lambda *_: None)
    assert res["per_question"]["Q01"]["fact_recall"]["fact_recall_dostepne"] is None
    assert res["per_question"]["Q02"]["fact_recall"]["fact_recall_dostepne"] is None
    overall = res["summary"]["fact_recall"]["overall"]
    assert overall["fact_recall"] == 1.0 and overall["fact_recall_dostepne"] is None


def test_metrics_apply_only_to_their_types():
    items = [item("Q01", "fakt_lokalny", [Fact("F1", "OCENA:jest", ())]),
             item("Q20", "bledne_zalozenie", [Fact("F1", "x", ())], answer="Założenie pytania jest błędne: …"),
             item("Q19", "brak_danych", [], answer="Klientka leczy się od 2010.")]
    res = run(items, get_metrics(["fact_recall", "refusal"]), FakeJudge(), log=lambda *_: None)
    assert set(res["per_question"]["Q01"]) == {"type", "fact_recall"}
    assert res["per_question"]["Q20"]["refusal"]["refusal"] == 1.0
    assert res["per_question"]["Q20"]["refusal"]["refusal_regula"] == 1.0
    assert res["per_question"]["Q19"]["refusal"]["refusal"] == 0.0
    assert res["summary"]["refusal"]["by_type"]["brak_danych"]["refusal"] == 0.0


def test_rule_filter_phrases():
    assert rule_hit("We fragmentach nie ma informacji o leczeniu.", "brak_danych")
    assert rule_hit("Założenie pytania jest błędne: to była siostra.", "bledne_zalozenie")
    assert rule_hit("Nie — to terapeuta zaproponował ćwiczenie [003, T041].", "bledne_zalozenie")
    assert rule_hit("To nie klientka, lecz terapeutka wspomniała o pracy.", "bledne_zalozenie")
    assert not rule_hit("Klientka mówiła o niepokoju przed pracą [003, T041].", "bledne_zalozenie")
    assert not rule_hit("Klientka leczy się od roku.", "brak_danych")


def test_new_metric_is_picked_up_by_registry():
    @register
    class Words(Metric):
        name = "test_words"
        score_keys = ("words",)

        def score_item(self, it, judge):
            return {"words": len(it.answer.split())}
    try:
        res = run([item("Q01", "parafraza", [], answer="a b c")], get_metrics(["test_words"]), None,
                  log=lambda *_: None)
        assert res["summary"]["test_words"]["overall"]["words"] == 3
    finally:
        METRICS.pop("test_words")


def test_save_and_calibration(tmp_path):
    facts = [Fact("F1", "OCENA:jest", ()), Fact("F2", "OCENA:brak", ())]
    res = run([item("Q01", "chronologia", facts)], get_metrics(["fact_recall"]), FakeJudge(), log=lambda *_: None)
    _, cpath = save(res, tmp_path, "003", {"judge": "fake:test"})
    rows = list(csv.DictReader(cpath.open(encoding="utf-8")))
    rows[0]["human"], rows[1]["human"] = "jest", "częściowo"
    with cpath.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    assert agreement(cpath)["fact_recall"] == {"n": 2, "zgodnosc": 0.5, "kappa": 0.333}
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0


def test_judge_cache(tmp_path):
    class Counting(Judge):
        backend = "ollama"
        n = 0

        def _call(self, prompt, schema, system):
            Counting.n += 1
            return {"ok": True}
    j = Counting("m", cache_dir=tmp_path)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    assert j.ask("p", schema) == {"ok": True} and j.ask("p", schema) == {"ok": True}
    assert Counting.n == 1 and j.cache_hits == 1


def test_judge_truncated_is_not_retried(tmp_path):
    import pytest
    from unittest.mock import MagicMock, patch
    from thelpy_rag.evaluation.llm_metrics.judge import JudgeTruncated, OllamaJudge
    resp = MagicMock()
    resp.json.return_value = {"done_reason": "length", "message": {"content": '{"oceny": [{"nr": 1'},
                              "prompt_eval_count": 4314, "eval_count": 3878}
    j = OllamaJudge("m", cache_dir=tmp_path)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    with patch("thelpy_rag.evaluation.llm_metrics.judge.requests.post", return_value=resp) as post, \
            patch("thelpy_rag.evaluation.llm_metrics.judge.time.sleep") as sleep:
        with pytest.raises(JudgeTruncated):
            j.ask("p", schema)
    assert post.call_count == 1 and not sleep.called


def test_faithfulness_verify_schema_fixes_list_length():
    from thelpy_rag.evaluation.llm_metrics.metrics.faithfulness import VERIFY_SCHEMA, verify_schema
    oceny = verify_schema(7)["properties"]["oceny"]
    assert oceny["minItems"] == oceny["maxItems"] == 7
    assert "maxItems" not in VERIFY_SCHEMA["properties"]["oceny"]   # stała bazowa nietknięta


def test_faithfulness_prompts_attribution_rules():
    """Twierdzenie o wypowiedzi ocenia się po tym, czy padła (nie czy jest trafna); wyliczenia rozbijane;
    uzasadnienie z numerem tury i zgodne z oceną. Oba prompty muszą się dalej formatować."""
    from thelpy_rag.evaluation.llm_metrics.metrics.faithfulness import EXTRACT_PROMPT, VERIFY_PROMPT
    verify = VERIFY_PROMPT.format(context="T094 Therapist: gdybym był na Pani miejscu…", claims="1. x")
    extract = EXTRACT_PROMPT.format(question="q", answer="a")
    assert "jeśli ta osoba to powiedziała" in verify and "Nie oceniasz, czy jej interpretacja jest trafna" in verify
    assert "wypowiedzi warunkowej" in verify and "interpretacja dodana przez odpowiedź" in verify
    assert "numer tury" in verify and "Uzasadnienie musi zgadzać się z oceną" in verify
    assert "Wyliczenia rozbijaj" in extract and "Zachowaj, kto coś powiedział" in extract


def test_context_is_read_from_results_without_session(tmp_path):
    import json
    from thelpy_rag.evaluation.llm_metrics import load_items
    bench = {"source_session_id": "003", "questions": [
        {"id": "Q01", "type": "fakt_lokalny", "question": "?",
         "required_info": [{"id": "F1", "fakt": "a", "evidence": ["T002"]},
                           {"id": "F2", "fakt": "b", "evidence": ["T050"]}]}]}
    res = {"setup": {"strategy": "turnbud512"}, "stats": {"session_id": "003"}, "questions": [
        {"id": "Q01", "answer": "odp", "context": "TEKST KONTEKSTU",
         "hits": [{"chunk_index": 0, "turn_ids": ["T001", "T002"]}, {"chunk_index": 3, "turn_ids": ["T010"]}]}]}
    (tmp_path / "b.json").write_text(json.dumps(bench))
    (tmp_path / "r.json").write_text(json.dumps(res))
    [it] = load_items(tmp_path / "b.json", tmp_path / "r.json", session_path=tmp_path / "brak.json")
    assert it.context_turns == {"T001", "T002", "T010"} and it.context_text == "TEKST KONTEKSTU"
    assert [it.fact_available(f) for f in it.facts] == [True, False]


def test_pool_counts_every_question_once(tmp_path):
    import json
    from thelpy_rag.evaluation.llm_metrics.runner import find_benchmarks, pool, session_results
    a = run([item("Q01", "fakt_lokalny", [Fact("F1", "OCENA:jest", ())])],
            get_metrics(["fact_recall"]), FakeJudge(), log=lambda *_: None)
    b = run([item("Q01", "fakt_lokalny", [Fact("F1", "OCENA:brak", ())]),
             item("Q02", "relacje", [Fact("F1", "OCENA:brak", ())])],
            get_metrics(["fact_recall"]), FakeJudge(), log=lambda *_: None)
    s = pool([a, b], get_metrics(["fact_recall"]))["fact_recall"]
    assert s["overall"]["n_fact_recall"] == 3                      # Q01 z obu sesji liczone osobno
    assert s["overall"]["fact_recall"] == round(1 / 3, 4)            # po pytaniach, nie po sesjach (0.5)
    assert s["by_type"]["fakt_lokalny"]["fact_recall"] == 0.5

    (tmp_path / "benchmark_x.json").write_text(json.dumps({"source_session_id": "002"}))
    (tmp_path / "benchmark_y.json").write_text(json.dumps({"source_session_id": "003"}))
    for n in ("002.json", "003.json", "llm_metrics_003__g.json", "004.json"):
        (tmp_path / n).write_text("{}")
    benches = find_benchmarks(tmp_path)
    assert set(benches) == {"002", "003"}
    assert [p.name for p in session_results(tmp_path, benches)] == ["002.json", "003.json"]


class FakeEmbedder:
    """Słowo -> stały wektor; pytanie oryginalne to 'q'."""
    model = "fake-embed"
    VECS = {"q": [1, 0], "a": [1, 0], "b": [0, 1], "c": [1, 1]}

    def embed_documents(self, texts):
        return [self.VECS.get(t, [0, 1]) for t in texts]


def test_answer_relevancy_cosine_evasive_and_types():
    from thelpy_rag.evaluation.llm_metrics.metrics.answer_relevancy import AnswerRelevancy
    m = AnswerRelevancy(embedder=FakeEmbedder())
    items = [QAItem("003", "Q01", "fakt_lokalny", "q", [], "a b c"),
             QAItem("003", "Q02", "relacje", "q", [], "a b nie ma informacji"),
             QAItem("003", "Q19", "brak_danych", "q", [], "a b c")]
    res = run(items, [m], FakeJudge(), log=lambda *_: None)
    q1 = res["per_question"]["Q01"]["answer_relevancy"]
    assert abs(q1["cos_mean"] - (1 + 0 + 2 ** -0.5) / 3) < 1e-4      # cos(a)=1, cos(b)=0, cos(c)=1/√2
    assert q1["answer_relevancy"] == q1["cos_mean"] and q1["wymijajaca"] == 0.0
    q2 = res["per_question"]["Q02"]["answer_relevancy"]
    assert q2["answer_relevancy"] == 0.0 and q2["cos_mean"] > 0          # wymijająca: zero mimo podobieństwa
    assert q2["wymijajaca"] == 1.0 and q2["wymijajaca_regula"] == 1.0
    assert "Q19" not in res["per_question"]                                # odmowy nie liczymy
    assert res["summary"]["answer_relevancy"]["overall"]["wymijajaca"] == 0.5


def test_cite_recall_example_from_definition():
    facts = [Fact("F1", "", ("T027", "T028")), Fact("F2", "", ("T032",)),
             Fact("F3", "", ("T035", "T036", "T038")), Fact("F4", "", ("T044", "T046", "T047")),
             Fact("F5", "w sesji nie ma mowy o X", ())]                        # bez evidence: poza mianownikiem
    it = item("Q01", "fakt_lokalny", facts, answer="… [002, T027–T030] … [002, T036].",
              context={"T027", "T028", "T029", "T030", "T035", "T036"})
    r = run([it], get_metrics(["cite_recall"]), None, log=lambda *_: None)["per_question"]["Q01"]["cite_recall"]
    assert r["cite_recall_fakty"] == 0.5                       # F1 i F3 z 4
    assert r["cite_recall_fakty_dostepne"] == 1.0              # dostępne były tylko F1 i F3
    assert r["cytowane_tury"] == 5
    no_cite = item("Q02", "relacje", facts[:1], answer="bez cytowań")
    r2 = run([no_cite], get_metrics(["cite_recall"]), None, log=lambda *_: None)["per_question"]["Q02"]["cite_recall"]
    assert r2["cite_recall_fakty"] == 0.0 and r2["cytowane_tury"] == 0


def test_compact_turns():
    from thelpy_rag.evaluation.llm_metrics.metrics.cite_recall import compact_turns
    assert compact_turns(["T036", "T027", "T028", "T029"]) == ["T027–T029", "T036"]
    assert compact_turns([]) == []


def test_cite_out_ctx_counts_citations_not_turns():
    ctx = {"T027", "T028", "T029", "T030", "T036"}
    answer = "[002, T027] [002, T028] [002, T036] [002, T027–T030] [002, T559–T594] [002, T027]"
    r = run([item("Q01", "fakt_lokalny", [], answer=answer, context=ctx)], get_metrics(["cite_out_ctx"]), None,
            log=lambda *_: None)["per_question"]["Q01"]["cite_out_ctx"]
    assert r["cytowania"] == 5                                   # powtórzone [T027] liczy się raz
    assert r["cite_out_ctx"] == 0.2                              # 1 zmyślone z 5, mimo że ma 36 tur
    assert r["zmyslone"] == [{"cytowanie": "T559–T594", "tury_poza_kontekstem": ["T559–T594"]}]
    part = run([item("Q02", "relacje", [], answer="[002, T029–T031]", context=ctx)], get_metrics(["cite_out_ctx"]),
               None, log=lambda *_: None)["per_question"]["Q02"]["cite_out_ctx"]
    assert part["cite_out_ctx"] == 1.0 and part["zmyslone"][0]["tury_poza_kontekstem"] == ["T031"]   # c ⊄ K
    none = run([item("Q03", "relacje", [], answer="bez cytowań", context=ctx)], get_metrics(["cite_out_ctx"]),
               None, log=lambda *_: None)["per_question"]["Q03"]["cite_out_ctx"]
    assert none["cite_out_ctx"] is None


def fitem(qid, qtype, answer, context="FRAGMENTY"):
    return QAItem("003", qid, qtype, "pytanie?", [], answer, context_turns={"T001"} if context else None,
                  context_text=context)


def test_faithfulness_example_from_definition():
    answer = "a OCENA:poparte; b OCENA:poparte; c OCENA:poparte; d OCENA:niepoparte; e OCENA:sprzeczne"
    res = run([fitem("Q01", "fakt_lokalny", answer)], get_metrics(["faithfulness"]), FakeJudge(),
              log=lambda *_: None)
    r = res["per_question"]["Q01"]["faithfulness"]
    assert r["faithfulness"] == 0.6 and r["twierdzenia"] == 5
    assert r["z_niepopartym"] == 1.0 and r["hallucination"] == 1.0
    assert (r["poparte"], r["niepoparte"], r["sprzeczne"]) == (3, 1, 1)
    assert len(res["judgments"]) == 5 and res["judgments"][4]["judge"] == "sprzeczne"


def test_faithfulness_refusal_unknown_context_and_rates():
    items = [fitem("Q01", "relacje", "a OCENA:poparte; b OCENA:sprzeczne"),
             fitem("Q02", "relacje", "a OCENA:poparte; b OCENA:niepoparte"),
             fitem("Q03", "relacje", "a OCENA:poparte"),
             fitem("Q19", "brak_danych", "   "),                       # brak twierdzeń (czysta odmowa)
             fitem("Q20", "brak_danych", "a OCENA:poparte", context=None)]
    res = run(items, get_metrics(["faithfulness"]), FakeJudge(), log=lambda *_: None)
    pq = res["per_question"]
    assert pq["Q19"]["faithfulness"]["faithfulness"] is None
    assert pq["Q19"]["faithfulness"]["hallucination"] == 0.0 and pq["Q19"]["faithfulness"]["z_niepopartym"] == 0.0
    assert pq["Q20"]["faithfulness"]["hallucination"] is None
    s = res["summary"]["faithfulness"]
    rel = s["by_type"]["relacje"]
    assert rel["faithfulness"] == round((0.5 + 0.5 + 1) / 3, 4)
    assert rel["hallucination"] == round(1 / 3, 4) and rel["z_niepopartym"] == round(1 / 3, 4)
    assert s["by_type"]["brak_danych"]["hallucination"] == 0.0 and s["by_type"]["brak_danych"]["n_hallucination"] == 1
    assert s["overall"]["hallucination"] == 0.25 and s["overall"]["n_hallucination"] == 4
    assert s["overall"]["n_faithfulness"] == 3


def test_faithfulness_align_by_number_and_missing():
    from thelpy_rag.evaluation.llm_metrics.metrics.faithfulness import align
    out = align(["x", "y", "z"], [{"nr": 2, "ocena": "sprzeczne"}, {"nr": 1, "ocena": "poparte"}])
    assert [c["ocena"] for c in out] == ["poparte", "sprzeczne", None]


# --- jezyk ----------------------------------------------------------------------------------------------
class FakeLingua:
    """Zakresy obce = zdania zaczynające się od 'She' (jak wynik detect_multiple_languages_of)."""
    class R:
        def __init__(self, lang, s, e):
            from types import SimpleNamespace
            self.language, self.start_index, self.end_index = SimpleNamespace(name=lang), s, e

    def detect_multiple_languages_of(self, text):
        i = text.find("She ")
        if i < 0:
            return [self.R("POLISH", 0, len(text))]
        j = text.find(".", i) + 1
        return [self.R("POLISH", 0, i), self.R("ENGLISH", i, j), self.R("POLISH", j, len(text))]


class LangJudge:
    """Korektor: zwraca z góry podane błędy (część celowo zmyślona)."""
    name = "fake:lang"

    def __init__(self, bledy, ocena=3):
        self.bledy, self.ocena = bledy, ocena

    def ask(self, prompt, schema, system=None):
        return {"bledy": self.bledy, "ocena": self.ocena}


def fake_lt(matches):
    from thelpy_rag.evaluation.llm_metrics.polish import detect_languagetool
    return lambda text: detect_languagetool(text, matches=[m(text) for m in matches])


def lt_match(word, cat, fix=""):
    def f(text):
        i = text.find(word)
        return {"offset": i, "length": len(word), "message": "", "replacements": [{"value": fix}],
                "rule": {"id": "X", "category": {"id": cat}}}
    return f


def lang_metric(**kw):
    from thelpy_rag.evaluation.llm_metrics.metrics.language_quality import LanguageQuality
    return LanguageQuality(lingua=FakeLingua(), **kw)


def test_polish_validators_and_merge():
    answer = ("Klientka opowiada o rozmowe z mamą i Kasią. She is characterized by strong feelings. "
              "Terapeutka adresuje problem, to robi sens. Klient mówi „no i tego jakby” [002, T027–T030]. "
              "Mama mówi że przyjdzie. Ma 你好 w notatkach.")
    judge = LangJudge([
        {"fragment": "opowiada o rozmowe z mamą", "poprawka": "opowiada o rozmowie z mamą", "typ": "ortografia"},
        {"fragment": "Mama mówi że przyjdzie", "poprawka": "Mama mówi, że przyjdzie", "typ": "interpunkcja"},
        {"fragment": "tego fragmentu nie ma", "poprawka": "x", "typ": "odmiana"}])
    lt = fake_lt([lt_match("rozmowe", "TYPOS", "rozmowie"), lt_match("Kasią", "TYPOS"),
                  lt_match("[cytat]", "PUNCTUATION"), lt_match("problem", "STYLE")])
    r = run([item("Q01", "fakt_lokalny", [], answer=answer)], [lang_metric(languagetool=lt)], judge,
            log=lambda *_: None)["per_question"]["Q01"]["jezyk"]
    errs = {e["fragment"]: e for e in r["errors"]}
    assert errs["rozmowe"]["obszar"] == "nieistniejace_slowa"                      # Morfeusz wygrywa
    assert errs["rozmowe"]["zrodla"] == ["morfeusz", "languagetool", "llm"]          # 3 źródła -> 1 błąd
    assert "Kasią" not in errs                                                       # nazwa własna pominięta
    assert errs["She is characterized by strong feelings"]["obszar"] == "jezyk_odpowiedzi"
    assert errs["你好"]["zrodla"] == ["alfabet"]
    assert errs["adresuje"]["obszar"] == errs["robi sens"]["obszar"] == "obce_i_kalki"
    assert errs["mówi"]["obszar"] == "ortografia_interpunkcja"                       # zawężone do słowa przed przecinkiem
    assert len(r["errors"]) == 6 and r["bledy"] == 6
    assert len(r["odrzucone_llm"]) == 1                                              # zmyślony fragment
    assert {s["kategoria"] for s in r["pominiete_lt"]} == {"TYPOS", "PUNCTUATION", "STYLE"}
    assert r["slowa_obce"] == 7 and abs(r["err_rate"] - 100 * 6 / r["slowa"]) < 1e-9
    ob = r["obszary"]["nieistniejace_slowa"]
    assert ob["bledy"] == 1 and ob["zrodla"]["morfeusz"] == 1 and ob["wylacznie"]["morfeusz"] == 0
    assert r["obszary"]["ortografia_interpunkcja"]["zrodla"] == {**{v: 0 for v in ob["zrodla"]}, "languagetool": 1,
                                                                 "llm": 2}


def test_language_aggregate_pooled_vs_mean():
    m = lang_metric(validators=["reguly", "morfeusz"])
    items = [item("Q01", "relacje", [], answer="To robi sens."),                                  # 1 błąd / 3 słowa
             item("Q02", "relacje", [], answer=" ".join(["Klientka mówi o pracy i domu."] * 6)),  # 0 / 36
             item("Q03", "brak_danych", [], answer="Klient adresuje rozmowe.")]                    # 2 / 3
    res = run(items, [m], None, log=lambda *_: None)
    rel = res["summary"]["jezyk"]["by_type"]["relacje"]
    assert rel["err_rate"] == round(100 * 1 / 39, 4)                     # łącznie: Σbłędów / Σsłów
    assert rel["err_rate_srednia"] == round((100 / 3 + 0) / 2, 4)        # średnia po odpowiedziach
    assert rel["bez_bledow"] == 0.5
    ov = res["summary"]["jezyk"]["overall"]
    assert ov["n_bledow"] == 3 and ov["n_slow"] == 42
    ob = ov["obszary"]
    assert ob["obce_i_kalki"]["bledy"] == 2 and ob["nieistniejace_slowa"]["bledy"] == 1
    assert abs(sum(a["udzial"] for a in ob.values() if a["udzial"]) - 1) < 1e-3
    assert ob["obce_i_kalki"]["odp_z_bledem"] == round(2 / 3, 4)
    assert ob["obce_i_kalki"]["zrodla"]["reguly"] == {"trafienia": 2, "wylacznie": 2}
    assert ov["nieistniejace_slowa"] == round(100 / 42, 4)                # płaski klucz do tabeli
    from thelpy_rag.evaluation.llm_metrics.runner import overall_row, pool
    assert "jezyk.obszary" not in overall_row(res["summary"])
    assert pool([res, res], [m])["jezyk"]["overall"]["n_bledow"] == 6
    assert not m.needs_judge


def test_language_precision(tmp_path):
    from thelpy_rag.evaluation.llm_metrics.calibration import precision
    rows = [("obce_i_kalki", "reguly", "obce_i_kalki"), ("nieistniejace_slowa", "morfeusz+llm", "ortografia_interpunkcja"),
            ("odmiana_skladnia", "llm", "brak"), ("odmiana_skladnia", "llm", "")]
    path = tmp_path / "j.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "judge", "regula", "human"])
        w.writeheader()
        w.writerows({"metric": "jezyk", "judge": j, "regula": r, "human": h} for j, r, h in rows)
    p = precision(path)
    assert p["ogolem"] == {"n": 3, "precyzja": 0.667, "zgodnosc_obszaru": 0.5}
    assert p["walidatory"]["llm"]["precyzja"] == 0.5 and p["obszary"]["odmiana_skladnia"]["precyzja"] == 0.0


def test_language_pilot_regressions():
    from thelpy_rag.evaluation.llm_metrics.polish import analyze, clean_with_gaps
    from thelpy_rag.generation.language_check import clean
    answer = "- W [003, T045] klientka mówi, np. o pracy, tzw. stresie. 1. T220–T222 She is."
    text, gaps = clean_with_gaps(answer)
    assert text == clean(answer) and text[gaps[0]:].startswith("klientka")
    lt = fake_lt([lt_match("W klientka", "SYNTAX")])
    r = analyze(answer, None, {"lingua", "morfeusz", "languagetool"}, languagetool=lt, lingua=FakeLingua())
    assert r["errors"] == []      # „np.”/„tzw.” to skróty; w „She is” Morfeusz zna połowę słów („is”) -> nie obcy
    assert [i["typ"] for i in r["przy_cytowaniu"]] == ["skladnia"]   # „W klientka” to artefakt usunięcia cytowania
    r2 = analyze("Klientka mówi. 1. T220–T222 T300.", None, {"lingua"}, lingua=FakeLingua())
    assert r2["errors"] == []


# --- kalibracja answer relevancy -----------------------------------------------------------------
class CalEmbedder:
    """Tekst -> wektor z tabeli; nieznane teksty -> [0, 0, 1]."""
    model = "bge-m3"
    VECS = {"A1": [1, 0, 0], "A2": [0.8, 0.6, 0], "B1": [0, 1, 0], "pA1": [1, 0, 0], "pA2": [0.8, 0.6, 0],
            "pB1": [0, 1, 0]}

    def embed_documents(self, texts):
        return [self.VECS.get(t, [0, 0, 1]) for t in texts]


class ParaJudge:
    name = "fake:para"

    def ask(self, prompt, schema, system=None):
        q = prompt.split("Pytanie: ")[1].strip()
        return {"parafrazy": [f"p{q}"] * 3}


def test_relevancy_calibration_floor_ceiling_and_normalize():
    from thelpy_rag.evaluation.llm_metrics import relevancy_calibration as RC
    qs = [{"session": "001", "qid": "Q1", "type": "t", "question": "A1"},
          {"session": "001", "qid": "Q2", "type": "t", "question": "A2"},
          {"session": "002", "qid": "Q1", "type": "t", "question": "B1"}]
    cal = RC.calibrate(qs, ParaJudge(), CalEmbedder(), log=lambda *_: None)
    assert cal["values"]["ta_sama_sesja"] == [0.8]               # A1·A2
    assert sorted(cal["values"]["inna_sesja"]) == [0.0, 0.6]     # A1·B1, A2·B1
    assert cal["floor"] == 0.8 and cal["ceiling"] == 1.0         # parafrazy identyczne -> cos 1
    assert abs(RC.normalize(0.9, cal) - 0.5) < 1e-9
    assert RC.normalize(None, cal) is None and RC.normalize(0.9, None) is None


def test_relevancy_neighbor_rank():
    from thelpy_rag.evaluation.llm_metrics import relevancy_calibration as RC
    qs = [{"session": "001", "qid": "Q1", "type": "t", "question": "A1"},
          {"session": "001", "qid": "Q2", "type": "t", "question": "B1"}]
    entries = [{"session": "001", "qid": "Q1", "judge": "j", "cos_mean": 1.0, "wymijajaca": 0.0, "pytania_gen": ["A1"]},
               {"session": "001", "qid": "Q2", "judge": "j", "cos_mean": 0.0, "wymijajaca": 0.0, "pytania_gen": ["A1"]}]
    r = RC.neighbor_ranks(entries, qs, CalEmbedder())
    assert r[0]["ranga"] == 1 and r[1]["ranga"] == 2 and r[1]["najblizsze_cudze"] == "Q1"


def test_answer_relevancy_norm_with_calibration():
    from thelpy_rag.evaluation.llm_metrics.metrics.answer_relevancy import AnswerRelevancy
    m = AnswerRelevancy(embedder=FakeEmbedder(), calibration={"floor": 0.5, "ceiling": 1.0})
    items = [QAItem("003", "Q01", "fakt_lokalny", "q", [], "a a a"),
             QAItem("003", "Q02", "relacje", "q", [], "a b nie ma informacji")]
    res = run(items, [m], FakeJudge(), log=lambda *_: None)
    assert res["per_question"]["Q01"]["answer_relevancy"]["answer_relevancy_norm"] == 1.0
    assert res["per_question"]["Q02"]["answer_relevancy"]["answer_relevancy_norm"] == 0.0   # wymijająca
    assert AnswerRelevancy(embedder=FakeEmbedder()).calibration is None   # inny model niż w pliku
