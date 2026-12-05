"""Poprawność polszczyzny odpowiedzi: ErrRate z rozbiciem na 5 obszarów walidacji.

    ErrRate = 100 · #błędów / #słów po language_check.clean()

clean() usuwa cytowania tur i dosłowne cytaty z transkrypcji (mowa potoczna z nagrania nie jest błędem odpowiedzi).
Błędy z kilku walidatorów są scalane po pozycji w tekście (polish.merge), więc jeden błąd liczy się raz.

Obszary (polish.AREAS) i walidatory:
  1. jezyk_odpowiedzi        lingua + regex alfabetów
  2. obce_i_kalki            reguły EN_WORDS / CALQUES (+ korektor LLM)
  3. nieistniejace_slowa     Morfeusz2 (+ LLM)
  4. odmiana_skladnia        korektor LLM (+ LanguageTool)
  5. ortografia_interpunkcja LanguageTool (+ LLM)

Agregacja (per typ pytania i ogółem): err_rate łącznie (Σbłędów / Σsłów), obok średnia po odpowiedziach,
odsetek odpowiedzi bez błędu, odsetek słów obcych i dla każdego obszaru: błędy na 100 słów, odsetek odpowiedzi
z ≥ 1 błędem, udział w błędach oraz trafienia każdego walidatora (i ile błędów złapał tylko on).

Walidatory włącza LANG_VALIDATORS (po przecinku; domyślnie wszystkie: alfabet,lingua,reguly,morfeusz,languagetool,llm).
LanguageTool: docker compose up -d languagetool.
"""
from __future__ import annotations

import os
from statistics import mean

from ..base import Metric, register
from ..polish import AREAS, VALIDATORS, analyze


def _r(x, nd=4):
    return None if x is None else round(x, nd)


@register
class LanguageQuality(Metric):
    name = "jezyk"
    needs_judge = True
    score_keys = ("err_rate", "bez_bledow", "odsetek_slow_obcych", "ocena_llm")

    def __init__(self, validators=None, languagetool=None, lingua=None):
        env = os.environ.get("LANG_VALIDATORS")
        self.validators = tuple(validators or (env.split(",") if env else VALIDATORS))
        unknown = set(self.validators) - set(VALIDATORS)
        if unknown:
            raise ValueError(f"nieznane walidatory {sorted(unknown)}; dostępne: {VALIDATORS}")
        self.needs_judge = "llm" in self.validators
        self.languagetool, self.lingua = languagetool, lingua

    def score_item(self, item, judge):
        a = analyze(item.answer, judge, self.validators, self.languagetool, self.lingua)
        n_words, errors = a["slowa"], a["errors"]
        if not n_words:
            return {"err_rate": None, "bez_bledow": None, "slowa": 0, "bledy": None, "slowa_obce": None,
                    "odsetek_slow_obcych": None, "ocena_llm": a["ocena_llm"], "obszary": None, "errors": []}
        obszary = {}
        for area in AREAS:
            in_area = [e for e in errors if e["obszar"] == area]
            obszary[area] = {
                "bledy": len(in_area),
                "zrodla": {v: sum(1 for i in a["issues"] if i["zrodlo"] == v and i["obszar"] == area)
                           for v in self.validators},
                "wylacznie": {v: sum(1 for e in in_area if e["zrodla"] == [v]) for v in self.validators},
            }
        return {
            "err_rate": 100 * len(errors) / n_words,
            "bez_bledow": float(not errors),
            "slowa": n_words, "bledy": len(errors),
            "slowa_obce": a["slowa_obce"], "odsetek_slow_obcych": a["slowa_obce"] / n_words,
            "ocena_llm": a["ocena_llm"],
            "obszary": obszary,
            "errors": [{k: e[k] for k in ("fragment", "obszar", "typ", "poprawka", "zrodla", "typy_zgloszone")}
                       for e in errors],
            "odrzucone_llm": a["odrzucone_llm"], "pominiete_lt": a["pominiete_lt"],
            "przy_cytowaniu": [{k: i[k] for k in ("fragment", "typ", "zrodlo")} for i in a["przy_cytowaniu"]],
            "judgments": [{"metric": self.name, "qid": item.qid, "type": item.type, "item_id": f"{item.qid}-E{i}",
                           "question": item.question, "answer": item.answer, "reference": e["fragment"],
                           "dostepny": None, "judge": e["obszar"], "regula": "+".join(e["zrodla"]),
                           "uzasadnienie": f"{e['typ']}: {e['poprawka']}"}
                          for i, e in enumerate(errors, 1)],
        }

    def aggregate(self, rows: list[dict]) -> dict:
        def agg(rs):
            rs = [r for r in rs if r.get("slowa")]
            W = sum(r["slowa"] for r in rs)
            B = sum(r["bledy"] for r in rs)
            oceny = [r["ocena_llm"] for r in rs if r.get("ocena_llm") is not None]
            out = {"err_rate": _r(100 * B / W) if W else None,
                   "err_rate_srednia": _r(mean(r["err_rate"] for r in rs)) if rs else None,
                   "bez_bledow": _r(mean(r["bez_bledow"] for r in rs)) if rs else None,
                   "odsetek_slow_obcych": _r(sum(r["slowa_obce"] for r in rs) / W) if W else None,
                   "ocena_llm": _r(mean(oceny)) if oceny else None,
                   "n_odpowiedzi": len(rs), "n_slow": W, "n_bledow": B}
            validators = sorted({v for r in rs for v in r["obszary"][AREAS[0]]["zrodla"]}, key=VALIDATORS.index)
            obszary = {}
            for area in AREAS:
                n = sum(r["obszary"][area]["bledy"] for r in rs)
                out[area] = _r(100 * n / W) if W else None          # płaski klucz do tabeli porównawczej
                obszary[area] = {
                    "bledy": n,
                    "na_100_slow": out[area],
                    "udzial": _r(n / B) if B else None,
                    "odp_z_bledem": _r(mean(float(r["obszary"][area]["bledy"] > 0) for r in rs)) if rs else None,
                    "zrodla": {v: {"trafienia": sum(r["obszary"][area]["zrodla"].get(v, 0) for r in rs),
                                   "wylacznie": sum(r["obszary"][area]["wylacznie"].get(v, 0) for r in rs)}
                               for v in validators},
                }
            out["obszary"] = obszary
            return out

        by_type = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r)
        return {"overall": agg(rows), "by_type": {t: agg(rs) for t, rs in sorted(by_type.items())}}
