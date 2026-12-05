"""Walidatory polszczyzny dla metryki `jezyk`: każdy zwraca trafienia z pozycjami w tekście po clean().

Pięć obszarów walidacji (każdy błąd trafia do dokładnie jednego):

  jezyk_odpowiedzi        — fragmenty w innym języku / alfabecie      lingua + regex alfabetów
  obce_i_kalki            — „adresować problem”, „robi sens”, „session”  reguły EN_WORDS, CALQUES (+ LLM)
  nieistniejace_slowa     — zmyślone formy, zlepki                    Morfeusz2 (+ LLM)
  odmiana_skladnia        — przypadek, liczba, rodzaj, składnia        korektor LLM (+ LanguageTool)
  ortografia_interpunkcja — literówki, przecinki                      LanguageTool (+ LLM)

Trafienia o nakładających się zakresach są scalane (`merge`) w jeden błąd z listą źródeł; obszar scalonego
błędu wybiera najpewniejsze źródło (PRIORITY). Moduł nie zależy od Metric — można go używać w notebooku:

    from thelpy_rag.evaluation.llm_metrics.polish import analyze
    analyze("Klientka opowiada o rozmowe z mamą.", judge=None, validators={"morfeusz"})
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from ... import config
from ...generation.language_check import (CALQUES, CITATION_RE, EN_WORDS, FOREIGN_SCRIPT_RE, JUDGE_SYSTEM, SCHEMA,
                                          clean, filter_llm_errors)

AREAS = ("jezyk_odpowiedzi", "obce_i_kalki", "nieistniejace_slowa", "odmiana_skladnia", "ortografia_interpunkcja")
VALIDATORS = ("alfabet", "lingua", "reguly", "morfeusz", "languagetool", "llm")
PRIORITY = {v: i for i, v in enumerate(VALIDATORS)}   # przy scalaniu wygrywa źródło wcześniejsze na liście

# typ błędu korektora LLM (language_check.ERROR_TYPES) -> obszar
TYPE_AREA = {"obce_slowo": "obce_i_kalki", "kalka": "obce_i_kalki", "slownictwo": "obce_i_kalki",
             "nieistniejace_slowo": "nieistniejace_slowa",
             "odmiana": "odmiana_skladnia", "rodzaj": "odmiana_skladnia", "skladnia": "odmiana_skladnia",
             "ortografia": "ortografia_interpunkcja", "interpunkcja": "ortografia_interpunkcja"}

# kategoria LanguageTool -> (obszar, typ); kategorie spoza mapy są pomijane (lista w wyniku: pominiete_lt)
LT_AREA_MAP = {"TYPOS": ("ortografia_interpunkcja", "ortografia"),
               "CASING": ("ortografia_interpunkcja", "ortografia"),
               "PUNCTUATION": ("ortografia_interpunkcja", "interpunkcja"),
               "GRAMMAR": ("odmiana_skladnia", "odmiana"),
               "SYNTAX": ("odmiana_skladnia", "skladnia")}
LT_DISABLED_CATEGORIES = ("TYPOGRAPHY", "STYLE")   # typografia (cudzysłowy, spacje) i styl — nie błędy; dostroić po pilotażu
LT_DISABLED_RULES = ("PL_UNPAIRED_BRACKETS",)      # niesparowane cudzysłowy „…" — typografia, nie błąd językowy
LT_CACHE_DIR = Path("data/judge_cache/languagetool")

LINGUA_LANGUAGES = ("POLISH", "ENGLISH", "GERMAN", "FRENCH", "SPANISH", "RUSSIAN", "UKRAINIAN", "CHINESE")
MIN_FOREIGN_WORDS = 2          # krótszy zakres „obcy” według lingua to zwykle szum; pojedyncze słowa łapie EN_WORDS

WORD_RE = re.compile(r"\w+")
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
PLACEHOLDER_RE = re.compile(r"„?\[cytat\]”?")
GAP_SENSITIVE_TYPES = {"odmiana", "rodzaj", "skladnia", "interpunkcja"}   # błędy kontekstowe, które może wywołać
                                                                          # usunięte cytowanie („W [T045] klientka”)


@dataclass
class Issue:
    start: int
    end: int
    fragment: str
    obszar: str
    typ: str
    zrodlo: str
    poprawka: str = ""


def _issue(text, start, end, obszar, typ, zrodlo, poprawka=""):
    return Issue(start, end, text[start:end], obszar, typ, zrodlo, poprawka)


def _overlaps(a0, a1, spans) -> bool:
    return any(a0 < b1 and b0 < a1 for b0, b1 in spans)


def words(text: str) -> list[re.Match]:
    """Słowa tekstu bez placeholdera „[cytat]” (usunięte cytaty z nagrania)."""
    ph = [m.span() for m in PLACEHOLDER_RE.finditer(text)]
    return [m for m in WORD_RE.finditer(text) if not _overlaps(*m.span(), ph)]


def count_words(text: str) -> int:
    return len(words(text))


def clean_with_gaps(answer: str) -> tuple[str, list[int]]:
    """clean(answer) oraz pozycje w wyniku, z których usunięto cytowania tur. Po usunięciu „W [003, T045] klientka”
    zostaje „W klientka”: LanguageTool i korektor widzą zły przypadek, którego w odpowiedzi nie było."""
    text = clean(CITATION_RE.sub(" \x00 ", answer or ""))
    parts = re.split(r"[ \t]*\x00[ \t]*", text)
    out, gaps = parts[0], []
    for p in parts[1:]:
        if out and p and out[-1] not in " \n(" and p[0] not in ".,;:!?)\n":
            out += " "
        gaps.append(len(out))
        out += p
    lead = len(out) - len(out.lstrip())
    out = out.strip()
    return out, sorted({min(max(g - lead, 0), len(out)) for g in gaps})


def at_gap(start: int, end: int, gaps, slack: int = 1) -> bool:
    return any(start - slack <= g <= end + slack for g in gaps)


# --- Morfeusz2 (używany w obszarze 3 i do sprawdzania zakresów z lingua) -----------------------------
_MORF = None


def _morfeusz():
    global _MORF
    if _MORF is None:
        import morfeusz2
        _MORF = morfeusz2.Morfeusz()
    return _MORF


def morf_unknown(word: str) -> bool:
    """True, gdy Morfeusz nie zna słowa (znacznik ign)."""
    return any(interp[2][2] == "ign" for interp in _morfeusz().analyse(word))


def morf_polish(word: str) -> bool:
    """True, gdy słowo ma w Morfeuszu pełną interpretację (nie ign i nie sam fragment zrostu)."""
    return all(interp[2][2] not in ("ign", "frag") for interp in _morfeusz().analyse(word))


def _sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip(" \t\"„“*_(")
    return not before or before[-1] in ".!?:…\n-•" or bool(re.search(r"(^|\n)\s*\d+[.)]$", before))


def _proper_name(text: str, m: re.Match) -> bool:
    w = m.group(0)
    return (w[:1].isupper() and not _sentence_start(text, m.start())) or (len(w) > 1 and w.isupper())


# --- obszar 1: język odpowiedzi -----------------------------------------------------------------------
_LINGUA = None


def lingua_detector():
    global _LINGUA
    if _LINGUA is None:
        from lingua import Language, LanguageDetectorBuilder
        _LINGUA = LanguageDetectorBuilder.from_languages(*(getattr(Language, n) for n in LINGUA_LANGUAGES)).build()
    return _LINGUA


def lingua_spans(text: str, detector=None) -> list[tuple[int, int, str]]:
    """[(start, end, język)] fragmentów nie po polsku według lingua (detect_multiple_languages_of)."""
    det = detector or lingua_detector()
    return [(r.start_index, r.end_index, r.language.name) for r in det.detect_multiple_languages_of(text)
            if r.language.name != "POLISH"]


def detect_foreign(text: str, detector=None, use_lingua: bool = True, use_alphabet: bool = True
                   ) -> tuple[list[Issue], int]:
    """(trafienia, liczba słów obcych). Obcy alfabet: każdy ciąg znaków to trafienie. lingua: jeden błąd na ciągły
    zakres nie po polsku, jeśli ma ≥ MIN_FOREIGN_WORDS słów i większość z nich jest Morfeuszowi obca (żeby polskie
    zdanie błędnie uznane za inny język nie było błędem). Liczą się tylko słowa z samych liter: resztki cytowań
    („1. T220–T222”) lingua przypisuje losowym językom."""
    issues = []
    if use_alphabet:
        issues += [_issue(text, *m.span(), "jezyk_odpowiedzi", "obce_slowo", "alfabet")
                   for m in FOREIGN_SCRIPT_RE.finditer(text)]
    if use_lingua:
        for s, e, lang in lingua_spans(text, detector):
            ws = [m for m in words(text) if s <= m.start() < e and m.group(0).isalpha()
                  and not FOREIGN_SCRIPT_RE.search(m.group(0))]   # bez resztek cytowań (T220, „1.”)
            if len(ws) < MIN_FOREIGN_WORDS:
                continue
            if sum(morf_polish(m.group(0)) for m in ws) * 2 >= len(ws):
                continue
            iss = _issue(text, ws[0].start(), ws[-1].end(), "jezyk_odpowiedzi", "obce_slowo", "lingua")
            iss.poprawka = f"[{lang.lower()}]"
            issues.append(iss)
    spans = [(i.start, i.end) for i in issues]
    n_foreign = sum(_overlaps(*m.span(), spans) for m in words(text))
    return issues, n_foreign


# --- obszar 2: obce słowa i kalki (reguły) ------------------------------------------------------------
def detect_rules(text: str) -> list[Issue]:
    issues = [_issue(text, *m.span(), "obce_i_kalki", "obce_slowo", "reguly")
              for m in re.finditer(r"\b[A-Za-z]+\b", text) if m.group(0).lower() in EN_WORDS]
    for pat, fix in CALQUES.items():
        issues += [_issue(text, *m.span(), "obce_i_kalki", "kalka", "reguly", fix)
                   for m in re.finditer(pat, text, re.I)]
    return issues


# --- obszar 3: nieistniejące słowa (Morfeusz2) ---------------------------------------------------------
def detect_morfeusz(text: str, skip_spans=()) -> list[Issue]:
    """Słowa nieznane Morfeuszowi (ign). Pomija nazwy własne (wielka litera w środku zdania, skróty), tokeny
    z cyframi i słowa w zakresach oznaczonych już jako obcy język / obce słowo."""
    out = []
    for m in words(text):
        w = m.group(0)
        if (any(c.isdigit() for c in w) or "_" in w or _proper_name(text, m) or _overlaps(*m.span(), skip_spans)
                or FOREIGN_SCRIPT_RE.search(w)):
            continue
        if text[m.end():m.end() + 1] == "." and not morf_unknown(w + "."):
            continue   # skrót z kropką: np., tzw., itp. (Morfeusz zna je tylko z kropką)
        if morf_unknown(w):
            out.append(_issue(text, *m.span(), "nieistniejace_slowa", "nieistniejace_slowo", "morfeusz"))
    return out


# --- obszary 4–5: LanguageTool -------------------------------------------------------------------------
class LanguageToolError(RuntimeError):
    pass


def languagetool_matches(text: str, url: str | None = None, cache_dir: Path | str | None = LT_CACHE_DIR) -> list[dict]:
    """Surowe dopasowania LanguageTool (/v2/check), z cache na dysku."""
    url = (url or config.LANGUAGETOOL_URL).rstrip("/")
    data = {"language": "pl-PL", "text": text, "disabledCategories": ",".join(LT_DISABLED_CATEGORIES)}
    if LT_DISABLED_RULES:
        data["disabledRules"] = ",".join(LT_DISABLED_RULES)
    path = None
    if cache_dir:
        key = hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = Path(cache_dir) / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    try:
        r = requests.post(f"{url}/v2/check", data=data, timeout=120)
        r.raise_for_status()
    except requests.RequestException as e:
        raise LanguageToolError(f"LanguageTool niedostępny pod {url} ({e}). Uruchom: docker compose up -d "
                                "languagetool, albo wyłącz walidator: LANG_VALIDATORS bez 'languagetool'") from e
    matches = r.json().get("matches", [])
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(matches, ensure_ascii=False), encoding="utf-8")
    return matches


def detect_languagetool(text: str, matches: list[dict] | None = None, **kw) -> tuple[list[Issue], list[dict]]:
    """(trafienia, pominięte). Pomijane: kategorie spoza LT_AREA_MAP, trafienia na placeholderze „[cytat]”
    i literówki w nazwach własnych (jak w Morfeuszu)."""
    matches = languagetool_matches(text, **kw) if matches is None else matches
    ph = [m.span() for m in PLACEHOLDER_RE.finditer(text)]
    issues, skipped = [], []
    for mt in matches:
        s, e = mt["offset"], mt["offset"] + mt["length"]
        rule = mt.get("rule", {})
        cat = rule.get("category", {}).get("id", "")
        info = {"fragment": text[s:e], "kategoria": cat, "regula": rule.get("id"), "komunikat": mt.get("message")}
        area = LT_AREA_MAP.get(cat)
        wm = WORD_RE.fullmatch(text, s, e) if e > s else None
        if area is None or _overlaps(s, max(e, s + 1), ph) or (cat == "TYPOS" and wm and _proper_name(text, wm)):
            skipped.append(info)
            continue
        if e <= s:   # zerowa długość (np. brak przecinka): kotwica na sąsiednim znaku
            e = s + 1
        fix = (mt.get("replacements") or [{}])[0].get("value", "")
        issues.append(_issue(text, s, e, area[0], area[1], "languagetool", fix))
    return issues, skipped


# --- obszary 2–5: korektor LLM ---------------------------------------------------------------------------
def _clean_fragment(frag: str) -> str:
    frag = re.sub(r"\*\*|__", "", frag)
    frag = re.sub(r"\s+", " ", frag).strip().strip("\"'“”„«»").strip()
    return frag.rstrip(".,;:!?")


def locate(text: str, fragment: str) -> tuple[int, int] | None:
    """Pozycja fragmentu w tekście (bez rozróżniania wielkości liter, dowolne odstępy)."""
    toks = _clean_fragment(fragment).split()
    if not toks:
        return None
    m = re.search(r"\s+".join(map(re.escape, toks)), text, re.I)
    return m.span() if m else None


def narrow(text: str, start: int, end: int, fix: str) -> tuple[int, int]:
    """Zakres faktycznie zmienionych tokenów fragmentu text[start:end] względem poprawki (difflib).
    Wstawienie (np. brakujący przecinek) kotwiczy na tokenie przed miejscem wstawienia."""
    toks = [(m.start() + start, m.end() + start, m.group(0).lower()) for m in TOKEN_RE.finditer(text[start:end])]
    fix_toks = [t.lower() for t in TOKEN_RE.findall(fix)]
    if not toks or not fix_toks:
        return start, end
    spans = []
    sm = difflib.SequenceMatcher(None, [t[2] for t in toks], fix_toks, autojunk=False)
    for op, i1, i2, _, _ in sm.get_opcodes():
        if op == "equal":
            continue
        if i2 > i1:
            spans.append((toks[i1][0], toks[i2 - 1][1]))
        else:
            k = max(0, min(i1, len(toks)) - 1)
            spans.append((toks[k][0], toks[k][1]))
    if not spans:
        return start, end
    return min(s for s, _ in spans), max(e for _, e in spans)


def detect_llm(text: str, judge) -> tuple[list[Issue], list[dict], int | None]:
    """(trafienia, odrzucone, ocena 1–5). Korektor dostaje tekst po clean() i JUDGE_SYSTEM z language_check."""
    out = judge.ask(f"Tekst do sprawdzenia:\n\n{text}", SCHEMA, JUDGE_SYSTEM)
    ok, rejected = filter_llm_errors(text, out.get("bledy", []))
    issues = []
    for e in ok:
        span = locate(text, e["fragment"])
        area = TYPE_AREA.get(e.get("typ"))
        if span is None or area is None:
            rejected.append({**e, "powod": "nie_zlokalizowano" if span is None else "nieznany_typ"})
            continue
        s, t = narrow(text, *span, e.get("poprawka", ""))
        issues.append(_issue(text, s, t, area, e["typ"], "llm", e.get("poprawka", "")))
    return issues, rejected, out.get("ocena")


# --- scalanie ----------------------------------------------------------------------------------------------
def merge(text: str, issues: list[Issue]) -> list[dict]:
    """Trafienia o nakładających się zakresach -> jeden błąd. Obszar, typ i poprawka z najpewniejszego źródła."""
    clusters: list[list[Issue]] = []
    end = -1
    for iss in sorted(issues, key=lambda i: (i.start, i.end)):
        if clusters and iss.start < end:
            clusters[-1].append(iss)
            end = max(end, iss.end)
        else:
            clusters.append([iss])
            end = iss.end
    out = []
    for cl in clusters:
        best = min(cl, key=lambda i: PRIORITY[i.zrodlo])
        s, e = min(i.start for i in cl), max(i.end for i in cl)
        poprawka = next((i.poprawka for i in sorted(cl, key=lambda i: PRIORITY[i.zrodlo]) if i.poprawka), "")
        out.append({"start": s, "end": e, "fragment": text[s:e], "obszar": best.obszar, "typ": best.typ,
                    "poprawka": poprawka, "zrodla": sorted({i.zrodlo for i in cl}, key=PRIORITY.get),
                    "obszary_zgloszone": sorted({i.obszar for i in cl}, key=AREAS.index),
                    "typy_zgloszone": sorted({i.typ for i in cl})})
    return out


# --- całość ------------------------------------------------------------------------------------------------
def analyze(answer: str, judge=None, validators=VALIDATORS, languagetool=None, lingua=None) -> dict:
    """Wszystkie włączone walidatory na clean(answer), scalenie i liczniki.
    languagetool: funkcja text -> (trafienia, pominięte) (domyślnie detect_languagetool); lingua: detektor lingua
    (domyślnie budowany raz). Błędy odmiany/składni/interpunkcji przy usuniętym cytowaniu są odkładane do
    przy_cytowaniu (artefakt czyszczenia, nie błąd odpowiedzi).
    Zwraca {text, slowa, slowa_obce, issues, errors, przy_cytowaniu, ocena_llm, odrzucone_llm, pominiete_lt}."""
    validators = set(validators)
    text, gaps = clean_with_gaps(answer)
    issues, rejected, skipped, ocena = [], [], [], None
    foreign, n_foreign = detect_foreign(text, lingua, use_lingua="lingua" in validators,
                                        use_alphabet="alfabet" in validators)
    issues += foreign
    if "reguly" in validators:
        issues += detect_rules(text)
    if "morfeusz" in validators:
        issues += detect_morfeusz(text, skip_spans=[(i.start, i.end) for i in issues])
    if "languagetool" in validators:
        lt, skipped = (languagetool or detect_languagetool)(text)
        issues += lt
    if "llm" in validators:
        if judge is None:
            raise ValueError("walidator llm wymaga sędziego (judge)")
        llm, rejected, ocena = detect_llm(text, judge)
        issues += llm
    at_citation = [i for i in issues if i.typ in GAP_SENSITIVE_TYPES and at_gap(i.start, i.end, gaps)]
    issues = [i for i in issues if i not in at_citation]
    return {"text": text, "slowa": count_words(text), "slowa_obce": n_foreign,
            "przy_cytowaniu": [asdict(i) for i in at_citation],
            "issues": [asdict(i) for i in issues], "errors": merge(text, issues), "ocena_llm": ocena,
            "odrzucone_llm": rejected, "pominiete_lt": skipped}
