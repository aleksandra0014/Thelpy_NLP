"""Korekta językowa tekstu (podsumowania) przed oceną: bez LLM (LanguageTool) albo korektorem LLM.

- "lt":  correct_lt — pierwsza sugestia LanguageTool dla kategorii z polish.LT_AREA_MAP (literówki, wielkość liter,
         interpunkcja, gramatyka). Cytowania tur są maskowane (⟦n⟧) i nie są ruszane, tak samo dosłowne cytaty „…”
         z nagrania i literówki w nazwach własnych. Deterministyczne, lokalne, z cache LT.
- "llm": language_check.correct — LLM przepisuje tekst; ochrona cytowań, cytatów i słów klient/terapeuta,
         kontrola długości (przy odrzuceniu zostaje oryginał i warning).

correct_cached() trzyma wyniki w pliku JSON w katalogu przebiegu, więc ponowne uruchomienie nie woła korektora.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from ...generation import language_check as lc
from . import polish

MARK_RE = re.compile(r"⟦\d+⟧")


def pick_replacement(fragment: str, replacements: list[dict], category: str) -> str | None:
    """Pierwsza sugestia LT. Dla literówek (TYPOS) pierwsza, która nie zmienia wielkości pierwszej litery
    („materasie” -> „Matrasie” to nazwa własna) i nie rozbija słowa na kilka („niemości” -> „nie mości”);
    None, gdy takiej nie ma — pewniejsza jest wtedy brak poprawki niż zła poprawka."""
    values = [r.get("value") for r in replacements or [] if r.get("value") is not None]
    if category != "TYPOS":
        return values[0] if values else None
    for v in values:
        if v[:1].isupper() == fragment[:1].isupper() and len(v.split()) == len(fragment.split()):
            return v
    return None


def correct_lt(text: str, matches: list[dict] | None = None, **lt_kw) -> dict:
    """Tekst z zastosowanymi sugestiami LanguageTool. matches: gotowe dopasowania LT dla tekstu po protect()
    (do testów); domyślnie polish.languagetool_matches. Zwraca {text, ok, changed, n_zmian, applied, skipped}."""
    masked, kept = lc.protect(text)
    if matches is None:
        matches = polish.languagetool_matches(masked, **lt_kw)
    protected = [m.span() for m in MARK_RE.finditer(masked)] + [m.span() for m in lc.QUOTE_RE.finditer(masked)]
    applied, skipped, edits = [], [], []
    for mt in matches:
        s, e = mt["offset"], mt["offset"] + mt["length"]
        rule = mt.get("rule", {})
        cat = rule.get("category", {}).get("id", "")
        fix = pick_replacement(masked[s:e], mt.get("replacements"), cat)
        info = {"fragment": masked[s:e], "poprawka": fix, "regula": rule.get("id"), "kategoria": cat}
        wm = polish.WORD_RE.fullmatch(masked, s, e) if e > s else None
        reason = ("kategoria" if cat not in polish.LT_AREA_MAP
                  else "brak sugestii" if fix is None
                  else "cytowanie/cytat" if polish._overlaps(s, max(e, s + 1), protected)
                  else "nazwa własna" if cat == "TYPOS" and wm and polish._proper_name(masked, wm)
                  else "nakłada się" if any(s < b and a < max(e, s + 1) for a, b in edits)
                  else None)
        if reason:
            skipped.append({**info, "powod": reason})
            continue
        edits.append((s, e))
        applied.append({**info, "_span": (s, e)})
    out = masked
    for a in sorted(applied, key=lambda a: a["_span"][0], reverse=True):
        s, e = a.pop("_span")
        out = out[:s] + a["poprawka"] + out[e:]
    out = lc.restore(out, kept)
    return {"text": out, "ok": True, "changed": out != text, "n_zmian": len(applied),
            "applied": applied, "skipped": skipped}


def correct_llm(text: str, model: str, **kw) -> dict:
    r = lc.correct(text, model=model, **kw)
    r["n_zmian"] = lc.diff_html(text, r["text"]).count("<ins>") if r.get("changed") else 0
    return r


def mode_key(mode: str, model: str | None = None) -> str:
    """Nazwa pliku cache / klucz: "lt" albo "llm_<model>"."""
    return "lt" if mode == "lt" else f"llm_{re.sub(r'[^A-Za-z0-9.-]+', '_', model or '')}"


def correct_cached(texts: dict[str, str], mode: str, cache_path: Path, model: str | None = None,
                   force: bool = False, log=print, lt=correct_lt, llm=correct_llm,
                   before_first=None) -> dict[str, dict]:
    """{klucz: tekst} -> {klucz: wynik korekty}. Cache: {klucz: {"source": tekst, **wynik}} — wpis jest ważny,
    dopóki tekst źródłowy się nie zmienił. Każdy wynik ma "seconds" (czas samej korekty).
    before_first: wołane raz przed pierwszą korektą spoza cache (np. rozgrzewka modelu korektora)."""
    if mode not in ("lt", "llm"):
        raise ValueError(f"nieznana korekta '{mode}' (lt, llm)")
    if mode == "llm" and not model:
        raise ValueError("korekta llm wymaga modelu korektora")
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() and not force else {}
    out = {}
    for key, text in texts.items():
        hit = cache.get(key)
        if hit is None or hit.get("source") != text:
            if before_first is not None:
                before_first()
                before_first = None
            t0 = time.perf_counter()
            r = lt(text) if mode == "lt" else llm(text, model)
            r.setdefault("seconds", time.perf_counter() - t0)
            r["seconds"] = round(r["seconds"], 2)
            hit = cache[key] = {"source": text, **r}
            log(f"  korekta {mode} {key}: {r['seconds']:.1f} s, {'zmieniona' if r.get('changed') else 'bez zmian'}, "
                f"zmian {r.get('n_zmian', 0)}" + (f" — {r['warning']}" if r.get("warning") else ""))
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        out[key] = {k: v for k, v in hit.items() if k != "source"}
    return out
