"""Walidacja poprawności językowej odpowiedzi (polszczyzna), niezależna od treści merytorycznej.

Dwa poziomy:
1. reguły bez LLM-a (`rule_issues`): obce alfabety (np. chińskie znaki, cyrylica), angielskie wtręty,
   słowo "session"/"turns" w cytowaniach, kalki z listy;
2. LLM jako korektor (`llm_check`): osobne wywołanie z JSON Schema (structured output Ollamy) — zwraca listę
   błędów {fragment, poprawka, typ} i ocenę 1–5. Fragmenty, których nie ma w tekście, są odrzucane
   (korektor też potrafi zmyślać).
3. korekta (`correct`, `correct_run`): LLM przepisuje odpowiedź poprawioną językowo; cytowania tur są przed
   wywołaniem zamieniane na znaczniki ⟦n⟧, a dosłowne cytaty „…” po korekcie przywracane z oryginału.
   Gdy zgubi znacznik albo wyraźnie zmieni długość — zostaje oryginał (ok=False). `diff_html` pokazuje zmiany.

Przed sprawdzeniem z odpowiedzi usuwane są cytowania tur ([003, T041–T045]) i dosłowne cytaty z transkrypcji
(„…”, "…") — mowa potoczna z nagrania nie jest błędem odpowiedzi.

Domyślny korektor to config.LLM_MODEL (qwen). Uwaga: ten sam model co generator nie widzi części własnych
błędów — wynik to dolne oszacowanie liczby błędów, reguły z punktu 1 to uzupełniają.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .. import config
from .llm import chat

# --- czyszczenie ----------------------------------------------------------------------------
CITATION_RE = re.compile(r"\[[^\[\]]*T\d{3,4}[^\[\]]*\]|\(T\d{3,4}[^()]*\)|\((?:[Tt]ury?|[Tt]urns?)\s+T?\d+[^()]*\)")
QUOTE_RE = re.compile(r"„[^”\"\n]{0,600}[”\"]|\"[^\"\n]{0,600}\"|“[^”\n]{0,600}”")


def clean(answer: str) -> str:
    """Odpowiedź bez cytowań tur i dosłownych cytatów (zastąpionych „[cytat]") oraz bez markdownu."""
    text = CITATION_RE.sub("", answer)
    text = QUOTE_RE.sub("„[cytat]”", text)
    text = re.sub(r"\*\*|__|^#+\s*|^>\s*", "", text, flags=re.M)
    return re.sub(r"[ \t]{2,}", " ", re.sub(r" +([.,;:])", r"\1", text)).strip()


# --- 1. reguły ------------------------------------------------------------------------------
FOREIGN_SCRIPT_RE = re.compile(r"[Ѐ-ӿͰ-Ͽ぀-ヿ㐀-鿿가-힯؀-ۿ]+")
EN_WORDS = {"the", "and", "of", "with", "which", "is", "are", "was", "this", "that", "for", "from", "by",
            "session", "turn", "turns", "client", "therapist", "however", "characterized", "feeling", "feelings"}
CALQUES = {  # kalka -> sugestia
    r"\badres(?:ow|uj)\w*": "zajmować się / odnosić się do",
    r"\brobi sens\b": "ma sens",
    r"\bw terminach\b": "pod względem",
    r"\bwnieść wniosek\b|\bwniósł wniosek\b": "doszedł do wniosku",
    r"\bna końcu dnia\b": "ostatecznie",
}


def rule_issues(answer: str) -> list[dict]:
    """Błędy wykrywalne bez LLM-a. Sprawdza tekst po `clean` (bez cytatów), poza 'cytowanie'."""
    issues = []
    for m in re.finditer(r"\[(sesja|session)\b[^\]]*\]|\[turns? [^\]]*\]|\((tury?|turns?) [^)]*\)", answer, re.I):
        issues.append({"fragment": m.group(0), "poprawka": "[ID sesji, T…]", "typ": "format_cytowania"})
    text = clean(answer)
    for m in FOREIGN_SCRIPT_RE.finditer(text):
        issues.append({"fragment": m.group(0), "poprawka": "", "typ": "obcy_alfabet"})
    for m in re.finditer(r"\b[A-Za-z]+\b", text):
        if m.group(0).lower() in EN_WORDS:
            ctx = text[max(0, m.start() - 20):m.end() + 20].replace("\n", " ")
            issues.append({"fragment": ctx, "poprawka": "", "typ": "obce_slowo"})
    for pat, fix in CALQUES.items():
        for m in re.finditer(pat, text, re.I):
            issues.append({"fragment": m.group(0), "poprawka": fix, "typ": "kalka"})
    return issues


# --- 2. LLM jako korektor -------------------------------------------------------------------
ERROR_TYPES = ["odmiana", "rodzaj", "skladnia", "kalka", "slownictwo", "obce_slowo", "nieistniejace_slowo",
               "ortografia", "interpunkcja"]

SCHEMA = {
    "type": "object",
    "properties": {
        "bledy": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "fragment": {"type": "string"},
                "poprawka": {"type": "string"},
                "typ": {"type": "string", "enum": ERROR_TYPES},
            },
            "required": ["fragment", "poprawka", "typ"]}},
        "ocena": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["bledy", "ocena"],
}

JUDGE_SYSTEM = """Jesteś korektorem języka polskiego. Oceniasz WYŁĄCZNIE poprawność językową tekstu, nie jego treść ani sens merytoryczny.

Szukaj błędów:
- odmiana: zły przypadek, liczba, forma czasownika („z klientem” zamiast „z klientów”);
- rodzaj: niezgodność rodzaju lub liczby („klientka i jej zespół zgodziły się” → „zgodzili się”), zmiana rodzaju tej samej osoby w tekście;
- skladnia: zdanie niegramatyczne, urwane, z zaburzonym szykiem;
- kalka: kalka z angielskiego („adresować problem”, „to robi sens”);
- slownictwo: słowo istniejące, ale użyte w złym znaczeniu lub złej kolokacji („wniósł wniosek” zamiast „doszedł do wniosku”);
- obce_slowo: wtręt w innym języku („characterized by”);
- nieistniejace_slowo: słowo, którego nie ma w polszczyźnie („niemość”);
- ortografia, interpunkcja: tylko wyraźne błędy.

Zasady:
- „fragment” przepisz z tekstu DOKŁADNIE, znak w znak (3–12 słów wokół błędu), „poprawka” to poprawiona wersja tego fragmentu.
- Fragmenty „[cytat]” to usunięte cytaty z nagrania — pomiń je.
- Nie zgłaszaj kwestii stylu ani przecinków dyskusyjnych. Jeśli tekst jest poprawny, zwróć pustą listę.
- „ocena”: 5 = bez błędów, 4 = drobne usterki, 3 = kilka błędów, ale tekst naturalny, 2 = liczne błędy lub nienaturalny język, 1 = tekst trudny do zrozumienia."""


def _norm(s: str) -> str:
    """Do porównań: bez markdownu, cudzysłowów okalających i końcowej interpunkcji, małe litery."""
    s = re.sub(r"\*\*|__", "", s)
    s = re.sub(r"\s+", " ", s).strip().strip("\"'“”„«»").strip()
    return s.rstrip(".,;:!?").lower()


def llm_check(answer: str, model: str = config.LLM_MODEL, url: str = config.OLLAMA_URL,
              num_ctx: int = 8192) -> dict:
    """Jedno wywołanie korektora. Zwraca {ocena, bledy, odrzucone, raw_tokens}; `odrzucone` to błędy z
    fragmentem, którego nie ma w tekście (halucynacje korektora) albo z poprawką identyczną z fragmentem."""
    text = clean(answer)
    r = chat([{"role": "system", "content": JUDGE_SYSTEM},
              {"role": "user", "content": f"Tekst do sprawdzenia:\n\n{text}"}],
             model=model, url=url, temperature=0.0, num_ctx=num_ctx, num_predict=1024, format=SCHEMA)
    try:
        out = json.loads(r["answer"])
    except json.JSONDecodeError:
        return {"ocena": None, "bledy": [], "odrzucone": [], "error": r["answer"][:300]}
    ok, rejected = filter_llm_errors(text, out.get("bledy", []))
    return {"ocena": out.get("ocena"), "bledy": ok, "odrzucone": rejected,
            "tokens": r["prompt_tokens"] + r["answer_tokens"]}


def filter_llm_errors(text: str, errors: list[dict]) -> tuple[list[dict], list[dict]]:
    """(przyjęte, odrzucone): odrzucony jest błąd, którego fragmentu nie ma w tekście (halucynacja korektora)
    albo którego poprawka jest identyczna z fragmentem."""
    hay = _norm(text)
    ok, rejected = [], []
    for e in errors:
        frag, fix = e.get("fragment", ""), e.get("poprawka", "")
        (ok if frag and _norm(frag) in hay and _norm(frag) != _norm(fix) else rejected).append(e)
    return ok, rejected


def check(answer: str, model: str | None = config.LLM_MODEL, **kw) -> dict:
    """Reguły + (gdy model nie jest None) korektor LLM."""
    res = {"reguly": rule_issues(answer)}
    if model:
        res.update(llm_check(answer, model=model, **kw))
    return res


def check_run(run_dir: str | Path, model: str, force: bool = False, log=print) -> dict:
    """Sprawdza wszystkie odpowiedzi (i podsumowania) zapisane w results/<run>/<sid>.json.
    Wynik w cache: results/<run>/lang_<model>.json -> {sid: {qid|summary_<wariant>: wynik}}."""
    run_dir = Path(run_dir)
    cache = run_dir / f"lang_{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}.json"
    out = json.loads(cache.read_text()) if cache.exists() and not force else {}
    for f in sorted(run_dir.glob("[0-9]*.json")):
        res = json.loads(f.read_text())
        sid = res["stats"]["session_id"]
        items = {q["id"]: q["answer"] for q in res["questions"]}
        items |= {f"summary_{k}": v["text"] for k, v in res.get("summaries", {}).items()}
        done = out.setdefault(sid, {})
        for key, text in items.items():
            if key in done:
                continue
            done[key] = check(text, model=model)
            log(f"{run_dir.name} {sid} {key}: ocena {done[key].get('ocena')}, "
                f"błędy LLM {len(done[key].get('bledy', []))}, reguły {len(done[key]['reguly'])}")
            cache.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def to_frame(results: dict, run: str = ""):
    """{sid: {qid: wynik}} -> DataFrame z liczbą błędów per typ (wiersz = odpowiedź)."""
    import pandas as pd
    rows = []
    for sid, items in results.items():
        for key, r in items.items():
            row = {"run": run, "sid": sid, "id": key, "ocena": r.get("ocena"),
                   "bledy_llm": len(r.get("bledy", [])), "odrzucone": len(r.get("odrzucone", [])),
                   "reguly": len(r["reguly"])}
            for e in r.get("bledy", []) + r["reguly"]:
                row[e["typ"]] = row.get(e["typ"], 0) + 1
            rows.append(row)
    return pd.DataFrame(rows).fillna(0)


# --- 3. korekta: LLM poprawia język odpowiedzi ----------------------------------------------
CORRECT_SYSTEM = """Jesteś korektorem języka polskiego. Dostajesz odpowiedź asystenta i zwracasz ją z poprawionymi błędami językowymi.

Poprawiaj tylko EWIDENTNE błędy:
- złą odmianę: przypadek, liczbę, formę czasownika („z powodu współprac” → „z powodu współpracy”);
- niezgodność rodzaju lub liczby w obrębie jednego zdania („klientka i jej zespół zgodziły się” → „zgodzili się”, „żadne próba” → „żadna próba”);
- słowa, których nie ma w polszczyźnie, i literówki („wymagająłyby” → „wymagałyby”);
- kalki z angielskiego („adresować problem” → „zajmować się problemem”) i wtręty w innym języku („characterized by”).

Czego NIE robić:
- Nie zmieniaj słów „klient”, „klientka”, „terapeuta”, „terapeutka” ani rodzaju gramatycznego osób — to wynika z nagrania, którego nie znasz.
- Nie zmieniaj poprawnych form tylko dlatego, że wolisz inne: „we fragmentach”, „we wtorek”, „ze względu” są poprawne.
- Nie dodawaj, nie usuwaj i nie przeinaczaj treści ani faktów, nie dopisuj słów od siebie, nie skracaj, nie zmieniaj struktury
  (akapity, listy, nagłówki, pogrubienia Markdown zostają).
- Tekstu w cudzysłowie „…” nie zmieniaj w ogóle — to dosłowne cytaty z nagrania, mowa potoczna jest w nich zamierzona.
- Znaczniki ⟦1⟧, ⟦2⟧, … to cytowania — przepisz każdy dokładnie w tym samym miejscu.

W razie wątpliwości zostaw oryginał. Jeśli tekst nie ma błędów, zwróć go bez zmian. Zwróć wyłącznie tekst, bez komentarzy."""


def protect(text: str) -> tuple[str, list[str]]:
    """Cytowania tur -> znaczniki ⟦n⟧ (korektor ich nie zmieni); zwraca (tekst, oryginały).
    Cytaty „…” zostają widoczne (bez nich model dopisywał treść w miejsce znacznika), a po korekcie są
    przywracane z oryginału przez `restore_quotes`."""
    kept: list[str] = []

    def sub(m):
        kept.append(m.group(0))
        return f"⟦{len(kept)}⟧"
    return CITATION_RE.sub(sub, text), kept


def restore(text: str, kept: list[str]) -> str:
    return re.sub(r"⟦(\d+)⟧", lambda m: kept[int(m.group(1)) - 1] if 0 < int(m.group(1)) <= len(kept) else m.group(0), text)


def restore_quotes(original: str, corrected: str) -> str | None:
    """Cytaty „…” w poprawionym tekście zastąpione (po kolei) oryginalnymi; None, gdy liczba cytatów się zmieniła."""
    orig = QUOTE_RE.findall(original)
    if len(QUOTE_RE.findall(corrected)) != len(orig):
        return None
    it = iter(orig)
    return QUOTE_RE.sub(lambda m: next(it), corrected)


PERSON_RE = re.compile(r"\b(klient|terapeut|pacjent)\w*", re.I)


def revert_person_changes(original: str, corrected: str) -> tuple[str, int]:
    """Cofa zmiany, w których korektor ruszył słowa klient/klientka/terapeuta/terapeutka/pacjent(ka)
    (zmiana rodzaju osoby — korektor nie zna nagrania, a prompt nie wystarcza). Zwraca (tekst, liczba cofniętych)."""
    import difflib
    a, b = re.split(r"(\s+)", original), re.split(r"(\s+)", corrected)
    out, reverted = [], 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        old, new = "".join(a[i1:i2]), "".join(b[j1:j2])
        if op != "equal" and (PERSON_RE.search(old) or PERSON_RE.search(new)):
            out.append(old); reverted += 1
        else:
            out.append(new if op != "equal" else old)
    return "".join(out), reverted


def correct(answer: str, model: str = config.LLM_MODEL, url: str = config.OLLAMA_URL, num_ctx: int = 8192) -> dict:
    """Poprawiona językowo wersja odpowiedzi. Zwraca {text, ok, changed, seconds, warning?}.
    ok=False (i text = oryginał), gdy korektor zgubił znaczniki cytowań, zmienił liczbę cytatów albo wyraźnie
    zmienił długość tekstu."""
    import time
    masked, kept = protect(answer)
    t0 = time.perf_counter()
    r = chat([{"role": "system", "content": CORRECT_SYSTEM},
              {"role": "user", "content": f"Tekst do korekty:\n\n{masked}"}],
             model=model, url=url, temperature=0.0, num_ctx=num_ctx,
             num_predict=int(len(masked.split()) * 3) + 200)
    seconds = time.perf_counter() - t0
    out = r["answer"].strip()
    out = re.sub(r"^(Poprawiony tekst|Tekst po korekcie)\s*:\s*", "", out, flags=re.I)
    marks_in, marks_out = re.findall(r"⟦\d+⟧", masked), re.findall(r"⟦\d+⟧", out)
    ratio = len(out.split()) / max(1, len(masked.split()))
    quoted = restore_quotes(masked, out)
    warning = None
    if sorted(marks_in) != sorted(marks_out):
        warning = f"zgubione/zmienione cytowania: {len(marks_in)} -> {len(marks_out)}"
    elif quoted is None:
        warning = "zmieniona liczba cytatów „…”"
    elif not 0.85 <= ratio <= 1.15 or r.get("truncated"):
        warning = f"zmieniona długość tekstu ({ratio:.2f}×)" + (", ucięta odpowiedź" if r.get("truncated") else "")
    if warning:
        return {"text": answer, "ok": False, "changed": False, "seconds": seconds, "warning": warning,
                "rejected": restore(out, kept)}
    text, reverted = revert_person_changes(answer, restore(quoted, kept))
    return {"text": text, "ok": True, "changed": text.strip() != answer.strip(), "seconds": seconds,
            "reverted": reverted}


def correct_run(run_dir: str | Path, model: str = config.LLM_MODEL, force: bool = False, log=print) -> dict:
    """Korekta wszystkich odpowiedzi z results/<run>/<sid>.json; cache: results/<run>/corrected_<model>.json
    -> {sid: {qid: wynik correct()}}."""
    run_dir = Path(run_dir)
    cache = run_dir / f"corrected_{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}.json"
    out = json.loads(cache.read_text()) if cache.exists() and not force else {}
    for f in sorted(run_dir.glob("[0-9]*.json")):
        res = json.loads(f.read_text())
        done = out.setdefault(res["stats"]["session_id"], {})
        for q in res["questions"]:
            if q["id"] in done:
                continue
            done[q["id"]] = c = correct(q["answer"], model=model)
            log(f"{f.stem} {q['id']}: {c['seconds']:.1f} s, "
                f"{'zmieniona' if c['changed'] else 'bez zmian'}{' — ' + c['warning'] if c.get('warning') else ''}")
            cache.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def diff_html(original: str, corrected: str) -> str:
    """Różnice na poziomie słów: usunięte <del>, dodane <ins> (HTML-escaped)."""
    import difflib
    import html
    a, b = re.split(r"(\s+)", original), re.split(r"(\s+)", corrected)
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            parts.append(html.escape("".join(a[i1:i2])))
            continue
        if i2 > i1:
            parts.append(f"<del>{html.escape(''.join(a[i1:i2]))}</del>")
        if j2 > j1:
            parts.append(f"<ins>{html.escape(''.join(b[j1:j2]))}</ins>")
    return "".join(parts)
