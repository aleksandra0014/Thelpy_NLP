"""Zgodność sędziego z oceną człowieka na CSV z runnera (kolumna "human" wypełniona ręcznie).

human dla fact_recall: jest / czesciowo / brak; dla refusal: true / false (albo 1 / 0);
dla faithfulness: poparte / niepoparte / sprzeczne; dla jezyk: poprawny obszar błędu albo brak (fałszywy alarm).
"""
from __future__ import annotations

import csv
import unicodedata
from collections import Counter
from pathlib import Path

_BOOL = {"true": "true", "1": "true", "tak": "true", "false": "false", "0": "false", "nie": "false"}


def _norm(v: str) -> str:
    v = unicodedata.normalize("NFKD", (v or "").strip().lower().replace("ł", "l"))
    v = "".join(c for c in v if not unicodedata.combining(c))
    return _BOOL.get(v, v)


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(csv_path: str | Path) -> dict:
    """{metric: {n, zgodnosc, kappa}} dla wierszy z wypełnioną kolumną human."""
    by_metric: dict[str, tuple[list, list]] = {}
    with Path(csv_path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not (row.get("human") or "").strip():
                continue
            a, b = by_metric.setdefault(row["metric"], ([], []))
            a.append(_norm(row["judge"]))
            b.append(_norm(row["human"]))
    return {m: {"n": len(a), "zgodnosc": round(sum(x == y for x, y in zip(a, b)) / len(a), 3),
                "kappa": None if (k := cohen_kappa(a, b)) is None else round(k, 3)}
            for m, (a, b) in by_metric.items()}


def precision(csv_path: str | Path, metric: str = "jezyk") -> dict | None:
    """Precyzja wykrytych błędów (metryka jezyk): odsetek wierszy, w których człowiek nie wpisał "brak",
    per obszar (kolumna judge) i per walidator (kolumna regula, źródła po "+"), oraz zgodność obszaru
    dla prawdziwych błędów. None, gdy w CSV nie ma ocenionych wierszy tej metryki."""
    rows = []
    with Path(csv_path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["metric"] == metric and (row.get("human") or "").strip():
                rows.append((_norm(row["judge"]), _norm(row["human"]), (row.get("regula") or "").split("+")))
    if not rows:
        return None

    def stats(rs):
        true = [(j, h) for j, h, _ in rs if h != "brak"]
        return {"n": len(rs), "precyzja": round(len(true) / len(rs), 3),
                "zgodnosc_obszaru": round(sum(j == h for j, h in true) / len(true), 3) if true else None}
    by_area, by_source = {}, {}
    for r in rows:
        by_area.setdefault(r[0], []).append(r)
        for src in r[2]:
            by_source.setdefault(src, []).append(r)
    return {"ogolem": stats(rows), "obszary": {k: stats(v) for k, v in sorted(by_area.items())},
            "walidatory": {k: stats(v) for k, v in sorted(by_source.items())}}
