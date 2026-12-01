"""Dane Thelpy w DVC (Google Drive, folder dvc_thelpy/nlp) i odtwarzanie Qdranta z plików.

Uruchamiane same przez hooki gita (git config core.hooksPath hooks):
    python -m scripts.data_sync push   # pre-push: dvc add, commit plików .dvc, dvc push
    python -m scripts.data_sync pull   # post-merge: dvc pull, potem wgrywa do Qdranta brakujące sesje

Źródło: data/ingested/<session_id>.json (zapisuje je POST /ingest): plik sesji, strategie, tematy.
"""
import json
import subprocess
import sys
from pathlib import Path

import requests

URL = "http://localhost:8000"
DATA = Path(__file__).resolve().parent.parent / "data"
TRACKED = ["*.json", "uploads/*.json", "ingested/*.json", "keywords.yaml"]


def run(*command: str) -> None:
    print(" ".join(command))
    subprocess.run(command, check=True)


def dvc(*args: str) -> None:
    """DVC z Pythona tego środowiska (hook nie musi mieć aktywnego .venv)."""
    run(sys.executable, "-m", "dvc", *args)


def sessions_in(strategy: str) -> set[str]:
    """ID sesji w kolekcji strategii; pusty zbiór, gdy kolekcji jeszcze nie ma."""
    answer = requests.get(f"{URL}/collections/{strategy}/sessions", timeout=60)
    if answer.status_code == 404:
        return set()
    answer.raise_for_status()
    return {s["session_id"] for s in answer.json()["sessions"]}


def restore() -> None:
    """Wgrywa do Qdranta sesje z data/ingested/, których brakuje w kolekcjach."""
    present: dict[str, set[str]] = {}
    for path in sorted((DATA / "ingested").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        missing = []
        for strategy in record["strategies"]:
            if strategy not in present:
                present[strategy] = sessions_in(strategy)
            if record["session_id"] not in present[strategy]:
                missing.append(strategy)
        if not missing:
            continue
        print(f"Wgrywam {record['session_id']} do {missing}")
        body = {"paths": [record["file"]], "strategies": missing, "topics": record["topics"]}
        requests.post(f"{URL}/ingest", json=body, timeout=1800).raise_for_status()


def tracked_files() -> list[str]:
    return [str(path) for pattern in TRACKED for path in sorted(DATA.glob(pattern))]


def has_staged() -> bool:
    """Czy git ma zmiany w data/ czekające na commit."""
    command = ["git", "diff", "--cached", "--quiet", "--", str(DATA)]
    return subprocess.run(command, check=False).returncode != 0


def push() -> int:
    """Nowe pliki .dvc: commit i 1 (push trzeba powtórzyć). Bez zmian: dvc push i 0."""
    files = tracked_files()
    if files:
        dvc("add", "--quiet", *files)
    run("git", "add", "-A", str(DATA))
    if has_staged():
        run("git", "commit", "-m", "DVC: dane Thelpy", "--", str(DATA))
        print("To nie błąd: dodano commit z nowymi danymi, a git przerwał push. Zrób git push jeszcze raz.")
        return 1
    dvc("push")
    return 0


def pull() -> int:
    dvc("pull")
    try:
        restore()
    except requests.ConnectionError:
        print(f"Backend nie odpowiada ({URL}), Qdrant nieuzupełniony. Po make up: python -m scripts.data_sync pull")
    print("Gotowe.")
    return 0


if __name__ == "__main__":
    commands = {"pull": pull, "push": push}
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in commands:
        raise SystemExit(__doc__)
    sys.exit(commands[name]())
