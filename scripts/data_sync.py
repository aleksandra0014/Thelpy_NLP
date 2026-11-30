"""Dane Thelpy w DVC (Google Drive) i odtwarzanie Qdranta z plików. Backend musi działać (make up).

    python -m scripts.data_sync pull   # dvc pull, potem wgrywa do Qdranta sesje, których w nim brakuje
    python -m scripts.data_sync push   # dvc add + dvc push plików sesji, commit plików .dvc (git push robisz sam)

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


def push() -> None:
    files = tracked_files()
    if not files:
        print("Brak plików do wysłania.")
        return
    run("dvc", "add", *files)
    run("dvc", "push")
    run("git", "add", "-A", str(DATA))
    staged = subprocess.run(["git", "diff", "--cached", "--quiet", "--", str(DATA)], check=False).returncode != 0
    if not staged:
        print("Nic nowego do zapisania w gicie.")
        return
    run("git", "commit", "-m", "DVC: dane Thelpy", "--", str(DATA))
    print("Gotowe. Wyślij commit: git push")


def pull() -> None:
    run("dvc", "pull")
    restore()
    print("Gotowe.")


if __name__ == "__main__":
    commands = {"pull": pull, "push": push}
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in commands:
        raise SystemExit(__doc__)
    commands[name]()
