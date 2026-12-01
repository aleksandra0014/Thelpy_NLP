# Thelpy_NLP

Pełna instrukcja uruchomienia od zera: [docs/URUCHOMIENIE.md](docs/URUCHOMIENIE.md).

## Dane w DVC (Google Drive)

Sesje (`data/uploads/`), zapis wgrań (`data/ingested/`), `data/keywords.yaml` i pliki `data/*.json` są w DVC.
Qdranta odtwarza się z nich, więc jego samego nie trzeba kopiować. Remote `drive` to folder `dvc_thelpy/nlp`
na Google Drive (obok `dvc_thelpy/relacyjna` z repo audio_thelpy).

Raz, w folderze repo z aktywnym `.venv` (`client_id` i `client_secret` od zespołu, te same co w audio_thelpy;
`--local` zapisuje je w `.dvc/config.local`, którego nie ma w gicie):

```bash
pip install "dvc[gdrive]"
dvc remote modify --local drive gdrive_client_id 'TWOJ_CLIENT_ID'
dvc remote modify --local drive gdrive_client_secret 'TWOJ_CLIENT_SECRET'
git config core.hooksPath hooks
```

Ostatnia komenda włącza hooki z `hooks/`, które robią wszystko same:

- `git pull`: hook `post-merge` pobiera dane z Drive i wgrywa do Qdranta brakujące sesje (backend musi działać;
  jeśli nie działa, po `make up` uruchom `make pull`).
- `git push`: hook `pre-push` dodaje nowe dane do DVC, robi commit „DVC: dane Thelpy” i przerywa push. To nie błąd:
  zrób `git push` drugi raz, wtedy dane idą na Drive.

Przy pierwszym użyciu otworzy się logowanie Google. Sprawdzenie: `dvc status -c` ma wypisać „in sync”.
`make pull` / `make push` robią to samo ręcznie.

## Serwer API (FastAPI)

Opis wszystkich endpointów: [thelpy_api/README.md](thelpy_api/README.md).

W kontenerze (razem z Qdrantem):

```bash
docker compose up -d --build    # qdrant + backend, API: http://127.0.0.1:8000/docs
docker compose logs -f backend
```

- `backend` używa sieci hosta, więc widzi Qdranta (`127.0.0.1:6333`) i Ollamę (`localhost:11434`)
  tak jak lokalne skrypty; inne adresy: `BACKEND_QDRANT_URL`, `BACKEND_OLLAMA_URL` w `.env`.
- `./data` jest zamontowane w `/app/data` — ścieżki w zapytaniach podawaj jak lokalnie, np. `data/annomi_64.json`.
- modele HF (tokenizer bge-m3, model tematów) są w wolumenie `hf_cache`, pobierane przy pierwszym użyciu.
- po zmianie kodu: `docker compose up -d --build backend`.

Lokalnie, bez Dockera:

```bash
uv pip install -r requirements.txt
python -m thelpy_api            # http://127.0.0.1:8000/docs  (albo: uvicorn thelpy_api.app:app)
```

| Endpoint | Odpowiednik | Tematy |
|---|---|---|
| `GET /health`, `/config`, `/topics`, `/collections` | — | `/topics` = klucze do `topic` |
| `POST /collections` | `scripts.create_collections` | |
| `GET /collections/{strategy}/sessions` | — | metadane sesji w kolekcji, `?client_id=` |
| `DELETE /collections/{strategy}/sessions/{id}` | — | |
| `POST /ingest`, `POST /ingest/upload` | `scripts.ingest` | `topics: true` |
| `POST /search` | `scripts.search` | `topic` |
| `POST /ask` | `scripts.ask` (opcjonalny ingest: `file` / `session`, `skip_ingest`; CLI: `--file`, `--skip-ingest`) | `topics`, `topic` |
| `POST /ask/upload`, `/summarize-session/upload`, `/session-keywords/upload` | to samo z plikiem sesji jako załącznikiem (`-F upload=@plik.json`) | `topics`, `topic` |
| `POST /summarize-session` | `scripts.summarize_session` (map-reduce całej sesji) | `topics`, `topic` |
| `POST /session-keywords` | `scripts.session_keywords` (keywordy: słownik + wolne frazy, bez LLM) | `topic` |
| `POST /benchmark-session` | `scripts.benchmark_session` (`xlsx: true` → plik) | `topics`, `topic` |
| `POST /evaluate` | `scripts.evaluate` | |

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"session_id": "64", "question": "What does he say about his friends?", "topic": "friends"}'
```
