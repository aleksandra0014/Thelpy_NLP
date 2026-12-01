# Jak uruchomić Thelpy_NLP u siebie (krok po kroku)

Przewodnik dla osoby, która zaczyna od zera. Thelpy_NLP to serwer RAG (FastAPI) z Qdrantem, z którego korzysta aplikacja z repo `audio_thelpy` (przycisk „Wgraj do bazy RAG” i zakładka „Analiza NLP”). Jak uruchomić całość, opisuje `docs/URUCHOMIENIE.md` w `audio_thelpy`.

Komendy z oznaczeniem **WSL** wpisujesz w terminalu Ubuntu (albo w Linuksie), **PowerShell** w terminalu Windows.

## 0. Czego potrzebujesz

- Git, **Python 3.14**, Docker (na Windowsie w WSL2: sprawdź `docker ps`).
- **Ollama** (https://ollama.com), na Windowsie instalowana w Windowsie.
- Dostęp do repo `Thelpy_NLP` i dane klienta Google do DVC (`client_id`, `client_secret`) od zespołu. To te same dane co w `audio_thelpy`.

## 1. Pobranie kodu

Repo sklonuj obok `audio_thelpy` (ten sam folder `PycharmProjects`):

```bash
git clone <adres_Thelpy_NLP> Thelpy_NLP
cd Thelpy_NLP
git checkout agregacja
```

## 2. Środowisko Pythona

Potrzebne do DVC i hooków gita (sam serwer działa w Dockerze).

**WSL / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "dvc[gdrive]"
```

**PowerShell:** to samo, tylko aktywacja przez `.venv\Scripts\activate`.

## 3. Dane z DVC (Google Drive)

Dane są w DVC, w folderze `dvc_thelpy/nlp` na Google Drive (obok `dvc_thelpy/relacyjna` z `audio_thelpy`):

- `data/uploads/`: pliki sesji,
- `data/ingested/`: zapis, które sesje i z jakimi strategiami wgrano do Qdranta,
- `data/keywords.yaml`: słownik słów kluczowych,
- `data/*.json`: zbiory danych (np. `annomi_64.json`).

Qdranta nie trzeba kopiować, odtwarza się z tych plików.

**Raz, na początku**, w folderze repo z aktywnym `.venv`:

```bash
dvc remote modify --local drive gdrive_client_id 'TWOJ_CLIENT_ID'
dvc remote modify --local drive gdrive_client_secret 'TWOJ_CLIENT_SECRET'
git config core.hooksPath hooks
```

- Remote nazywa się `drive` (sprawdzisz: `dvc remote list`). Opcja `--local` zapisuje dane logowania w `.dvc/config.local`, którego nie ma w gicie. Nie wpisuj ich do kodu ani do `.env`.
- Ostatnia komenda włącza hooki z folderu `hooks/`. Bez niej dane nie pobierają się ani nie wysyłają same.
- Na Linuksie dodatkowo `dvc config --local cache.type hardlink,copy` (dane nie zajmują dysku dwa razy).

Potem pobierz dane:

```bash
dvc pull
```

Przy pierwszym użyciu otworzy się logowanie Google.

## 4. Ollama

**PowerShell** (albo WSL, jeśli Ollama jest w Linuksie), jednorazowo:

```bash
ollama pull bge-m3
ollama pull qwen3.5:4b
```

`bge-m3` liczy embeddingi, `qwen3.5:4b` odpowiada na pytania.

## 5. Start serwera (Qdrant + backend)

**WSL / Linux**, w folderze repo:

```bash
TORCH_INDEX=cpu TORCH_VERSION=2.15.0 docker compose up -d --build
```

Bez karty NVIDIA usuń w `docker-compose.yaml` sekcję `deploy` w usłudze `backend` (GPU nie jest potrzebne, embeddingi i LLM liczy Ollama). Pierwszy build trwa kilka minut.

Sprawdź:

```bash
make health
```

albo `curl -s http://127.0.0.1:8000/health`. Opis API: http://127.0.0.1:8000/docs.

Gdy serwer działa, wgraj do Qdranta sesje z DVC (robi to też sam hook po `git pull`):

```bash
make pull
```

## 6. Codzienna praca

- **Na start:** `git pull`. Hook `post-merge` pobiera dane z Drive i wgrywa do Qdranta brakujące sesje. Jeśli backend nie działał, po `make up` uruchom `make pull`.
- **Po nowych sesjach** (wgranych z aplikacji albo przez API): `git push`. Hook `pre-push` dodaje nowe dane do DVC, robi commit „DVC: dane Thelpy” i przerywa push. To nie błąd: zrób `git push` drugi raz, wtedy dane idą na Drive.
- **Nowa gałąź:** pierwszy push przez `git push -u origin <gałąź>`.
- Sprawdzenie, czy wszystko jest na Drive: `dvc status -c` ma wypisać „in sync”.

## 7. Zatrzymanie

```bash
make down
```

Dane zostają w `qdrant_storage/` i `data/`.

## 8. Najczęstsze problemy

| Problem | Rozwiązanie |
|---|---|
| `make health`: „API nie odpowiada” | `make ps`, potem `make logs`. Po zmianie kodu `make rebuild`. |
| Odpowiedzi nie przychodzą, błąd Ollamy | Czy Ollama działa (`ollama list`) i ma oba modele (punkt 4). |
| `git push`: „has no upstream branch” | Pierwszy push gałęzi: `git push -u origin <gałąź>`. |
| Hook nic nie robi | Brakuje `git config core.hooksPath hooks` albo `.venv` (punkt 2 i 3). |
| `dvc pull`: błąd logowania | Sprawdź `client_id` i `client_secret` w `.dvc/config.local` (punkt 3). |
