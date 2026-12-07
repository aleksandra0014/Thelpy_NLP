# Plan: eksperyment porównawczy LLM (modele × prompty × temperatury)

> **Stan: zrealizowane, w zmienionej formie.** Opis tego, co faktycznie działa: `docs/LLM_METRICS.md`, sekcja 19.
> Różnice względem planu poniżej:
> - zamiast plików YAML jest CLI `--vary <wymiar> --values ...` ze stałymi `--model/--prompt/--temperature`;
> - prompty to warianty `v1/v2/v3` z `config/prompts.yaml`, a nie pliki `prompts/qa/*.txt`;
> - warianty mają wspólny katalog `runs/` (reużycie między etapami), a eksperyment to manifest `experiment.json`;
> - zamiast `llm_compare.py` jest `notebooks/llm_grid.ipynb`, w tym ręczny ranking (`ranking.html`) z metryką „preferencja”;
> - bez powtórzeń (`repeats`): jeden przebieg na wariant ze stałym seedem; bez testów istotności.

## Context
Metryki LLM-a są gotowe (`thelpy_rag/evaluation/llm_metrics/`, CLI `scripts/llm_metrics.py --runs ...`).
Odpowiedzi generuje się dziś ręcznie w notebooku (`notebooks/qa_demo_qwen.ipynb` → `Q.run_session` → `results/qa_demo_*/<sesja>.json`),
a model, temperatura i prompt są „wpięte na sztywno”:
- `qa_demo.SETUP` (globalny dict) bierze `config.LLM_MODEL`,
- `run_session` woła `generate(...)` bez `model`/`temperature`,
- prompt wybiera `build_messages` po języku (`SYSTEM_PROMPT_PL`), nie da się podać innego.
Każdy nowy wariant (np. bielik) to zmiana `.env` + nowy katalog + ręczne puszczanie notebooka.

Cel: jeden plik konfiguracyjny z siatką wariantów → skrypt generuje odpowiedzi dla każdego wariantu do osobnego katalogu
(z pełnym `setup` w JSON) → istniejące `llm_metrics --runs` liczy metryki → skrypt porównawczy robi tabelę + istotność.

## Kluczowe decyzje projektowe
1. **Retrieval raz, LLM wiele razy.** Wyszukiwanie nie zależy od LLM-a, więc `hits` + `context` liczymy raz na sesję
   i podajemy ten sam kontekst wszystkim wariantom. Uczciwe porównanie (zmienia się tylko LLM) i oszczędność czasu.
2. **Jeden wariant = jeden katalog przebiegu** `results/llm_grid/<nazwa_wariantu>/<sesja>.json` — format identyczny jak dziś,
   więc `llm_metrics --runs results/llm_grid/*` działa bez zmian (benchmark dobierany automatycznie, wynik `ALL`).
3. **Powtórzenia przy temp > 0.** Przy temperaturze > 0 wynik jest losowy → `repeats` (np. 3) z różnym `seed` Ollamy
   (`options.seed`), każdy powtórzony przebieg to osobny katalog `..._r1`, `..._r2`; w porównaniu średnia ± odchylenie.
   Przy temp = 0 wystarcza 1 powtórzenie.
4. **Nie pełna siatka od razu, tylko etapy** (koszt sędziego: Gemini free = 5 RPM i dzienny limit; ~42 pytania × ~5 metryk
   z sędzią na wariant). Pełna siatka 3×3×3×3 powtórzeń = 81 przebiegów — za dużo. Rekomendacja:
   - Etap A: 3 modele × prompt bazowy × temp 0.2 (wybór modelu),
   - Etap B: najlepszy model (ew. 2) × 3 prompty × temp 0.2,
   - Etap C: najlepszy model+prompt × temp {0.0, 0.2, 0.7} × 3 powtórzenia.
   Skrypt i tak obsłuży dowolną siatkę — etapy to tylko osobne pliki YAML.
   Opcjonalnie: tańsze metryki regułowe (`cite_recall`, `cite_out_ctx`) na całej siatce, sędzia tylko na finalistach.
5. **Prompty jako pliki**, nie stałe w kodzie: `prompts/qa/<nazwa>.txt` (obecny `SYSTEM_PROMPT_PL` → `pl_v1.txt`);
   w `setup` zapisujemy nazwę i hash promptu, żeby było wiadomo, czym generowano.

## Zmiany

### 1. `thelpy_rag/generation/llm.py` — prompt systemowy z zewnątrz
- `build_messages(..., system: str | None = None)` i `generate(..., system=None, seed=None)`: gdy `system` podany, używa go
  zamiast wyboru po języku (etykiety „Fragmenty/Pytanie” dalej po języku).
- `chat(..., seed=None)` → `options["seed"]`. Domyślne zachowanie bez zmian.

### 2. `thelpy_rag/evaluation/qa_demo.py` — `run_session` sparametryzowany
- `run_session(idx, questions, summaries=..., llm: dict | None = None, retrieval: dict | None = None)`:
  `llm = {"model", "temperature", "prompt_name", "system", "seed", "think"}` przekazywane do `generate`;
  `retrieval` = zapisane wcześniej `{qid: (hits, context)}` — gdy podane, pomija `idx.search`.
- `setup` w wyniku = kopia `SETUP` nadpisana `llm`, `temperature`, `prompt`, `prompt_sha`, `seed`, `variant`
  (zamiast współdzielonego globalnego dict).
- Domyślne wywołanie (notebook) działa jak dotąd.

### 3. Nowe: `experiments/llm_grid/*.yaml` — definicja siatki
```yaml
name: etap_A_modele
sessions: [data/pl_session_di.json, data/pl_session_yt.json]   # benchmark z nazwy (data/benchmark_<...>)
out: results/llm_grid
models: [qwen3.5:4b, "SpeakLeash/bielik-4.5b-v3.0-instruct:Q8_0", gemma3:4b]
prompts: [pl_v1]                 # prompts/qa/pl_v1.txt
temperatures: [0.2]
repeats: 1                       # przy temp>0 w etapie C: 3
summaries: []                    # podsumowania poza zakresem tego eksperymentu
```

### 4. Nowe: `scripts/llm_grid.py` — generowanie
- Wczytuje YAML, dla każdej sesji buduje `SessionIndex` i **raz** liczy retrieval (cache `results/llm_grid/_retrieval/<sesja>.json`).
- Iteruje warianty (model × prompt × temp × powtórzenie), nazwa katalogu np. `qwen3.5-4b__pl_v1__t0.2__r1` (slug z `runner.slug`).
- Pomija gotowe pliki (wznawialne; `--force` nadpisuje), rozgrzewa każdy model przed pomiarem czasu (jak w notebooku),
  grupuje warianty po modelu, żeby Ollama nie przeładowywała modeli.
- `--dry-run`: wypisuje listę wariantów i szacunkową liczbę odpowiedzi i wywołań sędziego.
- Na koniec wypisuje gotową komendę `python -m scripts.llm_metrics --runs results/llm_grid/<...>`.

### 5. Nowe: `scripts/llm_compare.py` — porównanie
- Czyta `llm_metrics_ALL__<sędzia>.json` z katalogów wariantów + per-question z `llm_metrics_<sesja>__*.json`.
- Tabela: wariant (model, prompt, temp) × metryki ogółem, średnia ± sd po powtórzeniach; CSV + markdown do `results/llm_grid/compare_<etap>.csv`.
- Istotność: pary wariantów na tych samych pytaniach → test Wilcoxona (scipy) + bootstrap 95% CI różnicy;
  rozbicie per typ pytania (`fakt_lokalny`, `brak_danych`, …), bo `aggregate` już je liczy.
- Do tego czasy (`timing.llm_s`, tok/s) z plików wyników — kompromis jakość/szybkość.
- Opcjonalnie wykres (heatmapa model × prompt dla FactRecall/Faithfulness).

### 6. Dokumentacja
- Sekcja „Eksperyment siatki” w `docs/LLM_METRICS.md`: przepływ YAML → `llm_grid` → `llm_metrics --runs` → `llm_compare`, rekomendacja etapów.

## Ponowne użycie (bez nowego kodu)
- `qa_demo.SessionIndex`, `qa_demo.dumps`, `retrieval_eval.load_benchmark`, `retrieval.search.build_context`, `llm.format_context_turns`
- `llm_metrics.runner.find_benchmarks/session_results/pool/save_pooled/slug`, CLI `--runs` (bez zmian)
- cache sędziego (`judge.py`, klucz = hash promptu) — powtórne liczenie metryk jest darmowe, przerwany przebieg wznawia się.

## Weryfikacja
1. `pytest tests/test_llm_metrics.py` + nowy test: `build_messages(system=...)` używa podanego promptu; `run_session(llm=..., retrieval=...)`
   z atrapą `generate` zapisuje poprawny `setup` i nie woła `search`.
2. Regresja: `run_session` bez nowych argumentów daje tę samą strukturę JSON co `results/qa_demo_pl3/003.json`.
3. `python -m scripts.llm_grid experiments/llm_grid/etap_A.yaml --dry-run` → 3 warianty × 2 sesje.
4. Mały realny przebieg: 2 modele, 1 sesja, `--sessions 003`; potem `llm_metrics --runs results/llm_grid/* --metrics cite_recall,cite_out_ctx`
   (bez sędziego), potem `llm_compare` → tabela z 2 wierszami.
5. Sprawdzić, że kontekst (`context`) jest identyczny we wszystkich wariantach tej samej sesji.
