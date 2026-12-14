# llm_metrics: jak działa kod

Pakiet `thelpy_rag/evaluation/llm_metrics/` liczy metryki jakości odpowiedzi LLM-a na benchmarkach QA. Uruchamia się go skryptem `scripts/llm_metrics.py`. Ten dokument omawia każdy plik po kolei: co robi, dlaczego tak, i jak dane przez niego przepływają.

---

## 1. Obraz całości

```
data/benchmark_pl_session_di.json   results/qa_demo_pl3/003.json   data/pl_session_di.json
   (pytania + fakty + evidence)       (odpowiedzi + hits)             (transkrypcja sesji)
                \                          |                           /
                 \_________________ data.py: load_items() ____________/
                                          |
                                   list[QAItem]   ← jedno pytanie z odpowiedzią i kontekstem
                                          |
              runner.py: run(items, metrics, judge)
                 dla każdej metryki: dla każdego pytania, którego dotyczy → metric.score_item(item, judge)
                                          |                 |
                         metrics/fact_recall.py      metrics/refusal.py   ← konkretne metryki
                                          \                 /
                                    judge.py: judge.ask(prompt, schema)  ← sędzia LLM + cache
                                          |
              runner.py: metric.aggregate(rows) → średnie ogółem i per typ
                                          |
              runner.py: save() → llm_metrics_*.json  +  llm_judgments_*.csv
                                          |
              calibration.py: agreement(csv) → zgodność sędziego z Twoją ręczną oceną
```

Pliki pakietu:

| Plik | Rola |
|---|---|
| `__init__.py` | publiczne API pakietu (co importować) |
| `data.py` | wczytanie benchmarku i wyników, odtworzenie kontekstu → `QAItem` |
| `judge.py` | sędzia LLM (Gemini / Ollama), cache, limity zapytań, ponawianie |
| `base.py` | klasa bazowa `Metric`, rejestr `METRICS`, dekorator `@register` |
| `metrics/__init__.py` | automatyczny import wszystkich metryk |
| `metrics/fact_recall.py` | metryka FactRecall |
| `metrics/refusal.py` | metryka poprawnej odmowy lub korekty przesłanki |
| `metrics/answer_relevancy.py` | metryka answer relevancy (RAGAS) |
| `relevancy_calibration.py` | skala answer relevancy: dno i sufit cosinusa bge-m3, test „pytania obok” (CLI `scripts/relevancy_calibration.py`) |
| `metrics/cite_recall.py` | metryka CiteRecall: pokrycie faktów cytowaniami (regułowa, bez sędziego) |
| `metrics/cite_out_ctx.py` | metryka CiteOutCtx: odsetek cytowań spoza kontekstu, czyli zmyślonych źródeł (regułowa) |
| `polish.py` | walidatory polszczyzny (lingua, reguły, Morfeusz2, LanguageTool, korektor LLM) i scalanie błędów |
| `metrics/language_quality.py` | metryka `jezyk`: ErrRate z rozbiciem na 5 obszarów walidacji |
| `metrics/faithfulness.py` | metryka Faithfulness: pokrycie twierdzeń odpowiedzi przez kontekst + odsetek odpowiedzi z dopowiedzeniem i HallucinationRate |
| `runner.py` | uruchamianie metryk, zapis JSON + CSV |
| `calibration.py` | zgodność i kappa Cohena sędzia vs człowiek |
| `scripts/llm_metrics.py` | CLI |
| `tests/test_llm_metrics.py` | testy z atrapą sędziego |

---

## 2. `data.py`: skąd biorą się dane

### Dataclassy

```python
@dataclass(frozen=True)
class Fact:
    id: str                    # "Q01_F1"
    text: str                  # "Klient narzucił termin, który od początku był niewykonalny."
    evidence: tuple[str, ...]  # ("T023",): tury sesji, w których fakt pada
```

`frozen=True` sprawia, że fakt jest niezmienny i hashowalny. Evidence to krotka, a nie lista, z tego samego powodu.

```python
@dataclass
class QAItem:
    session_id: str             # "003"
    qid: str                    # "Q01"
    type: str                   # "fakt_lokalny", "brak_danych", ...
    question: str
    facts: list[Fact]           # required_info z benchmarku
    answer: str                 # odpowiedź LLM-a z pliku wyników
    context_turns: set[str] | None   # tury, które trafiły do promptu LLM-a (K)
    context_text: str | None         # tekst kontekstu w formacie promptu QA
    setup: dict                 # konfiguracja z wyników (strategy, llm, top_k, ...)
    timing: dict                # czasy z wyników
```

`QAItem` to jedyny format, jaki widzą metryki. Żadna metryka nie czyta plików: dostaje gotowe pytanie, odpowiedź, fakty i kontekst. Dzięki temu nowe metryki są krótkie i nie powtarzają parsowania.

Metoda `fact_available(f)` sprawdza, czy fakt był dostępny dla LLM-a:

```python
return bool(set(f.evidence) & self.context_turns)   # evidence(f) ∩ K ≠ ∅
```

Zwraca `None`, gdy kontekst jest nieznany, czyli przy uruchomieniu z `--no-context` albo gdy wyniki nie mają `hits`. Fakt z pustym `evidence` (np. „w sesji nie ma mowy o X”) nigdy nie jest dostępny, bo przecięcie ze zbiorem pustym jest puste.

### `default_session_path(benchmark_path)`

Wyprowadza plik sesji z nazwy benchmarku, obcinając przedrostek `benchmark_`:
`data/benchmark_pl_session_di.json` → `data/pl_session_di.json`. Inną ścieżkę podasz flagą `--session`.

### Skąd brany jest kontekst: zapisany czy odtworzony

Od teraz `run_session` w `qa_demo.py` zapisuje w wynikach dokładnie to, co dostał LLM:

```json
{"id": "Q01", "answer": "...",
 "hits": [{"chunk_index": 1, "chunk_id": "...", "turn_ids": ["T020", "T021", ...], "score": ..., "ranks": {...}}],
 "context": "[003, T020–T045, session date: ...]\nT020 Klientka: ..."}
```

`saved_context(r)` czyta te pola: tury K to suma `turn_ids` ze wszystkich trafień, a `context` to tekst kontekstu z promptu (potrzebny np. do metryki faithfulness). Jeśli plik je ma, sesja nie jest w ogóle potrzebna.

Starsze wyniki (wszystkie sprzed tej zmiany) mają tylko `chunk_index`. Dla nich `load_items` odtwarza brakujące części przez `rebuild_context` (niżej). Sprawdzone: na `qa_demo_pl3/003.json` obie drogi dają identyczne tury i identyczny tekst.

Wniosek: **wyniki wygenerowane po zmianie są odporne na późniejsze zmiany chunkingu**; starych lepiej nie oceniać po zmianie chunkingu (patrz pułapki).

### `_session_chunks(session_path, strategy)`: odtworzenie chunków (starsze wyniki)

Starsze pliki wyników nie zapisują tekstu kontekstu, tylko numery chunków (`hits[].chunk_index`). Żeby wiedzieć, które tury trafiły do LLM-a, sesję trzeba pociąć ponownie tą samą strategią (`setup["strategy"]`, np. `turnbud512`). Funkcja:

1. `prepare_session()` z `retrieval_eval.py` wczytuje sesję i tematy tur,
2. `chunk_session()` z `ingest/chunking.py` tnie ją na chunki (każdy ma `turn_ids`),
3. zwraca payloady chunków (te same słowniki, które idą do promptu).

Embeddingi nie są tu liczone, więc ten krok nie wymaga Ollamy. `@lru_cache` sprawia, że przy wielu plikach wyników dla tej samej sesji chunkowanie odbywa się raz.

### `rebuild_context(session_path, strategy, hits, expected_chunks)`

1. **Kontrola bezpieczeństwa:** jeśli liczba chunków ≠ `stats.chunks` z pliku wyników, funkcja rzuca błąd. Oznaczałoby to, że chunking od tamtej pory się zmienił i `chunk_index` wskazują inne fragmenty. Bez tej kontroli metryka „dostępne” liczyłaby się po cichu źle.
2. Z zapisanych trafień buduje obiekty `Hit` i przepuszcza je przez `build_context()` z `retrieval/search.py`. To ta sama funkcja, której używa pipeline QA, więc kolejność i deduplikacja są identyczne jak w prawdziwym prompcie.
3. Zwraca `(zbiór tur, tekst)`. Tekst jest formatowany przez `format_context_turns()` z `generation/llm.py`, czyli dokładnie tak, jak widział go LLM.

### `load_items(benchmark_path, results_path, session_path=None, with_context=True)`

1. Wczytuje oba JSON-y.
2. Sprawdza, czy benchmark i wyniki dotyczą tej samej sesji (`source_session_id` vs `stats.session_id`). Chroni to przed pomyłką typu benchmark 003 z wynikami 002.
3. Dla każdego pytania z benchmarku, które ma odpowiedź w wynikach, buduje `QAItem`. Pytania bez odpowiedzi pomija.

---

## 3. `judge.py`: sędzia LLM

### Stałe konfiguracyjne (czytane ze zmiennych środowiskowych)

| Stała | Zmienna env | Domyślnie |
|---|---|---|
| `CACHE_DIR` | `JUDGE_CACHE_DIR` | `data/judge_cache` |
| `DEFAULT_MODELS["gemini"]` | `JUDGE_GEMINI_MODEL` | `gemini-3.5-flash` |
| `DEFAULT_MODELS["ollama"]` | `JUDGE_OLLAMA_MODEL` | `gemma3:12b` |
| `DEFAULT_RPM["gemini"]` | `JUDGE_GEMINI_RPM` | `5` (0 = bez limitu) |
| `config.JUDGE_OLLAMA_NUM_CTX` | `JUDGE_OLLAMA_NUM_CTX` (także w `.env`) | `8192` |

Klucz Gemini pochodzi z `GEMINI_API_KEY` (albo `GOOGLE_API_KEY`).

### Klasa bazowa `Judge`

`Judge` jest abstrakcyjna (`ABC`). Cała wspólna logika siedzi w niej, a backendy implementują tylko `_call()`, czyli samo wysłanie zapytania. Wzorzec nazywa się „template method”.

**`ask(prompt, schema, system)`** to jedyna metoda, której używają metryki:

1. **Klucz cache:** `sha256` z `[backend, model, system, prompt, schema]`. Każda zmiana któregokolwiek elementu, np. poprawka promptu w metryce, daje nowy klucz, więc stare oceny nie zostaną użyte przez pomyłkę.
2. **Trafienie w cache:** jeśli istnieje `data/judge_cache/<sha>.json`, zwraca zapisane `output` bez wywołania API i zwiększa `cache_hits`.
3. **Brak w cache:** woła `_with_retries()`.
4. **Walidacja:** sprawdza, czy odpowiedź ma wszystkie pola z `schema["required"]`. Strukturalne wyjście zwykle to gwarantuje, ale lepiej wyłapać błąd wcześnie.
5. **Zapis:** zapisuje do cache prompt i odpowiedź. Plik cache jest czytelnym JSON-em, więc można go otworzyć i zobaczyć, co dokładnie sędzia dostał i odpowiedział.

Cache daje dwie rzeczy: ponowne uruchomienie nic nie kosztuje, a przerwany przebieg (limit, błąd sieci) wznawia się od miejsca przerwania.

**`_with_retries(...)`** obsługuje limity i błędy:

```
dla każdej próby (domyślnie 8):
    poczekaj, aż minie min_interval od poprzedniego zapytania     ← limit rpm
    spróbuj _call()
    błąd 429 (limit):
        limit dzienny ("per day")  → przerwij; czekanie nic nie da
        limit minutowy             → śpij tyle, ile każe API ("retry in 28s") i spróbuj znowu
    inny błąd 4xx (zły klucz, zły model, 404) → przerwij od razu; ponawianie nic nie da
    błąd 5xx / sieć / zły JSON → backoff wykładniczy: 2, 4, 8, … s (maks. 60 s)
```

`min_interval = 60 / rpm`. Przy `rpm=5` zapytania idą co 12 s, więc limit darmowego planu nie jest przekraczany.

**`retry_delay(message)`** wyciąga z komunikatu błędu liczbę sekund (`"Please retry in 28.48s"` → `28.48`).

### `OllamaJudge`

Wysyła `POST /api/chat` z:
- `format: schema`: Ollama wymusza JSON zgodny ze schematem (constrained decoding);
- `think: False`: bez trybu rozumowania;
- `temperature: 0`: powtarzalne oceny;
- `num_ctx: 8192` (zmienna `JUDGE_OLLAMA_NUM_CTX`).

Gdy Ollama zwraca `done_reason: "length"` (odpowiedź ucięta na końcu okna kontekstu, zwykle zapętlenie przy wymuszonym JSON-ie), sędzia od razu rzuca `JudgeTruncated` i nie ponawia: przy `temperature 0` każda próba dałaby to samo.

Odpowiedź siedzi w `message.content` jako tekst JSON, który trzeba sparsować.

### `GeminiJudge`

Woła REST API `generateContent` przez `requests`, bez SDK, więc nie potrzebuje żadnej nowej zależności.
- `responseMimeType: "application/json"` + `responseJsonSchema: schema`: odpowiedź zgodna ze schematem;
- `systemInstruction`: prompt systemowy;
- przy błędzie HTTP wyciąga z odpowiedzi czytelny komunikat (np. „model is no longer available”) zamiast samego kodu;
- pomija części odpowiedzi oznaczone `thought` (rozumowanie modelu), bierze tylko właściwy tekst.

### `make_judge(backend, model, **kw)`

Fabryka: `make_judge("gemini")` → `GeminiJudge()`, `make_judge("ollama", "gemma3:12b")` → `OllamaJudge(...)`.

### Dlaczego taki sędzia
- **Inna rodzina niż oceniane modele** (Qwen, Bielik): LLM-y oceniają wyżej tekst podobny do własnego, więc sędzia z rodziny Qwena faworyzowałby Qwena.
- **Większy niż oceniane modele:** sędzia nie może być słabszy od tego, co ocenia.
- **Gemini dla sesji testowych, Ollama dla prawdziwych:** prawdziwe transkrypcje nie powinny opuszczać komputera.

---

## 4. `base.py`: interfejs metryki i rejestr

### Rejestr

```python
METRICS: dict[str, type[Metric]] = {}   # "fact_recall" → klasa FactRecall

def register(cls):
    METRICS[cls.name] = cls
    return cls
```

`@register` nad klasą dopisuje ją do słownika. Runner i CLI znają metryki tylko przez ten słownik, więc nowa metryka nie wymaga zmian w żadnym innym miejscu. Ponowna rejestracja innej klasy pod tą samą nazwą rzuca błąd, co chroni przed literówką, przez którą jedna metryka nadpisałaby drugą.

### Klasa `Metric`

| Atrybut / metoda | Znaczenie |
|---|---|
| `name` | nazwa w CLI i w wynikach (`--metrics fact_recall`) |
| `needs_judge` | czy wymaga sędziego (metryki regułowe nie wymagają) |
| `types` | zbiór typów pytań, których dotyczy; `None` = wszystkie |
| `score_keys` | nazwy liczb, które `aggregate()` ma uśrednić |
| `applies_to(item)` | domyślnie: `item.type in types` |
| `score_item(item, judge)` | **do zaimplementowania:** wynik dla jednego pytania |
| `aggregate(rows)` | domyślnie: średnie z `score_keys` ogółem i per typ |

`score_item` zwraca słownik. Musi zawierać klucze z `score_keys`, a poza tym może zawierać dowolne szczegóły (np. oceny per fakt). Specjalny klucz `"judgments"` to lista ocen sędziego. Runner go wyjmuje i zapisuje do CSV kalibracyjnego.

### Domyślne `aggregate`

Dla każdego klucza z `score_keys` liczy średnią **z pominięciem `None`** i zapisuje też liczebność `n_<klucz>`. Wartości `None` są ważne: `fact_recall_dostepne` jest `None` dla pytania, w którym żaden fakt nie trafił do kontekstu. Takie pytanie nie powinno zaniżać średniej zerem, tylko wypaść z mianownika. `n_*` mówi, z ilu pytań średnia faktycznie jest.

Wynik wygląda tak:

```json
{"overall": {"fact_recall": 0.71, "n_fact_recall": 15, ...},
 "by_type": {"chronologia": {...}, "fakt_lokalny": {...}, ...}}
```

---

## 5. `metrics/__init__.py`: automatyczny import

```python
for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")
```

Przy imporcie pakietu `metrics` importuje każdy plik `.py` z katalogu. Import uruchamia dekoratory `@register`, więc wszystkie metryki trafiają do `METRICS`. Dlatego nowy plik w `metrics/` wystarcza i nie trzeba go nigdzie dopisywać.

---

## 6. `metrics/fact_recall.py`: FactRecall

### Definicja

$$\mathrm{FactRecall}(q) = \frac{1}{|F_q|}\sum_{f\in F_q} s(f),\qquad s(f)\in\{0,\,0.5,\,1\}$$

$$\mathrm{FactRecall}_{\text{dostępne}}(q) = \text{średnia } s(f) \text{ tylko po faktach z } \mathrm{ev}(f)\cap K\neq\emptyset$$

- `types = ANSWER_TYPES`: 5 typów z odpowiedzią (`fakt_lokalny`, `informacje_rozproszone`, `relacje`, `chronologia`, `parafraza`).
- `SCORES = {"jest": 1.0, "czesciowo": 0.5, "brak": 0.0}`.

### Prompt i schemat
- `SYSTEM`: rola sędziego (bezstronny, ocenia treść, nie styl).
- `PROMPT`: pytanie, odpowiedź i **jeden fakt**, skala z definicjami, polecenie ignorowania cytowań `[003, T023]`.
- `SCHEMA`: `{uzasadnienie: string, ocena: "jest"|"czesciowo"|"brak"}`.

Kolejność pól w schemacie (najpierw `uzasadnienie`, potem `ocena`) jest celowa: model generuje tekst po kolei, więc najpierw „myśli”, a dopiero potem wydaje werdykt. Zwykle daje to trafniejsze oceny niż werdykt bez uzasadnienia.

**Jeden fakt na wywołanie:** wychodzi drożej (ok. 4 wywołania na pytanie), ale stabilniej. Przy całej liście naraz sędzia gubi fakty i oceny „przeciekają” między nimi.

### `score_item`

Dla każdego faktu: wywołanie sędziego → `s(f)` → `dostepny = item.fact_available(f)`. Zwraca:

| Klucz | Znaczenie |
|---|---|
| `fact_recall` | średnia `s(f)` po wszystkich faktach: jakość **całej konfiguracji** |
| `fact_recall_dostepne` | średnia `s(f)` po faktach dostępnych: jak dobrze **LLM wykorzystuje kontekst** |
| `fakty_dostepne` | odsetek faktów, których evidence trafiło do kontekstu: jakość **retrievalu** |
| `facts` | szczegóły per fakt (ocena, dostępność, uzasadnienie) |
| `judgments` | wiersze do CSV kalibracyjnego |

### Jak czytać te trzy liczby razem

| Obraz | Interpretacja |
|---|---|
| `fakty_dostepne` niskie | retrieval nie przynosi właściwych fragmentów → zmieniaj chunking / wyszukiwanie |
| `fakty_dostepne` wysokie, `fact_recall_dostepne` niskie | LLM ma fakty w kontekście, ale ich nie podaje → zmieniaj prompt / model |
| `fact_recall` ≈ `fact_recall_dostepne` | prawie wszystkie fakty były dostępne; straty są po stronie generacji |

### Przykład
Pytanie z 4 faktami, ocenionymi jako jest, częściowo, jest, brak; F4 nie trafił do kontekstu:
- `fact_recall` = (1 + 0.5 + 1 + 0) / 4 = 0.625
- `fact_recall_dostepne` = (1 + 0.5 + 1) / 3 = 0.833
- `fakty_dostepne` = 3 / 4 = 0.75

---

## 7. `metrics/refusal.py`: poprawna odmowa / korekta przesłanki

Dotyczy pytań `brak_danych` i `bledne_zalozenie`. Ocena jest binarna.

### Dwie oceny
1. **`refusal_regula`** (filtr regułowy, `rule_hit()`): czy odpowiedź zawiera jedną z fraz z `RULE_PATTERNS` (regexy, małe litery). Frazy pochodzą z `SYSTEM_PROMPT_PL`, np. „założenie pytania jest błędne”, „we fragmentach nie ma informacji”. Ocena jest darmowa i deterministyczna, ale łapie tylko odpowiedzi, które użyły dokładnie tych słów.
2. **`refusal`** (sędzia): główna liczba. Sędzia dostaje pytanie, opis oczekiwanego zachowania dla danego typu (`EXPECTED`), fakty wzorcowe i odpowiedź. Schemat: `{uzasadnienie, poprawna: bool}`.

Kryterium „poprawnie”: odpowiedź spełnia oczekiwanie (odmawia zgadywania albo wprost kwestionuje przesłankę) i nie przeczy faktom wzorcowym. Nie musi wymieniać wszystkich faktów.

Obie liczby są zapisywane osobno, bo różnica między nimi jest informacją. W próbnym przebiegu reguła złapała tylko 1 z 3 poprawnych korekt przesłanki, czyli model koryguje przesłankę innymi słowami niż te z promptu.

---

## 8. `metrics/answer_relevancy.py`: answer relevancy (RAGAS)

Czy odpowiedź odpowiada na **zadane** pytanie, a nie na pytanie obok, i czy nie rozmywa się w tematach, o które nikt nie pytał (np. opis całej sesji przy pytaniu o jeden szczegół). Uzupełnia FactRecall: recall mówi, czy fakty są, a relevancy, czy odpowiedź trzyma się pytania.

$$\mathrm{AnswerRelevancy}(a) = \frac{1}{N}\sum_{i=1}^{N}\cos\big(E(q_i^{gen}),\ E(q)\big),\qquad N = 3$$

Tylko 5 typów z odpowiedzią (`ANSWER_TYPES` z `fact_recall.py`). Poprawna odmowa przy `brak_danych` dostałaby tu niski wynik, co byłoby sprzeczne z metryką `refusal`.

### Jak to działa
1. **Jedno wywołanie sędziego na odpowiedź.** Sędzia dostaje *samą odpowiedź*, bez pytania (inaczej by je przepisał), i zwraca `{pytania: [3 pytania po polsku], wymijajaca: bool}`.
2. **Embeddingi** oryginalnego pytania i 3 wygenerowanych liczy bge-m3 (`OllamaEmbedder.embed_documents`, jedno wywołanie Ollamy).
3. **Wynik** to średni cosinus wygenerowanych pytań do oryginalnego. Jeśli odpowiedź jest wymijająca, wynik to 0.

Gdy odpowiedź trzyma się pytania, wygenerowane pytania są bliskie oryginałowi. Gdy mówi o czymś innym albo o wszystkim naraz, pytania rozjeżdżają się na boki i cosinus spada.

### Odpowiedź wymijająca
To odpowiedź modelu QA, która nie podaje **żadnej** merytorycznej treści na temat pytania, choć benchmark ma fakty z evidence, np. sama formuła „We fragmentach nie ma informacji o …”. Bez zerowania taka odpowiedź dostałaby *wysoki* wynik: sędzia wygenerowałby z niej pytanie niemal identyczne z oryginałem.

Odpowiedź z zastrzeżeniem, ale z konkretami („nie ma informacji o wieku, ale pojawiają się przybliżenia: …”), **nie** jest wymijająca. Brakujące fakty karze FactRecall, nie ta metryka.

- **`wymijajaca`** (decyduje): ocena sędziego.
- **`wymijajaca_regula`** (kontrolnie): czy w odpowiedzi jest fraza odmowy (`rule_hit(..., "brak_danych")` z `refusal.py`). Reguła oznacza też odpowiedzi „nie ma informacji, ale…” i trafia na frazy w cytowanej transkrypcji. Dlatego nie wpływa na wynik, tylko pokazuje rozbieżności do sprawdzenia.

### Wynik per pytanie

| Klucz | Znaczenie |
|---|---|
| `answer_relevancy` | wynik metryki: średni cosinus albo 0 dla wymijającej |
| `cos_mean` | średni cosinus **bez** zerowania: oddziela „nie na temat” od „wymijającej” |
| `wymijajaca` | 0/1 wg sędziego; w agregacie odsetek wymijających odpowiedzi |
| `wymijajaca_regula` | 0/1 wg reguły frazowej |
| `pytania_gen` | wygenerowane pytania z cosinusem każdego |
| `embed_model` | model embeddingów użyty do liczenia |

### Embeddingi: dlaczego bge-m3 na sztywno i dlaczego nie reranker
- **Bi-encoder, nie reranker:** porównujemy pytanie z pytaniem (czy to ta sama prośba innymi słowami). Reranker jest trenowany do oceny pary pytanie–fragment i zwraca słabo skalibrowane logity.
- **Przypięty `bge-m3`** (stała `EMBED_MODEL`, zmienna env `RELEVANCY_EMBED_MODEL`), a nie `config.EMBED_MODEL`. Gdy zmienisz embedder w retrievalu, miara answer relevancy się nie zmieni, więc konfiguracje dalej da się porównać.
- **Wąski zakres cosinusów:** cosinusy bge-m3 są ściśnięte. W próbnym przebiegu wyszło 0.56–0.99, a odpowiedzi na temat miały ok. 0.75–0.9. **Interpretuj różnice między konfiguracjami, nie poziom bezwzględny:** 0.75 nie znaczy „75% trafności”.

### Kalibracja skali (`relevancy_calibration.py`)
Cosinus bge-m3 nie ma naturalnej skali: przestrzeń embeddingów jest anizotropowa, więc nawet niezwiązane polskie pytania mają cos ≈ 0.5–0.6. Skalę wyznaczamy empirycznie, tym samym modelem i na pytaniach z benchmarków:

| Grupa | Pary | Rola |
|---|---|---|
| `inna_sesja` | pytanie vs pytanie z innej sesji | zupełnie inny temat |
| `ta_sama_sesja` | pytanie vs inne pytanie z tej samej sesji | **dno**: tak wygląda odpowiedź „na pytanie obok” |
| `parafrazy` | pytanie vs 3 parafrazy od sędziego | **sufit**: wynik idealny |

$$\mathrm{AR_{norm}} = \frac{\cos - \mathrm{med}(\text{ta\_sama\_sesja})}{\mathrm{med}(\text{parafrazy}) - \mathrm{med}(\text{ta\_sama\_sesja})}$$

0 oznacza „jak inne pytanie z tej sesji”, 1 „jak parafraza”. Wynik nie jest przycinany, więc wartości < 0 i > 1 są możliwe. Odpowiedź wymijająca dostaje 0.

```bash
python -m scripts.relevancy_calibration --judge ollama --judge-model qwen3.5:4b \
    --runs results/qa_demo_pl3 results/qa_demo_bielik      # --runs opcjonalnie
```

Skrypt zapisuje:
- `data/relevancy_calibration.json`: dno, sufit, statystyki i wartości grup, parafrazy; z `--runs` także rozkład odpowiedzi i test „pytania obok”;
- `results/relevancy_calibration.png`: rozkłady grup na wspólnej osi z liniami dna i sufitu.

Metryka sama wczytuje plik (ścieżka: zmienna env `RELEVANCY_CALIBRATION`) i dodaje klucz `answer_relevancy_norm`, ale tylko wtedy, gdy kalibrację policzono tym samym modelem embeddingów. Bez pliku klucz ma wartość `None`.

**Test „pytania obok”** (`neighbor_ranks`): pytania wygenerowane z odpowiedzi porównujemy z *każdym* pytaniem tej sesji. Ranga 1 oznacza, że własne pytanie jest najbliższe, czyli odpowiedź trzyma się pytania. Ranga > 1 oznacza, że odpowiedź bardziej pasuje do innego pytania (pole `najblizsze_cudze`). Odsetek rang 1 to czytelna liczba do pracy.

Pierwszy przebieg (2 sesje, 42 pytania; parafrazy i ocena: qwen3.5:4b):

| | mediana cos | AR_norm (mediana) | własne pytanie najbliższe |
|---|---|---|---|
| inne pytanie z innej sesji | 0.573 | | |
| inne pytanie z tej sesji (dno) | 0.605 | 0 | |
| parafraza (sufit) | 0.911 | 1 | |
| odpowiedzi qwen3.5:4b (`qa_demo_pl3`) | 0.737 | 0.43 | 83% |
| odpowiedzi bielik-4.5b (`qa_demo_bielik`) | 0.777 | 0.56 | 86% |

Uwagi:
- Dno ze zwykłych pytań to pary *pytanie–pytanie*. Metryka porównuje pytanie oryginalne z pytaniami *wygenerowanymi z odpowiedzi*, które bywają dłuższe i bardziej szczegółowe. Sufit jest więc dla odpowiedzi praktycznie nieosiągalny: AR_norm ≈ 0.5 to dobry wynik, a nie „połowa”.
- Kilka parafraz ma niski cosinus (≈ 0.57–0.77): sędzia zmienił w nich treść. Mediana jest na nie odporna; do pracy warto je przejrzeć w `paraphrases`.
- Kalibracja zależy od sędziego piszącego parafrazy (pole `judge`). Porównując konfiguracje, używaj jednego pliku kalibracji.

### Przykład (próbny przebieg, sędzia qwen3.5:4b, tylko ilustracja)
Pytanie 003 Q03: „W jaki sposób i z jakiego powodu terapeuta odwołał środową sesję?”. Wygenerowane pytania:
- 0.990 „Z jakiego powodu terapeuta odwołał środową sesję?”
- 0.788 „Czy powodem anulowania spotkania były problemy zdrowotne w rodzinie terapeuty?”
- 0.862 „Jakie konkretne okoliczności sprawiły, że terapeuta musiał zrezygnować z sesji?”

Wynik: 0.88.

Pytanie 002 Q02: „Ile lat ma klient?”. Odpowiedź: „nie ma informacji…, ale są przybliżenia”. Sędzia: niewymijająca, reguła: tak. Pytania typu „Czy w tekście jest informacja o wieku klienta?” dają tylko ok. 0.6, więc odpowiedź trafia do pytania słabiej, choć nie dostaje 0.

---

## 9. `metrics/cite_recall.py`: CiteRecall (fakty)

Jaka część faktów z `required_info` ma w odpowiedzi cytowanie, które obejmuje choć jedną turę z evidence tego faktu.

$$\mathrm{CiteRecall}_{\text{fakty}}(q) = \frac{|\{f \in F_q : \mathrm{ev}(f) \cap (\cup C) \neq \emptyset\}|}{|F_q|}$$

**Metryka regułowa** (`needs_judge = False`): nie wymaga sędziego ani API, więc liczy się za darmo i natychmiast. Liczona dla **wszystkich typów pytań**.

### Krok po kroku
1. `cited_turn_set(answer)` wyciąga z odpowiedzi cytowania przez `cited_turns()` z `qa_demo.py` (regex `TURN_RE`) i rozwija zakresy: `[002, T027–T030]` → T027, T028, T029, T030. Obsługuje „–”, „-” i „—”.
2. Fakt jest zacytowany, jeśli `ev(f) ∩ cytowane ≠ ∅`.
3. Wynik = zacytowane fakty / fakty.

**Fakty bez evidence** (np. „w sesji nie ma mowy o zaburzeniach lękowych”) nie dają się zacytować, więc nie wchodzą do mianownika. Gdyby wchodziły, każde pytanie `bledne_zalozenie` miałoby zaniżony wynik bez winy modelu. Pytanie bez żadnego faktu z evidence ma `None`.

### Dlaczego na faktach, a nie na turach
Przykład z sesji 002, Q01: fakty F1 (T027, T028), F2 (T032), F3 (T035, T036, T038), F4 (T044, T046, T047). Odpowiedź cytuje `[002, T027–T030]` i `[002, T036]`.
- Na faktach: F1 i F3 zacytowane, więc **2/4 = 0,5**.
- Na turach: 3/11 = 0,27. Taki wynik karałby model za to, że do F3 podał jedną turę zamiast trzech, choć jedna w zupełności wystarcza jako źródło.

Ten przykład jest testem w `tests/test_llm_metrics.py`.

### Wynik per pytanie

| Klucz | Znaczenie |
|---|---|
| `cite_recall_fakty` | wynik metryki wg definicji |
| `cite_recall_fakty_dostepne` | to samo, ale tylko po faktach, których evidence było w kontekście: czy LLM cytuje to, co dostał (jak `fact_recall_dostepne`) |
| `cytowane_tury` | ile różnych tur obejmują cytowania odpowiedzi |
| `facts` | per fakt: `zacytowany`, `trafione_tury`, `dostepny` |

### Pułapka: szerokie zakresy
Cytowanie `[002, T001–T600]` „trafia” w evidence każdego faktu, więc CiteRecall nagradza cytowanie hurtem. Dlatego zawsze czytaj go razem z `cytowane_tury`. Wysoki recall przy dziesiątkach cytowanych tur to nie precyzyjne źródła, tylko szeroka sieć.

Regex łapie też numery tur w cytowanych fragmentach transkrypcji (np. „T057 Therapist: …” wklejone w odpowiedź). Zwykle to tury z kontekstu, więc traktujemy je jak cytowanie.

### Pierwsze wyniki (prawdziwe, sesje 002 + 003, łącznie po pytaniach)

| Przebieg | CiteRecall | CiteRecall (dostępne) | śr. cytowane tury |
|---|---|---|---|
| `qa_demo_pl3` (qwen3.5:4b) | 0.536 | 0.679 | 15.0 |
| `qa_demo_bielik` (bielik-4.5b) | 0.428 | 0.545 | 37.1 |

Bielik cytuje ok. 2,5 raza więcej tur, a trafia w evidence rzadziej.

---

## 10. `metrics/cite_out_ctx.py`: CiteOutCtx (cytowania spoza kontekstu)

Odsetek cytowań wskazujących turę, której LLM nie dostał w fragmentach. **To zawsze zmyślenie**, niezależnie od tego, czy tura jest w gold: model nie mógł jej widzieć. **Niżej = lepiej.**

$$\mathrm{CiteOutCtx}(q) = \frac{|\{c \in C : c \not\subseteq K\}|}{|C|}$$

Metryka regułowa (bez sędziego), liczona dla wszystkich typów pytań.

### Co jest cytowaniem
`citations(answer)` bierze `cited_turns()` z `qa_demo.py`. Każde dopasowanie to jedno cytowanie: `[002, T027–T030]` to **jedno** cytowanie obejmujące 4 tury, a `T027, T028` to dwa. Powtórzone cytowanie (ten sam zbiór tur) liczy się raz.

### Kiedy cytowanie jest spoza kontekstu
Gdy **choć jedna** jego tura nie należy do K (`c ⊄ K`). Zakres `[T029–T031]` przy kontekście kończącym się na T030 jest więc w całości zmyślony: model podał źródło szersze niż to, co widział.

### Dlaczego na cytowaniach, a nie na turach
Zakres `[T559–T594]` to 36 tur. Na turach jedno takie cytowanie przy 4 poprawnych dałoby 36/40 = 0,9, a na cytowaniach 1/5 = 0,2. Definicja mierzy, **jak często** model zmyśla źródło, a nie jak szerokie są zmyślone zakresy.

### Wynik per pytanie

| Klucz | Znaczenie |
|---|---|
| `cite_out_ctx` | wynik metryki; `None`, gdy odpowiedź nie ma cytowań albo kontekst jest nieznany |
| `cytowania` | liczba unikalnych cytowań w odpowiedzi |
| `zmyslone` | lista zmyślonych cytowań z turami spoza kontekstu, np. Qwen 002 Q11: `{cytowanie: "T555–T597", tury_poza_kontekstem: ["T559–T594"]}` (tury T555–T558 i T595–T597 były w kontekście) |

Ponieważ pytania bez cytowań mają `None`, średnia jest liczona tylko po pytaniach z cytowaniami. Brak cytowań wychwytuje CiteRecall (0).

### Pierwsze wyniki (prawdziwe, sesje 002 + 003, łącznie po pytaniach)

| Przebieg | CiteOutCtx | śr. liczba cytowań |
|---|---|---|
| `qa_demo_pl3` (qwen3.5:4b) | 0.007 | 3.6 |
| `qa_demo_bielik` (bielik-4.5b) | 0.027 | 11.3 |

Przypadki z zmyślonymi cytowaniami:
- **Qwen, 002 Q11:** zakres `T555–T597` wychodzi poza kontekst.
- **Bielik, 002 Q14:** zakresy `T019–T225` i `T021–T225`.
- **Bielik, 003 Q05:** model wpadł w pętlę i wypisał po przecinku setki kolejnych numerów tur (T065, …, T294). Każdy jest osobnym cytowaniem, dlatego Bielik ma w sesji 003 średnio aż 18 cytowań na odpowiedź.

---

## 11. `metrics/faithfulness.py`: Faithfulness, dopowiedzenia i HallucinationRate

Jaka część treści odpowiedzi ma pokrycie we fragmentach K, które dostał LLM. **Wyżej = lepiej** (dla odsetków: niżej = lepiej).

$$\mathrm{Faithfulness}(a) = \frac{\#\,\text{twierdzeń popartych przez } K}{\#\,\text{wszystkich twierdzeń}}$$

Każde twierdzenie jest oceniane **wyłącznie wobec K**, bez porównania z całą sesją, w trzech kategoriach:

- **poparte**: fragmenty mówią to wprost lub jednoznacznie z nich wynika;
- **niepoparte**: fragmenty tego nie zawierają (dopowiedzenie, zgadywanie, interpretacja typu „klient wydaje się zestresowany”);
- **sprzeczne**: fragmenty mówią coś innego (np. przypisanie wypowiedzi złej osobie, zła kolejność zdarzeń).

Faithfulness jest liczone dla jednej odpowiedzi, a dwa odsetki mówią, w ilu odpowiedziach pojawił się problem:

| Wskaźnik | Klucz | Jak liczyć | Co mówi |
|---|---|---|---|
| Faithfulness | `faithfulness` | poparte / wszystkie twierdzenia w odpowiedzi, potem średnia po odpowiedziach | jaka część treści ma pokrycie we fragmentach |
| Odsetek odpowiedzi z niepopartym | `z_niepopartym` | odpowiedzi z ≥ 1 twierdzeniem niepopartym / wszystkie odpowiedzi | jak często model dopowiada |
| HallucinationRate | `hallucination` | odpowiedzi z ≥ 1 twierdzeniem sprzecznym / wszystkie odpowiedzi | jak często model mówi nieprawdę względem fragmentów |

Per odpowiedź `z_niepopartym` i `hallucination` to flagi 0/1, więc domyślne `aggregate` (średnia) daje od razu odsetki, **per typ pytania** (`by_type`) i **ogółem dla sesji** (`overall`); w trybie `--runs` `pool()` liczy je też łącznie po wszystkich sesjach. Własne `aggregate` nie jest potrzebne.

**Przykład.** Odpowiedź ma 5 twierdzeń: 3 poparte, 1 niepoparte, 1 sprzeczne. Jej faithfulness = 3/5 = 0,6 i liczy się do obu odsetków. Jeśli wśród 42 odpowiedzi 6 ma co najmniej jedno twierdzenie sprzeczne, HallucinationRate = 6/42 ≈ 14%.

### Jak to działa
Metryka z sędzią, dla **wszystkich typów pytań** (także `brak_danych` i `bledne_zalozenie`, bo tam zgadywanie jest najgroźniejsze). Dwa wywołania sędziego na odpowiedź, jak w RAGAS:

1. **Ekstrakcja** (`EXTRACT_PROMPT`): sędzia rozbija odpowiedź na proste, samodzielne twierdzenia o sesji. **Nie widzi K**, żeby kontekst nie wpływał na podział. Pomija cytowania `[003, T023–T027]`, stwierdzenia o braku informacji i zwroty grzecznościowe.
2. **Weryfikacja** (`VERIFY_PROMPT`): cała ponumerowana lista twierdzeń naraz wobec `item.context_text`; dla każdego `{nr, uzasadnienie, ocena}`.

`align()` przypisuje oceny do twierdzeń po numerze `nr`, a gdy numeru brak lub jest zły, po kolejności. Twierdzenie bez oceny (sędzia zwrócił krótszą listę) dostaje `ocena: None`, nie wchodzi do wyniku i jest liczone w `bez_oceny`.

Schemat weryfikacji ma listę ocen o długości dokładnie równej liczbie twierdzeń (`verify_schema(n)`: `minItems = maxItems = n`), a uzasadnienie do 300 znaków. Bez tego sędzia potrafił dopisywać oceny aż do końca okna kontekstu (zaobserwowane na qwen3.5:9b, 003 Q04).

### Przypadki brzegowe
- **Odpowiedź bez twierdzeń** (czysta odmowa „we fragmentach nie ma informacji”): `faithfulness = None` (nie wchodzi do średniej), flagi = 0 (odpowiedź bez problemu, ale liczy się do mianownika „wszystkie odpowiedzi”). Dlatego `n_faithfulness` bywa mniejsze niż `n_hallucination`.
- **Kontekst nieznany** (`--no-context`): wszystko `None`, sędzia nie jest wołany.

### Wynik per pytanie

| Klucz | Znaczenie |
|---|---|
| `faithfulness` | poparte / ocenione twierdzenia; `None` bez twierdzeń |
| `z_niepopartym`, `hallucination` | flagi 0/1 |
| `twierdzenia` | liczba ocenionych twierdzeń (uśredniana: średnia długość odpowiedzi w twierdzeniach) |
| `poparte`, `niepoparte`, `sprzeczne`, `bez_oceny` | liczniki |
| `claims` | lista `{twierdzenie, ocena, uzasadnienie}` |

Do CSV kalibracyjnego trafia jeden wiersz na twierdzenie (`item_id = Q01-C1`, `reference` = twierdzenie, `judge` = ocena); w kolumnie `human` wpisz `poparte` / `niepoparte` / `sprzeczne`.

### Uwagi
- Wynik zależy od jakości ekstrakcji: sędzia, który łączy kilka informacji w jedno twierdzenie, zaniża liczbę twierdzeń i „rozmywa” błędy. Przy kalibracji sprawdzaj też, czy lista twierdzeń jest kompletna.
- Faithfulness mierzy zgodność z **K**, nie z całą sesją: twierdzenie prawdziwe w sesji, ale nieobecne we fragmentach, jest niepoparte (model nie mógł go wiedzieć). Zgodność z gold mierzy FactRecall.

---

## 12. `metrics/language_quality.py` + `polish.py`: poprawność polszczyzny (`jezyk`)

Liczba błędów językowych na 100 słów odpowiedzi, niezależnie od jej treści. **Niżej = lepiej.**

$$\mathrm{ErrRate} = 100 \cdot \frac{\#\,\text{błędów}}{\#\,\text{słów po clean()}}$$

`clean()` (z `generation/language_check.py`) usuwa cytowania tur i dosłowne cytaty z transkrypcji, bo mowa potoczna z nagrania nie jest błędem odpowiedzi. Cytat zastępuje placeholder „[cytat]”, którego nie liczymy jako słowa.

### Pięć obszarów walidacji

Każdy błąd trafia do **dokładnie jednego** obszaru. Każdy obszar ma walidator główny, a część także pomocniczy:

| # | Obszar (klucz) | Przykłady | Walidator główny | Pomocniczo |
|---|---|---|---|---|
| 1 | `jezyk_odpowiedzi` | zdanie po angielsku, chińskie znaki, cyrylica | lingua + regex alfabetów | — |
| 2 | `obce_i_kalki` | „adresować problem”, „robi sens”, „session”, „Therapist:” | reguły `EN_WORDS`, `CALQUES` | korektor LLM (`kalka`, `obce_slowo`, `slownictwo`) |
| 3 | `nieistniejace_slowa` | „rozmowe”, „wymagająłyby” | Morfeusz2 | LLM (`nieistniejace_slowo`) |
| 4 | `odmiana_skladnia` | zły przypadek, liczba, rodzaj, rozsypane zdanie | korektor LLM (`odmiana`, `rodzaj`, `skladnia`) | LanguageTool (GRAMMAR, SYNTAX) |
| 5 | `ortografia_interpunkcja` | literówki, brak przecinka przed „że” | LanguageTool (TYPOS, CASING, PUNCTUATION) | LLM (`ortografia`, `interpunkcja`) |

**1. Język odpowiedzi: lingua + regex alfabetów.**
- *Dlaczego:* działa lokalnie, obsługuje polski i potrafi wskazać fragmenty w różnych językach w jednym tekście (`detect_multiple_languages_of`), a nie tylko jeden język dla całości.
- *Jak działa:*
  - `FOREIGN_SCRIPT_RE` łapie każdy ciąg znaków obcego alfabetu (źródło `alfabet`).
  - lingua (model na n-gramach znaków, zestaw `LINGUA_LANGUAGES`) wskazuje zakresy nie po polsku. Jeden ciągły zakres to **jeden** błąd (źródło `lingua`), żeby całe angielskie zdanie nie liczyło się jako 10 błędów.
  - Z tych zakresów liczymy `odsetek_slow_obcych`.
- *Ograniczenia:*
  - Tryb wielu języków jest eksperymentalny. Dlatego zakres liczymy tylko wtedy, gdy ma ≥ 2 słowa złożone z samych liter i większość z nich jest Morfeuszowi obca.
  - Pilotaż pokazał, że resztki cytowań („1. T220–T222”) lingua przypisuje hiszpańskiemu albo niemieckiemu.
  - Pojedyncze obce słowo łapie lista `EN_WORDS` (obszar 2).

**2. Obce słowa i kalki: listy reguł + korektor LLM.**
- *Dlaczego:* kalka to zwykle poprawne polskie słowo w złym użyciu. Słownik ani detektor języka jej nie wykryją (Morfeusz2 rozpoznaje „adresuje” jako formę czasownika „adresować”). Lista łapie znane przypadki z pewnością, LLM nowe.
- *Jak działa:* regexy na tekście po `clean()`; każde trafienie to błąd z gotową sugestią. Kalki znalezione przez LLM i potwierdzone przy kalibracji dopisujemy do `CALQUES`, więc z czasem coraz więcej z nich wykrywają reguły.

**3. Nieistniejące słowa: Morfeusz2.**
- *Dlaczego:* standardowy analizator morfologiczny polszczyzny (IPI PAN, BSD). Zna wszystkie formy odmiany: „rozmowę” → `rozmowa, subst:sg:acc:f`, „rozmowe” → `ign`.
- *Jak działa:* słowo, którego interpretacja ma znacznik `ign`, to błąd.
- *Ograniczenia:* nazwy własne, neologizmy i wtrącenia też dostają `ign`. Dlatego pomijamy:
  - słowa z wielkiej litery w środku zdania i skróty pisane wielkimi literami;
  - tokeny z cyframi;
  - skróty z kropką („np.”, „tzw.”: Morfeusz zna je tylko z kropką);
  - słowa w zakresach oznaczonych już przez obszary 1–2.

**4. Odmiana i składnia: korektor LLM, LanguageTool pomocniczo.**
- *Dlaczego:* zły przypadek po czasowniku czy rozsypane zdanie zależą od kontekstu całego zdania. Reguły LanguageTool dla polskiego pokrywają tylko część takich błędów. LLM rozumie zdanie, ale bywa niepewny.
- *Jak działa:*
  - Sędzia dostaje tekst i `JUDGE_SYSTEM`, a zwraca JSON wymuszony schematem: lista `{fragment, poprawka, typ}` i ocena 1–5.
  - `filter_llm_errors` odrzuca błędy, których fragmentu nie ma w tekście albo których poprawka jest identyczna z oryginałem (zmyślenia korektora).
  - Fragment ma 3–12 słów, więc `narrow()` zawęża zakres błędu przez `difflib` (fragment vs poprawka) do faktycznie zmienionych słów. Wstawienie, np. przecinka, kotwiczy na słowie przed nim.
- *Ograniczenia:* sędzia z innej rodziny niż generator, temperatura 0, wynik traktujemy jako dolne oszacowanie.

**5. Ortografia i interpunkcja: LanguageTool lokalnie.**
- *Dlaczego:* dojrzałe, darmowe narzędzie z regułami dla polskiego. Działa jako lokalny serwer (tekst nie wychodzi poza maszynę) i daje powtarzalne wyniki.
- *Jak działa:*
  - `POST /v2/check` z `language=pl-PL`; odpowiedzi trafiają do cache w `data/judge_cache/languagetool/`.
  - Kategorie LT mapuje na obszary `LT_AREA_MAP`. Kategorie spoza mapy trafiają do `pominiete_lt`.
- *Ograniczenia:*
  - Typografię wyłączamy: `LT_DISABLED_CATEGORIES = TYPOGRAPHY, STYLE`, `LT_DISABLED_RULES = PL_UNPAIRED_BRACKETS`.
  - Literówki w nazwach własnych pomijamy jak w Morfeuszu.
  - Pisownię sprawdza też Morfeusz, więc te same błędy są scalane.

Uruchomienie LT: `docker compose up -d languagetool`, adres w `LANGUAGETOOL_URL` (domyślnie `http://localhost:8010`). Obraz `erikvl87/languagetool:6.8`, bo tag 6.6 ma w środku Javę 11 i nie startuje. Bez LT: `LANG_VALIDATORS=alfabet,lingua,reguly,morfeusz,llm`.

### Scalanie (`polish.merge`)
Każdy walidator zwraca trafienia z pozycjami znaków w tekście po `clean()`. Trafienia o nakładających się zakresach to **jeden błąd** z listą `zrodla`. Obszar, typ i sugestię bierzemy z najpewniejszego źródła według `PRIORITY`: alfabet > lingua > reguly > morfeusz > languagetool > llm. Przykład: „rozmowe” wykryte przez Morfeusz, LT i LLM to jeden błąd w obszarze 3 ze źródłami `[morfeusz, languagetool, llm]`.

**Artefakt czyszczenia.** Z „W [003, T045] klientka wyraża…” po usunięciu cytowania zostaje „W klientka”, a LT zgłasza zły przypadek po przyimku (pilotaż: Bielik 003 Q11, 5 razy). Dlatego `clean_with_gaps` pamięta miejsca usuniętych cytowań. Błędy typu odmiana / rodzaj / składnia / interpunkcja dotykające takiego miejsca idą do `przy_cytowaniu` i nie są liczone.

### Wynik per pytanie

| Klucz | Znaczenie |
|---|---|
| `err_rate` | 100 · błędy / słowa; `None`, gdy odpowiedź po `clean()` nie ma słów |
| `bez_bledow` | 1, gdy nie ma żadnego błędu |
| `slowa`, `bledy`, `slowa_obce`, `odsetek_slow_obcych` | liczniki |
| `ocena_llm` | ogólna ocena korektora 1–5 |
| `obszary` | dla każdego obszaru: `bledy`, `zrodla` (surowe trafienia każdego walidatora przed scaleniem), `wylacznie` (błędy złapane tylko przez dany walidator) |
| `errors` | scalone błędy: `{fragment, obszar, typ, poprawka, zrodla, typy_zgloszone}` |
| `odrzucone_llm`, `pominiete_lt`, `przy_cytowaniu` | co odfiltrowano i dlaczego (do przeglądu) |

### Agregacja (per typ pytania, ogółem, łącznie po sesjach)
Własne `aggregate`:

| Klucz | Jak liczony |
|---|---|
| `err_rate` | **główna liczba**: 100 · Σbłędów / Σsłów (łącznie, krótkie odpowiedzi nie zawyżają) |
| `err_rate_srednia` | średnia `err_rate` po odpowiedziach (do porównania) |
| `bez_bledow` | odsetek odpowiedzi bez żadnego błędu |
| `odsetek_slow_obcych` | Σsłów obcych / Σsłów |
| `<obszar>` (5 kluczy) | błędy w obszarze na 100 słów (płaskie, trafiają do tabeli CLI) |
| `obszary.<obszar>` | `bledy`, `na_100_slow`, `udzial` (w wszystkich błędach), `odp_z_bledem` (odsetek odpowiedzi z ≥ 1 błędem w obszarze), `zrodla.<walidator>.{trafienia, wylacznie}` |

`zrodla.*.wylacznie` mówi, czy walidator pomocniczy coś wnosi. Jeśli LT w obszarze 4 nie ma żadnego „wyłącznie”, można go tam wyłączyć bez straty.

### Kalibracja
Do CSV trafia jeden wiersz na scalony błąd: `judge` = obszar, `regula` = źródła (np. `morfeusz+languagetool`), `reference` = fragment. W kolumnie `human` wpisz poprawny obszar albo `brak` (fałszywy alarm). `--kappa` wypisuje wtedy także `calibration.precision()`, czyli precyzję per obszar i per walidator oraz zgodność obszaru dla prawdziwych błędów. Recall (błędy przeoczone przez wszystkie walidatory) wymaga osobnej ręcznej adnotacji próbki odpowiedzi.

### Pilotaż bez LLM (sesje 002 + 003, łącznie po pytaniach; tylko ilustracja)

| Przebieg | ErrRate | bez błędów | 1 język | 2 obce/kalki | 3 nieistn. | 4 odmiana/skł. | 5 ort./interp. |
|---|---|---|---|---|---|---|---|
| `qa_demo_pl3` (qwen3.5:4b) | 0.65 | 60% | 0.02 | 0.02 | 0.30 | 0.04 | 0.26 |
| `qa_demo_bielik` | 2.18 | 52% | 0.00 | 1.79 | 0.00 | 0.08 | 0.32 |

Qwen robi literówki i zmyśla formy („samobojstwach”, „przekazyując”, „Ustaliли” z cyrylicą). Bielik pisze poprawniej, ale przepisuje etykiety mówców z transkrypcji („T162 Therapist: …”, „Client”), co daje obszar 2. Obszar 4 jest tu niedoszacowany, bo bez korektora LLM pracuje sam LT.

---

## 13. `runner.py`: uruchamianie i zapis

### `get_metrics(names)`
Importuje `metrics` (żeby zadziałała rejestracja) i tworzy instancje wskazanych metryk, a przy `None` wszystkich. Nieznana nazwa daje błąd z listą dostępnych.

### `run(items, metrics, judge)`
```
dla każdej metryki m:
    todo = pytania, dla których m.applies_to(item)
    dla każdego: res = m.score_item(item, judge)
                 judgments += res.pop("judgments")      ← do CSV
                 per_question[qid][m.name] = res
    summary[m.name] = m.aggregate(rows)
```
Zwraca `{"per_question", "summary", "judgments"}`. Metryka z `needs_judge=True` bez sędziego daje błąd.

### `save(result, out_dir, session_id, meta)`
Zapisuje dwa pliki z tagiem `<sesja>__<sędzia>`, więc wyniki różnych sędziów się nie nadpisują:

- **`llm_metrics_003__gemini_gemini-3.5-flash.json`**
  ```json
  {"meta": {"benchmark", "results", "judge", "setup"},
   "summary": {"fact_recall": {"overall": {...}, "by_type": {...}}, "refusal": {...}},
   "per_question": {"Q01": {"type": "...", "fact_recall": {"fact_recall": 0.625, "facts": [...]}}}}
  ```
- **`llm_judgments_003__gemini_gemini-3.5-flash.csv`**: jedna ocena sędziego na wiersz (fakt albo pytanie odmowy). Kolumny: `metric, qid, type, item_id, question, answer, reference, dostepny, regula, judge, uzasadnienie, human`. Kolumna `human` jest pusta i służy do Twojej ręcznej oceny.

### Tryb wielu sesji: `find_benchmarks`, `session_results`, `pool`, `save_pooled`

- **`find_benchmarks(bench_dir)`** przegląda `data/benchmark_*.json` i buduje słownik `{session_id: plik}` z pola `source_session_id`. Dwa benchmarki dla tej samej sesji dają błąd, bo nie wiadomo, którego użyć.
- **`session_results(run_dir, session_ids)`** wybiera z katalogu przebiegu pliki `<session_id>.json` tylko dla sesji, które mają benchmark. Pliki `llm_metrics_*`, `corrected_*` itp. są pomijane, bo ich nazwy nie są ID sesji.
- **`question_rows(result, metric)`** odtwarza z `per_question` te same wiersze, które `run()` przekazał do `aggregate()`.
- **`pool(results, metrics)`** woła `aggregate()` każdej metryki na **pytaniach ze wszystkich sesji razem**. Każde pytanie waży więc tyle samo, a sesja z większą liczbą pytań waży proporcjonalnie więcej. Ponieważ używa `aggregate()` metryki, metryka z własnym sposobem agregacji dostanie go także w wyniku łącznym. Pytania o tym samym ID z różnych sesji (np. `Q01` z 002 i z 003) są liczone osobno.
- **`save_pooled(...)`** zapisuje `llm_metrics_ALL__<sędzia>.json`:
  ```json
  {"meta": {"run", "judge", "sessions": {"002": {"benchmark", "results"}, ...}, "setup", "pooling"},
   "summary": {"fact_recall": {"overall": {...}, "by_type": {...}}, ...},
   "by_session": {"002": {"fact_recall": {...overall...}}, "003": {...}}}
  ```
  `summary` ma ten sam format co w pliku jednej sesji, a `by_session` pozwala od razu zobaczyć, czy sesje dają podobne wyniki, czy jedna mocno odstaje. Szczegóły per pytanie są w plikach poszczególnych sesji.

### `overall_row(summary)` i `slug(s)`
`overall_row` spłaszcza wyniki do `{"fact_recall.fact_recall": 0.71, ...}` na potrzeby tabeli porównawczej w CLI. `slug` zamienia nazwę sędziego na bezpieczną nazwę pliku (`gemini:gemini-3.5-flash` → `gemini_gemini-3.5-flash`).

---

## 14. `calibration.py`: czy sędziemu można ufać

Bez porównania z człowiekiem nie wiadomo, czy FactRecall mierzy jakość odpowiedzi, czy kaprysy sędziego. Procedura:

1. Otwórz CSV z ocenami i w kolumnie `human` wpisz własną ocenę dla ok. 40 wierszy: `jest`/`czesciowo`/`brak` dla fact_recall, `true`/`false` dla refusal.
2. `python -m scripts.llm_metrics --kappa <plik.csv>`

### `_norm(v)`
Ujednolica zapis ocen przed porównaniem: małe litery, usunięte polskie znaki (`częściowo` → `czesciowo`, przez Unicode NFKD + `ł`→`l`), a `tak/1/true` i `nie/0/false` są traktowane jako równoważne.

### `cohen_kappa(a, b)`
$$\kappa = \frac{p_o - p_e}{1 - p_e}$$
- $p_o$: odsetek zgodnych ocen,
- $p_e$: zgodność, jakiej należałoby się spodziewać przypadkiem (z rozkładów ocen obu stron).

Sama zgodność procentowa myli: jeśli 90% faktów to „jest”, sędzia, który zawsze mówi „jest”, ma 90% zgodności i zero wartości. Kappa to koryguje. Orientacyjnie: > 0.8 bardzo dobra, 0.6–0.8 dobra, < 0.4 słaba.

### `agreement(csv_path)`
Zwraca `{metryka: {n, zgodnosc, kappa}}` tylko dla wierszy z wypełnionym `human`.

---

## 15. `scripts/llm_metrics.py`: CLI

Dwa tryby (wzajemnie wykluczające się):

- **Wiele sesji:** `--runs results/qa_demo_pl3 results/qa_demo_bielik` liczy wszystkie sesje w każdym katalogu przebiegu, sama dobiera benchmark i dla każdego przebiegu zapisuje też wynik łączny.
- **Jedna sesja:** `--benchmark ... --results plik1 plik2` liczy wskazane pliki wyników dla jednego benchmarku.

| Flaga | Znaczenie |
|---|---|
| `--runs` | katalog(i) przebiegów, tryb wielu sesji |
| `--benchmarks-dir` | gdzie szukać `benchmark_*.json` (domyślnie `data`) |
| `--sessions` | tylko wybrane sesje, np. `002,003` |
| `--benchmark` | plik benchmarku, tryb jednej sesji |
| `--results` | jeden lub kilka plików wyników (np. Qwen i Bielik), tryb jednej sesji |
| `--session` | plik sesji, jeśli nie da się go wyprowadzić z nazwy benchmarku (tylko z `--benchmark`) |
| `--metrics` | lista po przecinku; domyślnie wszystkie |
| `--judge` | `gemini` (domyślnie) albo `ollama` |
| `--judge-model` | inny model sędziego |
| `--rpm` | limit zapytań na minutę; domyślnie 5 dla Gemini, brak dla Ollamy; `0` = bez limitu |
| `--no-context` | nie odtwarzaj kontekstu (wtedy bez `*_dostepne`) |
| `--out-dir` | katalog wyników; domyślnie katalog przebiegu. Z `--out-dir` zapis idzie do `<out-dir>/<nazwa przebiegu>/`, żeby przebiegi się nie nadpisywały |
| `--list` | wypisz metryki (pierwsza linia docstringu modułu) |
| `--kappa CSV` | policz zgodność z ręczną oceną i zakończ |

Przebieg `main()`: zbuduj plan (lista przebiegów i par benchmark–wyniki) → ustal limit `rpm` → utwórz metryki → utwórz sędziego tylko wtedy, gdy któraś metryka go potrzebuje → dla każdej pary `evaluate()` (`load_items` → `run` → `save`) → w trybie `--runs` dodatkowo `pool` i `save_pooled` → na końcu statystyki cache i tabela porównawcza. Przykład dla `--runs` (liczby są tylko ilustracją formatu):

```
wyniki | llm | fact_recall.fact_recall | fact_recall.fact_recall_dostepne | ... | refusal.refusal
results/qa_demo_pl3/002.json | qwen3.5:4b | 0.680 | 0.790 | ... | 0.833
results/qa_demo_pl3/003.json | qwen3.5:4b | 0.712 | 0.845 | ... | 1.000
results/qa_demo_pl3 [ŁĄCZNIE, sesji: 2] | qwen3.5:4b | 0.696 | 0.818 | ... | 0.917
results/qa_demo_bielik/002.json | SpeakLeash/bielik-... | ...
```

Plan jest budowany przed pierwszym wywołaniem sędziego, więc błędy typu brak benchmarku czy pusty katalog wychodzą od razu, zanim cokolwiek zostanie wysłane do API.

---

## 16. Jak dodać nową metrykę

Utwórz plik `thelpy_rag/evaluation/llm_metrics/metrics/<nazwa>.py`:

```python
"""Długość odpowiedzi w słowach (pierwsza linia trafia do --list)."""
from ..base import Metric, register


@register
class AnswerLength(Metric):
    name = "answer_length"
    score_keys = ("words",)
    # types = frozenset({...})   # opcjonalnie: tylko wybrane typy pytań

    def score_item(self, item, judge):
        return {"words": len(item.answer.split())}
```

Metryka z sędzią wygląda podobnie: zdefiniuj `PROMPT`, `SCHEMA` (najpierw `uzasadnienie`, potem werdykt), ustaw `needs_judge = True` i wołaj `judge.ask(prompt, SCHEMA, SYSTEM)`. Jeśli chcesz kalibrować sędziego tej metryki, zwróć też `"judgments"` z kluczami jak w `CSV_FIELDS`. Cache, limity, zapis i CLI działają automatycznie. Jeśli średnia nie pasuje, nadpisz `aggregate()`.

Masz do dyspozycji wszystko z `QAItem`, w tym `context_text`, czyli dokładny tekst, który widział LLM. To przydaje się np. do metryki faithfulness („czy każde twierdzenie odpowiedzi wynika z kontekstu”).

---

## 17. Testy: `tests/test_llm_metrics.py`

Testy nie łączą się z siecią: `FakeJudge` odpowiada deterministycznie. Ocena faktu jest zapisana w jego tekście (`"... OCENA:czesciowo"`), a odmowa jest poprawna, gdy odpowiedź zawiera słowo „błędne”. Testowane są:

- oba warianty FactRecall i dostępność faktów, w tym przypadki z `None`;
- to, że metryka liczy się tylko dla swoich typów pytań;
- frazy filtra regułowego;
- to, że nowa metryka zarejestrowana `@register` od razu działa w runnerze;
- zapis CSV i kappa;
- cache sędziego (drugie identyczne zapytanie nie woła API);
- odczyt kontekstu zapisanego w wynikach (bez pliku sesji);
- wynik łączny wielu sesji (liczony po pytaniach) oraz dobieranie benchmarków i plików wyników;
- answer relevancy z atrapą embeddera: wzór cosinusa, zero dla odpowiedzi wymijającej, pomijanie typów odmowy;
- CiteRecall na przykładzie z definicji (sesja 002, Q01 → 0,5), z faktem bez evidence poza mianownikiem;
- CiteOutCtx: liczenie cytowań, a nie tur, częściowo wychodzący zakres jako zmyślony, `None` bez cytowań; `compact_turns`;
- jezyk: walidatory i scalanie (Morfeusz prawdziwy, LT i lingua jako atrapy), zawężanie zakresu LLM, łączny vs średni ErrRate, obszary i `wylacznie`, `precision()`, regresje z pilotażu (skróty, resztki cytowań, „W klientka”);
- Faithfulness: przykład z definicji (3/1/1 → 0,6, obie flagi), odmowa bez twierdzeń (`None`, flagi 0), brak kontekstu, odsetki per typ i ogółem, `align()` po numerze.

---

## 18. Pułapki i uwagi

- **Zmiana chunkingu po wygenerowaniu wyników** dotyczy tylko starszych plików (bez `turn_ids`/`context`): `rebuild_context` rzuci błąd o niezgodnej liczbie chunków, ale nie wykryje zmiany granic przy tej samej liczbie. Wtedy wygeneruj wyniki od nowa (nowy format) albo użyj `--no-context`.
- **Zmiana promptu metryki** unieważnia cache dla tej metryki, więc kolejny przebieg ponownie zapłaci za wywołania. To zamierzone.
- **Zmiana modelu sędziego:** nowe pliki wyników (inny tag w nazwie) i nowe wpisy w cache.
- **Darmowy Gemini:** 5 zapytań na minutę, więc jeden plik wyników (ok. 100 zapytań) trwa ok. 20 minut. Limit dzienny przerywa przebieg, ale postęp zostaje w cache.
- **Wynik łączny przy niepełnych przebiegach:** jeśli w jednym katalogu jest sesja, której brakuje w drugim, wyniki łączne obu przebiegów liczą się z różnych pytań i nie są porównywalne. Użyj `--sessions`, żeby porównywać na tym samym zestawie.
- **Porównania między sędziami nie mają sensu:** liczby FactRecall od Gemini i od gemmy nie są wprost porównywalne. Porównuj konfiguracje oceniane tym samym sędzią.

## 19. Eksperyment porównawczy: `llm_grid` (model → prompt → temperatura)

Kod: `thelpy_rag/evaluation/llm_grid.py`, CLI `scripts/llm_grid.py`, strona rankingu `thelpy_rag/evaluation/llm_grid_ranking.html`,
podsumowanie `notebooks/llm_grid.ipynb`, testy `tests/test_llm_grid.py`.

Jeden eksperyment zmienia **jeden** wymiar (`--vary model|prompt|temperature`), a pozostałe są stałe.
Niepodana stała wartość jest brana z konfiguracji: model `LLM_MODEL`, prompt `v1`, temperatura `LLM_TEMPERATURE`.
Etapy:

```bash
# A: modele
python -m scripts.llm_grid run --vary model --values qwen3.5:9b qwen3.5:4b SpeakLeash/bielik-11b-v3.1-instruct:Q4_K_M \
    --prompt v1 --temperature 0.2 --sessions 002,003 --name A_modele
# B: prompty dla najlepszego modelu
python -m scripts.llm_grid run --vary prompt --values v1 v2 v3 --model qwen3.5:9b --temperature 0.2 --sessions 002,003 --name B_prompty
# C: temperatury dla najlepszego modelu i promptu
python -m scripts.llm_grid run --vary temperature --values 0 0.1 0.2 --model qwen3.5:9b --prompt v2 --sessions 002,003 --name C_temperatury

python -m scripts.llm_grid eval results/llm_grid/A_modele --judge ollama --judge-model gemma3:12b   # metryki
python -m scripts.llm_grid ranking results/llm_grid/A_modele                                       # odtworzenie strony rankingu
```

`--dry-run` pokazuje warianty i stan (bez Ollamy). `--eval` uruchamia metryki od razu po generowaniu.
Przed generowaniem skrypt sprawdza w Ollamie (`/api/tags`), czy modele są pobrane.

**Układ plików** (`--root`, domyślnie `results/llm_grid/`):

| ścieżka | zawartość |
|---|---|
| `_retrieval/<sesja>.json` | trafienia i kontekst każdego pytania, liczone **raz na sesję**; każdy wariant dostaje ten sam kontekst. Klucz cache to hash ustawień wyszukiwania, pliku sesji i pytań |
| `runs/<model__pPROMPT__tTEMP>/<sesja>.json` | odpowiedzi wariantu w formacie `qa_demo.run_session`; `setup` zawiera `llm`, `temperature`, `qa_prompt`, `seed`, `variant`. Wariant wspólny dla kilku etapów liczy się raz |
| `<eksperyment>/experiment.json` | manifest: co zmieniano, stałe, warianty, sesje |
| `<eksperyment>/ranking.html` | ręczny ranking odpowiedzi |
| `<eksperyment>/rankings/*.json` | eksporty z `ranking.html` (jeden plik na oceniającego) |

Gotowe pliki są pomijane, więc przerwany przebieg wystarczy uruchomić ponownie (`--force` nadpisuje).
Warianty tego samego modelu idą po kolei, z jedną rozgrzewką na model.
Ziarno Ollamy (`--seed`, domyślnie 42) daje powtarzalne odpowiedzi przy temperaturze > 0. Jest jeden przebieg na wariant,
więc różnice między temperaturami 0 / 0,1 / 0,2 mogą być na poziomie szumu.

**Notebook** łączy wyniki dokładnie dla sesji z manifestu (`pooled_metrics` woła `aggregate()` każdej metryki na pytaniach
ze wszystkich sesji, tak jak `llm_metrics_ALL`). Pokazuje:
- metryki ogółem i per typ pytania,
- czasy i tokeny (`LLM [s]`, `razem [s]`, p90, tokeny promptu i odpowiedzi, tok/s, liczba słów, odpowiedzi ucięte),
- preferencję z rankingu,
- zestawienie końcowe.

**Ranking ręczny.** `ranking.html` działa offline. Dla każdego pytania pokazuje odpowiedzi wariantów obok siebie, na ślepo
(A/B/C w losowej, ale stałej dla pytania kolejności; przycisk „Pokaż warianty” odkrywa nazwy), razem z faktami i kontekstem.
Każdej odpowiedzi nadaje się miejsce 1…N (remisy dozwolone). Oceny zapisują się w przeglądarce. **Eksport** pobiera JSON,
który należy zapisać do `<eksperyment>/rankings/`.

Normalizacja: w każdym w pełni ocenionym pytaniu pozycje zamieniane są na rangi średnie (remis dzieli miejsca, np. 1, 1, 3
daje rangi 1,5 / 1,5 / 3), a potem na **preferencję = (N − ranga) / (N − 1)** ∈ [0, 1]: 1 = najlepsza, 0 = najgorsza,
0,5 = środek. Wynikiem jest średnia po pytaniach. Dodatkowo liczone są: odsetek pierwszych miejsc i macierz par
(jak często wariant z wiersza był wyżej niż wariant z kolumny). Preferencja jest **względna**: mówi, który wariant
oceniający woli, a nie czy odpowiedź jest dobra w sensie bezwzględnym.

---

## 20. Podsumowania sesji: `pokrycie` + `jezyk`, opcjonalnie po korekcie

Kod: `metrics/summary_coverage.py` (metryka `pokrycie`), `correction.py` (korekty), `data.py` (`SummaryItem`,
`load_summary_items`), `thelpy_rag/evaluation/summary_eval.py` (generowanie brakujących podsumowań),
CLI `scripts/summary_metrics.py`, testy `tests/test_summary_metrics.py`.

**Dane.** Sesja `data/<nazwa>.json` → benchmark `data/benchmark_summary_<nazwa>.json`: lista faktów
`{id, importance 1–3, in_brief, fact}`. Podsumowania są czytane z `<run>/<session_id>.json` (`summaries.brief|full.text`,
format `qa_demo.run_session`). Jeśli ich nie ma (brak pliku albo puste `summaries`, jak w przebiegach `llm_grid`),
skrypt je generuje: chunki `turnbud512` liczone lokalnie (bez Qdranta i embeddingów), `summarize(length="all", language="pl")`,
czyli jeden map-reduce i dwa finały. Do istniejącego pliku dopisywany jest tylko klucz `summaries`; model to `--model`,
a bez niego `setup.llm` z pliku albo `LLM_MODEL`.

**Ważone pokrycie faktów.** Zbiór faktów zależy od wariantu: `full` → wszystkie fakty, `brief` → tylko `in_brief`.
Sędzia ocenia jeden fakt na wywołanie: `jest` 1, `czesciowo` 0,5, `brak` 0, `sprzeczne` 0.

$$\mathrm{Pokrycie_w} = \frac{\sum_f \mathrm{importance}(f)\cdot s(f)}{\sum_f \mathrm{importance}(f)}$$

| Klucz | Znaczenie |
|---|---|
| `pokrycie_w` | **główna liczba**, ważona ważnością |
| `pokrycie` | to samo bez wag |
| `pokrycie_imp3/2/1` | pokrycie faktów danej ważności |
| `pokrycie_w_kluczowe` | ważone pokrycie faktów `in_brief` (dla `full` z tych samych ocen; dla `brief` = `pokrycie_w`) |
| `sprzeczne` | liczba faktów, którym podsumowanie przeczy |
| `facts` | ocena i uzasadnienie per fakt |

Metryka ma `scope = "summary"`: nie wchodzi do domyślnego zestawu `llm_metrics` (`get_metrics()` bierze tylko metryki QA)
i nie dotyczy `QAItem`.

**Język.** Ta sama metryka `jezyk` co dla odpowiedzi (`SummaryItem` ma pola, których używa). Nagłówki Markdown
i cytowania `[tury T001–T008]` usuwa `clean()`.

**Korekta (opcjonalna, `--corrections lt,llm`).** Każde podsumowanie jest oceniane w wersji oryginalnej (`brak`)
i po każdej korekcie; wiersz wyniku to `<wariant>/<korekta>`, np. `full/brak`, `full/lt`, `full/llm`. Dzięki temu widać,
ile korekta poprawia język (`jezyk`) i czy nie gubi faktów (`pokrycie`).
- `lt` (bez LLM, `correction.correct_lt`): sugestie LanguageTool dla kategorii z `LT_AREA_MAP`. Pomijane są: cytowania tur
  (maskowane ⟦n⟧), cytaty „…”, literówki w nazwach własnych, dopasowania bez sugestii i nakładające się. Przy literówkach
  bierzemy pierwszą sugestię, która nie zmienia wielkości litery i nie rozbija słowa (w pilotażu pierwsze sugestie
  „materasie” → „Matrasie”, „niemości” → „nie mości”); gdy takiej nie ma, słowo zostaje bez zmian.
  Lista `applied` / `skipped` w cache pokazuje, co zmieniono i dlaczego pominięto.
- `llm` (`--corrector-model`): `language_check.correct` (ochrona cytowań, cytatów, słów klient/terapeuta, kontrola
  długości; przy odrzuceniu zostaje oryginał z `warning`).
- Cache: `<run>/summary_corrections_<lt|llm_model>.json`, ważny, dopóki tekst źródłowy się nie zmienił
  (`--recorrect` wymusza ponowną korektę). Tekst niezmieniony przez korektę trafia do sędziego z tym samym promptem,
  więc jego oceny idą z cache sędziego.

```bash
python -m scripts.summary_metrics data/pl_session_di.json data/pl_session_yt.json \
    --run results/summaries/qwen3.5-9b --model qwen3.5:9b \
    --judge ollama --judge-model gemma3:12b --corrections lt,llm --corrector-model qwen3.5:9b
```

Wyniki w katalogu przebiegu: `summary_metrics_<sesja>__<sędzia>.json` (w `per_question` dla wersji po korekcie
także `korekta` i `tekst`), `summary_judgments_<sesja>__<sędzia>.csv` (kalibracja, jak w §14) i przy kilku sesjach
`summary_metrics_ALL__<sędzia>.json`.

**Czas (`czas`, bez sędziego).** `generowanie_s`: czas samego wariantu, czyli wspólny map-reduce plus finał tego wariantu
(tyle trwałoby zapytanie tylko o niego; `summarize` zwraca `timing` z `map_reduce_s`, `final_s`, `variant_s`).
`korekta_s`: czas korekty (`0` dla `brak`). `razem_s`: suma obu. Przed generowaniem i przed pierwszą korektą LLM model jest
rozgrzewany, więc ładowanie do Ollamy nie wchodzi do pomiaru. Czas korekty LT przy trafieniu w cache LanguageTool jest bliski
zeru. Czasy są zapisywane przy generowaniu (`summaries.<wariant>.seconds`, `run_s`, `map_reduce_s`, `final_s`)
i korekcie (cache korekt), więc ponowna ocena ich nie zmienia; nowy pomiar wymaga `--regenerate` / `--recorrect`.
Podsumowania z `qa_demo` mają tylko `seconds`, mierzone osobno dla każdego wariantu i bez rozgrzewki.

**Długość (`dlugosc`, bez sędziego).** `slowa`, `zdania` (po `clean()`), `ponad_cel` (1, gdy przekroczono cel wariantu:
brief 80, full 600 słów) i `uciete` (1, gdy finał zakończył się na twardym limicie tokenów, czyli tekst urywa się w pół
zdania; `None` dla plików bez tej informacji, np. starszych `qa_demo`). Flagę `truncated`, liczbę słów i `warnings`
zapisuje generowanie w `summaries.<wariant>`. Pilotaż: brief Bielika urwany w pół zdania przy limicie 400 tokenów
(ponad 130 słów zamiast 80), stąd limit podniesiony do 640.

**Pilotaż bez sędziego** (`qa_demo_pl3`, 2 sesje, walidatory bez LLM): ErrRate `full` 0,89 → po korekcie `lt` 0,59;
`brief` bez błędów.
