# Plan ewaluacji chunkowania i retrievalu

Plan porównania strategii chunkowania, modeli embeddingów (bge-m3, Qwen3-Embedding, jina-embeddings-v3), trybów wyszukiwania (dense, lexical/BM25, hybrid RRF), wartości top-k oraz — w przyszłości — rerankera, dla sesji w różnych językach. Obejmuje jakość wyszukiwania, jakość odpowiedzi i czasy działania.

## Stan obecny

- Złoty standard jest zapisany na poziomie **tur**, a nie chunków, więc ten sam zbiór pytań działa dla każdej strategii chunkowania ([scripts/evaluate.py](../scripts/evaluate.py)).
- Strategie chunkowania: `fixed256`, `fixed256_ov64`, `fixed512`, `fixed512_ov128`, `turns4`, `turns8` ([thelpy_rag/config.py](../thelpy_rag/config.py)).
- Zbiór pytań: 4 sesje (3 EN z AnnoMI i 1 PL) po 17 pytań ([data/questions/](../data/questions/)). Typy pytań: `local_fact`, `scattered_information`, `relations`, `chronology`, `speaker_and_uncertainty`, `paraphrase`, `false_premise`, `unanswerable`.
- `evaluate.py` zwraca tylko średnie metryki, bez wyników dla pojedynczych pytań.

Do rzetelnej pracy brakuje trzech rzeczy: więcej pytań, wyników zapisywanych osobno dla każdego pytania (żeby dało się robić testy istotności) oraz porównania przy tym samym budżecie tokenów.

## 1. Dwa etapy ewaluacji

To standard w literaturze: BEIR i MTEB oceniają sam retrieval, a RAGAS i ARES całą odpowiedź.

| Etap | Co mierzymy | Koszt | Zakres |
|---|---|---|---|
| **A. Retrieval** (bez LLM) | recall, nDCG, MRR, latencja wyszukiwania | niski | **pełna siatka** |
| **B. End-to-end** (z LLM) | poprawność odpowiedzi, halucynacje, odmowy, czas generacji | wysoki | 4–6 najlepszych konfiguracji z etapu A + baseline |

## 2. Rozmiar siatki eksperymentów

- **Top-k nie jest osobnym wymiarem.** Raz pobieramy ranking do głębokości około 50, a metryki dla k = 1, 3, 5, 10, 20 liczymy z tej samej listy.
- **BM25 nie zależy od embeddera.** Daje to 6 konfiguracji lexical, 6×3 dense i 6×3 hybrid, czyli **42 runy na język**.
- **Indeksowanie:** 6 strategii × 3 embeddery = 18 kolekcji na język. Zapytania puszczamy potem tanio.
- **Reranker** dokładamy później na wierzchu listy kandydatów z najlepszych konfiguracji. Nie mnoży całej siatki.
- **Dodatkowe parametry** (k w RRF, `PREFETCH_LIMIT`, instrukcja zapytania, stemming) badamy etapowo: najpierw pełna siatka głównych czynników (chunking × embedder × tryb), potem pojedyncze czynniki od najlepszego punktu.

## 3. Zbiór testowy

Teraz około 12 pytań na sesję nadaje się do oceny retrievalu, bo pytań `unanswerable` i `false_premise` nie da się ocenić recall-em. Łącznie daje to około 48 pytań, czyli za mało, żeby wykazać istotne różnice. Voorhees i Buckley (2002) pokazują, że wnioski stają się stabilne dopiero przy około 50 lub więcej pytaniach na porównanie.

**Cel:** 8–10 sesji na język i około 25–30 pytań z odpowiedzią na sesję, czyli około 250–300 pytań na język.

- **Generowanie pytań:** LLM generuje pytania, a człowiek je weryfikuje i poprawia evidence (podejście z InPars i Promptagator). Pytania generujemy z **fragmentu sesji (zakresu tur), nie z chunka**. Inaczej faworyzowalibyśmy strategię chunkowania, z której pytanie powstało.
- **Wiarygodność adnotacji:** dla 15–20% pytań druga osoba niezależnie zaznacza evidence. Raportujemy zgodność, np. kappa Cohena albo pokrycie tur.
- **Języki w kontrolowanym układzie:** część sesji EN tłumaczymy razem z pytaniami na PL. Te same treści w dwóch językach izolują efekt języka. Do tego dochodzą natywne sesje PL, żeby wyniki odpowiadały prawdziwym danym. Ograniczenie do opisania: tekst tłumaczony brzmi inaczej niż naturalny polski (translationese).
- **Typy pytań:** taksonomia jest zbliżona do LongMemEval i LoCoMo. Wyniki raportujemy **osobno dla każdego typu pytania**, bo typ najpewniej wchodzi w interakcję z chunkowaniem. Pytania `scattered_information` mogą zyskiwać na mniejszych chunkach i większym k, a `local_fact` na precyzji.

## 4. Metryki

### Retrieval

- recall@k na poziomie tur, nDCG@10, MRR, hit@k.
- **Recall przy stałym budżecie tokenów (kluczowe).** Większe chunki „kupują” recall tokenami, więc porównanie `fixed256` z `fixed512` przy tym samym k jest niesprawiedliwe. Porównujemy recall przy budżecie kontekstu np. 1000, 2000 i 4000 tokenów, korzystając z pola `n_tokens`. Raport Chromy o chunkowaniu robi to samo, tylko mierzy precyzję i IoU na poziomie tokenów.

### End-to-end

- Pokrycie `required_info`.
- Występowanie `forbidden_additions` (halucynacje).
- Poprawna odmowa przy pytaniach `unanswerable` i `false_premise`.
- Jeśli używamy LLM jako sędziego, kalibrujemy go na podzbiorze ocen ręcznych i raportujemy zgodność z człowiekiem (Zheng i in. 2023).

## 5. Czasy działania

Każdy etap mierzymy osobno:

- **Indeksowanie:** throughput embeddingu (chunki/s), czas budowy indeksu, rozmiar kolekcji (wymiar × liczba chunków).
- **Zapytanie:** embedding zapytania, wyszukiwanie w Qdrant, fuzja RRF. Podajemy p50 i p95 z co najmniej 5 powtórzeń po rozgrzewce, z wyłączeniem pierwszego ładowania modelu.
- **Generacja:** czas do pierwszego tokena i tokeny/s jako funkcja długości promptu (k × rozmiar chunka). To łączy chunkowanie z czasem odpowiedzi.
- **Uczciwość porównania:** bge-m3 i Qwen3-Embedding działają w Ollamie, a jina-embeddings-v3 najpewniej przez sentence-transformers. Inne środowisko uruchomieniowe to inna latencja, więc wszystkie modele uruchamiamy w tym samym środowisku albo wyraźnie opisujemy różnicę.
- Zawsze podajemy sprzęt (GPU/CPU, WSL) i wersje oprogramowania.

## 6. Analiza statystyczna

- Wyniki zapisujemy w formacie długim, **jeden wiersz na (konfiguracja, pytanie)**, np. w parquet.
- Do porównań parami używamy testów sparowanych: permutacyjnego/randomizacyjnego albo bootstrapu z 95% przedziałem ufności. Przy wielu porównaniach stosujemy korektę Holma (Smucker i in. 2007, Fuhr 2017). Biblioteka **ranx** obsługuje to bezpośrednio.
- Dodatkowo model mieszany: `recall ~ chunking * embedder * tryb + język + (1|sesja) + (1|pytanie)`. Odpowiada na pytanie, czy efekt chunkowania zależy od embeddera i języka, a sesję i pytanie traktuje jako efekty losowe.
- Raportujemy wielkość efektu, nie tylko p-value.

## 7. Uwagi specyficzne dla projektu

- **Języki w BM25:** `BM25_STOPWORDS` i `BM25_STEMMER` mają domyślnie wartość `english` ([thelpy_rag/config.py](../thelpy_rag/config.py)). Dla sesji PL trzeba je przełączać. Stemming po polsku to osobny podeksperyment: brak, Snowball, lematyzacja (np. Morfeusz/spaCy-pl). Polska fleksja mocno wpływa na wyszukiwanie lexical.
- **Instrukcja zapytania:** `QUERY_INSTRUCTION` pasuje do Qwen3-Embedding, który oczekuje instrukcji. bge-m3 nie wymaga instrukcji. jina-embeddings-v3 używa zamiast tego adapterów `retrieval.query` i `retrieval.passage`. Każdy model promptujemy zgodnie z zaleceniami autorów. Wpływ instrukcji to osobny podeksperyment.
- **Wektory sparse z bge-m3:** porównanie „BM25 a sparse z bge-m3” w trybie hybrid to tani dodatek.
- **Late chunking** (Jina) jako dodatkowa strategia chunkowania.
- **Licencja:** jina-embeddings-v3 jest na licencji CC BY-NC. Do badań wystarcza, ale trzeba to odnotować.
- **Reprodukowalność:** przy każdym wyniku logujemy wersje modeli (digest w Ollamie), konfigurację i `run_id`.

## 8. Kolejność prac

1. **Harness:** zapis wyników per pytanie, recall przy budżecie tokenów, pomiar latencji.
2. **Zbiór pytań:** rozbudowa i adnotacja kontrolna.
3. **Etap A:** pełna siatka × 2 języki.
4. **Analiza:** testy statystyczne i wybór kandydatów.
5. **Etap B:** ewaluacja end-to-end dla kandydatów.
6. **Reranker.**

## Źródła

> Lista spisana z pamięci. Przed wstawieniem do bibliografii trzeba sprawdzić numery arXiv i miejsca publikacji.

### Metodologia benchmarków retrievalu

- Thakur i in. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of IR Models.* NeurIPS Datasets and Benchmarks. arXiv:2104.08663
- Muennighoff i in. (2023). *MTEB: Massive Text Embedding Benchmark.* EACL. arXiv:2210.07316
- Zhang i in. (2023). *MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages.* TACL. arXiv:2210.09984
- Dadas, Perełkiewicz, Poświata (2024). *PIRB: A Comprehensive Benchmark of Polish Dense and Hybrid Text Retrieval Methods.* LREC-COLING. arXiv:2402.13350

### Chunkowanie

- Smith, Troynikov (2024). *Evaluating Chunking Strategies for Retrieval.* Chroma Technical Report. https://research.trychroma.com/evaluating-chunking
- Chen i in. (2023). *Dense X Retrieval: What Retrieval Granularity Should We Use?* arXiv:2312.06648
- Qu, Tu, Bao (2024). *Is Semantic Chunking Worth the Computational Cost?* arXiv:2410.13070
- Günther i in. (2024). *Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models.* arXiv:2409.04701

### Modele i fuzja

- Chen i in. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings.* arXiv:2402.03216
- Zhang i in. (2025). *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models.* arXiv:2506.05176
- Sturua i in. (2024). *jina-embeddings-v3: Multilingual Embeddings With Task LoRA.* arXiv:2409.10173
- Cormack, Clarke, Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR

### Dane konwersacyjne i generowanie pytań

- Wu i in. (2024). *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory.* arXiv:2410.10813
- Maharana i in. (2024). *Evaluating Very Long-Term Conversational Memory of LLM Agents* (LoCoMo). ACL. arXiv:2402.17753
- Bonifacio i in. (2022). *InPars: Data Augmentation for Information Retrieval using Large Language Models.* arXiv:2202.05144
- Dai i in. (2022). *Promptagator: Few-shot Dense Retrieval From 8 Examples.* arXiv:2209.11755

### Ewaluacja RAG

- Es i in. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217
- Saad-Falcon i in. (2023). *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems.* arXiv:2311.09476
- Yu i in. (2024). *Evaluation of Retrieval-Augmented Generation: A Survey.* arXiv:2405.07437
- Zheng i in. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685

### Statystyka w IR

- Voorhees, Buckley (2002). *The Effect of Topic Set Size on Retrieval Experiment Error.* SIGIR
- Smucker, Allan, Carterette (2007). *A Comparison of Statistical Significance Tests for Information Retrieval Evaluation.* CIKM
- Sakai (2014). *Statistical Reform in Information Retrieval?* SIGIR Forum
- Fuhr (2017). *Some Common Mistakes in IR Evaluation, and How They Can Be Avoided.* SIGIR Forum
- Bassani (2022). *ranx: A Blazing-Fast Python Library for Ranking Evaluation and Comparison.* ECIR
