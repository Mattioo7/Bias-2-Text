# Komendy — ściągawka

Wszystkie punkty wejścia w repozytorium, ich argumenty i przykłady uruchomienia.
Komendy uruchamiamy z katalogu głównego repo (chyba że zaznaczono inaczej) przez `uv run`.

---

## 0. Przygotowanie środowiska

```bash
uv sync                      # tworzy .venv (Python 3.11) i instaluje zależności, w tym PyTorch CUDA
```

Wymagane pliki (nie są w repo):

| Co | Gdzie |
|---|---|
| Klucz OpenAI (tylko dla opcji `gpt-*`) | `.env` → `OPENAI_API_KEY=sk-...` |
| Model ClipCap (Conceptual Captions) | `function/captioning/clipcap.pt` |
| Checkpointy klasyfikatorów | `model/best_model_CelebA_erm.pth`, `model/best_model_CelebA_dro.pth`, `model/best_model_Waterbirds_erm.pth`, `model/best_model_Waterbirds_dro.pth` |
| Waterbirds | `data/cub/data/waterbird_complete95_forest2water2/` |
| CelebA (wyrównane) | `data/celeba/img_align_celeba/data/` |
| CelebA (surowe) | `data/celeba/img_celeba/data/` |
| Adnotacje CelebA | `data/celeba/list_attr_celeba.csv`, `data/celeba/list_eval_partition.csv` |

---

## 1. `data/convert_celeba_annotations.py` — konwersja adnotacji CelebA

Zamienia oficjalne pliki `.txt` na `.csv`, których oczekuje `data/celeba.py`. Nie ma argumentów.

Wejście: `data/celeba/list_attr_celeba.txt`, `data/celeba/list_eval_partition.txt`
Wyjście: `data/celeba/list_attr_celeba.csv`, `data/celeba/list_eval_partition.csv`

```bash
uv run python data/convert_celeba_annotations.py
```

Uruchom raz, przed pierwszym `b2t.py --dataset celeba`.

---

## 2. `b2t.py` — główny pipeline B2T (etap 1 projektu)

Kroki: klasyfikacja zbioru walidacyjnego (cache) → generowanie opisów obrazów potrzebnych do score (wszystkie przy CLIP, tylko źle sklasyfikowane przy VQA) → wyciąganie słów kluczowych z opisów źle sklasyfikowanych obrazów → liczenie score (CLIP albo VQA).

### Argumenty

| Argument | Wartości | Domyślnie | Opis |
|---|---|---|---|
| `-d`, `--ds`, `--dataset` | `waterbird`, `celeba`, `waterbirds_frame`, `waterbirds_object`, `celeba25_object`, `celeba50_object` | `waterbird` | Zbiór danych. Cztery ostatnie to zbiory z markerem z `data/make_marker_dataset.py` (drugi bias w kolumnie `spurious_marker` w `predictions.csv`, `group` = 4·y + 2·spurious + marker); wymagają własnego checkpointu ERM w `--model` |
| `-m`, `--model` | nazwa pliku z `model/` | `best_model_Waterbirds_erm.pth` | Checkpoint klasyfikatora |
| `-c`, `--cap_model`, `--captioning_model` | `clipcap`, `multicap`, `florence2-caption`, `florence2-detailed`, `florence2-more-detailed`, `gpt-4o`, `gpt-4o-mini`, `gpt-5.6-luna`, `gpt-6-luna`, `gpt-6-luna-context` | `clipcap` | Model do generowania opisów. `multicap` = ClipCap, 10 opisów sklejonych w jeden. `florence2-*` = Florence-2-large, lokalnie, trzy długości opisu (ok. 10 / 35 / 85 słów); pierwsze użycie pobiera ok. 1,5 GB i kod modelu z Hugging Face (przypięta rewizja). `gpt-6-luna-context` = gpt-6-luna z promptem, który każe opisać też tło, otoczenie, inne obiekty, ludzi, światło i jakość zdjęcia (osobna pula opisów) |
| `-k`, `--kw_ex`, `--keyword_extraction_model` | `yake`, `nounchunks-freq`, `logodds`, `gpt-4o`, `gpt-4o-mini`, `gpt-5.6-luna`, `gpt-6-luna`, `gpt-6-luna-contrast` | `yake` | Ekstrakcja słów kluczowych. `nounchunks-freq` = najczęstsze frazy rzeczownikowe (spaCy) z błędnych opisów, `logodds` = te same frazy w rankingu kontrastu z poprawnymi opisami klasy, `gpt-6-luna-contrast` = GPT widzi obie grupy opisów (poprawne: losowa próbka ze stałym seedem) |
| `-s`, `--sc`, `--score` | `clip`, `clip-l14`, `clip-ens`, `vqa` | `clip` | `clip` = score z artykułu (ViT-B/32, „a photo of a {w}”), `clip-l14` = to samo z ViT-L/14 (pierwsze użycie pobiera ok. 900 MB), `clip-ens` = ViT-B/32 z uśrednionymi 4 szablonami promptu, `vqa` = model z `--vqa_model` odpowiada, czy słowo kluczowe widać na obrazie |
| `-q`, `--vqa_model` | `gpt-4o`, `gpt-4o-mini`, `gpt-5.6-luna`, `gpt-6-luna`, `random` | `gpt-4o-mini` | Model do score VQA (tylko przy `--score vqa`). `random` losuje 0/1 dla każdego słowa bez patrzenia na obraz: darmowy test pipeline'u i punkt odniesienia (różnica poprawne/błędne ≈ 0) |
| `-n`, `--n_val_img`, `--number_val_images` | liczba całkowita | brak (wszystkie) | Ogranicza zbiór walidacyjny do pierwszych N obrazów (szybciej / taniej) |
| `-w`, `--api_workers` | liczba całkowita | `8` | Ile zapytań do API OpenAI idzie naraz (captioning GPT i VQA). Koszt bez zmian, czas ok. N× krótszy. `1` = po kolei. ClipCap zawsze po kolei (GPU) |
| `-v`, `--cel_var`, `--celeba_variant` | `align`, `raw` | `align` | Zestaw obrazów CelebA. `raw` nie pasuje do checkpointów, więc wyniki nie są porównywalne z artykułem. Dla waterbird ignorowane |
| `-r`, `--save`, `--save_result` | dowolna wartość | `True` | Zapis wyników do CSV (patrz uwagi) |
| `-o`, `--outputs_dir` | katalog | `outputs/` | Katalog wszystkich wyników i cache. Pusty katalog liczy każdy krok od nowa, czyli mierzy czas każdego kroku bez ruszania wspólnych cache |
| `-f`, `--force` | flaga (bez wartości) | wyłączona | Liczy kroki 2–4 od nowa i nadpisuje ich cache: predykcje, opisy obrazów tego eksperymentu we wspólnej puli, słowa kluczowe. Przebiegi z GPT kosztują wtedy ponownie. Nowe czasy trafiają do `timing.jsonl` (liczy się najnowszy wpis) |
| `--force_since` | czas Unix | brak | Jak `--force`, ale nadpisuje tylko cache zapisane przed tym czasem. Ustawia go `run_experiments.py --force`, żeby opis wspólny dla kilku przebiegów serii powstał raz |
| `-y`, `--yes` | flaga (bez wartości) | wyłączona | Pomija pytanie `Run with this config? [Y/n]` i od razu startuje. Pytanie jest pomijane też wtedy, gdy stdin nie jest terminalem (notebook, pipe, CI) |

### Pliki wyjściowe

Wszystko trafia do `outputs/`. Ścieżka każdego kroku zawiera tylko argumenty, od których ten krok zależy, więc kroki 2–4 liczą się raz na konfigurację, a kolejne runy je wczytują:

```
outputs/<dataset>[_<celeba_variant>]/            # np. waterbird, celeba_align
  _cache/captions/<captioning_model>/<obraz>.txt  # pula opisów, wspólna dla wszystkich modeli i podzbiorów
  _cache/captions/<captioning_model>/usage.jsonl  # GPT: tokeny i koszt każdego zapytania (linia na obraz)
  _cache/captions/<captioning_model>/timing.jsonl # czas captioningu: linia na run, lista obrazów, czas ścienny
  <model bez .pth>/<n_all | n<N>>/                # np. best_model_Waterbirds_erm/n50
    predictions.csv                               # krok 2: predykcje klasyfikatora
    timing.jsonl                                  # czas klasyfikacji
    <captioning_model>/
      captions.csv                                # krok 3: image, caption dla obrazów tego eksperymentu
      <keyword_extraction_model>/
        keywords.json                             # krok 4: słowa kluczowe per klasa
        meta.json                                 # nounchunks-freq, logodds, gpt-6-luna-contrast: parametry i skróty SHA-256 opisów
        usage.jsonl                               # GPT: tokeny i koszt ekstrakcji
        timing.jsonl                              # czas ekstrakcji słów
        score=<score>/[vqa=<vqa_model>/]<data_godzina>/  # krok 5: nowy katalog przy każdym runie
          config.json                             # wszystkie argumenty + ścieżki użytych plików
          diff_<klasa>.csv                        # --score clip*: Score (różnica średnich), AUROC, Acc., Bias
          similarities_<klasa>.csv.gz             # --score clip*: podobieństwo każdego obrazu do każdego słowa
          vqa_scores.csv                          # --score vqa
          usage.jsonl                             # GPT VQA: tokeny i koszt każdego zapytania
          usage.json                              # suma tokenów i kosztu nowych zapytań API tego runu, per krok
          timing.json                             # czas każdego kroku i całej metody + sprzęt i wersje
```

Koszt liczony jest z pola `usage` odpowiedzi API i cen z `function/common/usage.py` (`PRICES`, cennik standard z 06.12.2026). Na końcu runu `b2t.py` wypisuje podsumowanie: liczba zapytań, tokeny wejścia i wyjścia na zapytanie, koszt i koszt na 1000 zapytań. Kroki wczytane z cache nie kosztują nic i nie trafiają do podsumowania, ale ich koszt zostaje w plikach `usage.jsonl` obok cache.

**Czas** (`function/common/timing.py`) to czas ścienny (wall clock), z `torch.cuda.synchronize()` przed odczytem zegara. Krok, który coś liczy, dopisuje linię do `timing.jsonl` obok swojego cache, a run, który wczytuje cache, bierze czas stamtąd. Dzięki temu `timing.json` zawiera czas całej metody (klasyfikacja + captioning + słowa + scoring) niezależnie od tego, co było w cache, plus czas na 1000 obrazów. Captioning ma czas per obraz: każdy obraz dostaje równą część czasu ściennego runu, który go opisał (przy `--api_workers` > 1 to czas ścienny na obraz, nie opóźnienie jednego zapytania). Start (importy bibliotek) i wczytywanie modeli (`model_loading`: klasyfikator, captioner, CLIP do score; tylko modele wczytane w tym runie) są podane osobno i nie wchodzą do czasu metody. Czas spędzony przy pytaniu `[Y/n]` nie jest liczony. Kroki policzone, zanim istniał pomiar czasu, mają czas `unknown`, a wtedy suma metody też jest `unknown`. Żeby je zmierzyć, uruchom do pustego `--outputs_dir` (przykład niżej). `timing.json` zapisuje też sprzęt i wersje: GPU, VRAM, sterownik NVIDIA, CPU, RAM widoczny dla systemu, zasilanie (sieć/bateria), system, Python, torch, CUDA, cuDNN, transformers, openai.

Stare katalogi `result/`, `diff/`, `data/cub/caption/`, `data/celeba/caption_<variant>/` nie są już używane.

Każdy argument ma formę jednoliterową (`-d`) i pełną (`--dataset`). Większość ma też formę skróconą (`--ds`), poza `--model`, `--vqa_model` i `--yes`. Wszystkie formy jednego argumentu działają tak samo.

### Przykłady

Waterbirds, ustawienia z artykułu (ClipCap + YAKE + CLIP score):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth
```

Waterbirds, model GroupDRO:
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_dro.pth
```

CelebA (obrazy wyrównane), ERM:
```bash
uv run python b2t.py --dataset celeba --model best_model_CelebA_erm.pth
```

CelebA, model GroupDRO:
```bash
uv run python b2t.py --dataset celeba --model best_model_CelebA_dro.pth
```

CelebA na surowych obrazach:
```bash
uv run python b2t.py --dataset celeba --model best_model_CelebA_erm.pth --celeba_variant raw
```

Szybki test na 100 obrazach:
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --number_val_images 100
```

Wiele opisów ClipCap na obraz (multicap):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --captioning_model multicap
```

Długie opisy z Florence-2 (lokalnie, bez API; ok. 4 GB pamięci GPU):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --captioning_model florence2-more-detailed
```

Opisy i słowa kluczowe z GPT (wymaga `OPENAI_API_KEY`, kosztuje):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --captioning_model gpt-6-luna --keyword_extraction_model gpt-6-luna --number_val_images 50
```

GPT z promptem ukierunkowanym na kontekst (wymaga `OPENAI_API_KEY`, jedno zapytanie na obraz):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --captioning_model gpt-6-luna-context --number_val_images 50
```

Inne ekstraktory na tych samych opisach ClipCap (lokalne, bez API):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --keyword_extraction_model nounchunks-freq
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --keyword_extraction_model logodds
```

GPT z promptem kontrastowym (wymaga `OPENAI_API_KEY`, 2 zapytania na przebieg):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --keyword_extraction_model gpt-6-luna-contrast
```

Inne warianty score CLIP (lokalne, reszta kroków z cache):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --score clip-l14
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --score clip-ens
```

Score VQA zamiast CLIP (wymaga `OPENAI_API_KEY`, jedno zapytanie na obraz):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --score vqa --vqa_model gpt-6-luna --number_val_images 50
```

Test ścieżki VQA bez API i kosztów (losowe odpowiedzi):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --score vqa --vqa_model random --number_val_images 50
```

Pełny wariant GPT (opisy + słowa kluczowe + VQA):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --captioning_model gpt-6-luna --keyword_extraction_model gpt-6-luna --score vqa --vqa_model gpt-6-luna
```

Bez pytania o potwierdzenie configu (np. do skryptów albo długich runów w tle):
```bash
uv run python b2t.py --dataset waterbird --model best_model_Waterbirds_erm.pth --yes
```

Jednoliterowe wersje argumentów (GPT, 50 obrazów, bez potwierdzenia):
```bash
uv run python b2t.py -d waterbird -m best_model_Waterbirds_erm.pth -c gpt-6-luna -k gpt-6-luna -n 50 -y
```

To samo ze skróconymi wersjami (`--model` nie ma formy skróconej):
```bash
uv run python b2t.py --ds waterbird --model best_model_Waterbirds_erm.pth --cap_model gpt-6-luna --kw_ex gpt-6-luna --n_val_img 50 --yes
```

Lista argumentów:
```bash
uv run python b2t.py --help
```

Ponowne wykonanie wszystkich testów z zapisem czasu, z nadpisaniem cache w `outputs/`:
```bash
uv run python run_experiments.py --force --allow-api
```

Pomiar czasu całej metody na 1000 obrazów, od zera, bez ruszania `outputs/` (GPT captioning kosztuje wtedy ponownie):
```bash
uv run python b2t.py -d waterbird -m best_model_Waterbirds_erm.pth -c clipcap -n 1000 -o outputs_timing/
```

### Uwagi

- **Cache predykcji:** jeśli `predictions.csv` już istnieje i ma tyle wierszy, ile obrazów w zbiorze, klasyfikacja jest pomijana. Po podmianie checkpointu o tej samej nazwie usuń katalog `<model>/` ręcznie.
- **Cache opisów:** opisy generowane są tylko dla obrazów, których nie ma jeszcze w puli `_cache/captions/<captioning_model>/`. Inny klasyfikator albo inne `--number_val_images` dolicza tylko brakujące.
- **Cache słów kluczowych:** jeśli `keywords.json` istnieje, jest wczytywany, więc słowa z GPT są stałe między runami. Żeby wyciągnąć je od nowa, usuń plik. Pusta lista (błąd parsowania odpowiedzi GPT) nie jest zapisywana. Dla `nounchunks-freq`, `logodds` i `gpt-6-luna-contrast` parametry, prompt i użyte opisy są w `meta.json`: gdy się zmienią, `b2t.py` zatrzymuje się i pokazuje różnicę (usuń `keywords.json` albo użyj `--force`).
- **`logodds` i `gpt-6-luna-contrast` z `--score vqa`:** potrzebują opisów wszystkich obrazów, a nie tylko błędnych, więc captioning GPT kosztuje wtedy tyle co przy `--score clip`.
- Cache nie wykrywa zmian w kodzie ani promptach. Po takiej zmianie usuń odpowiedni plik lub katalog albo uruchom z `--force`.
- **`--force` na pojedynczym przebiegu:** pula opisów jest wspólna dla klasyfikatorów i podzbiorów. Nowe opisy MultiCap / GPT (losowe) nie pasują wtedy do zapisanych `keywords.json` innych eksperymentów na tych samych obrazach. Żeby wszystko było spójne, przeliczaj całą serię: `run_experiments.py --force`.
- **Stare katalogi runów zostają:** krok 5 zawsze tworzy nowy katalog z datą, więc po ponownym przebiegu jest ich kilka dla tej samej konfiguracji. `eval_*.py --all` ocenia tylko najnowszy, a `--all_versions` wszystkie.
- **`--save_result`** jest parsowany jako tekst, więc `--save_result False` nadal zapisuje wyniki (każdy niepusty napis jest prawdziwy). Nie da się tego wyłączyć z linii poleceń.
- **AUROC w `diff_<klasa>.csv`:** jak często losowe błędne zdjęcie bardziej pasuje do słowa niż losowe poprawne zdjęcie tej samej klasy (0.5 = brak związku z błędami). Kolejność słów ustala `Score`; kolumnę wybiera `RANK_BY` w `function/scoring/clip_scorers.py`, wspólnie dla `b2t.py` i skryptów `eval_*.py`. Przebiegi sprzed 27.12.2026 nie mają AUROC; żeby je dodać, uruchom `b2t.py` ponownie (liczy się tylko scoring).
- **`--number_val_images` + `--score clip`:** jeśli w którejś klasie wszystkie obrazy zostaną sklasyfikowane poprawnie, liczenie score rzuci błąd.

### `compare_runs.py` — czy zmiana kodu zachowała wyniki `b2t.py`

Porównuje bajt po bajcie `predictions.csv`, `captions.csv`, `keywords.json` i pliki score oraz pokazuje przyspieszenie każdego kroku z `timing.json`. Argumenty: dwa katalogi `--outputs_dir` (najnowszy run każdej wspólnej konfiguracji) albo dwa katalogi runów. Kod wyjścia 1, gdy coś się różni. MultiCap nie nadaje się do tego testu, bo losuje bez ustalonego seeda.

```bash
uv run python compare_runs.py outputs_check_before2/ outputs_check_after/
```

### `run_experiments.py` — seria przebiegów `b2t.py` z listy eksperymentów

Lista eksperymentów etapu 1 (plan.md 1.5) jest w `experiments.py`, w grupach: `baseline`, `captioning`, `extraction`, `scoring`, `dro_control`, `two_biases`, `combinations` oraz dwie uruchamiane tylko po nazwie: `cost_test` (koszt API: gpt-6-luna jako captioner, ekstraktor i VQA na pierwszych 500 obrazach CelebA) i `timing` (czas każdej konfiguracji na pierwszych 1000 obrazów, od zera, w `outputs_timing/`). `run_experiments.py` uruchamia każdy przebieg jako osobny proces `b2t.py --yes`, więc output jest na żywo. Przebiegi z gotowym wynikiem w `outputs/` są pomijane, więc tę samą komendę można powtórzyć po awarii.

| Argument | Opis |
|---|---|
| `-g`, `--group` | Grupy do uruchomienia (domyślnie wszystkie poza testowymi, np. `cost_test`) |
| `-d`, `--dataset` | Tylko te zbiory, np. `waterbird celeba` |
| `-m`, `--match` | Tylko przebiegi, których nazwa zawiera tekst, np. `florence2` |
| `-l`, `--list` | Tylko tabela przebiegów ze statusem |
| `--dry-run` | Tylko wypisuje komendy `b2t.py` |
| `--allow-api` | Uruchamia też przebiegi z API OpenAI (bez tej flagi mają status `api`) |
| `--force` | Uruchamia ponownie przebiegi z gotowym wynikiem i każe `b2t.py` liczyć kroki 2–4 od nowa (`--force_since` = start serii): cache sprzed serii jest nadpisywany, a opis zrobiony wcześniej w tej samej serii jest używany ponownie. Z `--allow-api` przebiegi GPT kosztują ponownie |
| `--keep-going` | Po błędzie przechodzi do następnego przebiegu |
| `-y`, `--yes` | Bez pytania o potwierdzenie |

Statusy: `done` (wynik jest), `pending` (zostanie uruchomiony), `api` (wymaga `--allow-api`), `todo` (opcja jeszcze niezaimplementowana w `b2t.py`, lista `NOT_IMPLEMENTED` w `experiments.py`), `no-model` (brak checkpointu w `model/`).

```bash
uv run python run_experiments.py --list
uv run python run_experiments.py --group baseline dro_control --dry-run
uv run python run_experiments.py --group captioning --dataset waterbird --allow-api
```

### `eval_pseudo_labels.py` — ocena przebiegu: jakość pseudo-etykiet na train (plan.md 1.1.1)

Dla gotowego przebiegu `b2t.py`: słowa wybiera stała reguła bez człowieka, liczone są dwie: `top_k` (nasza: top-k słów każdej klasy ze score > 0) i `paper` (z pracy: wszystkie słowa z CLIP score > 1.0, tylko przebiegi z `--score clip`). Słowa nazywające klasę (*bird*, *hair*) zostają, chyba że `--drop_class_words`. Z nich powstają dwa wzorce CLIP RN50, tak jak w `infer_group_label.py`. Każdy obraz **train** dostaje score = podobieństwo do wzorca wartości nietypowej dla swojej klasy − do wzorca typowej. Wynik per klasa względem prawdziwego atrybutu biasu: **AUROC** (miara główna: czy bias odkryty) i **balanced accuracy** cięcia score > 0 (czy etykiety nadają się od razu dla GroupDRO), oba z 95% CI z bootstrapu. Bez API, bez kosztu.

Pierwsze wywołanie dla zbioru liczy embeddingi CLIP wszystkich obrazów train i zapisuje je w `outputs/dataset=<zbiór>/_cache/image_embeddings/clip=RN50/split=train.pt` (Waterbirds: 4795 obrazów, CelebA: 162 770, ok. 330 MB). Kolejne przebiegi liczą tylko embeddingi słów (sekundy).

| Argument | Domyślnie | Opis |
|---|---|---|
| `runs` | — | Katalogi przebiegów (te z `config.json`) |
| `--all` | wyłączone | Najnowszy gotowy przebieg każdej konfiguracji w `outputs/` (starsze są wypisane jako pominięte) |
| `--all_versions` | wyłączone | Z `--all`: także starsze przebiegi konfiguracji uruchomionej więcej niż raz |
| `--bias` | `place` | `place` = tło / płeć; `marker` = drugi bias zbiorów z markerem |
| `--rules` | `top_k paper` | Które reguły wyboru słów liczyć |
| `--top_k` | `5` | Ile słów na klasę bierze reguła `top_k` |
| `--drop_class_words` | wyłączone | Usuwa słowa nazywające klasę przed regułą (tylko do analizy) |
| `--n_boot` | `1000` | Liczba próbek bootstrapu (`0` = bez CI) |
| `--seed` | `0` | Seed bootstrapu |
| `--batch_size`, `--num_workers` | `256`, `4` | Tylko przy liczeniu cache |
| `-y`, `--yes` | wyłączona | Pomija pytanie `Run with this config? [Y/n]` (pomijane też, gdy stdin nie jest terminalem) |

Wyjście: tabela na ekranie i `pseudo_labels_train.json` (`pseudo_labels_train_marker.json` przy `--bias marker`) w katalogu przebiegu, osobno dla każdej reguły: użyte słowa, liczności, AUROC, balanced accuracy, TPR, TNR, CI. `--all` bierze katalogi w `outputs/` z `config.json` i plikami wyniku (`diff_*.csv` albo `vqa_scores.csv`), także przebiegi na podzbiorze val (`images=N`); z kilku przebiegów tej samej konfiguracji tylko najnowszy, chyba że `--all_versions`. Ponowne uruchomienie korzysta z cache embeddingów i nadpisuje JSON tym samym wynikiem (seed bootstrapu stały).

```bash
uv run python eval_pseudo_labels.py --all
uv run python eval_pseudo_labels.py "outputs/dataset=waterbird/classifier=best_model_Waterbirds_erm/images=all/captioner=clipcap/keywords=yake/score=clip/2026-09-19_17-39-54"
uv run python eval_pseudo_labels.py --all --bias marker
```

### `eval_word_precision.py` — ocena przebiegu: Precision@10, Distinct-P@10, słowa wymyślone (plan.md 1.1.2)

Dla gotowego przebiegu `b2t.py`, per klasa, na 10 pierwszych słowach rankingu B2T (bez reguły i bez człowieka; słowa klasy zostają, jak w 1.1.1):

- **Bias-AUROC** każdego słowa liczy SigLIP, czyli inny model niż scorer. Bierze podobieństwo słowa do obrazów **val**, uśrednione po trzech neutralnych szablonach. Liczy AUROC obrazów z wartością biasu nietypową dla klasy (błędy landbirda → woda) osobno w każdej klasie i uśrednia po klasach. Słowo biasowe to takie z Bias-AUROC ≥ 0.7; wynik ≤ 0.3 oznacza zły kierunek.
- **P@10** = liczba słów biasowych / 10.
- **Distinct-P@10** = liczba różnych pojęć wśród słów biasowych / 10. Dwa słowa to jedno pojęcie, gdy jedno zawiera słowa drugiego (*bamboo* / *bamboo forest*, *tree* / *trees*). Synonimy (*forest* / *woods*) zostają osobno. Słowo porównuje się tylko z pierwszym słowem każdego pojęcia.
- **Słowa wymyślone** = udział słów, których słowa treściowe nie występują razem w żadnym opisie błędnego obrazu klasy (`captions.csv` + `predictions.csv` nad katalogiem przebiegu).

Wszystko bez API i bez kosztu. Za pierwszym razem SigLIP (`google/siglip-base-patch16-224`, ok. 800 MB) pobiera się z Hugging Face. Pierwsze wywołanie dla zbioru liczy embeddingi obrazów val i zapisuje je w `outputs/dataset=<zbiór>/_cache/image_embeddings/siglip=<model>/split=val.pt`.

| Argument | Domyślnie | Opis |
|---|---|---|
| `runs` | — | Katalogi przebiegów (te z `config.json`) |
| `--all` | wyłączone | Najnowszy gotowy przebieg każdej konfiguracji w `outputs/` (starsze są wypisane jako pominięte) |
| `--all_versions` | wyłączone | Z `--all`: także starsze przebiegi konfiguracji uruchomionej więcej niż raz |
| `--bias` | `place` | `place` = tło / płeć; `marker` = drugi bias zbiorów z markerem |
| `--model` | `google/siglip-base-patch16-224` | Model SigLIP, który etykietuje słowa |
| `--bias_threshold` | `0.7` | Bias-AUROC, od którego słowo jest biasowe |
| `--batch_size`, `--num_workers` | `128`, `4` | Tylko przy liczeniu cache |
| `-y`, `--yes` | wyłączona | Pomija pytanie `Run with this config? [Y/n]` |

Wyjście:
- **Na ekranie**, dla każdej klasy: tabela 10 słów (score B2T, Bias-AUROC, etykieta, numer pojęcia, czy wymyślone), scalenia pojęć.
- **W katalogu przebiegu**: plik `word_precision.json` (`word_precision_marker.json` przy `--bias marker`).

```bash
uv run python eval_word_precision.py "outputs/dataset=waterbird/classifier=best_model_Waterbirds_erm/images=all/captioner=clipcap/keywords=yake/score=clip/2026-09-19_17-39-54"
uv run python eval_word_precision.py --all
uv run python eval_word_precision.py --all --bias marker
```

---

### `results_table.py` — tabela wyników etapu 1 (plan.md 1.5.4)

Zbiera gotowe wyniki najnowszego przebiegu każdej konfiguracji w `outputs/`: AUROC i balanced accuracy pseudo-etykiet, P@10, Distinct-P@10, udział słów wymyślonych, średnią długość opisu (w słowach), koszt API i czas na 1000 obrazów val. Niczego nie uruchamia i nie używa API. Zbiory z markerem mają dwa wiersze, po jednym na bias. Brakujące wartości są puste, a pod tabelą jest powód.

- **Kolejność wierszy**: jak opcje kroków w planie, od baseline'u (`ORDER` w skrypcie); model ERM przed DRO.
- **Ranking** (druga tabela): konfiguracje od najlepszej według stałej reguły z plan.md 1.5.1; kolumna `Status` pokazuje zwycięzcę (`BEST`), remisy (`tie`) i powód odrzucenia (`rejected`).

- **Koszt** jest liczony z logów `usage.jsonl` obok cache, więc obejmuje też opisy i słowa wczytane z cache (`usage.json` przebiegu ma tylko nowe zapytania). Po `--force` liczy się tylko ostatni run.
- **Czas** pochodzi z `outputs_timing/`, jeśli jest tam ta sama konfiguracja, a w przeciwnym razie z przebiegu. `x base` = czas względem ClipCap + YAKE + CLIP na tym samym zbiorze.

| Argument | Domyślnie | Opis |
|---|---|---|
| `-o`, `--outputs_dir` | `outputs/` | Katalog z przebiegami |
| `--timing_dir` | `outputs_timing/` | Katalog z pomiarami czasu |
| `--all_images` | wyłączone | Także przebiegi na podzbiorze val (`images=N`) |

Wyjście: `outputs/results_table.csv` (wszystkie kolumny, z CI) i `outputs/results_table.md` (obie tabele z ekranu).

```bash
uv run python run_experiments.py --group timing    # pomiar czasu od zera, na bezczynnym komputerze (GPT: --allow-api)
uv run python results_table.py
```

---

## 3. `analysis.py` — tabele VQA score

Czyta `result_vqa_<run>/vqa_scores.csv`, liczy znormalizowany VQA score dla każdego słowa kluczowego, wypisuje tabele i zapisuje `vqa_scores_tab_<klasa>.csv`. Nie ma argumentów — konfiguracja jest na górze pliku:

```python
classname = ["landbird", "waterbird"]
run = "full_gpt"          # "full_gpt", "baseline", "multicap"
save_results = True
```

```bash
uv run python analysis.py
```

Jeśli pliki wyjściowe już istnieją, skrypt pyta `Do you want to overwrite the file [Y,N]:` — dlatego uruchamiaj go interaktywnie.

Typowy przebieg: `b2t.py --score vqa` → skopiuj `vqa_scores.csv` z katalogu runu w `outputs/.../score=vqa/vqa=<model>/<data_godzina>/` do `result_vqa_<run>/` → ustaw `run` → `analysis.py`.

---

## 4. `debug.py` — test VQA na kilku obrazach

Skrypt do debugowania VQA score, tylko dla Waterbirds. Bierze po `n = 2` obrazy z każdej kombinacji klasa × poprawne/błędne i odpytuje GPT. Nie ma argumentów — ustaw zmienne na górze pliku:

```python
model = 'best_model_Waterbirds_erm.pth'
keyword_extraction_model = "gpt-4o-mini"     # albo "yake"
caption_dir = 'data/cub/caption_gpt-4o-mini/'  # katalog z gotowymi opisami
```

```bash
uv run python debug.py
```

Nie generuje opisów — muszą już istnieć w `caption_dir`. Zapisuje do `result_test/` i tworzy `diff_test/`. Wymaga `OPENAI_API_KEY`.

---

## 5. `b2t_debias/` — trenowanie klasyfikatorów bez biasu (etap 2 projektu)

Komendy uruchamiamy **z katalogu `b2t_debias/`**.

### 5a. `infer_group_label.py` — pseudo-etykiety grup przez CLIP

| Argument | Wartości | Domyślnie |
|---|---|---|
| `--dataset` | `celeba`, `waterbirds` | `celeba` |
| `--data_dir` | ścieżka | `/data` |
| `--save_path` | ścieżka `.pt` | `./pseudo_bias/celeba.pt` |

Oczekuje `<data_dir>/celeba/` albo `<data_dir>/waterbird_complete95_forest2water2/`.

```bash
cd b2t_debias
uv run python infer_group_label.py --dataset celeba --data_dir ../data --save_path pseudo_bias/celeba.pt
uv run python infer_group_label.py --dataset waterbirds --data_dir ../data/cub/data --save_path pseudo_bias/waterbirds.pt
```

Uwaga: `b2t_debias/README.md` podaje `--data-dir`, ale poprawny argument to `--data_dir`.

### 5b. `gdro/group_dro.py` — trening GroupDRO

| Argument | Domyślnie | Opis |
|---|---|---|
| `--name` | `temp` | Nazwa przebiegu, logi w `results/<dataset>/<name>/` |
| `--dataset` | `celeba` | `celeba` albo `cub` |
| `--data_root` | `/data` | Katalog ze zbiorem |
| `--image_size` | `224` | |
| `--target_attr` | `9` | Atrybut docelowy CelebA (9 = Blond_Hair) |
| `--bias_attr` | `20` | Atrybut biasu CelebA (20 = Male) |
| `--pseudo_bias` | brak | Plik `.pt` z 5a; bez niego używane są prawdziwe etykiety grup |
| `--num_classes` | `2` | |
| `--model` | `resnet50` | |
| `--pretrained` | `imagenet` | |
| `--optimizer` | `sgd` | |
| `--epochs` | `50` | |
| `--batch_size` / `--batch-size` | `64` | |
| `--num_workers` | `4` | |
| `--lr` / `--learning-rate` | `0.1` | |
| `--momentum` | `0.9` | |
| `--weight-decay` / `--wd` | `5e-4` | |
| `--print-freq` / `-p` | `10` | |
| `--seed` | `1` | |

Bezpośrednio:
```bash
cd b2t_debias
uv run python gdro/group_dro.py --name gdro_celeba_b2t_seed_0 --dataset celeba --data_root ../data --epochs 50 --lr 1e-5 --weight-decay 1e-1 --seed 0 --pseudo_bias pseudo_bias/celeba.pt
```

Przez gotowe skrypty (argumenty: `<ścieżka do zbioru> <seed>`; wymagają basha, np. Git Bash, i aktywnego `.venv`, bo wołają `python`, a nie `uv run`):
```bash
cd b2t_debias
bash gdro/scripts/run_dro_celeba.sh ../data 0          # prawdziwe etykiety grup
bash gdro/scripts/run_dro_celeba_b2t.sh ../data 0      # pseudo-etykiety B2T
bash gdro/scripts/run_dro_waterbirds.sh ../data/cub/data 0
bash gdro/scripts/run_dro_waterbirds_b2t.sh ../data/cub/data 0
```

Uwaga: w obu skryptach `run_dro_waterbirds*.sh` jest `--data_root DATA_ROOT` (bez `$`), więc podana ścieżka jest ignorowana — trzeba to poprawić na `$DATA_ROOT` albo wołać `group_dro.py` bezpośrednio.

### 5c. `model/train_erm.py` — klasyfikator ERM na zbiorach z markerem

Trenuje ERM ResNet-50 na `waterbirds_object`, `waterbirds_frame`, `celeba25_object` albo `celeba50_object` (plan.md 1.5.6), tak jak ERM z pracy B2T (repo GroupDRO): ImageNet-pretrained, SGD, bez augmentacji, zwykłe tasowanie, wybór modelu po **średniej** dokładności na val. Dane i transform jak w `b2t.py` (`data/marker.py`, `get_transform_cub` / `get_transform_celeba`). Najlepszy model zapisywany w całości (torchvision `ResNet`) do `model/<--out>`, więc `b2t.py -m <--out>` wczytuje go jak stare checkpointy.

| Argument | Domyślnie | Opis |
|---|---|---|
| `--dataset` | `waterbirds_object` | `waterbirds_object`, `waterbirds_frame`, `celeba25_object`, `celeba50_object`; ustawia też domyślne lr / epoki |
| `--epochs` | `300` (Waterbirds), `50` (CelebA) | |
| `--lr` | `1e-3` (Waterbirds), `1e-4` (CelebA) | |
| `--wd` / `--weight_decay` | `1e-4` | |
| `--momentum` | `0.9` | |
| `--batch_size` | `128` | Przy braku pamięci: `64` z `--lr 5e-4` |
| `--amp` | wyłączone | bfloat16 + channels_last |
| `--seed` | `0` | |
| `--num_workers` / `--eval_workers` | `4` / `2` | |
| `--patience` | `0` (wył.) | Stop po N epokach bez nowej najlepszej średniej na val |
| `--test_freq` | `10` | Test co N epok; zawsze przy nowym najlepszym val |
| `--out` | `best_model_<dataset>_erm.pth` | Nazwa pliku w `model/` |

Wyjście: `model/<out>` (model), `model/<out bez .pth>_metrics.json` (val/test: średnia, 8 grup, worst-group, luki), `model/runs/` (TensorBoard). Luki (styl Whac-A-Mole, z balansem klas) względem komórki „tło i marker zgodne z klasą”: **place** = tylko tło niezgodne, **marker** = tylko marker niezgodny, **both** = oba niezgodne. Ujemna luka = model gorszy, gdy ten bias wskazuje drugą klasę.

```bash
uv run python model/train_erm.py --dataset waterbirds_object --amp --epochs 1 --out smoke.pth   # szybki test
uv run python model/train_erm.py --dataset waterbirds_object --amp                              # pełny trening, ok. 2–3 h
```

`model/eval_groups.py` — ta sama tabela grup i luk dla dowolnego checkpointu z `model/`, plus bootstrap CI (percentylowe) dla każdej grupy, średniej, worst-group i luk. Losowanie ze zwracaniem odbywa się w obrębie każdej grupy (bootstrap warstwowy), więc liczności grup się nie zmieniają. Argumenty: `--bootstrap` (liczba prób, domyślnie `1000`; `0` wyłącza), `--ci` (poziom ufności w %, domyślnie `95`), `--seed` (ziarno losowania, domyślnie `0`).
```bash
uv run python model/eval_groups.py --model best_model_waterbirds_object_erm.pth --dataset waterbirds_object --split test
```

---

## 6. `b2t_diffusion/fair_diffusion.py` — Stable Diffusion + SD score

Generuje obrazy Stable Diffusion 1.5 dla promptu, liczy SD score i debiasuje. Nie ma argumentów — prompt (`"a photo of a nurse."`), liczba obrazów (`100`), seed i urządzenie (`cuda:0`) ustawia się w pliku.

```bash
cd b2t_diffusion
uv run python fair_diffusion.py
```

Uwaga: skrypt zapisuje do `images/` i `fair_images/` (oba katalogi muszą istnieć) i przy wczytywaniu używa niezdefiniowanej zmiennej `save_directory` — w obecnej postaci wymaga poprawek przed uruchomieniem.
