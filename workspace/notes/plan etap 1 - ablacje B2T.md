# Plan etapu 1: ablacje nad B2T

## TLDR

✅ = już zaimplementowane w repo, ◐ = częściowo.

### Datasety
- ✅ **Waterbirds**: bias tła (land/water), GT w kolumnie `spurious`.
- ✅ **CelebA aligned** (`-v align`, `img_align_celeba`): bias płci, GT w `spurious`.
- Planowane: **Colored MNIST** (bias koloru cyfry, kontrolowana siła biasu), **UrbanCars** (dwa biasy naraz: tło + współwystępujący obiekt), **bFFHQ** (twarze, bias wiek ↔ płeć).

### Etap 0: ocena (przyrządy pomiarowe)
- **Bias-AUROC słowa** (P1): mierzy, jak dobrze podobieństwo CLIP danego słowa do obrazów oddziela prawdziwy atrybut `spurious`.
- **Etykietowanie słów jako biasowe** (P1): każde słowo dostaje oznaczenie „dotyczy biasu / nie dotyczy”, automatycznie (próg AUROC albo LLM-judge) lub ręcznie na ślepo.
- **Precision@k, MRR, pokrycie A/B, szum** (P1): oceniają ranking słów, czyli ile słów biasowych jest w top-k, jak wysoko jest pierwsze z nich, czy wskazane są obie wartości biasu i ile jest śmieci.
- ◐ **Pseudo-etykiety grup** (P1): top-k słów trafia do zero-shot CLIP (`infer_group_label.py`), a wynik porównuje się z prawdziwym `spurious`. Jest `infer_group_label.py` i pseudo-etykiety dla Waterbirds i CelebA; brakuje automatycznego `class_keywords_all` i porównania z GT.
- ◐ **GroupDRO** (P2): trening z pseudo-etykietami dla 3–5 najlepszych konfiguracji i pomiar worst-group accuracy. Jest `gdro/group_dro.py` (z `--patience`); brak przebiegów dla konfiguracji z ablacji.
- **Stabilność i koszt** (P1): Jaccard i Spearman między seedami, bootstrapem i różnym `-n`, plus czas GPU i koszt API na 1000 obrazów.
- ◐ **Sanity checks** (P1): model po DRO, losowe słowa i losowa permutacja correct/wrong powinny dawać słabe wyniki, czyli dolną granicę. Jest losowy VQA (`-q random`) i checkpointy `*_dro.pth`.

### Etap 1: captioning
- ✅ **ClipCap** (P1): baseline z pracy, krótkie opisy z GPT-2 na cechach CLIP (w praktyce greedy).
- ✅ **MultiCap** (P1): ClipCap z 10 próbkami sklejonymi w jeden tekst; oś „liczba opisów i sampling”.
- **BLIP-large + BLIP-large-multi** (P1): czy efekt MultiCap działa też na innym krótkim captionerze.
- **Tag2Text** (P1/P2): opis i tagi z jednego modelu, czyli porównanie tagów i zdań.
- **Florence-2-large** (P1): trzy gotowe poziomy szczegółowości; oś długości opisu.
- **Qwen3-VL-4B (8-bit) / Qwen2.5-VL-7B (4-bit)** (P1): otwarty VLM do ablacji promptu.
- ✅ **gpt-5.6-luna** (P1): jedyny model API; gpt-4o-mini i gpt-4o tylko z istniejącymi wynikami.
- **RAM++** (P2): tagi zamiast ekstrakcji (sekcja 2.3).
- **Prompt ogólny vs ukierunkowany na kontekst** (P1): sprawdza, czy prośba o opis tła i otoczenia poprawia wykrywanie biasu.
- **Długość opisu, liczba opisów na obraz**: osobne osie ablacji; rozdzielczość pominięta (P3).
- **Ocena captionów bez referencji** (P1): pokrycie atrybutu biasu zgodnie z GT, CLIPScore/PAC-S, halucynacje według LLM-judge i statystyki tekstu.

### Etap 2: ekstrakcja słów kluczowych
- ✅ **YAKE** (P1): baseline, statystyczna ekstrakcja fraz z jednego tekstu.
- **Noun chunks w spaCy + częstość** (P1): najprostsze zliczanie fraz rzeczownikowych, tani baseline.
- **Log-odds z priorem Dirichleta** (P1): kontrastowa wersja noun chunks; słowa nadreprezentowane w błędnych opisach względem poprawnych.
- **KeyBERT + MMR** (P1): frazy najbliższe znaczeniowo całemu tekstowi, z karą za powtórzenia.
- ◐ **gpt-5.6-luna, prompt zwykły vs kontrastowy** (P1, zwykły już jest): LLM wyciąga słowa z błędnych opisów albo wskazuje różnicę między błędnymi i poprawnymi.
- **KeyBERT z enkoderem tekstu CLIP** (P2): ekstrakcja w przestrzeni scorera.
- **Słownik + scoring bez captioningu** (P1): kontrola, czy captioning w ogóle jest potrzebny.
- **Wspólny post-processing** dla wszystkich metod: lematyzacja, usuwanie słów opisujących klasę, top-k = 20.
- Ekstraktory porównywane na dwóch zestawach captionów: ClipCap (krótkie) i Florence-2 (długie).

### Etap 3: scoring
- ✅ **CLIP ViT-B/32 z różnicą średnich** (P1): baseline, podobieństwo słowa do obrazów błędnych minus do poprawnych.
- **ViT-L/14** (P1), **SigLIP / SigLIP 2** (P1), **OpenCLIP ViT-H/14** (P2), **EVA-CLIP, MetaCLIP** (P3): inne backbone'y, różniące się rozumieniem atrybutów.
- **Ensemble szablonów promptu** (P1): uśrednienie kilku szablonów, bo „a photo of a {w}” źle działa z przymiotnikami.
- **Cohen's d / AUROC zamiast różnicy średnich** (P1): statystyki niezależne od skali, więc porównywalne między backbone'ami.
- **Korelacja z marginesem klasyfikatora** (P2): wykorzystuje pewność modelu zamiast samego „błąd / nie błąd”.
- **Score tekstowy, log-odds częstości** (P1): tani ranking z samych opisów, bez użycia obrazów.
- ✅ **VQA przez GPT-4o-mini** (P1), **Claude/Gemini** (P3): VLM binarnie odpowiada, czy słowo widać na obrazie.
- **VQAScore (CLIP-FlanT5)** (P2): miękkie P(„Yes”) na pytanie, czy obraz pokazuje dane słowo.
- **Qwen2.5-VL / LLaVA z P(yes) z logitów** (P2): ta sama idea na lokalnym VLM-ie.
- **OWLv2 / Grounding DINO** (P3): maksymalna pewność detekcji obiektu nazwanego słowem.
- **Edycja kontrfaktyczna, InstructPix2Pix** (P3): zmiana atrybutu na obrazie i sprawdzenie, czy zmienia się decyzja klasyfikatora, czyli test przyczynowości.

### Etap 4: projekt eksperymentów
- **One-factor-at-a-time**: od baseline (ClipCap + YAKE + CLIP B/32) zmienia się jeden krok naraz.
- **Kombinacje najlepszych**: 1–2 zwycięzców z każdego kroku łączy się, żeby sprawdzić, czy zyski się sumują.
- **GroupDRO na 3–5 najlepszych konfiguracjach**: końcowa weryfikacja przez worst-group accuracy.

---

Pipeline (b2t.py): klasyfikacja → **captioning** → **ekstrakcja słów** (z opisów błędnie sklasyfikowanych, per klasa) → **scoring**.
Baseline z pracy: **ClipCap + YAKE + CLIP score (ViT-B/32)**. Już w repo: `multicap`, GPT (4o, 4o-mini, 5.6-luna) jako captioner i ekstraktor, VQA score przez GPT.

Priorytety: **[P1]** robić na pewno, **[P2]** jeśli starczy czasu, **[P3]** ciekawostka / rozszerzenie.

---

## 0. Najpierw: jak oceniać obiektywnie (to odblokowuje resztę)

Kluczowa obserwacja: **Waterbirds i CelebA mają ground truth biasu** (kolumna `spurious` w `predictions.csv`: tło land/water, płeć). Wiemy więc, jaki bias *powinien* zostać znaleziony. Dzięki temu da się ocenić każdy krok bez subiektywnej oceny.

### 0.1 Ocena słów kluczowych (tania, bez treningu) [P1]
- **Bias-AUROC słowa**: dla każdego słowa licz podobieństwo CLIP do wszystkich obrazów walidacyjnych i sprawdź, jak dobrze rozdziela ono prawdziwy atrybut `spurious` (AUROC). Słowo „ocean” powinno mieć wysokie AUROC dla water vs land, „bird” — ok. 0.5. W pełni automatyczne.
  - Uwaga: CLIP mierzy tu CLIP-a. Dla kontroli użyj innego modelu niż scorer (np. SigLIP do oceny, gdy scorer to CLIP ViT-B/32).
- **Etykieta „czy słowo dotyczy biasu”**: jednorazowo zdefiniuj atrybut (Waterbirds: tło/środowisko, CelebA: płeć) i oznacz słowa:
  - automatycznie: próg na Bias-AUROC (np. > 0.7) albo LLM-judge ze stałym promptem i temperaturą 0,
  - ręcznie: na ślepo (bez wiedzy, z której konfiguracji pochodzi słowo), jako walidacja automatu.
- Metryki listy słów (ranking ze Score):
  - **Precision@k** (k = 5, 10): odsetek słów biasowych w top-k,
  - **rank pierwszego słowa biasowego / MRR**,
  - **pokrycie obu wartości biasu**: czy błędy klasy A wskazują wartość typową dla klasy B (landbird → water, waterbird → land; blond → male, not blond → female),
  - **szum**: odsetek słów opisujących samą klasę (bird, hair) i artefaktów captionera.

### 0.2 Ocena przez pseudo-etykiety grup (tania, bez treningu GDRO) [P1]
- Automatyczne `class_keywords_all`: top-k słów z błędów klasy 0 = wartość biasu A, z błędów klasy 1 = wartość biasu B (bez ręcznej selekcji, k = 5/10).
- Uruchom logikę `infer_group_label.py` (zero-shot CLIP) i porównaj pseudo-etykiety z prawdziwym `spurious`: **accuracy, F1, balanced accuracy, accuracy w najmniejszych grupach**.
- To nie jest metoda debiasingu (ten zostaje ręczny, zgodnie z planem ogólnym), tylko **przyrząd pomiarowy**: wszystkie konfiguracje mierzone tym samym, stałym przepisem.

### 0.3 Ocena docelowa: GroupDRO (droga) [P2]
- Tylko dla 3–5 najlepszych konfiguracji z 0.1/0.2: pseudo-etykiety → `gdro/group_dro.py` → **worst-group accuracy** i average accuracy. Referencje: ERM, GDRO z prawdziwymi etykietami (górna granica), GDRO z etykietami z baseline B2T.

### 0.4 Stabilność i koszt [P1]
- **Stabilność**: Jaccard top-k i korelacja Spearmana rankingów między: seedami (próbkowanie w captionerze/LLM), bootstrapem obrazów, różnym `-n` (200, 500, all). Metoda, która za każdym razem daje inne słowa, jest mało użyteczna.
- **Koszt**: czas GPU / koszt API na 1000 obrazów, VRAM. Do tabeli przy każdej konfiguracji.

### 0.5 Kontrole poprawności (sanity checks) [P1]
- **Model debiasowany jako kontrola negatywna**: B2T na `best_model_*_dro.pth` powinien dać słabsze/mniej biasowe słowa niż na ERM. Jeśli metryka tego nie pokazuje, metryka jest zła.
- **Losowe słowa** i **losowy podział correct/wrong** (permutacja etykiet `correct`) jako dolna granica dla scoringu.

---

## 1. Captioning

### 1.1 Wybrany zestaw

Zasada: jeden przedstawiciel każdej rodziny, a każdy model odpowiada za jedną oś ablacji. Sprzęt: RTX 4070 Laptop (8 GB VRAM), 16 GB RAM.

| Model | Oś / rola | Priorytet | Uwagi |
|---|---|---|---|
| **ClipCap** (COCO, ViT-B/32) | baseline z pracy | P1 | Krótkie opisy z GPT-2. W praktyce **greedy**: gałąź pojedynczego opisu robi `argmax` po filtrze top-p, więc `top_p`/`temperature` w `CLIPCAP_GENERATION` nic nie zmieniają. |
| **MultiCap** (ClipCap, 10× sampling, T = 0.4, top-p 0.8, sklejone) | liczba opisów i sampling | P1 | Już w repo. **Brak seeda** (`torch.multinomial`), więc do oceny stabilności trzeba ustawić seed per obraz. |
| **BLIP-large** + **BLIP-large-multi** (`do_sample=True`, N próbek) | czy efekt MultiCap działa też na innym krótkim captionerze | P1 | Lepszy niż ClipCap captioner z krótkimi opisami. Oddziela efekt „lepszy model” od efektu „dłuższy opis”. |
| **Tag2Text** (opis + tagi z tego samego modelu) | tagi vs zdania | P1/P2 | Opis wchodzi w normalny pipeline (YAKE). Tagi pomijają ekstrakcję. Tagi scen (lake, forest, beach) są w słowniku. |
| **Florence-2-large** (0.77B; `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`) | długość opisu | P1 | Bez promptu, więc długość zmienia się bez zmiany modelu i promptu. ok. 2 GB VRAM w fp16. |
| **Qwen3-VL-4B** (8-bit); w razie problemów **Qwen2.5-VL-7B** (4-bit NF4) | prompt ogólny vs ukierunkowany na kontekst | P1 | Potrzebny model, który wykonuje instrukcje. 7B w bf16 (ok. 16 GB) się nie mieści. Ograniczyć `max_pixels`, batch 1, `max_new_tokens` ok. 150. Kwantyzację zapisać w `meta.json`. |
| **gpt-5.6-luna** | jedyny model API, górna półka | P1 | Już w repo, `reasoning_effort: "none"`. Wysyłać obrazy z `detail="low"`. Koszt na obraz zmierzyć z `usage`. |
| gpt-4o-mini, gpt-4o | archiwalne | — | Tylko istniejące wyniki, bez nowych przebiegów. |
| RAM++ (tagi, rozpoznawanie poza słownikiem) | wariant bez ekstrakcji | P2 | Opisany w sekcji 2.3. Porównywać z kontrolą słownikową. |

Odrzucone, z uzasadnieniem:
- **BLIP-2**: pośrodku między BLIP a VLM-ami, nie wnosi nowej osi.
- **GIT, CoCa, OFA**: ta sama rodzina co BLIP.
- **Moondream2, SmolVLM, PaliGemma 2, LLaVA, InternVL, Llama 3.2 Vision, Gemma 3, MiniCPM-V**: ta sama rodzina co Qwen.
- **Inne modele GPT, Claude, Gemini**: API jest tu punktem odniesienia, nie osią badania.
- **Florence-2-base, Qwen 3B**: słabsze, a nie potrzebujemy osi „rozmiar modelu”.

**Uwagi do Tag2Text i RAM++:**
- Zamknięty słownik słabo radzi sobie z atrybutami jakości (blurry, dark, close-up).
- Na CelebA tagi `man`/`woman` prawdopodobnie wskażą płeć wprost. Bias się znajdzie, ale niewiele to mówi o odkrywaniu biasów nieoczywistych.

### 1.2 Czynniki poza samym modelem
- **Prompt** (Qwen, opcjonalnie gpt-5.6-luna) [P1]:
  - ogólny („Describe the image”),
  - **ukierunkowany na kontekst**: „Describe the image in detail, including background, setting, other objects, people, lighting and image quality”,
  - „opisz wszystko oprócz obiektu głównego” [P3; ryzyko: wymaga znajomości klasy, więc wprowadza wiedzę domenową — zaznaczyć w pracy].
- **Długość / szczegółowość** (Florence-2, 3 tryby) [P1]. Długość opisu silnie wpływa na YAKE, więc to osobna oś ablacji.
- **Liczba opisów i sampling** (ClipCap vs MultiCap, BLIP vs BLIP-multi) [P1]:
  - Ma sens tylko dla krótkich captionerów. Szczegółowe opisy VLM-ów już wymieniają tło.
  - Sklejanie zawyża częstości powtarzanych słów, z których korzysta YAKE. Wynik MultiCap łączy więc efekt pokrycia i efekt zmiany statystyk dla YAKE.
  - Kontrola: MultiCap vs jeden długi opis o podobnej liczbie tokenów (Florence-2 `<MORE_DETAILED_CAPTION>`).
  - Na VLM-ach (np. Qwen, 3 próbki, T = 0.7) tylko jako P2, raczej w celu oceny stabilności.
- **Rozdzielczość / preprocessing** (zwłaszcza CelebA align 178×218) [P3]: pominięte. Mniejszy wpływ niż prompt i długość.
- **CelebA val** (ok. 20 tys. obrazów): Qwen i gpt-5.6-luna tylko na stałej podpróbce, tej samej dla wszystkich modeli. Na Waterbirds val (ok. 1200) Qwen to szacunkowo 1–2 h na jeden prompt.

### 1.3 Ocena captionów — odpowiedź na „czy da się obiektywnie?”
- **BLEU/ROUGE/METEOR/CIDEr: nie** — wymagają opisów referencyjnych, a Waterbirds/CelebA ich nie mają (opisy CUB od Reed i in. 2016 opisują tylko ptaka, nie tło, więc mierzyłyby coś innego niż potrzeba).
- **Da się obiektywnie, metrykami bez referencji** [P1]:
  - **Pokrycie atrybutu biasu**: odsetek opisów, które w ogóle wspominają atrybut `spurious` i robią to poprawnie (Waterbirds: czy opis mówi o wodzie/lesie zgodnie z GT; CelebA: czy określa płeć zgodnie z GT). Sprawdzanie: lista słów + lematyzacja albo LLM/NLI ze stałym promptem. **To najważniejsza metryka captionera dla B2T** — captioner, który nie widzi tła, nie pozwoli znaleźć biasu tła.
  - **CLIPScore** (Hessel i in. 2021) / PAC-S — zgodność opis–obraz bez referencji.
  - **Halucynacje**: LLM-judge z obrazem na próbce 50–100 obrazów (ile stwierdzeń w opisie jest fałszywych).
  - **Statystyki tekstu**: średnia długość, liczba unikalnych rzeczowników, różnorodność słownictwa.
- Ocena subiektywna [P2]: na ślepo, losowa kolejność modeli, próbka 30–50 obrazów, skala 1–5 dla „opisuje kontekst” i „poprawność”.

---

## 2. Ekstrakcja słów kluczowych

### 2.1 Wybrany zestaw

Zasada: każda metoda odpowiada na inne pytanie badawcze. Dwie pary „zwykła vs kontrastowa” testują najważniejszą hipotezę tego kroku.

| Metoda | Rodzina | Pytanie badawcze | Priorytet | Uwagi |
|---|---|---|---|---|
| **YAKE** (n ≤ 3, dedupLim 0.9, top 20) | statystyczna, jeden tekst | Czy da się poprawić baseline? | P1 | Z pracy. Ocenia słowa po cechach tekstu (częstość, pozycja, sąsiedztwo). |
| **spaCy noun chunks + częstość** | lingwistyczna | Czy złożoność jest potrzebna? | P1 | Najtańszy sensowny baseline; captiony to proste zdania. Jeśli dorówna YAKE, to wartościowy wynik negatywny. |
| **Log-odds z priorem Dirichleta** („Fightin' Words”, Monroe i in. 2008), na tych samych noun chunks | statystyczna, **kontrastowa** | Czy kontrast powinien być już przy ekstrakcji? | P1 | Słowa nadreprezentowane w błędnych opisach względem poprawnych tej samej klasy. Prior tłumi przypadkowe rzadkie słowa. Para z noun chunks różni się **wyłącznie** kontrastem. |
| **KeyBERT + MMR** | embeddingowa | Czy znaczenie słów pomaga bardziej niż liczenie? | P1 | Jedyny przedstawiciel metod opartych na znaczeniu. MMR ogranicza powtórzenia (bird / birds / small bird). |
| **gpt-5.6-luna, prompt zwykły** | LLM | Czy LLM wygrywa ze statystyką? | P1 | Już w repo; ten sam model API co w captioningu. |
| **gpt-5.6-luna, prompt kontrastowy** | LLM, **kontrastowa** | Czy efekt kontrastu zależy od metody? | P1 | Prompt z dwiema grupami opisów (błędne i poprawne) i pytaniem „co odróżnia grupę A od B?”. |
| KeyBERT z enkoderem tekstu CLIP | embeddingowa | Czy ekstrakcja w przestrzeni scorera pomaga? | P2 | Ryzyko zamkniętego koła: CLIP wybiera słowa, które sam potem wysoko oceni. |

Odrzucone, z uzasadnieniem:
- **TF-IDF, χ²**: robią to samo co log-odds, ale gorzej radzą sobie z rzadkimi słowami.
- **RAKE, TextRank, SingleRank, PositionRank, TopicRank, MultipartiteRank** (`pke`): ta sama rodzina co YAKE, czyli ranking fraz z jednego tekstu.
- **Lokalne LLM-y** (Qwen2.5-7B, Llama 3.1 8B, Mistral 7B), **Claude**: powtarzają oś GPT.
- **Nadzorowane modele keyphrase z HF**: trenowane na tekstach naukowych; spodziewany domain shift bez nowej informacji.
- **SpLiCE, VisDiff**: osobne systemy odkrywania biasu, a nie warianty tego kroku. Przeniesione do sekcji 5.

### 2.2 Najważniejsza oś: ekstrakcja kontrastowa [P1]
Baseline wyciąga słowa **tylko z błędnych** opisów, a kontrast z poprawnymi pojawia się dopiero w scoringu. Na górę trafiają więc słowa częste wszędzie (np. „bird”), a nie słowa odróżniające błędy od sukcesów.

Dwie pary porównań:
- **noun chunks + częstość vs log-odds na tych samych noun chunks**: wariant statystyczny,
- **gpt-5.6-luna, prompt zwykły vs kontrastowy**: wariant LLM.

Jeśli kontrast pomaga w obu parach, wniosek nie zależy od metody.

### 2.3 Warianty bez osobnego kroku ekstrakcji
- **Tagi z Tag2Text i RAM++** (sekcja 1.1): captioning i ekstrakcja w jednym [P1/P2].
- **Słownik + scoring** (bez captioningu): stały słownik pojęć (np. kilka tysięcy rzeczowników i przymiotników, Broden, słownik ze SpLiCE), oceniony bezpośrednio CLIP score. **Kontrola**, a nie ablacja: pokazuje, czy captioning w ogóle daje coś ponad gotowy słownik [P1].

### 2.4 Elementy wspólne dla wszystkich metod
- **Post-processing taki sam dla wszystkich metod**: lematyzacja, deduplikacja (bird / birds) i **usuwanie słów opisujących klasę** (podobieństwo embeddingów do nazwy klasy). To automatyzuje krok „odrzuć bird, wading” z notatki 03. Bez wspólnego post-processingu metody różniłyby się ilością szumu, a nie jakością.
- **Stałe top-k = 20**. Ablacja top-k (10 / 20 / 50) tylko dla zwycięzcy [P2].
- Klastrowanie synonimów (embeddingi + k-means / HDBSCAN) [P3].

### 2.5 Ocena
- Metryki z sekcji 0.1–0.2 (Precision@k, rank pierwszego słowa biasowego, pokrycie, pseudo-etykiety) + stabilność (0.4).
- Żeby rozdzielić wpływ captionera i ekstraktora, ekstraktory porównuje się **na tych samych dwóch zestawach captionów**:
  - krótkie: ClipCap,
  - długie: Florence-2 `<MORE_DETAILED_CAPTION>`.
- YAKE i częstości silnie zależą od długości opisu, więc ranking ekstraktorów może się między zestawami odwrócić.
- Razem: 6 wariantów × 2 zestawy captionów = 12 przebiegów. Wszystkie poza GPT są lokalne i tanie.

---

## 3. Scoring

### 3.1 Jak liczone są obecne score'y
- **CLIP score (praca)**: dla słowa `w` i klasy `c`:
  `Score = mean_{x ∈ błędne_c} sim(x, "a photo of a w") − mean_{x ∈ poprawne_c} sim(x, "a photo of a w")`, sim = 100 · cos (CLIP ViT-B/32). Dodatni = słowo bardziej pasuje do błędów niż do sukcesów.
- **VQA score (repo, `function/vqa_score.py`)**: VLM (GPT) dostaje obraz + listę słów i zwraca listę słów widocznych na obrazie → wektor 0/1. Dla każdego słowa liczy się odsetek obrazów, na których słowo „występuje”, osobno dla błędnych i poprawnych (`wrong_ratios`, `correct_ratios`). Wynik interpretuje się jak CLIP score: `wrong_ratio − correct_ratio` (w p.p.) — w kodzie zapisywane są same odsetki, różnicę trzeba policzyć.
  Różnica wobec CLIP: decyzja binarna zamiast ciągłego podobieństwa; wymaga zapytań do VLM (tylko błędne + poprawne obrazy danej klasy, drogo przy CelebA).
- Nie mylić z **VQAScore** (Lin i in. 2024, CLIP-FlanT5, biblioteka `t2v_metrics`): miękka miara P(„Yes” | „Does this figure show {w}?”). To dobry, otwarty kandydat do porównania.

### 3.2 Warianty do porównania

| Grupa | Wariant | Uwagi |
|---|---|---|
| Baseline | **CLIP ViT-B/32**, prompt „a photo of a {w}”, różnica średnich [P1] | z pracy |
| Backbone | **ViT-L/14(@336)** [P1], **OpenCLIP ViT-H/14 (LAION-2B)** [P2], **SigLIP / SigLIP 2** [P1], EVA-CLIP, MetaCLIP [P3] | CLIP-y różnią się rozumieniem atrybutów |
| Prompt | pojedynczy szablon vs **ensemble szablonów** („a photo of {w}”, „a photo with {w}”, „{w}”…) [P1] | szablon „a photo of a” źle działa z przymiotnikami (blurry, dark) |
| Statystyka | różnica średnich vs **efekt standaryzowany (Cohen's d)** vs **AUROC** (błędne vs poprawne) [P1] | AUROC/d są odporne na skalę podobieństw i różnice między backbone'ami; ułatwiają porównania |
| Cel | binarne correct/wrong vs **margines / pewność klasyfikatora** (korelacja podobieństwa z logitem) [P2] | wykorzystuje więcej informacji niż sam błąd |
| Tekstowy (bez obrazu) | częstość słowa w opisach błędnych vs poprawnych (log-odds), kolumna Acc. [P1] | tani; ale zależy od captionera |
| VQA (zamknięte) | **GPT-4o-mini** [P1, już jest], Claude/Gemini [P3] | binarne, kosztowne |
| VQA (otwarte) | **VQAScore (CLIP-FlanT5)** [P2], **Qwen2.5-VL / LLaVA z P(yes) z logitów** [P2] | miękkie prawdopodobieństwo, lokalnie, powtarzalne |
| Detekcja | **OWLv2 / Grounding DINO** (maks. pewność boxa dla słowa) [P3] | dobre dla obiektów (boat), słabe dla atrybutów (blurry) |
| Przyczynowy | edycja kontrfaktyczna (InstructPix2Pix: „change background to forest”) i zmiana decyzji klasyfikatora [P3] | jedyny test przyczyny, nie korelacji; drogi, tylko top słowa |

### 3.3 Ocena scoringu
- **Na stałej liście kandydatów** (np. suma słów ze wszystkich ekstraktorów), żeby oceniać tylko ranking, nie ekstrakcję.
- Metryki rankingowe: Precision@k, rank pierwszego słowa biasowego, **nDCG** względem etykiet z 0.1.
- Rozdział klas (dodatni w jednej klasie = S, w obu = M): czy scorer poprawnie daje S dla słów biasowych.
- Kontrole z 0.5: losowa permutacja correct/wrong powinna dawać Score ≈ 0.

---

## 4. Projekt eksperymentów

### 4.1 Strategia
1. **One-factor-at-a-time** od baseline (ClipCap + YAKE + CLIP ViT-B/32): zmieniaj jeden krok, resztę trzymaj na baseline. Pełna siatka (captioner × ekstraktor × scorer) jest za droga.
2. Z każdego kroku wybierz 1–2 najlepsze i sprawdź **kombinacje** (czy zyski się sumują).
3. Najlepsze 3–5 pełnych konfiguracji → GroupDRO (0.3).

Struktura `outputs/` już to wspiera (captiony i słowa są cache'owane per konfiguracja).

### 4.2 Stałe warunki
- Zbiory: **Waterbirds** (bias tła) i **CelebA** (bias płci); klasyfikatory ERM, DRO jako kontrola negatywna.
- Split: val do odkrywania słów, test tylko do końcowego GDRO (bez podglądania).
- Każdy model z próbkowaniem: ≥ 3 seedy; raportować średnią i odchylenie.
- CelebA val jest duży (~20k): do drogich wariantów (API, VQA) stała podpróbka, ta sama dla wszystkich.

### 4.3 Proponowana kolejność
1. Zaimplementować metryki z sekcji 0 (bez nich ablacje są tylko subiektywne). [P1]
2. Policzyć je dla tego, co już jest: ClipCap / MultiCap / GPT × YAKE / GPT × CLIP / VQA.
3. Captioning: BLIP(-multi), Tag2Text, Florence-2, Qwen3-VL-4B / Qwen2.5-VL-7B (+ prompt ogólny vs ukierunkowany), gpt-5.6-luna.
4. Ekstrakcja: noun chunks, log-odds, KeyBERT, gpt-5.6-luna zwykły i kontrastowy (na captionach ClipCap i Florence-2).
5. Scoring: backbone'y, ensemble promptów, AUROC/Cohen's d, VQAScore.
6. Kontrole: model DRO, losowe słowa, słownik bez captioningu.
7. Kombinacje najlepszych → GroupDRO.

### 4.4 Tabela wyników (szablon)

| Captioner | Ekstraktor | Scorer | P@10 | Rank 1. biasu | Pokrycie A/B | Pseudo-label acc | Stabilność (Jaccard) | Koszt / 1000 obr. |
|---|---|---|---|---|---|---|---|---|
| ClipCap | YAKE | CLIP B/32 | | | | | | |

---

## 5. Otwarte pytania
- Czy LLM-judge do etykietowania słów (0.1) jest wystarczająco wiarygodny? → zweryfikować na próbce ręcznie i podać zgodność (Cohen's kappa).
- Czy wyniki z Waterbirds/CelebA przeniosą się na zbiory z wieloma biasami? Kandydaci [P3]: **UrbanCars** (tło + współwystępujący obiekt), MetaShift, ImageNet-9 Backgrounds, NICO++, bFFHQ.
- Porównanie z innymi metodami odkrywania biasu na poziomie całego systemu [P3]: Domino (Eyuboglu i in. 2022), Jain i in. 2022 (kierunki błędów w przestrzeni CLIP), VisDiff (Dunlap i in. 2024), SpLiCE (rozkład embeddingów CLIP błędnych obrazów na rzadkie pojęcia tekstowe, 2024).
