# Plan etapu 1: ablacje nad B2T

## TLDR

### Etap 0: ocena (przyrządy pomiarowe)
- **Bias-AUROC słowa** (P1): mierzy, jak dobrze podobieństwo CLIP danego słowa do obrazów oddziela prawdziwy atrybut `spurious`.
- **Etykietowanie słów jako biasowe** (P1): każde słowo dostaje oznaczenie „dotyczy biasu / nie dotyczy”, automatycznie (próg AUROC albo LLM-judge) lub ręcznie na ślepo.
- **Precision@k, MRR, pokrycie A/B, szum** (P1): oceniają ranking słów, czyli ile słów biasowych jest w top-k, jak wysoko jest pierwsze z nich, czy wskazane są obie wartości biasu i ile jest śmieci.
- **Pseudo-etykiety grup** (P1): top-k słów trafia do zero-shot CLIP (`infer_group_label.py`), a wynik porównuje się z prawdziwym `spurious`.
- **GroupDRO** (P2): trening z pseudo-etykietami dla 3–5 najlepszych konfiguracji i pomiar worst-group accuracy.
- **Stabilność i koszt** (P1): Jaccard i Spearman między seedami, bootstrapem i różnym `-n`, plus czas GPU i koszt API na 1000 obrazów.
- **Sanity checks** (P1): model po DRO, losowe słowa i losowa permutacja correct/wrong powinny dawać słabe wyniki, czyli dolną granicę.

### Etap 1: captioning
- **ClipCap** (P1): baseline z pracy, krótkie opisy z GPT-2 na cechach CLIP.
- **MultiCap** (P1): wariant już obecny w repo.
- **BLIP base/large** (P1): szybki, lokalny captioner dający krótkie opisy.
- **BLIP-2** (P2): mocniejszy captioner z dużym LLM-em (OPT/Flan-T5).
- **GIT, CoCa, OFA** (P3): inne klasyczne captionery, dla szerszego porównania.
- **Florence-2** (P1): mały VLM z trzema gotowymi poziomami szczegółowości opisu.
- **Moondream2, SmolVLM, PaliGemma 2** (P3): inne małe VLM-y uruchamiane lokalnie.
- **Qwen2.5-VL 3B/7B** (P1): średni otwarty VLM, który generuje szczegółowe opisy sterowane promptem.
- **LLaVA, InternVL2.5, Llama 3.2 Vision, Gemma 3, MiniCPM-V** (P2): alternatywne otwarte VLM-y.
- **GPT-4o-mini / 4o / 5.6-luna** (P1, już jest): płatne API jako górna półka jakości.
- **Claude** (P2), **Gemini Flash** (P3): inne płatne API.
- **RAM / RAM++, Tag2Text** (P2): zwracają od razu tagi, więc można pominąć ekstrakcję.
- **Prompt ogólny vs ukierunkowany na kontekst** (P1): sprawdza, czy prośba o opis tła i otoczenia poprawia wykrywanie biasu.
- **Długość opisu, dekodowanie (beam vs sampling), liczba opisów na obraz, rozdzielczość**: osobne osie ablacji, które wpływają na dalsze kroki.
- **Ocena captionów bez referencji** (P1): pokrycie atrybutu biasu zgodnie z GT, CLIPScore/PAC-S, halucynacje według LLM-judge i statystyki tekstu.

### Etap 2: ekstrakcja słów kluczowych
- **YAKE** (P1): baseline, statystyczna ekstrakcja fraz z jednego tekstu, plus ablacja jej parametrów.
- **TF-IDF** (P1): słowa częste w danej grupie opisów, a rzadkie w pozostałych.
- **RAKE** (P2): frazy wyznaczane przez podział na stop-words i współwystępowanie.
- **TextRank, SingleRank, PositionRank, TopicRank, MultipartiteRank** (P2): grafowe rankingi fraz z biblioteki `pke`.
- **KeyBERT + MMR** (P1): wybiera frazy najbliższe embeddingowi całego dokumentu, z karą za powtórzenia.
- **KeyBERT z enkoderem tekstu CLIP** (P2): to samo, ale w przestrzeni CLIP-a, czyli tej samej co scorer.
- **Noun chunks w spaCy + częstość** (P1): proste zliczanie fraz rzeczownikowych, jako tani baseline.
- **Nadzorowane modele keyphrase z HF** (P3): modele wytrenowane na tekstach naukowych, możliwy domain shift.
- **GPT** (P1, już jest), **Claude** (P2): LLM wyciąga słowa kluczowe z opisów.
- **Qwen2.5-7B, Llama 3.1 8B, Mistral 7B** (P2): lokalne LLM-y, powtarzalne przy temperaturze 0.
- **Log-odds z priorem Dirichleta, „Fightin' Words”** (P1): słowa nadreprezentowane w błędnych opisach względem poprawnych tej samej klasy.
- **χ² / TF-IDF kontrastowe** (P1): to samo, ale z klasycznym testem lub wagą TF-IDF dla dwóch grup.
- **LLM kontrastowy** (P1): LLM dostaje obie grupy opisów i wskazuje, co je różni.
- **Słownik + scoring bez captioningu** (P2): stały słownik pojęć oceniany bezpośrednio przez CLIP, jako kontrola sensu captioningu.
- **SpLiCE** (P3): rozkłada embeddingi CLIP błędnych obrazów na rzadkie pojęcia tekstowe.
- **VLM na zbiorach obrazów, w stylu VisDiff** (P3): VLM widzi siatki obrazów błędnych i poprawnych i opisuje różnicę.
- **Post-processing** (P2): lematyzacja, usuwanie słów opisujących samą klasę, klastrowanie synonimów i dobór top-k.

### Etap 3: scoring
- **CLIP ViT-B/32 z różnicą średnich** (P1): baseline, podobieństwo słowa do obrazów błędnych minus do poprawnych.
- **ViT-L/14** (P1), **SigLIP / SigLIP 2** (P1), **OpenCLIP ViT-H/14** (P2), **EVA-CLIP, MetaCLIP** (P3): inne backbone'y, różniące się rozumieniem atrybutów.
- **Ensemble szablonów promptu** (P1): uśrednienie kilku szablonów, bo „a photo of a {w}” źle działa z przymiotnikami.
- **Cohen's d / AUROC zamiast różnicy średnich** (P1): statystyki niezależne od skali, więc porównywalne między backbone'ami.
- **Korelacja z marginesem klasyfikatora** (P2): wykorzystuje pewność modelu zamiast samego „błąd / nie błąd”.
- **Score tekstowy, log-odds częstości** (P1): tani ranking z samych opisów, bez użycia obrazów.
- **VQA przez GPT-4o-mini** (P1, już jest), **Claude/Gemini** (P3): VLM binarnie odpowiada, czy słowo widać na obrazie.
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

### 1.1 Modele do porównania

| Grupa | Model | Uwagi |
|---|---|---|
| Baseline | **ClipCap** (COCO, ViT-B/32) [P1] | z pracy; krótkie opisy, GPT-2 |
| Baseline+ | **MultiCap** [P1] | już w repo |
| Klasyczne captionery | **BLIP** (base/large) [P1], **BLIP-2** (OPT-2.7b / Flan-T5-XL) [P2], GIT, CoCa (open_clip), OFA [P3] | szybkie, lokalne, krótkie opisy |
| Małe VLM (lokalnie) | **Florence-2** (base 0.23B / large 0.77B; tryby `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`) [P1], Moondream2, SmolVLM, PaliGemma 2 [P3] | Florence-2: bardzo dobry stosunek jakości do kosztu, mieści się na małym GPU |
| Średnie VLM open source | **Qwen2.5-VL 3B/7B** (lub nowszy Qwen3-VL) [P1], LLaVA-1.6 / LLaVA-OneVision, InternVL2.5, Llama 3.2 Vision 11B, Gemma 3, MiniCPM-V [P2] | 7B+ w 4-bit przy ograniczonym VRAM |
| Płatne API | **GPT-4o-mini / GPT-4o / gpt-5.6-luna** [P1, już jest], **Claude** (Haiku/Sonnet) [P2], Gemini Flash [P3] | koszt liczyć na 1000 obrazów |
| Tagging zamiast opisu | **RAM / RAM++** (Recognize Anything), Tag2Text [P2] | daje od razu tagi → można pominąć krok ekstrakcji |

### 1.2 Czynniki poza samym modelem
- **Prompt** (dla VLM) [P1]:
  - ogólny („Describe the image”),
  - **ukierunkowany na kontekst**: „Describe the image in detail, including background, setting, other objects, people, lighting and image quality”,
  - „opisz wszystko oprócz obiektu głównego” [P3; ryzyko: wymaga znajomości klasy, więc wprowadza wiedzę domenową — zaznaczyć w pracy].
- **Długość / szczegółowość**: krótki vs szczegółowy opis (Florence-2 ma 3 tryby gotowe). Uwaga: długość opisu silnie wpływa na YAKE, więc to musi być osobna oś ablacji.
- **Dekodowanie** (ClipCap/BLIP): beam search vs nucleus sampling; **liczba opisów na obraz** (1 vs 3–5 próbek).
- **Rozdzielczość / preprocessing** obrazu (zwłaszcza CelebA align 178×218).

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

### 2.1 Metody do porównania

| Grupa | Metoda | Uwagi |
|---|---|---|
| Baseline | **YAKE** (n ≤ 3, dedupLim 0.9, top 20) [P1] | z pracy; też ablacja parametrów n, top-k |
| Statystyczne | **RAKE** [P2], **TF-IDF** [P1] | proste, deterministyczne |
| Grafowe (biblioteka `pke`) | TextRank, SingleRank, PositionRank, TopicRank, MultipartiteRank [P2] | jedna biblioteka, wiele metod tanim kosztem |
| Embeddingowe | **KeyBERT** (+ MMR dla różnorodności) [P1]; wariant z **enkoderem tekstu CLIP** zamiast sentence-transformera [P2] | KeyBERT + KeyphraseVectorizers dla fraz rzeczownikowych |
| Lingwistyczne (spaCy) | frazy rzeczownikowe (noun chunks) + częstość [P1] | bardzo dobry, tani baseline; captiony to proste zdania |
| Nadzorowane | modele keyphrase z HF (np. `ml6team/keyphrase-extraction-kbir-inspec`) [P3] | trenowane na tekstach naukowych, możliwy domain shift |
| LLM płatne | **GPT** [P1, już jest], Claude [P2] | |
| LLM open source | **Qwen2.5-7B-Instruct**, Llama 3.1 8B, Mistral 7B [P2] | lokalnie, powtarzalne przy temp. 0 |

### 2.2 Najważniejsza oś: ekstrakcja kontrastowa [P1]
Baseline wyciąga słowa **tylko z błędnych** opisów, a kontrast z poprawnymi pojawia się dopiero w scoringu. Alternatywa: kontrast już przy ekstrakcji.
- **Log-odds ratio z informacyjnym priorem Dirichleta** („Fightin' Words”, Monroe i in. 2008): słowa nadreprezentowane w opisach błędnych vs poprawnych tej samej klasy.
- **χ² / TF-IDF**, gdzie „dokumenty” to: błędne vs poprawne tej klasy.
- **LLM kontrastowy**: prompt z dwiema grupami opisów („co odróżnia grupę A od B?”) zamiast jednej sklejonej grupy.
- Porównanie: zwykła vs kontrastowa wersja tej samej metody (YAKE/KeyBERT/LLM).

### 2.3 Warianty bez osobnego kroku ekstrakcji [P2]
- **Tagi z RAM++** (sekcja 1.1) — captioning i ekstrakcja w jednym.
- **Słownik + scoring** (bez captioningu): stały słownik pojęć (np. kilka tysięcy rzeczowników/przymiotników, Broden, słownik ze SpLiCE), oceniony bezpośrednio CLIP score. **Ważna kontrola**: pokazuje, czy captioning w ogóle daje coś ponad gotowy słownik.
- **SpLiCE** (sparse linear concept embeddings, 2024): rozkład embeddingów CLIP błędnych obrazów na rzadkie pojęcia tekstowe [P3].
- **VLM na zbiorach obrazów** (w stylu VisDiff, Dunlap i in. 2024): VLM dostaje siatkę obrazów błędnych i poprawnych i proponuje różnice [P3].

### 2.4 Post-processing (osobna mała ablacja) [P2]
- lematyzacja i deduplikacja (bird / birds),
- **usuwanie słów opisujących klasę** (podobieństwo CLIP/embeddingów do nazwy klasy) — automatyzuje krok „odrzuć bird, wading” z notatki 03,
- klastrowanie synonimów (embeddingi + k-means / HDBSCAN),
- liczba słów top-k (10 / 20 / 50) — wpływa na recall vs szum.

### 2.5 Ocena
Metryki z sekcji 0.1–0.2 (Precision@k, rank pierwszego słowa biasowego, pokrycie, pseudo-etykiety) + stabilność (0.4). Żeby rozdzielić wpływ captionera i ekstraktora: porównywać ekstraktory **na tych samych captionach** (ClipCap i jeden silny VLM).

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
3. Captioning: BLIP, Florence-2, Qwen2.5-VL (+ prompt ogólny vs ukierunkowany).
4. Ekstrakcja: TF-IDF, noun chunks, KeyBERT, kontrastowy log-odds, LLM kontrastowy.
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
- Porównanie z innymi metodami odkrywania biasu na poziomie całego systemu [P3]: Domino (Eyuboglu i in. 2022), Jain i in. 2022 (kierunki błędów w przestrzeni CLIP), VisDiff (Dunlap i in. 2024).
