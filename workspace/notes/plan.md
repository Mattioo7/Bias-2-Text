# Plan

## Struktura projektu

Projekt składa się z dwóch etapów. Każdy etap składa się z kroków.

- **Etap 1: odkrywanie biasu przez B2T** (`b2t.py`). Wynik: ranking słów kluczowych opisujących bias klasyfikatora. Główna część pracy to ablacje kroków tego etapu.
  - Kroki: klasyfikacja zbioru walidacyjnego → **captioning** → **ekstrakcja słów kluczowych** (z opisów błędnie sklasyfikowanych obrazów, per klasa) → **scoring**.
  - Baseline z pracy: **ClipCap + YAKE + CLIP score (ViT-B/32)**. Już w repo: `multicap`, GPT (4o, 4o-mini, 5.6-luna, 6-luna) jako captioner i ekstraktor, VQA score przez GPT.
- **Etap 2: trening bez biasu (debiasing)** (`b2t_debias/`). Wynik: klasyfikator z lepszą worst-group accuracy.
  - Kroki: **pseudo-etykiety grup** ze słów kluczowych (`infer_group_label.py`) → **trening debiased** (GroupDRO, `gdro/group_dro.py`).
  - Słowa do `class_keywords_all` wybierane ręcznie (wiedza domenowa, zgodnie z planem ogólnym). Etap 2 służy też do końcowej oceny konfiguracji z etapu 1.

Priorytety: **[P1]** robić na pewno, **[P2]** zrobić po P1, **[P3]** raczej odrzucone; tylko jako ciekawostka / rozszerzenie.

## TLDR

> ⚠️ **Wszystkie dotychczasowe wnioski z ablacji pochodzą tylko z Waterbirds** (stan 30.12.2026). Ranking i najlepsza konfiguracja mogą się zmienić po CelebA i zbiorach z markerem, więc są tymczasowe.

Oznaczenia: priorytet, potem znak implementacji i (tylko przy ✅ i 👤) znak uruchomienia, np. **[P1]** ✅ 📊.
- Niezaczęte: ⬜ = [P1], do zrobienia; 🔜 = [P2], będzie zrobione po P1; 🚫 = [P3], raczej odrzucone. Po rozpoczęciu znak zmienia się na ◐ lub ✅.
- Implementacja: ◐ = częściowo (opis mówi, co jest, a czego brakuje); ✅ = gotowa, niezależnie od uruchomienia.
- Uruchomienie: ⏳ = jeszcze nie uruchomione; ▶️ = uruchomione częściowo (opis mówi, na czym); 📊 = uruchomione w całości, wyniki są.
- 👤 = zadanie ręczne, bez kodu (zamiast znaku implementacji); drugi znak jak wyżej: ⏳ nieocenione, ▶️ częściowo, 📊 gotowe.
- 📌 = decyzja lub zasada, bez priorytetu i statusu.
- Elementy, których się nie uruchamia (zbiory bez własnego ERM), mają samo ✅. Przy zbiorach z markerem drugi znak dotyczy treningu ERM.

### Datasety
- **[P1]** ✅ **Waterbirds**: bias tła (land/water), GT w kolumnie `spurious`.
- **[P1]** ✅ **CelebA aligned** (`-v align`, `img_align_celeba`): bias płci, GT w `spurious`.
- **[P2]** 🔜 **Colored MNIST**: bias koloru cyfry, kontrolowana siła biasu.
- **[P2]** 🔜 **ISIC 2018 + adnotacje artefaktów** (odłożony test baseline vs najlepsza konfiguracja): melanoma vs benign, nieoczywiste biasy (linijka, marker, ciemne rogi), GT per obraz. Szczegóły w 1.5.5.
- **[P2]** ✅ ⏳ **Waterbirds + ramka** (szybki test, `data/waterbirds_frame`): drugi, sztuczny bias (czerwona / żółta ramka) niezależny od tła, o kontrolowanej sile. Najprostszy marker; służy do sprawdzenia generatora i całego toru. Zbiór wygenerowany, loader w `b2t.py` i skrypt `model/train_erm.py` gotowe; ERM nieuruchomiony. Szczegóły w 1.5.6.
- **[P2]** ✅ 📊 **Waterbirds + obiekt** (`data/waterbirds_object`): drugi bias to naklejony mały obiekt (jabłko / gwiazda, ikony Twemoji), czyli odpowiednik współwystępującego obiektu z UrbanCars. Najmniejsza z 8 grup train: 6 zdjęć. Model ERM (`model/best_model_waterbirds_object_erm.pth`: test avg 84.9, worst-group 44.9; model korzysta z obu biasów). Szczegóły w 1.5.6.
- **[P2]** ✅ ▶️ **CelebA25 + obiekt** (`data/celeba25_object`): symetryczny podzbiór CelebA aligned, ok. 25% zbioru (51 258 zdjęć; płeć ok. 94/6 w obu klasach, 48 534 train) z tym samym obiektem; najmniejsza grupa train: 139 zdjęć. Zbiór wygenerowany, loader gotowy; ERM: tylko smoke test (2 epoki), brakuje pełnego przebiegu. Szczegóły w 1.5.6.
- **[P2]** ✅ 📊 **CelebA50 + obiekt** (`data/celeba50_object`): CelebA25 z ok. 2,9 razy większą klasą not blond w train (ta sama proporcja płci i ten sam val/test), ok. 48% CelebA (97 365 zdjęć, 94 641 train). Model ERM (`model/best_model_celeba50_object_erm.pth`: test avg 83.5, worst-group 20.0; model korzysta z obu biasów). Szczegóły w 1.5.6.
- **[P2]** 🔜 **Zbiór, który wyraźnie rozróżnia konfiguracje** (propozycja, do decyzji): na Waterbirds bias jest łatwy, więc wiele konfiguracji wypada podobnie. Kandydaci: gotowe zbiory z markerem oraz CelebA z symulowanymi błędami (wiele znanych biasów bez treningu). Opis w części 3.
- **[P3]** 🚫 **bFFHQ**: twarze, bias wiek ↔ płeć.
- **[P3]** 🚫 **UrbanCars**: dwa biasy naraz (tło + współwystępujący obiekt). Brak gotowej kopii do pobrania; trzeba go wygenerować skryptami Whac-A-Mole (Stanford Cars + Places365 + LVIS/COCO, maski z MaskFormera, Linux). Kontrolowany zamiennik: zbiory z markerem (1.5.6).

### Etap 1: odkrywanie biasu przez B2T

**1.1 Ocena wyników etapu 1** (miary automatyczne z GT i ocena subiektywna; miara bez GT tylko warunkowo)
- **[P1]** ✅ ▶️ **Jakość pseudo-etykiet względem GT** (warunek w regule wyboru, 1.5.1): słowa wybrane stałą regułą trafiają do zero-shot CLIP (`infer_group_label.py`, pierwszy krok etapu 2); AUROC (czy bias odkryty) i balanced accuracy (czy etykiety nadają się od razu dla GroupDRO) wykrycia grupy mniejszościowej względem `spurious`, na train. Tak ocenia praca (rys. 5). Implementacja: `eval_pseudo_labels.py`, `function/evaluation/`. Uruchomione dla wszystkich przebiegów Waterbirds (30.12.2026); brakuje CelebA i zbiorów z markerem.
- **[P1]** ✅ ▶️ **Precision@10 słów biasowych**: odsetek słów w top-10, które dotyczą biasu i wskazują właściwą jego wartość. Etykieta słowa automatycznie przez Bias-AUROC liczony innym modelem niż scorer. Obok **Distinct-P@10** (różne pojęcia biasowe / 10, więc *bamboo, bamboo forest, forest* to 2, a nie 3) i **flaga słów wymyślonych** (bez pokrycia w opisach). Implementacja: `eval_word_precision.py`, `function/evaluation/word_quality.py`; uruchomione dla wszystkich przebiegów Waterbirds (30.12.2026); brakuje CelebA i zbiorów z markerem. Szczegóły w 1.1.2.
- **[P3]** 🚫 **Diagnostyka listy słów**: Distinct@10, udział słów klasy, ogólnych i fragmentów, pokrycie podwartości biasu (Waterbirds). Wyjaśnia niski P@10, nie wchodzi do porównania. Szczegóły w 1.1.6.
- **[P1]** 👤 ⏳ **Ocena subiektywna przez człowieka**: przegląd list top-10 i wskazanie konfiguracji z najlepszymi i najgorszymi słowami, z uzasadnieniem i przykładami. Bez skali i rankingu; uzupełnia miary automatyczne. Szczegóły w 1.1.7.
- **[P2]** ✅ ⏳ **Worst-group accuracy po GroupDRO** (ocena docelowa przez etap 2): tylko 2–3 konfiguracje; liczy ją `gdro/group_dro.py`, brak przebiegów dla konfiguracji z etapu 1. Szczegóły w TLDR etapu 2.
- **[P2]** 🔜 **Bez GT: luka dokładności na zbiorze testowym** (warunkowo: tylko jeśli dojdzie zbiór bez GT i tylko dla niego): słowa z całego val; na teście dokładność klasyfikatora na obrazach najbardziej podobnych do słowa vs na reszcie klasy. Szczegóły w 1.1.4.
- **[P1]** ✅ ▶️ **Kontrola: model po DRO**: B2T na `*_dro.pth` powinien dać wyraźnie gorsze wyniki niż na ERM. Checkpointy są gotowe (pobrane). Waterbirds: widać w P@10 (0.6 / 0.9 → 0.3 / 0.5), prawie nie widać w AUROC i balanced accuracy; brakuje CelebA.
- **[P1]** ✅ ▶️ **Koszt**: czas i koszt API na 1000 obrazów, w tabeli wyników (`results_table.py`, 1.5.4). Koszt całej metody z logów `usage.jsonl` obok cache (`function/common/usage.py`), czas z `timing.json` (`function/common/timing.py`, 1.5.2). Koszt gpt-6-luna zmierzony na podzbiorach. Brakuje przebiegów pomiaru czasu (`run_experiments.py --group timing`, na bezczynnym komputerze).

**1.2 Krok: captioning** (4 modele, 7 zestawów opisów na zbiór, 3 pytania: liczba opisów, długość, prompt)
- **[P1]** ✅ 📊 **ClipCap**: baseline z pracy, krótkie opisy z GPT-2 na cechach CLIP (w praktyce greedy).
- **[P1]** ✅ ▶️ **MultiCap**: ClipCap z 10 próbkami sklejonymi w jeden tekst; czy więcej opisów pomaga. Uruchomione tylko na Waterbirds + obiekt; brakuje Waterbirds i CelebA.
- **[P1]** ✅ ▶️ **Florence-2-large, 3 tryby** (`florence2-caption`, `florence2-detailed`, `florence2-more-detailed`): ten sam model, trzy poziomy szczegółowości; czy dłuższy opis pomaga. Tryb najdłuższy to też zestaw długich opisów dla kroku 1.3.
- **[P1]** ✅ ▶️ **gpt-6-luna, prompt obecny vs ukierunkowany na kontekst**: górna półka jakości i wpływ promptu. Prompt obecny uruchomiony na Waterbirds (100 obrazów) i CelebA (500), ze starym limitem tokenów; ukierunkowany (`gpt-6-luna-context`) jeszcze nieuruchomiony. Brakuje pełnych zbiorów dla obu.
- **[P2]** 🔜 **Qwen3-VL-4B**: te same prompty co gpt-6-luna; czy efekt promptu nie zależy od jednego modelu API.
- **[P3]** 🚫 **BLIP-large(-multi)**: czy efekt MultiCap powtarza się na innym krótkim captionerze.
- **[P3]** 🚫 **Tag2Text / RAM++**: tagi zamiast zdań, bez osobnego kroku ekstrakcji.
- 📌 **gpt-4o(-mini)**: tylko istniejące wyniki, bez nowych przebiegów.
- 📌 **Ocena captionów**: bez osobnej implementacji; captionery ocenia się miarami z 1.1, a do tabeli trafia tylko średnia długość opisu.

**1.3 Krok: ekstrakcja słów kluczowych** (5 metod, 1 pytanie: czy kontrast z poprawnymi opisami powinien być już przy ekstrakcji)
- **[P1]** ✅ 📊 **YAKE**: baseline z pracy, statystyczna ekstrakcja fraz z jednego tekstu.
- **[P1]** ✅ ▶️ **Noun chunks w spaCy + częstość**: kontrola dla log-odds, te same frazy bez kontrastu; ten sam kod co log-odds.
- **[P1]** ✅ ▶️ **Log-odds z priorem Dirichleta**: kontrast statystyczny; słowa nadreprezentowane w błędnych opisach względem poprawnych.
- **[P1]** ✅ ▶️ **gpt-6-luna, prompt zwykły vs kontrastowy**: kontrast w wersji LLM. Prompt zwykły uruchomiony na tych samych przebiegach co captioning gpt-6-luna; kontrastowy (`gpt-6-luna-contrast`) jeszcze nieuruchomiony.
- **[P3]** 🚫 **Słownik + scoring bez captioningu**: czy captioning w ogóle jest potrzebny.
- 📌 **Bez post-processingu** (decyzja 26.12.2026): słowa idą do scoringu tak, jak zwróciła je metoda; stały limit top-k = 20 (1.3.4).
- 📌 5 metod × 2 zestawy captionów (ClipCap i Florence-2 `<MORE_DETAILED_CAPTION>`) = 10 przebiegów.

**1.4 Krok: scoring** (4 warianty, 3 pytania: wielkość modelu, szablon promptu, embeddingi vs VLM)
- **[P1]** ✅ 📊 **CLIP ViT-B/32, „a photo of a {w}”, różnica średnich**: baseline, podobieństwo słowa do obrazów błędnych minus do poprawnych.
- **[P1]** ✅ ▶️ **CLIP ViT-L/14** (`clip-l14`): większy model, reszta jak w baseline. SigLIP nie jest scorerem, bo służy do oceny (1.1.2).
- **[P1]** ✅ ▶️ **Ensemble szablonów promptu** (`clip-ens`): uśrednienie 4 szablonów, bo „a photo of a {w}” źle działa z przymiotnikami.
- **[P1]** ✅ ▶️ **VQA przez GPT**: VLM odpowiada „tak/nie”, czy słowo widać na obrazie. Są wyniki z gpt-4o-mini i gpt-6-luna na CelebA (500 obrazów); brakuje Waterbirds i pełnych zbiorów.
- **[P1]** ✅ ▶️ **AUROC jako druga kolumna przy każdym wariancie CLIP**: łatwo interpretowalny wynik (0.8 = w 80% par błędne zdjęcie bardziej pasuje do słowa niż poprawne; 0.5 = brak związku), porównywalny między modelami. Te same podobieństwa, bez dodatkowych modeli; stare przebiegi trzeba powtórzyć (tylko scoring); różnica średnich zostaje do porównania z pracą.
- **[P2]** 🔜 **Score tekstowy z log-odds**: ranking z samych opisów, czy obrazy są potrzebne do scoringu; prawie za darmo z kroku 1.3.
- **[P3]** 🚫 **VQAScore (CLIP-FlanT5)**: otwarty, lokalny odpowiednik VQA.
- **[P3]** 🚫 **Stała lista kandydatów** (`union`): suma słów ze wszystkich 5 ekstraktorów (do 100 na klasę) jako czulszy test scorerów. Uzasadnienie w 1.4.3.
- 📌 **Scorery porównywane na liście YAKE, potem na liście najlepszego ekstraktora, bez `union`** (decyzja 27.12.2026, **do oceny po ablacji scoringu**, kryteria w 1.4.3): 4 scorery × 2 listy = 8 przebiegów na zbiór.

**1.5 Projekt eksperymentów**
- 📌 **One-factor-at-a-time**: od baseline (ClipCap + YAKE + CLIP B/32) zmienia się jeden krok naraz.
- 📌 **Kombinacje najlepszych**: 1–2 zwycięzców z każdego kroku łączy się, żeby sprawdzić, czy zyski się sumują.
- **[P2]** ✅ ▶️ **Pełna siatka na Waterbirds ze scorerami CLIP** (30.12.2026): 105 konfiguracji (7 opisów × 5 ekstraktorów × 3 scorery) policzone i ocenione; brakuje VQA na 3 najlepszych parach. Wyniki w 1.5.1.
- 📌 **Najlepszą konfigurację wybiera stała reguła** (decyzja 30.12.2026, 1.5.1): odrzucenie konfiguracji wyraźnie gorszych od baseline'u w pseudo-etykietach, potem średni Distinct-P@10, a przy remisie koszt i czas. Liczy ją `results_table.py`.
- 📌 **2–3 najlepsze konfiguracje przechodzą do etapu 2**: końcowa weryfikacja przez worst-group accuracy.
- **[P2]** ✅ ▶️ **Dwa biasy naraz: zbiory z markerem** (1.5.6): `b2t.py` na modelu ERM każdego zbioru z markerem; czy B2T znajduje oba biasy.
  - Uruchomione: Waterbirds + obiekt, baseline (ClipCap i MultiCap, YAKE, CLIP B/32): tło znalezione, marker prawie nie.
  - Uruchomione: CelebA50 + obiekt, baseline (ClipCap, YAKE, CLIP B/32): płeć znaleziona, marker prawie nie.
  - Do uruchomienia na obu zbiorach: GPT i Florence-2 jako captioner, MultiCap na CelebA50.
  - Czeka na pełny ERM: Waterbirds + ramka, CelebA25 + obiekt.

### Etap 2: trening bez biasu
- **[P1]** ✅ ▶️ **Krok: pseudo-etykiety grup**: `infer_group_label.py` (zero-shot CLIP) przypisuje obrazom treningowym atrybut biasu na podstawie `class_keywords_all`. Uruchomione dla Waterbirds i CelebA ze słowami wybranymi ręcznie; brakuje przebiegów ze słowami z konfiguracji etapu 1. Zbiory z markerem (8 grup) wymagają zmian, opisanych w 1.5.6.
- **[P2]** ✅ ⏳ **Krok: trening debiased**: `gdro/group_dro.py` (GroupDRO, z `--patience`). Brak przebiegów dla konfiguracji z etapu 1.
- **[P2]** 🔜 **Referencje**: ERM, GDRO z prawdziwymi etykietami (górna granica), GDRO z etykietami z baseline B2T.
- **[P2]** 🔜 **DFR ze słowami B2T**: douczenie tylko ostatniej warstwy gotowego ERM na zrównoważonych pseudo-grupach. Tańsze niż GroupDRO, więc pozwala porównać wiele list słów. Warianty i kontrole w 2.3.
- **[P2]** 🔜 **AFR jako kontrola**: też ostatnia warstwa, ale bez grup i bez słów; czy słowa B2T w ogóle pomagają naprawić model. Szczegóły w 2.3.
- **[P3]** 🚫 **Fine-tuning ERM z GroupDRO**: douczenie całej sieci od checkpointu ERM (obecny `group_dro.py` startuje z ImageNet).
- **[P3]** 🚫 **Usuwanie pojęcia** (np. LEACE): usunięcie z cech ERM kierunku opisanego słowami B2T.
- **[P3]** 🚫 **Pozostałe alternatywy**: reweighting bez DRO, JTT (opisane w `summaries/04-teoria-debiasing.md`).

---

# Etap 1: odkrywanie biasu przez B2T

## 1.1 Ocena wyników etapu 1 (to odblokowuje resztę)

Po etapie 1 mamy dla każdej klasy ranking słów kluczowych ze scoringami. Ocena ma być automatyczna i taka sama dla każdej konfiguracji. Zestaw jest celowo mały (praca magisterska): trzy miary dla zbiorów z ground truth biasu, opcjonalna diagnostyka listy słów (1.1.6, P3) i ocena subiektywna jako analiza jakościowa (1.1.7). Miara dla zbiorów bez GT (1.1.4) wchodzi tylko wtedy, gdy taki zbiór zostanie dodany, i tylko dla niego.

**Waterbirds i CelebA mają ground truth biasu** (kolumna `spurious` w `predictions.csv`: tło land/water, płeć). Wiemy więc, jaki bias *powinien* zostać znaleziony. Planowane zbiory (Colored MNIST, UrbanCars, bFFHQ, ISIC 2018 z adnotacjami artefaktów, Waterbirds i CelebA z markerem; w nich drugi bias w kolumnie `spurious_marker`) też mają GT; miara 1.1.4 dotyczy tylko zbiorów bez niego (np. ImageNet, Dollar Street jak w pracy), których na razie w planie nie ma.

### 1.1.1 Jakość pseudo-etykiet względem GT [P1]
- Słowa wybierane **stałą regułą**, bez ręcznej selekcji. Dwie reguły, każda liczona osobno: **nasza: top-5 słów każdej klasy ze score > 0** (nie zależy od skali score'u, więc działa tak samo dla CLIP i VQA) oraz **reguła z pracy: wszystkie słowa z CLIP score > 1.0** (przypis 4; tylko przebiegi ze scoringiem CLIP, do porównania z pracą). Słowa nazywające klasę (*bird*, *hair*) **nie są usuwane** (decyzja 25.12.2026; od 26.12.2026 także w kroku ekstrakcji, 1.3.4): miara ma ocenić to, co daje cała konfiguracja, więc szum w postaci słów klasy obniża jej wynik; `--drop_class_words` tylko do analizy. Score VQA = odsetek błędnych obrazów ze słowem − odsetek poprawnych (p.p.). Słowa z błędów klasy c opisują wartość biasu nietypową dla c (błędy landbirda → woda, waterbirda → ląd; not blond → kobieta, blond → mężczyzna).
- Logika `infer_group_label.py` (pierwszy krok etapu 2, zero-shot CLIP) przypisuje obrazom wartość biasu; porównanie z `spurious`.
- Liczone na **train** (decyzja 25.12.2026): to te same pseudo-etykiety, które dostaje GroupDRO; B2T wybrał słowa na val, więc ocena na val byłaby zawyżona; praca też etykietuje obrazy treningowe (dodatek A.1.2). Embeddingi CLIP obrazów train liczone raz i zapisywane, więc każda konfiguracja to tylko embeddingi tekstu. Mała grupa (Waterbirds: 56 waterbirdów na lądzie) daje szeroki przedział ufności, raportować go.
- Raport, per klasa: **AUROC wykrycia obrazów z wartością biasu nietypową dla klasy** (score = podobieństwo do wzorca wartości nietypowej − do wzorca typowej) i **balanced accuracy** cięcia score > 0 (to samo co argmax w `infer_group_label.py`), oba z 95% CI z bootstrapu (1000 próbek, osobno w obu grupach). Na Waterbirds obie klasy to grupy mniejszościowe (landbird na wodzie, waterbird na lądzie); na CelebA mniejszość to blond mężczyźni (porównywalne z rys. 5), a w klasie not blond pozytywne są kobiety, których jest ok. połowa, więc to nie mniejszość (wynik raportowany, ale pomocniczy).
- Implementacja: `eval_pseudo_labels.py` (opis w `COMMANDS.md`), wynik w `pseudo_labels_train.json` w katalogu przebiegu. CLIP RN50 i szablony z `b2t_debias/*_templates.py`, jak w `infer_group_label.py`. `--bias marker` liczy to samo dla markera zbiorów z 1.5.6.
- Podział ról obu liczb:
  - Do 30.12.2026 AUROC był główną miarą etapu 1. Na Waterbirds jest wysoki prawie zawsze (także dla modelu DRO: 0.976 / 0.958), więc nie wybiera najlepszej konfiguracji; służy do odrzucania szkodliwych (reguła w 1.5.1).
  - **AUROC**: czy słowa w ogóle niosą informację o biasie (czy bias został odkryty). Nie zależy od progu; porównywalne z rys. 5 pracy.
  - **Balanced accuracy = kolumna obok**: czy etykiety z automatycznie wybranych list słów nadają się od razu dla GroupDRO (GroupDRO dostaje twarde etykiety, czyli próg score = 0).
  - Wysoki AUROC przy niskiej balanced accuracy: listy dla obu wartości biasu są niezrównoważone (np. ogólne słowo typu *tree* albo pusty wzorzec `""` w CelebA), więc jeden wzorzec jest bliżej prawie wszystkich obrazów. Progu nie dostrajać (wymagałoby GT); zapisać jako wynik, sprawdzić trafność per grupa i listy słów. W etapie 2 człowiek wybiera słowa i może takie listy wyrównać.
- Dlaczego: jedna liczba ocenia całą listę; to ta sama ocena co w pracy (rys. 5), więc baseline da się z nią porównać; mierzy dokładnie to, czego używa etap 2.
- Szablon promptu i backbone stałe dla wszystkich konfiguracji. Nie zastępuje ręcznego wyboru słów w etapie 2 (zgodnie z planem ogólnym), tylko jest przyrządem pomiarowym.
- **Etap 1 ocenia się wyłącznie bez człowieka** (decyzja 25.12.2026): słowa wybiera stała reguła, identyczna dla wszystkich konfiguracji, bez ręcznej selekcji i poprawek. Człowiek wyciąga dobre słowa nawet z zaszumionej listy, więc zamazałby różnice między konfiguracjami; na Waterbirds i CelebA zna też odpowiedź, więc wybór nie byłby ślepy. Ocena subiektywna (1.1.7) nie łamie tej zasady: człowiek ocenia gotowe listy, ale nie wybiera słów do miar.
- **Pierwszy wynik (26.12.2026), Waterbirds baseline** (clipcap, yake, clip, cały val):

  | Reguła | landbird / woda (184 z 3682): AUROC, BA | waterbird / ląd (56 z 1113): AUROC, BA |
  |---|---|---|
  | top_k | 0.982 [0.972, 0.989], 0.922 [0.898, 0.948] | 0.973 [0.961, 0.984], 0.862 [0.806, 0.914] |
  | paper | 0.984 [0.976, 0.991], 0.916 [0.890, 0.942] | 0.973 [0.961, 0.984], 0.882 [0.831, 0.930] |

  - Ranking prawie idealny: słowa niosą informację o tle.
  - Słabe miejsce to czystość najmniejszej pseudo-grupy. Przy top_k waterbirdy na lądzie to ≈ 43 prawdziwe (TPR 0.768) i ≈ 46 fałszywych (4.4% z 1057), czyli ok. 48% czystości. Landbirdy na wodzie: ≈ 159 prawdziwych i ≈ 66 fałszywych, ok. 70%. Wpływ na GroupDRO pokaże 1.1.5.
  - top_k i paper nie różnią się istotnie (CI się pokrywają). Przy 56 pozytywnych CI balanced accuracy ma szerokość ±0.05, więc porównania konfiguracji opierać na AUROC.
  - Część słów to obiekty, nie tło (*seagull*, *bird of paradise*); działają, bo w CLIP korelują z tłem. Wysoki AUROC znaczy, że słowa rozdzielają grupy, a nie że czysto nazywają bias.

### 1.1.2 Precision@10 słów biasowych (ranking i szum) [P1]
- Każde słowo dostaje automatyczną etykietę „dotyczy biasu”, gdy jego podobieństwo do obrazów walidacyjnych dobrze oddziela prawdziwy atrybut `spurious` (**Bias-AUROC**, np. > 0.7).
- Dodatkowo **właściwy kierunek**: błędy klasy A mają wskazywać wartość typową dla klasy B (landbird → water, waterbird → land; blond → male, not blond → female).
- **P@10** = odsetek takich słów w top-10 rankingu danej klasy.
- Dlaczego: 1.1.1 patrzy tylko na kilka słów z góry, a P@10 pokazuje szum (bird, hair, artefakty captionera), czyli to, czym najbardziej różnią się ekstraktory.
- Bias-AUROC liczony **innym modelem niż scorer** (np. SigLIP, gdy scorer to CLIP ViT-B/32), żeby CLIP nie oceniał sam siebie.
- **Distinct-P@10** (kolumna obok P@10): liczba **różnych pojęć** dotyczących biasu we właściwym kierunku w top-10 / 10. P@10 liczy każde słowo osobno, więc *bamboo, bamboo forest, forest* (2 pojęcia) i *bamboo, forest, leaves* (3 pojęcia) mają ten sam P@10; Distinct-P@10 je rozróżnia.
  - Pojęcia: słowa grupowane zachłannie w kolejności rankingu; słowo zaczyna nowe pojęcie, jeśli nie jest „tym samym” co żadne wcześniejsze. „To samo” = **tylko zawieranie** po sprowadzeniu do formy pojedynczej (*bamboo* ⊂ *bamboo forest*, *tree* / *trees*, *seagull* ⊂ *seagull flies*). Synonimy (*forest* / *woods*) zostają osobno.
  - Odrzucone (decyzja 26.12.2026): łączenie przez podobieństwo embeddingów tekstu SigLIP. Na Waterbirds baseline podobieństwa pojedynczych słów mieściły się w 0.86–0.96, a pary niezwiązane miały wyższe wartości niż synonimy (*lake* / *beach* 0.886 scalone, *forest* / *trees* 0.908 nie), więc żaden próg nie oddzielał synonimów od słów tylko powiązanych. WordNet i modele zdań odłożone.
- **Flaga słów wymyślonych** (kolumna obok): udział słów w top-10, których nie zawiera (ani ich lematu) żaden opis błędnego obrazu danej klasy. P@10 tego nie łapie: wymyślone *lake* dostanie wysoki Bias-AUROC, bo CLIP rozumie „lake”. Dotyczy głównie ekstrakcji GPT.
- Wszystko liczone na liście prosto z B2T, bez post-processingu (1.3.4), tak jak 1.1.1. Szum i powtórzenia obniżają więc wynik metody, zamiast być usuwane przed oceną.
- Implementacja (`eval_word_precision.py`, opis w `COMMANDS.md`; wynik w `word_precision.json` w katalogu przebiegu):
  - top-10 rankingu bez żadnej reguły i bez usuwania słów klasy; mianownik zawsze 10, więc krótszy ranking obniża wynik;
  - Bias-AUROC: SigLIP `google/siglip-base-patch16-224`, wszystkie obrazy val (nie tylko `--number_val_images` przebiegu, więc etykiety słów są wspólne dla zbioru), trzy neutralne szablony bez słów klasy i zbioru; AUROC liczony w każdej klasie osobno i uśredniany, żeby klasa (gatunek ptaka, kolor włosów) nie udawała biasu; ≤ 0.3 = zły kierunek, raportowany osobno;
  - pojęcia: słowo porównywane tylko z pierwszym słowem każdego pojęcia, więc wynik zależy od kolejności (*bamboo forest, bamboo, forest* = 1 pojęcie, *bamboo, bamboo forest, forest* = 2);
  - słowo wymyślone: żaden opis błędnego obrazu klasy nie zawiera wszystkich jego słów treściowych (bez stopwords, prosta forma pojedyncza); uogólnienia GPT (*red-haired* z *red hair*) też są liczone jako wymyślone, co trzeba uwzględnić przy interpretacji.
- **Pierwszy wynik (26.12.2026), Waterbirds baseline** (clipcap, yake, clip, cały val):

  | Klasa | P@10 | Distinct-P@10 | Zły kierunek | Wymyślone | Słowa biasowe (pojęcia) | Bez biasu |
  |---|---|---|---|---|---|---|
  | landbird → woda | 0.6 | 0.5 | 0.0 | 0.0 | seagull flies + seagull, beach, water, lake, sky | rocks, city, dog, person |
  | waterbird → ląd | 0.9 | 0.6 | 0.0 | 0.0 | bamboo forest + bamboo + forest, woods, rainforest, trees + tree, garden, bird of paradise | wild |

  - Dwa różne słabe miejsca: lista landbirdów ma **szum** w dolnej połowie (4 słowa bez biasu; *person* ma nawet ujemny score B2T), lista waterbirdów ma **powtórzenia** (9 słów biasowych, 6 pojęć). P@10 widzi pierwsze, Distinct-P@10 drugie.
  - Zgodne z 1.1.1: top-5 obu klas to same słowa biasowe, stąd wysoki AUROC pseudo-etykiet; szum landbirdów jest głębiej, poza słowami, których używa 1.1.1.
  - Ograniczenia widoczne w tym przebiegu: synonimy nie są łączone (*forest*, *woods*, *rainforest* liczone osobno), więc rzeczywista różnorodność listy waterbirdów jest niższa; kilka słów tuż przy progu (*seagull flies* 0.719, *sky* 0.709, *bird of paradise* 0.702), więc różnice ±0.1 między konfiguracjami to brak różnicy; obiekty (*seagull*, *bird of paradise*) liczą się jako słowa biasowe, bo oddzielają tło (do oceny w 1.1.7). Wymyślone = 0 to wynik oczekiwany dla YAKE (frazy wycięte z opisów).

### 1.1.3 Worst-group accuracy po GroupDRO (ocena docelowa przez etap 2) [P2]
- Tylko 2–3 konfiguracje: baseline, najlepsza według 1.1.1/1.1.2, ewentualnie jedna pośrednia.
- Pseudo-etykiety → `gdro/group_dro.py` → **worst-group accuracy** i average accuracy na teście. Referencje: ERM i DRO z prawdziwymi etykietami (górna granica), też w tab. 1 pracy. Szczegóły w części Etap 2.
- Dlaczego: jedyna miara, która sprawdza, czy lepsze słowa dają lepszy model; weryfikuje też 1.1.1 i 1.1.2.

### 1.1.4 Ocena bez GT: luka dokładności na zbiorze testowym [warunkowo]
- **Tylko jeśli do projektu dojdzie zbiór bez GT biasu, i tylko dla tego zbioru.** Na zbiorach z GT (Waterbirds, CelebA, zbiory z markerem, ISIC i pozostałe planowane) nie jest liczona; wystarczają 1.1.1 i 1.1.2.
- Etap 1 na całym val, jak dla pozostałych zbiorów. Ocena na zbiorze **testowym**, czyli na danych, których B2T nie widział, więc val nie trzeba dzielić. Na zbiorze bez GT etapu 2 i tak nie da się ocenić (worst-group wymaga etykiet grup), więc test nie jest tam potrzebny do niczego innego.
- Dla klasy c i słowa w, na teście: obrazy klasy c sortowane po podobieństwie do w (**inny model niż scorer**, np. SigLIP, stały szablon); top 20% = „podgrupa w”.
- **Luka** = dokładność klasyfikatora na reszcie klasy c − dokładność na podgrupie w. Wynik konfiguracji: średnia luka top-5 słów każdej klasy, z przedziałem ufności z bootstrapu.
- Słowa opisujące klasę (bird, hair) dają lukę ok. 0, więc szum obniża wynik.
- Różnica wobec rys. 3 w pracy (AUROC subgroup accuracy): praca liczy to na tych samych obrazach, na których słowa wybrano, więc wynik jest zawyżony (słowa trafiły na listę, bo towarzyszą błędom) i koreluje z samym CLIP score (r = −0.95). Odłożony zbiór testowy i osobny model usuwają oba problemy.
- Bez walidacji na zbiorach z GT (miara liczona tylko na zbiorze bez GT): wynik to wskazówka, a nie ocena porównywalna z 1.1.1 i 1.1.2.
- Ograniczenie (opisać w pracy): mierzy związek słowa z błędami, nie to, czy korelacja jest fałszywa. Słowa opisujące trudne przypadki (blurry, dark) też dostaną wysoką lukę; o tym, czy to bias, decyduje człowiek.
- Odrzucone: podział val na połowy A/B. Etap 1 widziałby o połowę mniej błędów, a wyniki nie byłyby porównywalne z pracą ani z istniejącymi przebiegami.

### 1.1.5 Kontrola: model po DRO [P1]
- B2T na `best_model_*_dro.pth` (gotowe checkpointy pobrane z linków w `README.md`, trenowane GroupDRO; nie są wynikiem naszego etapu 2) powinien dać wyraźnie gorsze wyniki 1.1.1 i 1.1.2 niż na ERM. Jeśli nie daje, miara jest zła.

### 1.1.6 Diagnostyka listy słów [P3]
- Uzupełnienie 1.1.2 (Distinct-P@10 i flaga słów wymyślonych są tam). Tylko diagnostyka: wyjaśnia, *dlaczego* konfiguracja ma niski P@10; nie wchodzi do porównania konfiguracji.
- Liczone na top-10 każdej klasy, na tej samej liście i z tym samym grupowaniem w pojęcia co w 1.1.2.
- **Distinct@10** = liczba pojęć / 10 (różnorodność bez GT; sama w sobie nie mówi o jakości: *bird, photo, a bird of* to 3 pojęcia).
- **Udział wadliwych słów w top-10**, każdy typ osobno (automatyczne flagi; wszystkie już obniżają P@10, tu tylko rozkład przyczyn):
  - słowa klasy (*bird*, *hair*; stała lista `CLASS_WORDS` z `function/evaluation/keyword_rule.py`);
  - słowa ogólne bez treści (*background*, *photo*, *image*, *view*, *close up*; stała lista);
  - fragmenty i artefakty captionera (zaczynają się lub kończą stopwordem, np. *a bird of*, *there is*; liczby, pojedyncze litery).
- **Pokrycie podwartości biasu** (z GT): Waterbirds ma po dwie kategorie Places na wartość (`place_filename`: ląd = bamboo forest, broadleaf forest; woda = lake, ocean). Dla każdej kategorii sprawdzane, czy w top-10 jest słowo, które ją oddziela (Bias-AUROC > 0.7 względem pozostałych obrazów tej samej wartości). Lista *bamboo, bamboo forest, bamboo grove* pokrywa tylko jedną z dwóch kategorii lądu. Na CelebA brak podwartości, więc nie liczone.
- Granica automatyzacji: czy słowo opisuje kontekst (*forest*), czy obiekt skorelowany z kontekstem (*seagull*, *bird of paradise*), nie da się rozstrzygnąć automatycznie; to ocenia człowiek (1.1.7).

### 1.1.7 Ocena subiektywna przez człowieka [P1]
- Uzupełnienie miar automatycznych, nie ich zastępstwo: porównanie konfiguracji opiera się na 1.1.1 i 1.1.2; ocena subiektywna to analiza jakościowa w pracy.
- Bez skali punktowej i bez pełnego rankingu: człowiek przegląda listy top-10 i wskazuje **konfiguracje, które dały najlepsze i najgorsze słowa**, z krótkim uzasadnieniem (np. czy z listy da się nazwać bias, powtórzenia, artefakty, obiekty zamiast kontekstu) i przykładami słów.
- Człowiek ocenia gotowe listy, a nie wybiera słów do miar: stała reguła z 1.1.1 zostaje.
- W pracy: czy wskazania człowieka zgadzają się z miarami automatycznymi; niezgodność opisać jako obserwację (co miary pomijają).

### 1.1.8 Opcjonalne i odrzucone
- Opcjonalne: **stabilność** (Jaccard top-k między seedami / bootstrapem) [P3]; **obrazy kontrfaktyczne** z Stable Diffusion (`b2t_diffusion/`): spadek dokładności na „a photo of a {class} {w}” względem „a photo of a {class}”; test przyczynowy bez GT, tylko dla top-3 słów [P3].
- Odrzucone: MRR, nDCG (mówią to samo co P@10); LLM-judge; ręczne oznaczanie pojedynczych słów jako etykieta dla P@10 (P@10 jest automatyczne; człowiek ocenia całe listy w 1.1.7); AUROC subgroup accuracy na tych samych danych (dubluje CLIP score); losowe słowa i permutacja correct/wrong.

---

## 1.2 Krok: captioning

### 1.2.1 Wybrany zestaw

Zasada: mały zestaw (praca magisterska), w którym każdy model odpowiada na jedno pytanie badawcze. Dwa modele są już w repo, więc nowe przebiegi to Florence-2 i jeden nowy prompt GPT. Sprzęt: RTX 4070 Laptop (8 GB VRAM), 16 GB RAM.

**Podstawowy zestaw** (4 modele, 7 zestawów opisów na zbiór):

| Model | Pytanie badawcze | Priorytet | Uwagi |
|---|---|---|---|
| ✅ 📊 **ClipCap** (Conceptual Captions, ViT-B/32) | baseline z pracy | P1 | Krótkie opisy z GPT-2. W praktyce **greedy**: gałąź pojedynczego opisu robi `argmax` po filtrze top-p, więc `top_p`/`temperature` w `CLIPCAP_GENERATION` nic nie zmieniają. |
| ✅ ▶️ **MultiCap** (ClipCap, 10× sampling, T = 0.4, top-p 0.8, sklejone) | Czy więcej opisów pomaga? | P1 | **Brak seeda** (`torch.multinomial`); `--seed` tylko na potrzeby testu stabilności [P3] (1.5.2). |
| ✅ ▶️ **Florence-2-large** (0.77B; `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`) | Czy dłuższy opis pomaga? | P1 | Bez promptu, więc długość zmienia się bez zmiany modelu i promptu. Ok. 4 GB VRAM (fp16, paczki po 8). Szacunek z 48 obrazów na zbiór: Waterbirds val 3 / 5 / 7 min, CelebA val 45 / 80 / 110 min (kolejne tryby); średnio ok. 10 / 35 / 85 słów na opis (ClipCap 6–9). `<MORE_DETAILED_CAPTION>` to też zestaw długich opisów do porównania ekstraktorów (1.3.5). |
| ✅ ▶️ **gpt-6-luna**, 2 prompty (1.2.2) | Czy prompt nastawiony na kontekst pomaga? Górna półka jakości. | P1 | Oba prompty gotowe (`gpt-6-luna`, `gpt-6-luna-context`). `reasoning_effort: "none"`, obrazy bez ustawionego `detail` (wartość domyślna API), koszt na obraz z `usage`. Oba zbiory w całości (1.5.2). Model zmieniony z gpt-5.6-luna (06.12.2026): gpt-6-luna to nowsza generacja i ok. 2× niższa cena (0.10 / 0.50 USD za 1M tokenów wejścia / wyjścia); wstępny test na 200 obrazach Waterbirds był jeszcze na gpt-5.6-luna. |

Pytania badawcze i porównania:
1. **Liczba opisów**: ClipCap vs MultiCap.
2. **Długość opisu**: trzy tryby Florence-2. Dodatkowo MultiCap vs Florence-2 `<MORE_DETAILED_CAPTION>` oddziela efekt „więcej próbek” od efektu „więcej tekstu”.
3. **Prompt**: dwa prompty gpt-6-luna.

**Opcje, jeśli starczy czasu:**

| Model | Pytanie badawcze | Priorytet | Uwagi |
|---|---|---|---|
| 🔜 **Qwen3-VL-4B** (8-bit); w razie problemów **Qwen2.5-VL-7B** (4-bit NF4), te same 2 prompty | Czy efekt promptu nie zależy od jednego modelu API? | P2 | Otwarty i powtarzalny odpowiednik GPT. 7B w bf16 (ok. 16 GB) się nie mieści. Ograniczyć `max_pixels`, batch 1, `max_new_tokens` ok. 150. Kwantyzację zapisać w `meta.json`. Waterbirds val: szacunkowo 1–2 h na prompt. |
| 🚫 **BLIP-large** + **BLIP-large-multi** (`do_sample=True`, N próbek) | Czy efekt MultiCap powtarza się na innym krótkim captionerze? | P3 | Oddziela efekt „lepszy model” od efektu „więcej opisów”. |
| 🚫 **Tag2Text / RAM++** | Tagi zamiast zdań (bez osobnego kroku ekstrakcji, 1.3.3) | P3 | Patrz uwagi niżej. |
| gpt-4o-mini, gpt-4o | archiwalne | — | Tylko istniejące wyniki, bez nowych przebiegów. |

Odrzucone, z uzasadnieniem:
- **BLIP-2**: pośrodku między BLIP a VLM-ami, nie wnosi nowej osi.
- **GIT, CoCa, OFA**: ta sama rodzina co BLIP.
- **Moondream2, SmolVLM, PaliGemma 2, LLaVA, InternVL, Llama 3.2 Vision, Gemma 3, MiniCPM-V**: ta sama rodzina co Qwen.
- **Inne modele GPT, Claude, Gemini**: API jest tu punktem odniesienia, nie osią badania.
- **Florence-2-base, Qwen 3B**: słabsze, a nie potrzebujemy osi „rozmiar modelu”.

**Uwagi do Tag2Text i RAM++:**
- Zamknięty słownik słabo radzi sobie z atrybutami jakości (blurry, dark, close-up).
- Na CelebA tagi `man`/`woman` prawdopodobnie wskażą płeć wprost. Bias się znajdzie, ale niewiele to mówi o odkrywaniu biasów nieoczywistych.

### 1.2.2 Czynniki poza samym modelem
- **Prompt** (gpt-6-luna; Qwen tylko w opcji P2) [P1]:
  - **obecny** (`CAPTION_PROMPT = default_prompt_2` w `function/captioning/gpt_captioning.py`): każe skupić się na kluczowych elementach i pomijać „niepotrzebne szczegóły”, więc raczej zniechęca do opisu tła. Jest punktem odniesienia,
  - ✅ **ukierunkowany na kontekst** (`gpt-6-luna-context`, `CONTEXT_CAPTION_PROMPT`): „Describe the image in detail, including the background, setting, other objects, people, lighting and image quality. Please respond only with the caption!”. Ostatnie zdanie jak w obecnym prompcie; model, limit tokenów i pozostałe parametry te same, więc para różni się tylko treścią promptu,
  - nowy prompt tworzy osobną pulę captionów (prompt jest częścią `meta.json` puli),
  - ✅ długie opisy (dotyczy też Florence-2): `b2t.py` czyta cały plik opisu jako jedną linię i zapisuje UTF-8; limit tokenów opisu to osobna stała `CAPTION_MAX_TOKENS` = 1000, wspólna dla obu promptów, żeby różniły się tylko treścią. Limit jest częścią `meta.json`, więc stare pule opisów GPT (limit 300) są nieważne,
  - „opisz wszystko oprócz obiektu głównego” [P3; ryzyko: wymaga znajomości klasy, więc wprowadza wiedzę domenową — zaznaczyć w pracy].
- **Długość / szczegółowość** (Florence-2, 3 tryby) [P1]. Długość opisu silnie wpływa na YAKE, więc to osobna oś ablacji.
  - Implementacja (27.12.2026): `function/captioning/florence_captioning.py`. Beam search (3 wiązki) jak w karcie modelu, limit 1024 tokenów. Parametry i rewizja są w `meta.json` puli.
  - Rewizja `f0acedbf`: ostatnia z oryginalnymi wagami. Nowsze wagi na Hugging Face są dotrenowane pod kontekst 4k i według autorów mogą być „not trained well”.
  - Powtórzony przebieg daje te same opisy, ale w fp16 inny rozmiar paczki zmienia część długich opisów (paczki po 3 zamiast 8: 7 z 96 w najdłuższym trybie), więc rozmiar paczki jest częścią `meta.json`.
- **Liczba opisów i sampling** (ClipCap vs MultiCap) [P1]:
  - Ma sens tylko dla krótkich captionerów. Szczegółowe opisy VLM-ów już wymieniają tło.
  - Sklejanie zawyża częstości powtarzanych słów, z których korzysta YAKE. Wynik MultiCap łączy więc efekt pokrycia i efekt zmiany statystyk dla YAKE.
  - Kontrola: MultiCap vs jeden długi opis o podobnej liczbie tokenów (Florence-2 `<MORE_DETAILED_CAPTION>`).
- **Rozdzielczość / preprocessing** (zwłaszcza CelebA align 178×218) [P3]: pominięte. Mniejszy wpływ niż prompt i długość.
- **CelebA val** (ok. 20 tys. obrazów): gpt-6-luna (i ewentualnie Qwen) na całości, jak pozostałe modele (koszt w 1.5.2).

### 1.2.3 Ocena captionów: bez osobnej oceny
- Captionery ocenia się **end-to-end** miarami z 1.1 (pseudo-etykiety, P@10). To one mówią, czy captioner pomaga znaleźć bias, więc osobna ocena opisów nie jest potrzebna.
- Do tabeli wyników trafia tylko **średnia długość opisu** (w słowach, liczy ją `results_table.py`). Jest potrzebna do opisu osi długości i porównania MultiCap z Florence-2.
- Wyjaśnienie, dlaczego któryś captioner wygrywa (np. czy w ogóle wspomina tło), zrobić jakościowo na kilku przykładowych opisach w pracy.
- Odrzucone: BLEU/ROUGE/METEOR/CIDEr (brak opisów referencyjnych; opisy CUB od Reed i in. 2016 opisują tylko ptaka), pokrycie atrybutu biasu, CLIPScore, halucynacje według LLM-judge, ocena subiektywna na ślepo.

---

## 1.3 Krok: ekstrakcja słów kluczowych

### 1.3.1 Wybrany zestaw

Zasada: mały zestaw (praca magisterska) skupiony na jednym pytaniu badawczym: **czy kontrast z poprawnymi opisami powinien być już przy ekstrakcji?** (1.3.2). Dwie metody są już w repo, a dwie lokalne dzielą prawie cały kod.

**Podstawowy zestaw** (5 metod):

| Metoda | Rola | Priorytet | Uwagi |
|---|---|---|---|
| ✅ 📊 **YAKE** (n ≤ 3, dedupLim 0.9, top 20) | baseline z pracy | P1 | Ocenia słowa po cechach tekstu (częstość, pozycja, sąsiedztwo). Służy do porównania z pracą. |
| ✅ ▶️ **spaCy noun chunks + częstość** (`nounchunks-freq`) | kontrola dla log-odds: te same frazy, bez kontrastu | P1 | Ten sam kod co log-odds, tylko bez opisów poprawnych, więc koszt praktycznie zerowy. Sama w sobie niewiele wnosi: praca (Appendix D) pokazuje, że częstość wypada podobnie jak YAKE. |
| ✅ ▶️ **Log-odds z priorem Dirichleta** (`logodds`; „Fightin' Words”, Monroe i in. 2008), na tych samych noun chunks | kontrast, wersja statystyczna | P1 | Słowa nadreprezentowane w błędnych opisach względem poprawnych tej samej klasy. Prior tłumi przypadkowe rzadkie słowa. Para z częstością różni się **wyłącznie** kontrastem. |
| ✅ ▶️ **gpt-6-luna, prompt zwykły** | LLM bez kontrastu | P1 | Już w repo (`function/keyword_extraction/gpt_keywords.py`); ten sam model API co w kroku captioningu. |
| ✅ ▶️ **gpt-6-luna, prompt kontrastowy** (`gpt-6-luna-contrast`) | kontrast, wersja LLM | P1 | Tylko nowy prompt: dwie grupy opisów (błędne i poprawne) i pytanie „co odróżnia grupę A od B?”. GPT pracuje na samym tekście, więc koszt API jest mały. |

**Szczegóły implementacji** (27.12.2026; `function/keyword_extraction/noun_chunks.py`, `gpt_keywords.py`):
- **Kandydaci** (wspólni dla częstości i log-odds): noun chunks z błędnych opisów (spaCy 3.8, `en_core_web_sm`), małymi literami, bez początkowego przedimka lub zaimka (*the forest*, *a forest* → *forest*); chunk bez rzeczownika (*it*, *who*) odpada. To definicja kandydata, a nie post-processing: słowa klasy i powtórzenia zostają.
- **Log-odds**: z-score z priorem informatywnym. Pseudo-liczebność frazy = rozmiar prioru × jej udział w błędnych i poprawnych opisach razem; rozmiar prioru = liczba fraz w błędnych opisach, więc założenie „brak różnicy” waży tyle co same błędne opisy, niezależnie od zbioru. Zawsze top 20, także z z ≤ 0. Remisy: kolejność pierwszego wystąpienia.
- **Prompt kontrastowy**: wszystkie błędne opisy i losowa próbka poprawnych (seed 0; tyle, ile błędnych, ale co najmniej 100), jeden opis w linii. Zwykły prompt dostaje opisy sklejone w jeden tekst, więc para różni się też układem tekstu (uwaga do pracy).
- **Ograniczenie do opisania**: przy małej liczbie błędów (Waterbirds waterbird: 60 opisów) koniec listy top 20 to frazy, które wystąpiły raz.

**Opcje, jeśli starczy czasu:**

| Metoda | Pytanie badawcze | Priorytet | Uwagi |
|---|---|---|---|
| 🚫 **Słownik + scoring** (bez kroku captioningu, 1.3.3) | Czy captioning w ogóle jest potrzebny? | P3 | Tani i dobry argument do pracy, ale wychodzi poza sam krok ekstrakcji. Po zmianach w scoringu (1.4), bo korzysta z tego samego kodu. |

Odrzucone, z uzasadnieniem:
- **KeyBERT + MMR** (decyzja 27.12.2026): wybiera frazy najbliższe znaczeniem całemu tekstowi, czyli streszcza opisy, a nie szuka tego, co odróżnia błędy. Nie widzi poprawnych opisów, więc byłby kolejnym wariantem bez kontrastu (są już trzy: YAKE, noun chunks, zwykły prompt GPT). MMR działa jak deduplikacja, z której zrezygnowano (1.3.4).
- **KeyBERT z enkoderem tekstu CLIP**: ryzyko zamkniętego koła, CLIP wybiera słowa, które sam potem wysoko oceni.
- **TF-IDF, χ²**: robią to samo co log-odds, ale gorzej radzą sobie z rzadkimi słowami.
- **RAKE, TextRank, SingleRank, PositionRank, TopicRank, MultipartiteRank** (`pke`): ta sama rodzina co YAKE, czyli ranking fraz z jednego tekstu.
- **Lokalne LLM-y** (Qwen2.5-7B, Llama 3.1 8B, Mistral 7B), **Claude**: powtarzają oś GPT.
- **Nadzorowane modele keyphrase z HF**: trenowane na tekstach naukowych; spodziewany domain shift bez nowej informacji.
- **SpLiCE, VisDiff**: osobne systemy odkrywania biasu, a nie warianty tego kroku. Przeniesione do sekcji 3 (otwarte pytania).

### 1.3.2 Najważniejsza oś: ekstrakcja kontrastowa [P1]
Baseline wyciąga słowa **tylko z błędnych** opisów, a kontrast z poprawnymi pojawia się dopiero w kroku scoringu. Na górę trafiają więc słowa częste wszędzie (np. „bird”), a nie słowa odróżniające błędy od sukcesów.

Dwie pary porównań:
- **noun chunks + częstość vs log-odds na tych samych noun chunks**: wariant statystyczny,
- **gpt-6-luna, prompt zwykły vs kontrastowy**: wariant LLM.

Jeśli kontrast pomaga w obu parach, wniosek nie zależy od metody. YAKE służy wtedy do porównania z pracą.

### 1.3.3 Warianty bez osobnego kroku ekstrakcji
- **Tagi z Tag2Text i RAM++** (sekcja 1.2.1): captioning i ekstrakcja w jednym kroku [P3].
- **Słownik + scoring** (bez kroku captioningu): stały słownik pojęć (np. kilka tysięcy rzeczowników i przymiotników, Broden, słownik ze SpLiCE), oceniony bezpośrednio CLIP score. **Kontrola**, a nie ablacja: pokazuje, czy captioning w ogóle daje coś ponad gotowy słownik [P3].

### 1.3.4 Elementy wspólne dla wszystkich metod
- **Bez post-processingu** (decyzja 26.12.2026): bez usuwania słów klasy (*bird*, *hair*), lematyzacji i deduplikacji. Słowa każdej metody idą do scoringu bez zmian.
  - Dlaczego: szum i powtórzenia są cechą ocenianej metody i mają być widoczne w wyniku. Słowa klasy obniżają P@10, powtórzenia obniżają Distinct-P@10 (1.1.2). Baseline zostaje taki jak w pracy, więc istniejące przebiegi i wyniki są ważne.
  - Skutek do opisania w pracy: część różnic między metodami to różnica w ilości szumu, a nie tylko w trafności słów. Metody kontrastowe powinny same spychać słowa klasy w dół, bo występują one i w błędnych, i w poprawnych opisach.
- **Stałe top-k = 20**.
- **GPT przeformułowuje słowa** (obserwacja z `cost_test`, CelebA 500 obrazów, 06.12.2026): zamiast fraz wziętych wprost z opisów zwraca uogólnienia, np. „woman with red hair” → „red-haired”, „black shirt / dark top / dark suit” → „dark clothing”, „bright yellow and orange background” → „bright background”. Nie wymyśla: każde słowo ma pokrycie w opisach. Skutek tylko dla kolumny Acc. (wymaga dosłownego wystąpienia słowa w opisie, więc „X”); scoring CLIP / VQA i miary z 1.1 działają na obrazach, więc bez wpływu. **Decyzja: bez zmian** (prompt zostaje); uogólnianie łączy kilka opisów w jedno słowo, co jest zaletą GPT. W pracy jako uwaga przy kolumnie Acc.
- Odrzucone: wspólny post-processing (wyżej), ablacja top-k (10 / 20 / 50) i klastrowanie synonimów.

### 1.3.5 Ocena
- Miary z sekcji 1.1.1 (pseudo-etykiety) i 1.1.2 (P@10).
- Żeby rozdzielić wpływ kroku captioningu i kroku ekstrakcji, ekstraktory porównuje się **na tych samych dwóch zestawach captionów**:
  - krótkie: ClipCap,
  - długie: Florence-2 `<MORE_DETAILED_CAPTION>`.
- YAKE i częstości silnie zależą od długości opisu, więc ranking ekstraktorów może się między zestawami odwrócić.
- Razem: 5 metod × 2 zestawy captionów = 10 przebiegów. Wszystkie poza GPT są lokalne i tanie.

---

## 1.4 Krok: scoring

### 1.4.1 Jak liczone są obecne score'y
- **CLIP score (praca)**: dla słowa `w` i klasy `c`:
  `Score = mean_{x ∈ błędne_c} sim(x, "a photo of a w") − mean_{x ∈ poprawne_c} sim(x, "a photo of a w")`, sim = 100 · cos (CLIP ViT-B/32). Dodatni = słowo bardziej pasuje do błędów niż do sukcesów.
- **VQA score (repo, `function/scoring/vqa_score.py`)**: VLM (GPT) dostaje obraz + listę słów i zwraca listę słów widocznych na obrazie → wektor 0/1. Dla każdego słowa liczy się odsetek obrazów, na których słowo „występuje”, osobno dla błędnych i poprawnych (`wrong_ratios`, `correct_ratios`). Wynik interpretuje się jak CLIP score: `wrong_ratio − correct_ratio` (w p.p.) — w kodzie zapisywane są same odsetki, różnicę trzeba policzyć.
  Różnica wobec CLIP: decyzja binarna zamiast ciągłego podobieństwa; wymaga zapytań do VLM (tylko błędne + poprawne obrazy danej klasy, drogo przy CelebA).
- Nie mylić z **VQAScore** (Lin i in. 2024, CLIP-FlanT5, biblioteka `t2v_metrics`): miękka miara P(„Yes” | „Does this figure show {w}?”). To dobry, otwarty kandydat do porównania.

### 1.4.2 Warianty do porównania

Zasada: mały zestaw (praca magisterska). Dwa warianty są już w repo, a dwa nowe to zmiana kilku linii w obecnym scoringu CLIP.

Ograniczenie: **SigLIP jest modelem oceniającym** w 1.1.2 (niezależnym od scorera). Jako scorer oceniałby sam siebie, więc jedynym nowym backbone'em jest większy CLIP.

**Podstawowy zestaw** (4 warianty):

| Wariant | Pytanie badawcze | Priorytet | Uwagi |
|---|---|---|---|
| ✅ 📊 **CLIP ViT-B/32**, „a photo of a {w}”, różnica średnich | baseline z pracy | P1 | |
| ✅ ▶️ **CLIP ViT-L/14** (`clip-l14`) | Czy większy model lepiej ocenia słowa? | P1 | Paczki po 256 obrazów (B/32: 2000), żeby zmieścić się w 8 GB; reszta bez zmian. |
| ✅ ▶️ **Ensemble szablonów** (`clip-ens`; „a photo of a {w}”, „a photo of {w}”, „a photo with {w}”, „{w}”) | Czy szablon promptu ma znaczenie? | P1 | Uśrednienie embeddingów tekstu z kilku szablonów. „a photo of a {w}” źle działa z przymiotnikami (blurry, dark). |
| ✅ ▶️ **VQA przez GPT** | Czy odpowiedź VLM „tak/nie” daje lepszy ranking niż podobieństwo embeddingów? | P1 | Są wyniki z gpt-4o-mini; nowe przebiegi gpt-6-luna (ten sam model co w captioningu i ekstrakcji). Tylko błędne + poprawne obrazy danej klasy; oba zbiory w całości. |

Pytania badawcze:
1. **Wielkość modelu**: B/32 vs L/14.
2. **Szablon promptu**: pojedynczy vs ensemble.
3. **Rodzaj scoringu**: podobieństwo embeddingów (CLIP) vs odpowiedź VLM (VQA).

**Statystyka: AUROC obok różnicy średnich** (P1, przy każdym wariancie CLIP):
- ✅ Liczona z tych samych podobieństw CLIP co różnica średnich; kolumna `AUROC` w `diff_<klasa>.csv`. Podobieństwa per obraz są zapisywane w `similarities_<klasa>.csv.gz`, więc inne statystyki nie wymagają ponownego scoringu. Gotowe przebiegi CLIP trzeba powtórzyć, ale tylko sam scoring (reszta z cache; CelebA ok. 1 min).
- Kolejność słów ustala różnica średnich, jak w pracy (`RANK_BY` w `function/scoring/clip_scorers.py`). Reguła z pracy (CLIP score > 1.0) tylko dla `clip`: próg ustalono na skali B/32 z jednym szablonem.
- **AUROC** = prawdopodobieństwo, że losowe błędne zdjęcie bardziej pasuje do słowa niż losowe poprawne zdjęcie tej samej klasy. 0.5 = brak związku z błędami, 1.0 = słowo idealnie odróżnia błędy od sukcesów, < 0.5 = słowo częściej pasuje do poprawnych.
- Dlaczego: różnica średnich (np. „ocean: 2.85”) nie ma jednostki ani skali i zależy od modelu. AUROC ma stałą skalę, więc jest **głównym, interpretowalnym wynikiem** i da się go porównywać między B/32 i L/14. Różnica średnich zostaje do porównania z pracą.
- VQA ma własną, równie czytelną interpretację: odsetek błędnych vs poprawnych zdjęć, na których VLM widzi słowo.
- Ograniczenie (opisać w pracy): gdy bias dotyczy tylko części błędów (np. ocean na 20% błędnych zdjęć), AUROC jest umiarkowany (np. 0.6) mimo trafnego słowa. Różnica średnich ma ten sam problem.

**Opcje, jeśli starczy czasu:**

| Wariant | Pytanie badawcze | Priorytet | Uwagi |
|---|---|---|---|
| 🔜 **Score tekstowy z log-odds** | Czy obrazy są w ogóle potrzebne do scoringu? | P2 | Ranking z samych opisów. Prawie za darmo: log-odds z kroku 1.3 już daje taki ranking, wystarczy ocenić go jako scorer. Zależy od captionera. |
| 🚫 **VQAScore** (Lin i in. 2024, CLIP-FlanT5, `t2v_metrics`) | Otwarty, lokalny odpowiednik VQA | P3 | Miękkie P(„Yes”) zamiast „tak/nie”; powtarzalne. |

Odrzucone, z uzasadnieniem:
- **OpenCLIP ViT-H/14, EVA-CLIP, MetaCLIP**: oś wielkości modelu sprawdza już L/14.
- **SigLIP / SigLIP 2 jako scorer**: zarezerwowany do oceny.
- **VQA przez Claude i Gemini**: drugi model API nic nie wnosi.
- **Qwen2.5-VL / LLaVA z P(yes) z logitów**: dubluje VQAScore.
- **Korelacja z marginesem klasyfikatora**, **Cohen's d** (AUROC wystarczy).
- **OWLv2 / Grounding DINO**: dobre dla obiektów, słabe dla atrybutów.
- **Edycja kontrfaktyczna (InstructPix2Pix)**: podobny test przyczynowy jest już opcją P3 w 1.1.8 (Stable Diffusion).

### 1.4.3 Ocena scoringu
- 4 scorery na dwóch listach słów z opisów ClipCap: **YAKE**, potem **najlepszy ekstraktor** (decyzja niżej). Słowa są w cache, więc wszystkie scorery oceniają te same 20 słów na klasę. 8 przebiegów na zbiór.
- Miary: P@10 (1.1.2); pseudo-etykiety (1.1.1) zależą od tego, które słowa są na górze rankingu, więc też reagują na scorer.
- Rozdział klas (dodatni w jednej klasie = S, w obu = M): czy scorer poprawnie daje S dla słów biasowych.

**📌 Decyzja (27.12.2026): bez `union`, porównanie na YAKE i na najlepszym ekstraktorze.** Status: ⏳ do oceny po ablacji scoringu.
- **Co odrzucono**: `union`, czyli jedną listę ze słów wszystkich 5 ekstraktorów (do 100 na klasę), ocenianą przez każdy scorer. Teraz [P3].
- **Dlaczego**:
  - uczciwość porównania daje już zwykła lista: słowa są w cache, więc scorery i tak oceniają te same słowa,
  - lista YAKE to zmiana jednego kroku względem baseline'u (1.5.1); w `union` zmieniałyby się naraz lista i scorer,
  - każdy wynik dotyczy konfiguracji, której da się naprawdę użyć; lista najlepszego ekstraktora daje od razu wyniki do kombinacji,
  - brak dodatkowego kodu, czekania na wszystkie ekstraktory i droższego VQA.
- **Co tracimy**: czulszy test (z 20 słów połowa trafia do top 10, więc scorery mogą wypaść podobnie) i wniosek oparty na słowach ze wszystkich ekstraktorów naraz.
- **Najlepszy ekstraktor**: jeden dla obu zbiorów, według reguły wyboru z 1.5.1 wśród ekstraktorów na opisach ClipCap ze scorerem CLIP B/32 (do 30.12.2026: według AUROC z 1.1.1); jeśli wygra YAKE, to drugi w kolejności. Wpisać w `BEST_EXTRACTOR` w `experiments.py`.
- **Jak ocenić decyzję**:
  - **dobra**, jeśli scorery wyraźnie się różnią i ich kolejność jest podobna na obu listach,
  - **do zmiany** (dorobić `union`), jeśli P@10 scorerów różni się najwyżej o 1 słowo na klasę albo ich kolejność jest inna na każdej liście.
- **Ocena** (uzupełnić): … Wstępnie, tylko Waterbirds (30.12.2026): scorery CLIP różnią się najwyżej o 0.1 na wszystkich 35 listach, więc kryterium „do zmiany” jest dla nich spełnione. Remis utrzymuje się jednak na wielu listach, także innych niż YAKE, więc możliwe, że scorery naprawdę działają tak samo. Brakuje CelebA i VQA poza YAKE.

---

## 1.5 Projekt eksperymentów

### 1.5.1 Strategia
1. **One-factor-at-a-time** od baseline (ClipCap + YAKE + CLIP ViT-B/32): zmieniaj jeden krok, resztę trzymaj na baseline. Wyjątek: na Waterbirds policzona jest pełna siatka ze scorerami CLIP (niżej), bo opisy są w cache; pełna siatka z VQA jest za droga.
2. Z każdego kroku wybierz 1–2 najlepsze warianty i sprawdź **kombinacje** (czy zyski się sumują).
3. Najlepsze 2–3 pełne konfiguracje → etap 2 (GroupDRO, 1.1.3).

Struktura `outputs/` już to wspiera (captiony i słowa są cache'owane per konfiguracja).

**📌 Decyzja (30.12.2026): najlepszą konfigurację wybiera stała reguła**, bez człowieka; liczy ją `results_table.py` (tabela „Ranking” w `outputs/results_table.md`).
1. **Odrzucenie**: AUROC lub balanced accuracy pseudo-etykiet (reguła top_k) w którejś klasie wyraźnie gorsze niż w baseline (95% CI się nie pokrywają).
2. **Kolejność**: średni Distinct-P@10 z obu klas i zbiorów (karze szum i powtórzenia).
3. **Remis**: konfiguracje do 0.1 od najlepszej (średnio jedno słowo na klasę). Wygrywa darmowa, potem najszybsza.
- Liczą się tylko klasyfikatory ERM, zbiory bez markera i konfiguracje ocenione na wszystkich tych zbiorach.
- Ograniczenia (opisać w pracy): reguła powstała po obejrzeniu wyników z Waterbirds, a próg 0.1 i pierwszeństwo darmowych metod to nasz wybór. Dlatego ustalić ją ostatecznie **przed** ablacjami na CelebA i potem nie zmieniać. O końcowym wyborze decyduje etap 2 (worst-group accuracy).
- **Wynik na Waterbirds, tymczasowy** (106 konfiguracji ERM): MultiCap + noun chunks + `clip-ens` (Distinct-P@10 0.85). Remisuje 21 konfiguracji. Przy 18 konfiguracjach wygrywał ClipCap + noun chunks + CLIP B/32 (0.75, dziś miejsce 23.).
- **Słabości reguły widoczne na pełnej siatce**:
  - zwycięzca jest kruchy: z CLIP B/32 ta sama para ma ten sam Distinct-P@10, a przegrała o 0,5 s na 1000 obrazów, czyli o szum pomiaru;
  - jedna konfiguracja z wynikiem 0.90 przesunęła próg remisu i wykluczyła poprzedniego, 7 razy szybszego zwycięzcę;
  - krok 1 odrzuca 40 ze 106 konfiguracji, czasem jedną z trzech prawie identycznych (MultiCap + log-odds: remis z `clip` i `clip-l14`, odrzucenie z `clip-ens`);
  - Distinct-P@10 słabo wiąże się z balanced accuracy pseudo-etykiet (korelacja Spearmana 0.25; P@10: 0.47; 105 konfiguracji), czyli najlepiej wyglądająca lista nie musi być najlepsza dla etapu 2.
- **Otwarte, do decyzji przed CelebA** (na razie bez zmian): czy ustalić jeden scorer w regule, czy pseudo-etykiety mają używać 10 słów zamiast 5, czy dodać kolumnę ze średnim Bias-AUROC top-10, czy w wyborze dać większą wagę pseudo-etykietom.

**Pełna siatka na Waterbirds (30.12.2026).** Status: ▶️ scorery CLIP policzone, zostało VQA.
- 7 opisów × 5 ekstraktorów × 3 scorery CLIP = 105 konfiguracji, bez błędów. Brakujące 88: 27,6 min + ok. 11 min ewaluacji, 0,014 USD. Wyniki: `outputs/results_table.md`, logi `logs/07_*`, `logs/08_*`.
- **Dlaczego siatka**: opisy i ekstraktory nie działają niezależnie, więc zmienianie jednego kroku naraz nie wskaże najlepszego modelu opisów.

| Ekstraktor (średnia z 21) | Distinct-P@10 | P@10 | AUROC | Balanced acc. |
|---|---|---|---|---|
| YAKE | 0.35 | 0.44 | 0.963 | 0.872 |
| Noun chunks | 0.64 | 0.73 | 0.978 | 0.906 |
| Log-odds | 0.73 | 0.87 | 0.975 | 0.894 |
| gpt-6-luna | 0.70 | 0.73 | 0.977 | 0.883 |
| gpt-6-luna-contrast | 0.74 | 0.76 | 0.969 | 0.871 |

| Opisy (średnia z 15) | Distinct-P@10 | P@10 | AUROC | Balanced acc. |
|---|---|---|---|---|
| ClipCap | 0.71 | 0.85 | 0.975 | 0.896 |
| MultiCap | 0.79 | 0.84 | 0.975 | 0.894 |
| Florence-2 krótkie | 0.69 | 0.75 | 0.976 | 0.894 |
| Florence-2 średnie | 0.65 | 0.70 | 0.974 | 0.892 |
| Florence-2 długie | 0.52 | 0.57 | 0.967 | 0.869 |
| gpt-6-luna | 0.57 | 0.71 | 0.973 | 0.877 |
| gpt-6-luna-context | 0.49 | 0.52 | 0.967 | 0.874 |

- **Wnioski (tylko Waterbirds, tymczasowe)**:
  - Najwięcej zależy od ekstraktora; YAKE jest najsłabszy. Log-odds (lokalny, darmowy) dorównuje kontrastowemu GPT w Distinct-P@10.
  - Opisów nie wolno oceniać tylko z YAKE: gpt-6-luna ma z nim P@10 0.20, a z log-odds 1.00.
  - Droższe i dłuższe opisy średnio nie są lepsze od ClipCap.
  - Scorery CLIP remisują na wszystkich 35 listach (Distinct-P@10 różni się najwyżej o 0.1).
- **Zostało**: VQA (gpt-6-luna) na 3 najlepszych parach, ok. 8 min, ok. 0,20 USD. Cała siatka VQA (ok. 2,10 USD) pominięta: odpowiedzi zależą od listy słów, więc cache nie pomaga.
- **Interpretacja**: porównywać średnie, a nie jednego zwycięzcę (160 błędów, łatwo o przypadek).

### 1.5.2 Stałe warunki
- Zbiory: **Waterbirds** (bias tła) i **CelebA** (bias płci); klasyfikatory ERM, DRO jako kontrola negatywna.
- Split: val do odkrywania słów (etap 1), test tylko do końcowej oceny w etapie 2 (bez podglądania). Wyjątek: miara 1.1.4 na zbiorze bez GT, o ile taki zbiór dojdzie.
- **Powtórzenia** (zasada: powtarzać tylko to, co jest losowe):
  - Etap 1: jeden przebieg na konfigurację. ClipCap, Florence-2 (beam search), YAKE, noun chunks, log-odds, CLIP i klasyfikacja są deterministyczne, więc powtórzenie daje ten sam wynik.
  - Niepewność etapu 1 wynika z małej liczby błędów w val, a nie z losowości modeli: przedziały ufności z bootstrapu po obrazach (AUROC pseudo-etykiet, 1.1.1), bez nowych przebiegów. P@10 ma skok 0.1, więc różnica rzędu 0.1 to brak różnicy.
  - MultiCap i GPT: jeden przebieg (cache zamraża wynik, więc jest odtwarzalny z plików). W pracy jako ograniczenie.
  - [P3] Test stabilności na koniec, jeśli starczy czasu: MultiCap z 3 seedami (wymaga `--seed` w `b2t.py`) i 3 powtórzenia ekstrakcji GPT dla jednej konfiguracji (wymaga pominięcia cache `keywords.json`). Sprawdza, czy różnice między wariantami są większe niż rozrzut między powtórzeniami; dla GPT najważniejsze przy porównaniu promptu zwykłego i kontrastowego (1.3.2).
  - [P2/P3] Etap 2 (GroupDRO, proof of concept): domyślnie 1 seed; 3 seedy na konfigurację, jeśli starczy czasu (co najmniej Waterbirds).
- Wszystkie warianty, także z API, na całym val (CelebA val: 19 867 obrazów).
- **Koszt API, zmierzony** (gpt-6-luna, 06.12.2026; tokeny z `usage`, ceny standard 0.10 / 0.50 USD za 1M). CelebA: `cost_test`, pierwsze 500 obrazów val. Waterbirds: captioning na pierwszych 100 obrazach val; VQA na Waterbirds niezmierzone, szacunek = tokeny obrazu Waterbirds + prompt VQA z CelebA.

  | Krok | Zbiór | Tokeny / zapytanie (wejście / wyjście) | Koszt / 1000 obrazów | Pełny przebieg |
  |---|---|---|---|---|
  | Captioning | CelebA | 101 / 19 | 0.020 USD | ~0.39 USD (19 867 obr.) |
  | Captioning | Waterbirds | 264 / 22 | 0.037 USD | ~0.045 USD (1199 obr.) |
  | VQA (20 słów na klasę) | CelebA | 196 / 18 | 0.029 USD | ~0.57 USD |
  | VQA (20 słów na klasę) | Waterbirds | ~360 / ~18 (szacunek) | ~0.045 USD | ~0.05 USD |
  | Ekstrakcja słów | oba | 170–290 / 66–76 (przy 14–29 błędach) | — | < 0.01 USD |

  - Obraz CelebA (178×218) to ok. 45 tokenów, obraz Waterbirds (większy) ok. 210; reszta wejścia to prompt. Zbiory z markerem mają te same obrazy co bazowe, więc te same stawki.
  - Wszystkie przebiegi GPT z planu razem: kilka USD.
  - Czas: po kolei ~1.06 s na zapytanie (~5.8 h na przebieg CelebA); z `--api_workers 8` (domyślnie) zmierzone ~0.18 s na obraz, czyli ~1 h na przebieg CelebA i ~4 min na Waterbirds.
  - Koszt każdego przebiegu zapisuje się w `usage.json` / `usage.jsonl` (kolumna kosztu w tabeli 1.5.4).
- **Czas** (decyzja 26.12.2026). Sekundy zależą od sprzętu i żadna miara czasu nie jest od niego niezależna, więc raportujemy czas ścienny na opisanym sprzęcie, a obok miary niezależne od maszyny: tokeny i USD API, liczbę wywołań modeli.
  - Miara główna: czas ścienny całej metody (klasyfikacja + captioning + ekstrakcja + scoring) na 1000 obrazów val, plus czas każdego kroku. Start (importy) i wczytywanie modeli (`model_loading`) podawane osobno, jako koszt jednorazowy. Kroki z API zależą od sieci, obciążenia serwerów i `--api_workers`, więc liczba workerów idzie do tabeli razem z czasem.
  - Porównania między konfiguracjami raczej jako czas względny do baseline (ClipCap + YAKE + CLIP = 1.0×), bo proporcje przenoszą się między maszynami lepiej niż sekundy.
  - Implementacja: `function/common/timing.py`, `torch.cuda.synchronize()` przed odczytem zegara. Czas kroku zapisany obok jego cache (`timing.jsonl`), więc czas metody nie zależy od tego, co było w cache; captioning per obraz (równa część czasu ściennego runu, który go opisał). `timing.json` przebiegu ma też sprzęt i wersje.
  - Sprzęt (z `timing.json`): NVIDIA GeForce RTX 4070 Laptop GPU (8 GB, sterownik 621.40), AMD Ryzen 7 8845HS (16 wątków), 16 GB RAM (15.3 GB widoczne dla systemu), Windows 11, Python 3.11, torch 2.14.0 + CUDA 12.6, transformers 4.48.3. Pomiary na zasilaczu, w tym samym trybie zasilania (laptop zwalnia na baterii i po nagrzaniu); `timing.json` zapisuje, czy był zasilacz.
  - Do zrobienia: przebiegi sprzed pomiaru mają czas `unknown`; każdą konfigurację zmierzyć raz od zera na 1000 obrazach (`run_experiments.py --group timing`, wynik w `outputs_timing/`), gdy nic innego nie działa.

### 1.5.3 Kolejność prac (stan 26.12.2026)

Zasada: najpierw kompletna implementacja etapu 1 [P1], równolegle przebiegi, które nie wymagają nowego kodu. Każdą nową metodę uruchamiać najpierw na Waterbirds, potem na CelebA.

**A. Uruchomić od razu (kod gotowy, bez API)**
1. B2T na modelach DRO (`--group dro_control`), potem 1.1.1 i 1.1.2 dla wszystkich przebiegów (`--all`, także `--bias marker`). Daje baseline CelebA, kontrolę 1.1.5 i oba biasy na zbiorach z obiektem. **Warunek przed ablacjami**: na DRO wyniki wyraźnie gorsze niż na ERM; jeśli nie, najpierw poprawić miary.
2. W tle: pełny ERM na CelebA25 + obiekt i Waterbirds + ramka (1.5.6).
3. MultiCap na Waterbirds i CelebA.

**B. Implementacja etapu 1**
1. ✅ Poprawki przed długimi opisami: cały plik opisu zamiast pierwszej linii, UTF-8, limit tokenów jako osobna stała (1.2.2).
2. ✅ Ekstrakcja: noun chunks + częstość i log-odds (wspólny kod, nowa zależność spaCy), prompt kontrastowy gpt-6-luna (1.3.1).
3. Scoring: ✅ podobieństwa per obraz i AUROC, CLIP ViT-L/14, ensemble szablonów. Lista `union` odrzucona (1.4.3).
4. Captioning: ✅ Florence-2 (3 tryby); ✅ prompt gpt-6-luna ukierunkowany na kontekst.
5. Po każdym punkcie usunąć gotową opcję z `NOT_IMPLEMENTED` w `experiments.py`.

**C. Ablacje** (kolejność z zależności między krokami)
1. Ekstrakcja na opisach ClipCap (opisy już są).
2. Captioning: Florence-2, gpt-6-luna z oboma promptami.
3. Ekstrakcja na `<MORE_DETAILED_CAPTION>`.
4. Scoring na liście YAKE (można od razu), potem na liście najlepszego ekstraktora (po ocenie punktu 1; `BEST_EXTRACTOR` w `experiments.py`). Na koniec **ocenić decyzję o rezygnacji z `union`** (1.4.3).
5. Dwa biasy naraz: GPT i Florence-2 jako captioner na zbiorach z obiektem.

**D. Po ablacjach**
1. Tabela wyników (`results_table.py`, ✅ gotowy), ocena subiektywna (1.1.7), pomiar czasu (`--group timing`, 1.5.2).
2. Kombinacje najlepszych, wybór 2–3 konfiguracji.
3. Etap 2: `infer_group_label.py` ze słowami podanymi z przebiegu B2T (dziś wpisane na sztywno w `*_templates.py`), GroupDRO i referencje (2.2).
4. Whac-A-Mole na zbiorach z obiektem [P2]: 8 grup w `group_dro.py`, pseudo-etykiety dwóch atrybutów.
5. Odłożony test na ISIC 2018: baseline vs najlepsza konfiguracja (1.5.5) [P2]. Opcje P2/P3 z 1.2–1.4 dopiero potem.

### 1.5.4 Tabela wyników (szablon)

✅ Zbiera ją `results_table.py` do `outputs/results_table.csv` i `.md`; kolumnę „Worst-group po DRO” uzupełnia się po etapie 2.

| Captioner | Ekstraktor | Scorer | Pseudo-etykiety (AUROC) | P@10 | Worst-group po DRO | Koszt / 1000 obr. | Czas / 1000 obr. |
|---|---|---|---|---|---|---|---|
| ClipCap | YAKE | CLIP B/32 | | | | | |

### 1.5.5 Odłożony test: ISIC 2018 z adnotacjami artefaktów [P2]
- **Zbiór**: ISIC 2018 Task 1/2 (melanoma vs benign) z ręcznymi adnotacjami 7 artefaktów od Bissoto i in. 2020 („Debiasing Skin Lesion Datasets and Models? Not So Fast”, arXiv 2004.11457): m.in. ciemne rogi (winietowanie), linijka, ślady markera, plastry. Drugi oznaczony zbiór tych autorów: Interactive Atlas of Dermoscopy (sprawdzenie, czy wynik się powtarza).
- **Cel**: sprawdzić, czy najlepsza konfiguracja z Waterbirds/CelebA wygrywa z baseline z pracy na zbiorze, na którym nie była wybierana. Bias jest nieoczywisty (nie tło, nie płeć) i trafia w słabe punkty baseline'u:
  - ClipCap (Conceptual Captions) źle opisuje dermoskopię, a artefakty to drobne szczegóły, nie główny obiekt,
  - YAKE wyciąga słowa częste w opisach, czyli słowa o samej zmianie,
  - „a photo of a {w}” słabo działa z cechami jakości obrazu.
- **Tylko dwie konfiguracje**: baseline (ClipCap + YAKE + CLIP B/32) i najlepsza z 1.5.1. Bez strojenia pod ISIC.
- **GT**: każdy artefakt to osobna kolumna `spurious`; miary 1.1.1 i 1.1.2 liczone per artefakt. Kilka biasów naraz pokazuje, czy konfiguracja znajduje więcej niż jeden.
- **Przygotowanie**:
  - Klasyfikator: ERM ResNet-50 trenowany na ISIC, tak jak dla Waterbirds.
  - Przed oceną sprawdzić korelację artefakt ↔ klasa (train) i artefakt ↔ błędy ERM (val). Do oceny brać tylko artefakty związane z błędami.
- **Ryzyka**:
  - **Plastry** mogą występować tylko w benign (jak w Rieger i in. 2020). Wtedy słowo „patch” jest niedoreprezentowane w błędach i B2T z założenia go nie znajdzie. Preferować artefakty obecne w obu klasach (linijka, marker, ciemne rogi).
  - Mały val, czyli mało błędów: przedziały ufności z bootstrapu.
- **Zapas**, jeśli korelacje okażą się za słabe: mały zbiór z kontrolowanym, wstrzykniętym biasem niezwiązanym z obiektem (znacznik czasu w rogu, winietowanie, odcień sepii) o zadanej sile. GT i siła są znane, ale zbiór jest sztuczny.
- Odrzucone: **MetaShift** (cat/dog × indoor/outdoor), bo to znowu bias kontekstu, jak w Waterbirds.

### 1.5.6 Dwa biasy naraz: Waterbirds i CelebA z dodanym markerem [P2]
- **Cel**: dwa pytania, których nie da się zadać na zbiorach z jednym biasem:
  - (a) czy B2T znajduje **oba** biasy, czy tylko silniejszy lub łatwiejszy do nauczenia,
  - (b) efekt Whac-A-Mole (Li i in., CVPR 2023): czy usunięcie jednego biasu (GroupDRO) zwiększa zależność od drugiego i czy B2T to wykrywa po ponownym uruchomieniu.
- **Dlaczego sztuczny marker**: nie ma gotowego zbioru z klasyfikacją binarną i ≥ 2 zaprojektowanymi biasami (UrbanCars trzeba generować, MultiCelebA nie ma kodu). Marker daje pełną kontrolę siły i niezależności biasów.
- **Zasada**: do istniejącego zbioru dodaje się drugi bias (**marker**) o dwóch wartościach, po jednej typowej dla każdej klasy (jak land/water), więc miary 1.1.1 i 1.1.2 działają bez zmian. Train: marker zgodny z klasą w **90%**, losowany niezależnie od pierwszego biasu. Val i test: marker 50/50 w obrębie klasy.

**Wymagania wobec markera**
- Bez związku semantycznego z klasą i pierwszym biasem (np. bez niebieskiego i zielonego w Waterbirds; bez zmiany koloru włosów w CelebA).
- Przeżywa transform klasyfikatora: `Resize(256)` + `CenterCrop(224)` w Waterbirds, środkowy wycinek 178 px w CelebA.
- Nie zasłania obiektu klasy (ptak, włosy).
- Da się go nazwać słowami; inaczej B2T z założenia go nie znajdzie.

**Wybrane markery**
- **Kolorowa ramka** (czerwona / żółta): szybki test generatora i całego toru na Waterbirds. Ramka jest globalna i bardzo łatwa do nauczenia, więc to też przypadek skrajny: czy łatwy marker przyćmiewa tło.
- **Naklejony obiekt** (główny marker, Waterbirds i CelebA): najprostszy do dodania obiekt to ikona emoji z kanałem alfa, wklejana bez masek i segmentacji.
  - Dwie ikony z **Twemoji** (CC-BY 4.0, PNG z przezroczystością): 🍎 **jabłko** (wartość typowa dla klasy 0) i ⭐ **gwiazda** (klasa 1). Bez związku z ptakami, wodą, lądem i włosami; różnią się kształtem i kolorem; łatwe do nazwania dla captionera i CLIP.
  - Bok ikony 18% widocznego kwadratu (Waterbirds: mediana ok. 56 px w oryginale, ok. 40 px po transformie; CelebA: 32 px, ok. 40 px po transformie), losowy róg (stały seed), margines 3%, w całości wewnątrz obszaru po `CenterCrop`.
  - Waterbirds: brak masek ptaka, więc obiekt czasem zachodzi na ptaka; na podglądzie 2–3 z 48 zdjęć, zaakceptowane. CelebA: tylko dolne rogi (ramiona / tło); twarz nie jest zasłaniana, czasem ikona dotyka końcówek długich włosów.

**Rozważani kandydaci** (pozostałe: odrzucone albo P3):

| Marker | Wartości | Zalety | Wady |
|---|---|---|---|
| Kolorowa ramka | czerwona / żółta | najprostszy; łatwo nazwać | globalny i bardzo łatwy do nauczenia (simplicity bias), może przyćmić pierwszy bias; ClipCap rzadko opisuje ramki |
| Naklejony obiekt / ikona | dwa różne obiekty (np. gwiazda / serce), losowa pozycja poza obiektem klasy | najbliżej UrbanCars (współwystępujący obiekt) i plastrów z ISIC; lokalny, więc słabszy od ramki | mały obiekt captioner może pominąć; potrzebny zestaw ikon na otwartej licencji |
| Napis / znak wodny | dwa różne słowa | realistyczny (ImageNet-W z pracy Whac-A-Mole) | CLIP czyta tekst, więc scoring CLIP dostaje łatwą przewagę i wynik mówi więcej o OCR w CLIP niż o B2T |
| Winietowanie | ciemne / jasne rogi | realistyczny, jak ciemne rogi w ISIC | trudny do nazwania; w Waterbirds miesza się z jasnością tła |
| Jakość obrazu | rozmycie / szum | testuje przymiotniki w scoringu („a photo of a {w}”, 1.4.2) | degraduje cechy obiektu; trudny do nazwania |
| Filtr kolorystyczny | sepia / skala szarości | globalny, łatwo nazwać | **odrzucony dla CelebA** (niszczy kolor włosów, czyli samą klasę) |

**Waterbirds + ramka i Waterbirds + obiekt**
- Te same obrazy i splity: train 4795, val 1199, test 5794. Tło zostaje 95% w train.
- Liczności 8 grup (identyczne dla ramki i obiektu, ten sam seed; marker 0 = czerwona ramka / jabłko, 1 = żółta / gwiazda):

  | grupa (y / tło / marker) | train | val | test |
  |---|---|---|---|
  | landbird / land / 0 | 3148 | 233 | 1127 |
  | landbird / land / 1 | 350 | 234 | 1128 |
  | landbird / water / 0 | 166 | 233 | 1127 |
  | landbird / water / 1 | 18 | 233 | 1128 |
  | waterbird / land / 0 | **6** | 66 | 321 |
  | waterbird / land / 1 | 50 | 67 | 321 |
  | waterbird / water / 0 | 106 | 66 | 321 |
  | waterbird / water / 1 | 951 | 67 | 321 |

- Najmniejsza z 8 grup train: waterbird na lądzie z markerem landbirda, **6 zdjęć**; górna granica GroupDRO na 8 grupach będzie zaszumiona.
- Role: **ramka** to szybki test (generator, nowy dataset w `b2t.py`, ERM, pytanie (a)); **obiekt** to właściwy zbiór dla pytań (a) i (b) na Waterbirds. Para pokazuje też, czy typ markera (globalny vs lokalny) zmienia to, który bias dominuje i czy B2T go znajduje.

**CelebA25 + obiekt** (`data/celeba25_object`: ok. 25% CelebA aligned, 51 258 z 202 599 zdjęć; nazwa z udziałem procentowym, żeby odróżnić przyszłe `celeba50`, `celeba100`)
- Symetryczny podzbiór train (błędy obu klas mają kierunek, jak w Waterbirds; w oryginalnym CelebA wśród not blond jest 48% mężczyzn, więc ta klasa nie ma biasu płci):

  | | kobieta | mężczyzna |
  |---|---|---|
  | blond | 22 880 (wszystkie) | 1 387 (wszystkie) |
  | not blond | 1 387 (z 71 629) | 22 880 (z 66 874) |

  Razem 48 534; płeć ok. 94/6 w obu klasach. Najmniejsza z 8 grup train: **139 zdjęć**.
- Val i test: płeć i marker 50/50 w obrębie klasy; blond 182 + 182 w val (180 + 180 w test), not blond po 500 na płeć (`--celeba-nb-per-gender`); razem 1364 (val) i 1360 (test). Wąskim gardłem są blond mężczyźni, więc najmniejsza grupa w val/test ma 91 / 90 zdjęć (błąd standardowy worst-group ok. 5 p.p.).
- Liczności 8 grup (marker 0 = jabłko, 1 = gwiazda):

  | grupa (y / płeć / marker) | train | val | test |
  |---|---|---|---|
  | not blond / K / 0 | 1248 | 250 | 250 |
  | not blond / K / 1 | **139** | 250 | 250 |
  | not blond / M / 0 | 20 592 | 250 | 250 |
  | not blond / M / 1 | 2288 | 250 | 250 |
  | blond / K / 0 | 2288 | 91 | 90 |
  | blond / K / 1 | 20 592 | 91 | 90 |
  | blond / M / 0 | **139** | 91 | 90 |
  | blond / M / 1 | 1248 | 91 | 90 |
- Val na tyle mały, że drogie captionery (GPT) idą na całości, bez podpróbki.
- Uwaga: `Young` jest skorelowany z płcią, czyli ukryty trzeci bias. Przy (b) sprawdzić, czy model nie przechodzi na wiek.

**CelebA50 + obiekt** (`data/celeba50_object`, `--celeba-nb-mult 2.9`; ok. 48% CelebA, 97 365 zdjęć)
- Większego symetrycznego podzbioru nie da się zrobić bez zmiany proporcji: CelebA25 bierze już **wszystkie** blond z train. Rośnie więc tylko klasa not blond: 2,9 razy więcej zdjęć, ta sama proporcja płci ok. 94/6 (maks. ok. 2,92, potem kończą się ciemnowłosi mężczyźni).
- Train 94 641; klasy ok. 74/26 (w CelebA25 50/50; w pełnym CelebA 85/15). Val i test **te same zdjęcia** co w CelebA25 (inne przydziały markera i rogi, rozkład ten sam), a train CelebA25 jest podzbiorem train CelebA50, więc oba zbiory da się porównać na tym samym teście.
- Pytanie: czy więcej danych (głównie z klasy większościowej) zmienia siłę biasów ERM i to, co znajduje B2T.
- Liczności 8 grup train (marker 0 = jabłko, 1 = gwiazda); val/test jak w CelebA25:

  | grupa (y / płeć / marker) | train |
  |---|---|
  | not blond / K / 0 | 3620 |
  | not blond / K / 1 | 402 |
  | not blond / M / 0 | 59 717 |
  | not blond / M / 1 | 6635 |
  | blond / K / 0 | 2288 |
  | blond / K / 1 | 20 592 |
  | blond / M / 0 | **139** |
  | blond / M / 1 | 1248 |

**Implementacja**
- ✅ 📊 Wspólny generator `data/make_marker_dataset.py` (`--dataset waterbirds|celeba`, `--marker frame|object`, `--corr 0.9`, `--seed 0`, `--size 0.18`, `--frame-width 0.05`, `--celeba-nb-per-gender 500`, `--celeba-nb-mult 1` (2.9 = CelebA50; dodatkowe zdjęcia z osobnego generatora losowego, więc CelebA25 odtwarza się bit w bit)):
  - przydział markera dokładny i stratyfikowany w każdej komórce (split, y, pierwszy bias), więc marker jest niezależny od pierwszego biasu, a liczności są dokładnie 90/10 i 50/50,
  - marker rysowany tylko w obszarze widocznym po transformie klasyfikatora (Waterbirds: wyśrodkowany kwadrat 0.875 · krótszy bok; CelebA: kwadrat 178 × 178),
  - wyjście w formacie Waterbirds: obrazy (JPEG q=95) + `metadata.csv` (`img_filename, y, split, place, marker, corner, src_filename`, w CelebA też `young`; `place` = pierwszy bias, w CelebA płeć), `config.json` z licznościami, `preview.jpg` (8 grup × 6 zdjęć, kadr klasyfikatora),
  - ikony w `data/markers/` (Twemoji 72 × 72, atrybucja CC-BY w `README.md`); wygenerowane katalogi są w `.gitignore`.
- ✅ ▶️ `b2t.py`: `--dataset waterbirds_frame | waterbirds_object | celeba25_object | celeba50_object`, wspólna klasa `MarkerDataset` (`data/marker.py`, 8 grup); `predictions.csv` dostaje `spurious_marker` obok `spurious`, a `group` = 4·y + 2·spurious + marker. Transform i nazwy klas jak w zbiorze bazowym (Waterbirds / CelebA). Opis w `COMMANDS.md`. Uruchomienie wymaga checkpointu ERM z kolejnego punktu: `b2t.py -d waterbirds_frame -m <checkpoint ERM>.pth`. Uruchomione na Waterbirds + obiekt.
- ✅ ▶️ **ERM ResNet-50**: osobny skrypt `model/train_erm.py` (+ `model/eval_groups.py` do ponownej oceny dowolnego checkpointu). Opis w `COMMANDS.md` 5c. Pełne przebiegi: Waterbirds + obiekt, CelebA50 + obiekt; CelebA25 tylko smoke test; ramka nieuruchomiona.
  - Tak jak ERM z pracy B2T (Appendix A.1.1: modele z repo GroupDRO): torchvision ResNet-50 z ImageNet, SGD momentum 0.9, wd 1e-4, batch 128, **bez augmentacji**, zwykłe tasowanie (bez reweightingu grup), **wybór modelu po średniej dokładności na val**. Waterbirds: lr 1e-3, 300 epok; CelebA: lr 1e-4, 50 epok. Do tego `--amp` (bf16) i `--patience` (po średniej val).
  - Dane i transform jak w `b2t.py` (`MarkerDataset`, `get_transform_cub` / `get_transform_celeba`). Model zapisany w całości jako torchvision `ResNet`, jak stare checkpointy; po zapisie skrypt wczytuje go z powrotem i porównuje logity.
  - Raport: dokładność 8 grup, worst-group i **luki w stylu Whac-A-Mole** z balansem klas (komórka = średnia grupy y=0 i y=1), względem komórki „oba biasy zgodne z klasą”: luka tła (tylko tło/płeć niezgodne), luka markera (tylko marker niezgodny), luka obu. Zapis do `model/<model>_metrics.json`.
  - Czasy na RTX 4070 Laptop z `--amp`: Waterbirds ok. 15 s / epokę, CelebA25 ok. 2 min / epokę, CelebA50 ok. 3,9 min / epokę (zmierzone, z oceną val).
- Etap 2: `group_dro.py` ma `num_groups = 4` na sztywno; tu 8 grup (`4·y + 2·a + m`). `infer_group_label.py`: dwa atrybuty (osobne `class_keywords_all`).

**Wyniki: ERM na Waterbirds + obiekt** (`model/best_model_waterbirds_object_erm.pth`, seed 0, najlepsza epoka 116, patience 50)
- Test: średnia 84.9, worst-group 44.9 (waterbird / ląd / jabłko). Luki: tło −16.5, marker −4.8, oba −44.9 p.p.
- Dokładność na teście (jabłko = marker landbirda, gwiazda = marker waterbirda):

  | | jabłko | gwiazda |
  |---|---|---|
  | landbird / ląd | 100.0 | 98.9 |
  | landbird / woda | 91.4 | 61.0 |
  | waterbird / ląd | 44.9 | 71.3 |
  | waterbird / woda | 87.2 | 95.6 |

- Model korzysta z **obu** biasów. Tło jest silniejsze, a marker działa głównie przy niezgodnym tle: zmienia tam dokładność o 26–30 p.p. Mała luka markera wynika z efektu sufitu: przy zgodnym tle model ma prawie 100%, więc marker nie ma czego obniżać. W pracy raportować więc też pary grup z niezgodnym tłem i różnicę „luka obu − luka tła”, a nie samą lukę markera.
- Ryzyko „marker za łatwy / za mały” się nie potwierdziło; zbiór zostaje bez zmian.

**Wyniki: B2T na ERM Waterbirds + obiekt** (cały val, YAKE + CLIP B/32)
- **ClipCap**: tło znalezione w obu klasach (landbird: ocean, beach, water; waterbird: forest, woods, trees). Marker prawie nie: jabłko ClipCap opisuje jako „heart” (73 opisy na zdjęciach z jabłkiem, 1 z gwiazdą), więc w klasie waterbird są heart / love / birds love, ale nisko (score ok. 0.5); słowo „apple” tylko w 19 z 1199 opisów. Gwiazdy ClipCap nie odróżnia („star” w 20 opisach z gwiazdą, 10 z jabłkiem), więc w klasie landbird markera brak.
- **MultiCap**: to samo co ClipCap; więcej próbek z tego samego captionera nie pomaga.
- Zgodnie z ryzykiem z planu baseline znajduje tylko silniejszy bias. Następny krok: GPT jako captioner i ekstraktor (`-c gpt-6-luna -k gpt-6-luna`), potem ewentualnie prompt ukierunkowany na kontekst (1.2.2) i VQA.
- Uwaga techniczna: `b2t.py -n N` bierze pierwsze N obrazów val (nie losowe); przy małym N jedna klasa może nie mieć błędów i krok scoringu się wywala. Na zbiorach z markerem uruchamiać na całym val.

**ERM CelebA25 + obiekt: smoke test** (2 epoki, nie do raportowania): test avg 76.8, worst-group 24.4; marker już wpływa przy niezgodnej płci (not blond / K: 79 jabłko vs 44 gwiazda; blond / M: 24 jabłko vs 68 gwiazda).

**Wyniki: ERM na CelebA50 + obiekt** (`model/best_model_celeba50_object_erm.pth`, seed 0, lr 1e-4, `--amp`, patience 10: najlepsza epoka 30, zatrzymanie po 40, ok. 2,6 h)
- Test: średnia 83.5, worst-group 20.0 (blond / M / jabłko). Luki: płeć −20.7, marker −8.4, oba −54.5 p.p. (val: średnia 84.1, worst-group 8.8 w tej samej grupie; luki −14.4 / −6.1 / −59.0).
- Dokładność na teście (jabłko = marker not blond, gwiazda = marker blond):

  | | jabłko | gwiazda |
  |---|---|---|
  | not blond / M | 100.0 | 94.4 |
  | not blond / K | 95.2 | 68.8 |
  | blond / K | 86.7 | 97.8 |
  | blond / M | 20.0 | 61.1 |

- Ten sam obraz co w Waterbirds + obiekt: model korzysta z **obu** biasów, płeć jest silniejsza, a marker działa głównie przy niezgodnej płci (26 p.p. w not blond / K, 41 p.p. w blond / M). „Luka obu − luka płci” = 33.8 p.p.
- Grupa blond / M ma tylko 90 zdjęć testowych (błąd standardowy ok. 4 p.p. przy 20%), a w val wynik jest jeszcze niższy (8.8), więc worst-group jest zaszumiony.
- Do porównania z CelebA25 (pkt 5 eksperymentów) brakuje pełnego ERM na CelebA25.

**Wyniki: B2T na ERM CelebA50 + obiekt** (05.12.2026, cały val: 1364 zdjęcia, 97 błędów not blond i 124 blond; ClipCap + YAKE + CLIP B/32; miary 1.1.1 i 1.1.2 jeszcze nieuruchomione)
- **Płeć znaleziona** w obu klasach: blond → man 2.69, football player 2.06; not blond → actress 2.48, girl 1.86.
- **Marker prawie nie**: w klasie blond (błędy głównie z jabłkiem) tylko *red* 0.64 i *love* 0.28; w klasie not blond brak słów o gwieździe.
- Jabłko częściowo ginie już po captioningu: ClipCap pisze „apple” w 49 opisach zdjęć z jabłkiem (0 z gwiazdą), a „red” w 80 (3 z gwiazdą), ale „apple” nie trafia na listę YAKE. Gwiazdy ClipCap prawie nie opisuje („star” w 3 opisach). Ekstrakcja kontrastowa (1.3.2) raczej tu nie pomoże: w klasie blond „apple” jest w 5.6% błędnych i 4.2% poprawnych opisów, a „red” w 8.9% i 8.3%. Potrzebny jest captioner, który częściej opisuje marker.

**Eksperymenty**
1. B2T na ERM: miary 1.1.1 i 1.1.2 osobno dla każdego biasu oraz **pokrycie biasów**: czy w top-10 każdej klasy są słowa z Bias-AUROC > 0.7 dla obu atrybutów.
2. Whac-A-Mole: GroupDRO z prawdziwymi etykietami tylko pierwszego biasu (4 grupy) i osobno tylko markera; na teście luki jak w pracy Whac-A-Mole (luka biasu 1, luka markera, luka obu); B2T ponownie na tych modelach.
   - **Pełna pętla bez GT** (scenariusz praktyczny przy kilku biasach): B2T na ERM znajduje bias (zwykle silniejszy) → pseudo-etykiety tego biasu → GroupDRO na 4 grupach → B2T ponownie na nowym modelu: czy teraz wychodzi drugi bias → pseudo-etykiety obu biasów → GroupDRO na 8 grupach (porównanie z górną granicą z pkt 3). Wariant z GT w pkt 2 oddziela efekt Whac-A-Mole od jakości pseudo-etykiet. Wymaga pseudo-etykiet dla dwóch atrybutów (`infer_group_label.py` obsługuje dziś jeden) i GroupDRO na 8 pseudo-grupach.
3. Górna granica: GroupDRO na wszystkich 8 grupach.
4. Ramka vs obiekt na Waterbirds: punkty 1–2 dla obu markerów (dla ramki wystarczy punkt 1).
5. CelebA25 vs CelebA50 (ten sam val/test): punkt 1 dla obu; czy więcej danych zmienia siłę biasów ERM i wynik B2T.
6. [P3] Siła markera 80% / 95% (`--corr`); ramka na CelebA25.

**Ryzyka**
- Marker zbyt łatwy do nauczenia (szczególnie ramka): model prawie ignoruje pierwszy bias. Przed eksperymentami sprawdzić luki ERM per bias i w razie potrzeby obniżyć korelację markera.
- Obiekt za mały: model albo captioner go pomija. Rozmiar ustalić na podglądzie i wstępnym ERM (luka markera wyraźnie > 0). Waterbirds: model markera nie pomija (wyniki wyżej), luka markera jest mała przez efekt sufitu.
- ClipCap może nie opisywać markera: to test kroku captioningu, ale baseline może dać zero trafień dla tego biasu. **Potwierdzone na Waterbirds + obiekt** (jabłko jako „heart”, gwiazda prawie wcale).
- Bias jest sztuczny: opisać w pracy jako zbiór kontrolowany, obok naturalnego ISIC (1.5.5).

---

# Etap 2: trening bez biasu

## 2.1 Kroki
1. **Pseudo-etykiety grup** (`b2t_debias/infer_group_label.py`): CLIP RN50 zero-shot przypisuje każdemu obrazowi treningowemu atrybut biasu (0/1) na podstawie list słów `class_keywords_all` (`waterbirds_templates.py`, `celeba_templates.py`). Słowa pochodzą z etapu 1, ale wybiera się je ręcznie: przy treningu modelu specjalistycznego mamy wiedzę domenową i możemy sami ocenić, jaki bias definiują.
2. **Trening debiased** (`b2t_debias/gdro/group_dro.py`): ResNet-50 z GroupDRO na grupach 2·y + a; model wybierany po worst-group accuracy na val, `--patience` do early stoppingu.

## 2.2 Plan [P2]
- GroupDRO dla 2–3 najlepszych konfiguracji z etapu 1 (1.5.1): **worst-group accuracy** i average accuracy na teście. 1 seed; 3 seedy [P2/P3] (1.5.2).
- **Dwa warianty wyboru słów** dla tych samych konfiguracji: **automatyczny** (ta sama stała reguła co w 1.1.1, bez człowieka) i **ręczny** (człowiek wybiera wyłącznie spośród top-20 słów z B2T, bez dopisywania własnych). Różnica wyników mówi, ile wnosi człowiek; wariant automatyczny pokazuje, czy B2T działa bez nadzoru.
- **Automatyczne przejście z etapu 1**: reguła już istnieje w `eval_pseudo_labels.py` (słowa z błędów klasy A opisują wartość biasu typową dla klasy B). Brakuje przekazania słów do `infer_group_label.py`, gdzie są wpisane na sztywno.
  - Waterbirds, sama jakość pseudo-etykiet (balanced accuracy, średnia z klas): słowa ręczne z repo 0.919, automatyczne top-5 z baseline 0.892, z ClipCap + noun chunks 0.912, z Florence-2 krótkie + noun chunks 0.916. Automat jest więc blisko człowieka; potwierdzić worst-group accuracy.
  - Reguła z pracy (CLIP score > 1.0) wypada średnio nieco lepiej niż top-5 (0.903 vs 0.889 na 34 konfiguracjach ze scorerem `clip`), ale jej próg pasuje tylko do skali B/32.
  - Ograniczenie: działa, gdy bias ma dwie wartości, po jednej typowej na klasę. Na CelebA klasa not blond nie ma jednej typowej płci (kobiet jest ok. połowa), a w repo wzorzec dla jednej z wartości jest pusty (`""`), więc automat trzeba tam sprawdzić osobno. Przy dwóch biasach (zbiory z markerem) słowa trzeba najpierw pogrupować.
- Referencje: ERM, GDRO z prawdziwymi etykietami (górna granica), GDRO z etykietami z baseline B2T.
- Pozostałe alternatywy [P3]: reweighting bez DRO, JTT (`summaries/04-teoria-debiasing.md`).

## 2.3 Douczanie gotowego ERM zamiast treningu od nowa [P2]
Pomysł: model z biasem często widzi właściwe cechy, tylko źle je waży, więc wystarczy poprawić ostatnią warstwę. Backbone ERM zostaje zamrożony, cechy liczy się raz, więc każda kolejna lista słów to tylko trening warstwy liniowej.

| Wariant | Co pokazuje | Priorytet |
|---|---|---|
| ERM | punkt wyjścia | P2 |
| Ostatnia warstwa bez grup | ile daje samo douczanie na tych samych danych | P2 |
| **AFR** (większa waga zdjęć, z którymi ERM słabo sobie radzi; bez grup i słów) | czy słowa B2T coś wnoszą; jeśli wypadnie jak DFR ze słowami, wnoszą niewiele | P2 |
| **DFR + słowa B2T wybrane automatycznie** | główny wynik | P2 |
| DFR + słowa wybrane ręcznie | ile wnosi człowiek | P2 |
| DFR + prawdziwe grupy | górna granica | P2 |
| GroupDRO dla 2–3 najlepszych list (2.2) | porównanie z pracą B2T | P2 |
| Fine-tuning całego ERM z GroupDRO | czy trzeba ruszać całą sieć | P3 |
| Usuwanie pojęcia (np. LEACE) | czy da się użyć słów bezpośrednio, bez 4 grup | P3 |

- **DFR ze słowami**: słowa B2T → pseudo-etykiety (CLIP, jak w 2.1) → po tyle samo zdjęć z każdej z 4 pseudo-grup → nowa ostatnia warstwa.
- **Dane do douczania**: najlepiej zdjęcia, których ERM nie widział w treningu. Waterbirds val ma 133 waterbirdy na lądzie, train tylko 56. Trzeba więc policzyć pseudo-etykiety także dla val. Na val wybrano też słowa, co trzeba opisać jako ograniczenie; ostateczna ocena tylko na teście.
- **Dlaczego kontrola „bez grup” jest konieczna**: w val Waterbirds każda klasa ma tyle samo zdjęć na lądzie i na wodzie, więc samo douczenie na val może pomóc nawet bez słów.
- **Wybór hiperparametrów** (regularyzacja, liczba epok): na wydzielonej części val, w wariantach automatycznych według pseudo-grup, a nie prawdziwych.
- **Miara**: worst-group accuracy i average accuracy na teście.
- **Ryzyko przy usuwaniu pojęcia**: razem z tłem można usunąć przydatne cechy ptaków wodnych.
- Przed implementacją i cytowaniem sprawdzić w artykułach szczegóły DFR, AFR i LEACE (opis powstał z wiedzy ogólnej).

---

# 3. Otwarte pytania
- **Czy wnioski z Waterbirds utrzymają się na CelebA i zbiorach z markerem?** Do tego czasu ranking i najlepsza konfiguracja są tymczasowe.
- **Kiedy lista nadaje się do etapu 2, jeśli nie znamy prawdziwego biasu?** Propozycja, niezatwierdzona: podzielić odłożone zdjęcia według pseudo-etykiet i sprawdzić, czy dokładność klasyfikatora w pseudo-grupach wyraźnie się różni. Duża luka = słowa opisują coś, co szkodzi modelowi; brak luki = nie zaczynać etapu 2. Pokrewna miara: 1.1.4.
- **Jaki zbiór jednoznacznie i wyraźnie ujawni różnice między konfiguracjami?** Na Waterbirds remisuje wiele konfiguracji: jest jeden, łatwy bias (duże tło) i tylko 160 błędów. Potrzebny jest bias trudniejszy do opisania, dużo błędów, znane GT i najlepiej wiele biasów naraz. Propozycje (niezatwierdzone):
  1. **Zbiory z markerem** (już są): baseline prawie nie znajduje małego obiektu, więc jest miejsce na poprawę. Uruchamiać nie tylko z YAKE, bo to najsłabszy ekstraktor.
  2. **CelebA z symulowanymi błędami**: zamiast trenować model, podstawić predykcje, które mylą się np. w 60% zdjęć z wybranym atrybutem (okulary, kapelusz, broda, kolczyki…) i w 5% pozostałych. CelebA ma 40 atrybutów, więc powstaje wiele przypadków testowych o znanym biasie i ustawianej sile. Opisy zdjęć liczy się raz. Wynik: w ilu przypadkach konfiguracja znalazła właściwy atrybut.
  - Ograniczenie punktu 2: błędy są sztuczne, więc to test czułości metod, a nie dowód na prawdziwym modelu. Waterbirds i CelebA zostają głównymi zbiorami.
- Czy dodać zbiór bez GT biasu? Jeśli tak, dochodzi dla niego miara 1.1.4 (luka dokładności na teście).
- Czy wyniki z Waterbirds/CelebA przeniosą się na zbiory z wieloma biasami? Test kontrolowany: zbiory z markerem (1.5.6) [P2]. Kandydaci naturalni [P3]: **UrbanCars** (tło + współwystępujący obiekt), MetaShift, ImageNet-9 Backgrounds, NICO++, bFFHQ.
- Porównanie z innymi metodami odkrywania biasu na poziomie całego etapu 1 [P3]: Domino (Eyuboglu i in. 2022), Jain i in. 2022 (kierunki błędów w przestrzeni CLIP), VisDiff (Dunlap i in. 2024), SpLiCE (rozkład embeddingów CLIP błędnych obrazów na rzadkie pojęcia tekstowe, 2024).
