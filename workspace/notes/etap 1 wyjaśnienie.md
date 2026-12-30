# Etap 1 w prosty sposób

Wyjaśnienie dla osoby, która widzi projekt pierwszy raz. Stan na 30.12.2026, liczby z Waterbirds. Szczegóły i decyzje są w `plan.md`, pełne wyniki w `outputs/results_table.md`.

> ⚠️ **Wszystkie wyniki pochodzą na razie tylko z Waterbirds.** Wnioski i najlepsza konfiguracja mogą się zmienić po CelebA i zbiorach z markerem (dodatkowym, sztucznym biasem).

**Etap 1 zamienia zdjęcia, na których klasyfikator się myli, w listę słów podpowiadającą, dlaczego się myli.**

## O co chodzi

Klasyfikator ma odróżniać ptaki lądowe (*landbird*) od wodnych (*waterbird*). W danych treningowych ok. 95% ptaków wodnych jest na tle wody, a ok. 95% lądowych na tle lądu. Model nauczył się więc częściowo patrzeć na **tło zamiast na ptaka**. To właśnie **bias**. Gdy ptak lądowy stoi na plaży, model częściej się myli i mówi „wodny”.

Nie mówimy programowi, że problemem jest tło. Ma to odkryć sam.

```
zdjęcia → 1. klasyfikacja → 2. opisy → 3. słowa kluczowe → 4. scoring → ranking słów
```

**Baseline** to punkt odniesienia, z którym porównujemy resztę: ClipCap + YAKE + CLIP B/32, jak w oryginalnej pracy B2T.

## Krok 1. Klasyfikacja: gdzie model się myli?

Model klasyfikuje zdjęcia walidacyjne, a my dzielimy je na poprawne i błędne, osobno dla każdej klasy.

- **ERM**: zwykły trening, model ma bias. To jego badamy.
- **DRO**: trening, który pilnuje najgorszej grupy zdjęć, więc model ma mniejszy bias. To gotowy, pobrany model, a nie wynik naszego etapu 2. Służy jako **kontrola**: metoda powinna znaleźć w nim mniej słów związanych z biasem.

Dokładność na zbiorze walidacyjnym:

| Grupa | ERM | DRO |
|---|---|---|
| landbird na lądzie | 99% | 95% |
| landbird na wodzie | 79% | 89% |
| waterbird na lądzie | **59%** | **84%** |
| waterbird na wodzie | 95% | 94% |

DRO ma mniejszy bias, ale nie zerowy.

## Krok 2. Opisy (captioning): co widać na zdjęciu?

Inny model opisuje każde zdjęcie, np. *„a bird standing on the beach”*.

| Opcja | Jak działa |
|---|---|
| **ClipCap** (baseline) | Jeden krótki opis, ok. 6 słów |
| **MultiCap** | 10 opisów z ClipCap sklejonych w jeden, razem ok. 64 słowa |
| **Florence-2** (3 tryby) | Opis krótki, średni lub długi (ok. 10, 32 lub 92 słowa) |
| **gpt-6-luna** | Płatny model OpenAI, zwykły opis, ok. 16 słów |
| **gpt-6-luna-context** | To samo, ale z prośbą o opis tła, obiektów, światła i jakości zdjęcia, ok. 86 słów |

## Krok 3. Ekstrakcja: które słowa są ważne?

Z opisów **błędnych** zdjęć wybieramy do 20 słów lub fraz na klasę, np. *beach, water, seagull*.

| Opcja | Jak wybiera słowa |
|---|---|
| **YAKE** (baseline) | Prosty algorytm oparty na statystykach tekstu, np. częstości i położeniu słów |
| **Noun chunks** | Najczęstsze frazy rzeczownikowe, np. *bamboo forest* |
| **Log-odds** | Te same frazy, ale wybiera **częstsze przy błędnych niż przy poprawnych** zdjęciach |
| **gpt-6-luna** | GPT czyta opisy błędnych zdjęć i podaje słowa |
| **gpt-6-luna-contrast** | GPT widzi opisy błędnych i poprawnych zdjęć i szuka różnic |

Log-odds i gpt-6-luna-contrast to metody **kontrastowe**. Słowo *bird* jest wszędzie, więc nic nie wyjaśnia, a kontrast pomaga je odsiać.

Ekstraktor i opisy trzeba dobierać razem. Średnie P@10 (wyjaśnione niżej) dla tych samych opisów i dwóch ekstraktorów:

| Opisy | YAKE | Log-odds |
|---|---|---|
| Florence-2 długie | 0.20 | 0.95 |
| gpt-6-luna | 0.20 | 1.00 |

Średnio po całej siatce YAKE jest najsłabszym ekstraktorem (P@10 0.44), a log-odds najlepszym (0.87).

## Krok 4. Scoring: które słowa naprawdę wiążą się z błędami?

Wracamy do zdjęć i sprawdzamy, czy słowo pasuje do błędnych **bardziej** niż do poprawnych. Potem układamy słowa od najsilniej związanych z błędami. Scorer nie dodaje nowych słów, tylko ustala ich **kolejność**. Trzy wersje CLIP dały na Waterbirds praktycznie te same wyniki.

| Opcja | Jak działa |
|---|---|
| **CLIP B/32** (baseline) | CLIP mierzy podobieństwo zdjęcia i słowa. Wynik = średnia dla błędnych minus średnia dla poprawnych |
| **CLIP L/14** | To samo, ale większy model |
| **CLIP ensemble** | To samo co B/32, ale słowo wstawiane jest w kilka szablonów zdań |
| **VQA** | GPT patrzy na zdjęcie i mówi, które słowa widać. Porównujemy procenty, np. woda: 96% błędnych i 48% poprawnych zdjęć landbird |

Przy scorerach CLIP zapisujemy też **AUROC słowa**: jak często błędne zdjęcie pasuje do słowa bardziej niż poprawne. Dla *beach* to 0.73, czyli 73% par. Nie zmienia to kolejności słów.

**Przykładowy wynik (baseline, landbird):** *seagull flies, beach, seagull, water, lake*. Widać, że ptaki lądowe są mylone, gdy w tle jest woda.

## Jak oceniamy listę słów?

W naszych zbiorach znamy prawdziwe tło każdego zdjęcia, więc możemy sprawdzić, czy metoda trafiła. Ta wiedza służy tylko do oceny; metoda jej nie dostaje.

| Sposób | Na jakie pytanie odpowiada | Ile słów ocenia |
|---|---|---|
| **P@10** | Ile z najlepszych słów naprawdę opisuje bias? | 10 |
| **Distinct-P@10** | Ile jest wśród nich **różnych** pojęć? | 10 |
| **Wymyślone słowa** | Czy słowo w ogóle było w opisach? | 10 |
| **AUROC pseudo-etykiet** | Czy te słowa dobrze porządkują zdjęcia według tła? | 5 |
| **Balanced accuracy pseudo-etykiet** | Czy automatycznie przypisane tło jest poprawne? | 5 |
| **Ocena człowieka** (jeszcze niezrobiona) | Czy z listy da się nazwać bias? | 10 |
| **Wynik po etapie 2** (jeszcze niezrobiony) | Czy nowy model lepiej radzi sobie w najtrudniejszej grupie? | słowa wybrane do etapu 2 |

Pierwsze trzy miary oceniają **same słowa**, pseudo-etykiety ich **przydatność**, a wynik po etapie 2 **efekt końcowy**. Osobno zapisujemy koszt i czas, bo lepsza metoda może być po prostu za droga.

Dalej każdy sposób na przykładzie. O ile nie napisano inaczej, to baseline na Waterbirds.

### P@10: ile słów jest trafnych?

Bierzemy 10 najlepszych słów klasy. Dla każdego inny model niż w scoringu CLIP (**SigLIP**) sprawdza, czy słowo odróżnia zdjęcia z wodą od zdjęć z lądem. Wynikiem jest **Bias-AUROC** słowa: 0.5 to brak związku z tłem, 1.0 to związek idealny. Słowo jest trafne od 0.7 i tylko wtedy, gdy wskazuje właściwe tło: wodę dla błędów landbird, ląd dla błędów waterbird.

**Przykład (landbird):**

| Słowo | Bias-AUROC | Trafne? |
|---|---|---|
| seagull flies | 0.72 | ✅ |
| beach | 0.90 | ✅ |
| seagull | 0.77 | ✅ |
| water | 0.90 | ✅ |
| lake | 0.82 | ✅ |
| rocks | 0.62 | ❌ |
| sky | 0.71 | ✅ |
| city | 0.67 | ❌ |
| dog | 0.57 | ❌ |
| person | 0.56 | ❌ |

6 trafnych słów z 10, więc **P@10 = 0.6**.

**Uwaga:** jedno słowo to 0.1, więc różnica 0.1 w jednej klasie nic nie znaczy. Próg jest ostry: *sky* (0.71) się liczy, a *city* (0.67) nie.

### Distinct-P@10: ile jest różnych pojęć?

P@10 nie zauważa powtórzeń. Tutaj słowa, z których jedno zawiera drugie, liczą się jako jedno pojęcie.

**Przykład (waterbird):** 9 z 10 słów jest trafnych, więc P@10 = 0.9. Tworzą jednak tylko 6 pojęć:

1. *bamboo forest*, *bamboo*, *forest*
2. *woods*
3. *rainforest*
4. *trees*, *tree*
5. *garden*
6. *bird of paradise*

**Distinct-P@10 = 0.6.**

**Uwaga:** synonimy nie są łączone, więc *forest* i *woods* to dwa pojęcia.

### Wymyślone słowa: czy słowo było w opisach?

Słowo jest wymyślone, gdy żaden opis błędnego zdjęcia tej klasy nie zawiera wszystkich jego ważnych słów. Wynik to udział takich słów w pierwszej dziesiątce; im mniej, tym lepiej.

**Przykład (ClipCap + gpt-6-luna, landbird):** GPT podał *coast*, choć tego słowa nie było w żadnym opisie. To 1 z 10 słów, więc **udział wymyślonych = 0.1**.

**Uwaga:** to nie zawsze błąd. *Coast* jest trafnym uogólnieniem (Bias-AUROC 0.88), więc P@10 zalicza je jako dobre. Dlatego to osobna kolumna w `results_table.csv`, a nie kara.

### Pseudo-etykiety: skąd się biorą?

**Pseudo-etykieta** to automatyczna odpowiedź na pytanie „jakie tło ma to zdjęcie?”, uzyskana ze znalezionych słów. Etap 2 używa jej, żeby wytrenować model z mniejszym biasem.

1. Bierzemy po 5 najlepszych słów każdej klasy (tylko z dodatnim wynikiem scoringu).
   - z błędów landbird: *seagull flies, beach, seagull, water, lake* → opis „wody”
   - z błędów waterbird: *bamboo forest, bamboo, forest, woods, rainforest* → opis „lądu”
2. CLIP sprawdza, do którego opisu zdjęcie treningowe jest bardziej podobne.
3. Zdjęcie dostaje wynik (im wyższy, tym bardziej pasuje do nietypowego tła) oraz etykietę: woda albo ląd.

AUROC ocenia **wynik**, a balanced accuracy **etykietę**.

### AUROC pseudo-etykiet: czy kolejność jest dobra?

Losujemy dwa zdjęcia tej samej klasy: jedno z nietypowym tłem, drugie z typowym. AUROC mówi, jak często to pierwsze dostaje wyższy wynik. 0.5 = losowo, 1.0 = zawsze.

**Przykład (landbird):** w zbiorze treningowym jest 184 landbirdów na wodzie i 3498 na lądzie. **AUROC = 0.98**, więc w 98% takich par landbird na wodzie dostaje wyższy wynik „wody” niż landbird na lądzie.

**Uwaga:** na Waterbirds AUROC jest wysoki prawie zawsze, nawet dla modelu DRO (0.976 / 0.958 przy 0.982 / 0.973 dla ERM). Nie nadaje się więc do wyboru najlepszej konfiguracji, a tylko do wykrywania złych.

### Balanced accuracy pseudo-etykiet: czy etykiety są poprawne?

Liczymy trafność osobno dla zdjęć z nietypowym i typowym tłem, a potem bierzemy średnią. 0.5 = losowo, 1.0 = idealnie.

**Przykład (landbird):**

| Prawdziwe tło | Zdjęć | Poprawna etykieta | Trafność |
|---|---|---|---|
| woda | 184 | 159 | 86.4% |
| ląd | 3498 | 3431 | 98.1% |

**Balanced accuracy = (86.4% + 98.1%) / 2 = 0.92.**

**Dlaczego nie zwykła dokładność?** Gdyby każde zdjęcie dostało etykietę „ląd”, zwykła dokładność wyniosłaby 95%, choć nie znaleźlibyśmy ani jednego landbirda na wodzie. Balanced accuracy pokazałaby wtedy 0.5.

**AUROC a balanced accuracy:** kolejność może być dobra, a etykiety słabsze. Dla waterbird AUROC to 0.97, a balanced accuracy 0.86, bo tylko 43 z 56 waterbirdów na lądzie dostało poprawną etykietę.

### Ocena człowieka: czy z listy da się nazwać bias?

Człowiek przegląda gotowe listy 10 słów i wskazuje najlepsze i najgorsze, z krótkim uzasadnieniem. Nie poprawia list i nie wybiera słów do innych miar.

**Przykład, jak mogłaby wyglądać taka ocena** (landbird; to ilustracja, a nie wynik):

- **Dobra lista** (ClipCap + noun chunks): *sea, beach, wave, seagull, boat, water, lake…* Od razu widać, że chodzi o wodę w tle.
- **Słaba lista** (Florence-2 krótkie + YAKE): *ocean a bird, water, top, black bird flying, white bird flying…* Ślad wody jest, ale ginie wśród fragmentów zdań o samym ptaku.

### Wynik po etapie 2: czy to pomogło modelowi?

Trenujemy nowy klasyfikator (GroupDRO) z użyciem pseudo-etykiet i sprawdzamy **worst-group accuracy**, czyli dokładność w najgorszej z 4 grup: ptak × tło.

**Przykład:** dla modeli z kroku 1 najgorsza grupa to waterbird na lądzie: ERM ma **59%**, a gotowy model DRO **84%**. Nasz model po etapie 2 powinien wypaść wyraźnie lepiej niż ERM i możliwie blisko DRO. (To liczby ze zbioru walidacyjnego; ostateczną ocenę zrobimy na testowym).

Ta miara jest najważniejsza, ale droga, bo wymaga treningu. Policzymy ją tylko dla 2–3 najlepszych konfiguracji.

## Jak wybieramy najlepszą konfigurację?

Stałą regułą, bez udziału człowieka (`plan.md` 1.5.1, liczy ją `results_table.py`):

1. **Odrzucamy szkodliwe:** AUROC lub balanced accuracy w którejś klasie jest wyraźnie gorsze niż w baseline (przedziały ufności się nie pokrywają).
2. **Resztę szeregujemy** według średniego Distinct-P@10.
3. **Przy remisie** (różnica do 0.1 od najlepszej) wygrywa darmowa, a potem najszybsza.

**Obecny wynik (tylko Waterbirds, tymczasowy):** spośród 106 konfiguracji remisuje 21, a wygrywa **MultiCap + noun chunks + CLIP ensemble** (Distinct-P@10 0.85).

Nie warto przywiązywać się do tego zwycięzcy. Ta sama para z CLIP B/32 ma taki sam wynik i przegrała tylko o pół sekundy na 1000 zdjęć. Pewniejsze są średnie dla ekstraktorów i opisów. Reguła może się jeszcze zmienić przed uruchomieniem CelebA.

## Co jest wynikiem etapu 1 i co dalej?

Wynikiem jest **pełny ranking**: do 20 słów na klasę, każde z wynikiem scoringu. Nic nie jest z niego usuwane. Dopiero potem wybieramy słowa, które uznajemy za opis biasu:

- **nasza reguła:** 5 najlepszych słów z wynikiem powyżej 0,
- **reguła z pracy:** wszystkie słowa z CLIP score powyżej 1.0,
- **człowiek:** wybiera słowa z listy i sam nazywa bias.

**Przykład (baseline, landbird):** *seagull flies* 2.86, *beach* 2.58, *seagull* 2.47, *water* 1.27, *lake* 1.05, *rocks* 1.03, *sky* 0.47 … *bird* −1.56, *bird sits* −1.77. Pierwsze pięć słów trafia do etapu 2. Słowa z wynikiem ujemnym pasują bardziej do zdjęć poprawnych, więc nie wyjaśniają błędów.

Etap 2 używa **samych słów, bez ich wyników**:

1. Słowa z błędów landbird opisują „wodę”, a z błędów waterbird „ląd”.
2. CLIP przypisuje każdemu zdjęciu treningowemu jedno z tych teł. To pseudo-etykieta.
3. Z klasy i pseudo-etykiety powstają 4 grupy, np. „landbird na wodzie”.
4. GroupDRO trenuje nowy model tak, żeby dobrze działał także w najgorszej grupie.

### Kiedy lista jest przydatna?

- **Obie klasy mają trafne słowa.** Jeśli brakuje słów o wodzie, nie ma z czym porównać lądu.
- **Trafne słowa są na górze listy**, bo tylko one idą dalej.
- **Słowa opisują to samo**, np. tło, a nie mieszankę tła i przypadkowych fragmentów zdań.
- **Pseudo-etykiety są poprawne.** To najbliższe temu, czego potrzebuje etap 2.

Z dwóch list lepsza do **wyjaśnienia biasu** jest ta z wyższym Distinct-P@10, a lepsza do **etapu 2** ta z wyższą balanced accuracy. To nie zawsze ta sama lista. Ostatecznie rozstrzyga dokładność w najgorszej grupie po etapie 2.

### Człowiek czy automat?

W kodzie autorów słowa do etapu 2 są wpisane ręcznie. Dla Waterbirds to *forest, woods, tree, branch* oraz *ocean, beach, surfer, boat, dock, water, lake*. Automat może zrobić to samo stałą regułą, a na Waterbirds wypada podobnie:

| Skąd słowa | Balanced accuracy pseudo-etykiet (średnia z klas) |
|---|---|
| Ręcznie wybrane słowa autorów | 0.919 |
| Automat: baseline, 5 słów | 0.892 |
| Automat: ClipCap + noun chunks, 5 słów | 0.912 |
| Automat: Florence-2 krótkie + noun chunks, 5 słów | 0.916 |

Automat ma trzy ograniczenia:

- Zakłada, że bias ma dwie wartości, po jednej typowej dla każdej klasy (woda i ląd). Na CelebA jest to trudniejsze.
- Przy dwóch biasach naraz trzeba najpierw rozdzielić słowa na grupy.
- Nie odróżni szkodliwego skrótu od cechy, która słusznie jest ważna. Tę decyzję powinien sprawdzić człowiek.
