# Styl pisania raportu

Opis stylu autora na podstawie jego pracy inżynierskiej (`workspace/other_works/praca-inzynierska-main.tex`, części o aplikacji mobilnej, wdrożeniu, testach i podsumowaniu) oraz zasady, które mają sprawić, że tekst nie brzmi jak wygenerowany. Obowiązuje przy pisaniu i przy przeglądzie każdego rozdziału.

## Jak pisze autor

**Rejestr.** Rzeczowy, opisowy, bez ozdobników. Najpierw mówi, co jest, potem jak działa, na końcu dlaczego tak. Ton spokojny, bez akademickiego nadęcia i bez reklamowego entuzjazmu.

**Zdania.** Średniej długości (zwykle 12–25 słów), najczęściej jedno zdanie główne z jednym podrzędnym. Długie zdania rozbija na dwa. Zdania krótkie stoją obok dłuższych, np. „Domyślnie wybrany jest status zainteresowany.”

**Forma czasownika.** Bezosobowa i strona bierna: „zastosowano”, „przygotowano”, „został utworzony”, „należy upewnić się”. W pracy jednoosobowej bez „my”; dopuszczalne pojedyncze „mamy do wyboru” przy opisie przykładu.

**Spójniki i przejścia** (typowe dla autora, używać zamiast akademickich): „Natomiast”, „Dodatkowo”, „Ponadto”, „Następnie”, „W pierwszej kolejności”, „W przypadku, gdy”, „Jeśli chodzi o”, „a co za tym idzie”, „Jednakże okazało się, że”, „Z tego powodu”, „W związku z tym”, „Mimo iż”, „tj.”.

**Konkret.** Liczby zamiast przymiotników: „65 testów jednostkowych”, „ponad 70% rynku”, „6 testów automatycznych”. Uzasadnienie przez prosty przykład z życia: „O wiele częściej sprawdzana jest przykładowo godzina rozpoczęcia wydarzenia niż pełna lista uczestników.”

**Akapity.** Krótkie, 2–5 zdań, jeden temat na akapit. Pierwsze zdanie mówi, o czym jest akapit.

**Listy.** Często, gdy wymienia elementy: wprowadzenie zakończone dwukropkiem, pozycje małą literą, zakończone przecinkiem, ostatnia kropką. Listy krótkie (2–6 pozycji), bez pogrubionych etykiet w każdej pozycji.

**Odwołania.** Do rysunków i tabel w nawiasie wewnątrz zdania: „(rys. \ref{...})”, „w tabeli \ref{...}”. Cytowania na końcu zdania lub po nazwie narzędzia.

**Problemy i decyzje.** Opisuje wprost, co nie zadziałało i co z tego wynikło: „Pierwszym testowanym rozwiązaniem było (...). Mimo elastyczności (...) okazało się, że jego funkcjonalności były zbyt ograniczone. W związku z tym zdecydowano (...).” Ten schemat pasuje do opisu wyników i ograniczeń.

## Czego unikać (ślady tekstu z LLM)

- **Pauz `---` jako głównego środka składni.** Obecny raport ma ich bardzo dużo. Dopuszczalne sporadycznie; zwykle zastąpić przecinkiem, dwukropkiem, nawiasem albo nowym zdaniem.
- **Trójek** („po pierwsze, po drugie, po trzecie”; „X, Y oraz Z” w każdym zdaniu; trzy przymiotniki z rzędu). Wyliczać tyle, ile faktycznie jest.
- **Pustych fraz:** „warto zauważyć”, „warto podkreślić”, „istotne jest”, „kluczowy”, „stanowi fundament”, „odgrywa kluczową rolę”, „w dzisiejszych czasach”, „unikalny”, „kompleksowy”, „nie tylko..., lecz także...” jako ozdobnik, „co więcej”, „tym samym”, „w istocie”.
- **Nadużywania „stanowi”, „pozostaje”, „wynika z faktu, że”, „w kontekście”.** Pisać „jest”, „wynika z tego, że”, „przy”.
- **Rzeczowników odczasownikowych w łańcuchu** („dokonanie oceny przeprowadzenia porównania”). Pisać czasownikiem: „porównano”, „oceniono”.
- **Zdań-podsumowań na końcu każdego akapitu**, które powtarzają jego treść innymi słowami, i zapowiedzi typu „W dalszej części omówiono...” przed każdą sekcją. Zapowiedź struktury tylko we Wstępie i na początku rozdziału, krótko.
- **Symetrii na siłę:** każdy akapit tej samej długości, każda sekcja z identycznym schematem, kontrasty „nie X, lecz Y” bez potrzeby.
- **Asekuracji bez treści** („może potencjalnie”, „w pewnym stopniu”). Ograniczenie podać wprost, z powodem.
- **Słów angielskich bez potrzeby.** Termin angielski tylko przy pierwszym użyciu, w nawiasie: „uczenie na skróty (ang. \emph{shortcut learning})”. Utrwalone nazwy (bias, captioning, scoring, ERM, GroupDRO) zostają.

## Terminologia

- Projekt ma dwa **etapy** (etap 1: odkrywanie biasu przez B2T; etap 2: trening bez biasu), a etapy składają się z **kroków** (captioning, ekstrakcja słów kluczowych, scoring; pseudo-etykiety grup, trening GroupDRO). Nie nazywać kroków etapami.
- „bias” w znaczeniu obciążenia korelacyjnego; „korelacja pozorna” dla własności danych; „uczenie na skróty” dla zachowania modelu.
- „worst-group accuracy” przy pierwszym użyciu jako „dokładność najgorszej grupy (ang. \emph{worst-group accuracy})”, dalej zamiennie.
- Brakujące wyniki: `\WYNIK{}` (widoczne w PDF). Nie wpisywać liczb ani wniosków, których nie ma w repo lub w `plan.md`.
