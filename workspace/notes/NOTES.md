# Notes
- mogę przyjąć, że na początku człowiek musi sam spojrzeć na listę słów kluczowych i nazwać bias. Natomiast jako kolejne 
"badanie" sprawdzić, czy można to zautomatyzować

  
- dobra muszę wybrać mniej metod na ablacje
- [WAŻNE] muszę zdecydować się na jakieś "obiektywne" metryki do oceny jakości słów kluczowych, obok subiektywnej własnej oceny
- spiąć to z etapem 2
  - najpierw z ręcznym nazywaniem biasu na podstawie słów kluczowych
  - zastanowić się nad automatycznym nazywaniem biasu na podstawie słów kluczowych
- dodać nowy dataset
  - np. UrbanCars
- wytrenować model na UrbanCars i sprawdzić czy da się odkryć bias w tym datasetcie i czy da się go zredukować przy pomocy B2T

- a jutro muszę ogarnąć latex'a
- może jakiś dataset z nieoczywistym biasem???

- jest problem z ekstrakcją GPT, że wymyśla sobie słowa

- puścić agenta na high, aby poszukał optymalizacji w kodzie (m.in. aby przyspieszyć działanie captioningu)

- ogarnąć jak działa orkiestracja agentów, aby móc robić wiele zadań jednocześnie

- może więcej scoringów potrzebuję?

- wykonać kompleksową analizę czy wszystkie zaimplenetowane/planowane metody są sensowne; czy czegoś nie pominać; czy czegoś lepszego nie dodać

- czy obecnie robię pełny grid ablation studies, czy baseline + najlepsze z poprzedniego etapu?

- dłuższe opisy -> więcej słów kluczowych -> lepsze wyniki w scoringu? (czyli lepsze odkrywanie biasu)

- sprawdzić, o co chodzi z plikiem `similarities_<klasa>.csv.gz` (np. `similarities_landbird.csv.gz`): podobieństwo CLIP każdego zdjęcia do każdego słowa, zapisuje go `b2t.py` w scoringu obok `diff_<klasa>.csv`; czy przyda się do wykresów / przykładów w pracy
