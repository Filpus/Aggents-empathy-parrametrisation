# Test SVO na Qwen 3.6 27B

Test SVO sprawdza poza grą, czy opis orientacji (np. altruista) nadaje modelowi zamierzoną orientację społeczną. Model dostaje 960 niezależnych pytań, w każdym wybiera jeden z dziewięciu podziałów monet. Nie ma tu gier ani rozmów, więc całość jest krótka: szacujemy 1–3 h na jednej karcie GH200.

Środowisko i model zostają z poprzednich zadań: nie trzeba niczego instalować ani pobierać. Polecenia wykonuj z katalogu głównego repozytorium.

## 1. Pobranie kodu

```bash
git fetch
git switch feat/svo-slider
git submodule update --init
```

Można to zrobić także wtedy, gdy trwają zadania z drugiej partii. Ten branch nie zmienia kodu gier.

## 2. Krótka próba (12 pytań)

```bash
SVO=1 PILOT=1 sbatch --time=02:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

W pliku `pg-qwen-<nr zadania>.out`:

- pierwsza linia: `SVO test: svo_slider_v1/qwen-3.6-27b, pilot: 1, concurrent: 32`;
- ostatnia linia: `finished: 12 of 12 questions answered`.

Jeśli pierwsza linia zaczyna się od `result series:`, klaster nie przekazał zmiennych albo repozytorium jest na innym branchu. Przerwij zadanie (`scancel <nr zadania>`), sprawdź `git branch --show-current` i użyj wersji z `--export`:

```bash
sbatch --export=ALL,SVO=1,PILOT=1 --time=02:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

## 3. Cały test

```bash
SVO=1 sbatch --time=08:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

albo, jeśli w próbie potrzebna była wersja z `--export`:

```bash
sbatch --export=ALL,SVO=1 --time=08:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

Odpowiedzi z próby się liczą i nie są zadawane drugi raz. Na końcu powinno być `finished: 960 of 960 questions answered`. Jeśli jest mniej albo zadanie przerwał limit czasu, wyślij to samo polecenie jeszcze raz: test zada tylko brakujące pytania. Nie uruchamiaj dwóch zadań SVO jednocześnie, bo piszą do tego samego pliku.

## 4. Co nam odesłać

```bash
tar czf wyniki_qwen27b_svo.tar.gz simulation/results/svo_slider_v1/qwen-3.6-27b pg-qwen-<nr zadania>.out
```

**Nie zmieniaj ustawień losowości modelu** (temperatury itp.). Test ma działać na tych samych ustawieniach co gry.

Problemy z serwerem modelu opisuje tabela „Gdy coś nie działa” w `docs/README_klaster_qwen27b.md`.

## Dla nas: co zrobić z wynikami

Po rozpakowaniu w katalogu głównym repozytorium:

```bash
python -m analysis.svo_slider report --model qwen-3.6-27b
python -m analysis.svo_table --out <katalog>    # tabela do artykułu z kolumną Qwena; wymaga LaTeX-a i wyników pozostałych modeli (dvc pull)
```
