# Wersja zapasowa: Qwen 27B przez Ollamę (karty 32–47 GB)

> Główna instrukcja (vLLM, szybsza): [README_klaster_qwen27b.md](README_klaster_qwen27b.md).
> Tu model jest skompresowany do 4 bitów, więc nie mieszaj w jednej siatce gier z obu wersji.

**Co uruchamiasz:** symulację, w której 5 agentów (modeli językowych) gra przez 12 rund w grę
ekonomiczną. Jedna „gra” to jeden proces w Pythonie, który odpytuje model Qwen 27B. Model działa
lokalnie na GPU przez [Ollamę](https://ollama.com). Do zagrania jest **62 gry**. Gotowy skrypt
sam uruchamia je po kolei, pomija gry już zakończone i zapisuje wyniki do plików.

**Czego potrzebujesz:**

|             |                                                                           |
| ----------- | ------------------------------------------------------------------------- |
| harmonogram | SLURM (inny harmonogram: zob. [na końcu](#inny-harmonogram-niż-slurm))    |
| GPU         | 1 karta NVIDIA z **co najmniej 32 GB VRAM** (A100, L40S, H100) na zadanie |
| RAM / CPU   | 64 GB, 8 rdzeni na zadanie                                                |
| dysk        | ok. 30 GB (model 20 GB + reszta)                                          |

Kroki 1–3 wykonujesz raz, na węźle logowania (potrzebny internet). Kroki 4–5 to zadania w kolejce.

---

## 1. Pobranie kodu i instalacja

```bash
cd <katalog z miejscem na dysku>
git clone --recurse-submodules https://github.com/Filpus/Aggents-empathy-parrametrisation.git
cd Aggents-empathy-parrametrisation

module load python/3.11              # jeśli klaster używa modułów; nazwa może być inna
python3.11 -m venv .venv
.venv/bin/pip install -r pathfinder/requirements.txt -r requirements.txt
```

Sprawdzenie (nic nie uruchamia, tylko wypisuje 62 polecenia):

```bash
.venv/bin/python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --dry-run | wc -l   # 62
```

## 2. Instalacja Ollamy (bez uprawnień administratora)

```bash
mkdir -p $HOME/.local
curl -L https://ollama.com/download/ollama-linux-amd64.tgz -o /tmp/ollama.tgz
tar -C $HOME/.local -xzf /tmp/ollama.tgz
echo 'export PATH=$HOME/.local/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
ollama --version
```

Jeśli klaster ma już Ollamę (moduł albo kontener), możesz użyć jej. Ważne jest tylko, żeby
polecenie `ollama` było dostępne w zadaniu.

## 3. Pobranie modeli

Węzły GPU zwykle nie mają internetu, więc modele pobieramy wcześniej. Jeśli katalog domowy jest
mały, ustaw obie ścieżki na dysk z miejscem i **dopisz te dwie linie `export` do `~/.bashrc`**,
żeby zadania widziały te same katalogi:

```bash
export OLLAMA_MODELS=$HOME/ollama_models     # ok. 20 GB
export HF_HOME=$HOME/.cache/huggingface      # ok. 2 GB

ollama serve > /tmp/ollama_pull.log 2>&1 &
ollama pull qwen3.5:27b
ollama list                                  # powinien pokazać qwen3.5:27b
kill %1

.venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('mixedbread-ai/mxbai-embed-large-v1')"
```

## 4. Jedna gra próbna

Skrypt zadania to `scripts/slurm_grid.sh`. Najpierw otwórz go i dopasuj linie `#SBATCH` na
początku do klastra. Zwykle trzeba dopisać partycję i konto, a czasem zmienić sposób prośby o GPU
(`--gres=gpu:1`, `--gres=gpu:a100:1` albo `--gpus=1`).

Potem wyślij jedną grę, żeby sprawdzić, czy wszystko działa. Przy długich kolejkach warto użyć
krótkiej partycji testowej, jeśli klaster ją ma:

```bash
mkdir -p logs/slurm
GAMES=1 VARIANTS=talk sbatch --time=08:00:00 scripts/slurm_grid.sh
```

Gdy zadanie się skończy:

```bash
.venv/bin/python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --games 1 --variants talk --status
cat logs/grid/*/grid_status.jsonl
```

- **Pierwsza komenda** powinna wypisać `done` przy `g01_baseline_talk_qwen27b`.
- **Druga komenda** pokazuje czas gry (`started` i `ended` w sekundach). Przyda się do podziału
  siatki w kroku 5.

Jeśli gra się nie udała, zajrzyj do [tabeli problemów](#gdy-coś-nie-działa) albo wyślij nam pliki
z katalogów `logs/slurm/` i `logs/grid/`.

## 5. Cała siatka

Gry nie da się wznowić od środka: przerwana przez limit czasu zadania zacznie się przy następnym
uruchomieniu od początku. Dlatego dzielimy 62 gry na zadania, z których każde mieści swoje gry z
zapasem.

**Ile gier na zadanie:** limit czasu zadania (w godzinach) podzielony przez czas jednej gry z
kroku 4 razy 1,3 (zapas), w zaokrągleniu w dół. Przykład: limit 48 h i gra 3,5 h daje
48 / (3,5 × 1,3) ≈ 10 gier.

Gry mają numery 1–31, każda w dwóch wariantach (`talk` i `nocom`). Dla 10 gier na zadanie wysyłasz
6 zadań naraz:

```bash
for V in talk nocom; do
  for G in 1-10 11-20 21-31; do
    VARIANTS=$V GAMES=$G sbatch --job-name=pg-$V-$G --time=48:00:00 scripts/slurm_grid.sh
  done
done
```

Gra z kroku 4 jest już zrobiona, więc pierwsze zadanie ją pominie.

**Zasada:** zadania, które mogą działać równocześnie, nie mogą mieć wspólnych gier. Wtedy te same
gry zostałyby zagrane dwa razy. Pętla wyżej spełnia ten warunek.

Każde zadanie uruchamia własny serwer Ollamy na swoim GPU. Kilka zadań może więc działać naraz na
różnych kartach i różnych węzłach.

### Postęp i ponowne wysłanie

Stan całej siatki (62 gry: `done`, `incomplete` albo `todo`):

```bash
.venv/bin/python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --status
```

Jeśli któreś zadanie skończyło się przed zagraniem swoich gier (limit czasu, awaria węzła), wyślij
**dokładnie to samo polecenie** jeszcze raz. Zakończone gry zostaną pominięte. Stan `incomplete`
oznacza grę przerwaną: zostanie zagrana od nowa, a jej niedokończone pliki nie przeszkadzają.

Na koniec `--status` powinien pokazać `done 62`.

## 6. Co nam odesłać

```bash
tar czf wyniki_qwen27b.tar.gz simulation/results/publicgoods_v9.0 logs
```

Plik ma kilkaset MB. Wyślij go dowolną drogą (link do chmury, `scp`). Jeśli nie wszystkie gry się
udały, odeślij to, co jest.

## Gdy coś nie działa

| objaw (w `logs/slurm/` lub `logs/grid/`)                          | co zrobić                                                                                                                             |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `ollama serve did not start`                                      | w zadaniu nie ma polecenia `ollama` (krok 2) albo port jest zajęty; szczegóły w `logs/slurm/ollama-<nr zadania>.log`                  |
| `model "qwen3.5:27b" not found`                                   | zadanie nie widzi katalogu z kroku 3: sprawdź `OLLAMA_MODELS` w `~/.bashrc`                                                           |
| błąd połączenia z `huggingface.co`                                | model z kroku 3 nie został pobrany albo zadanie nie widzi `HF_HOME`                                                                   |
| `ReadTimeout`                                                     | model działa za wolno, zwykle dlatego, że nie mieści się w pamięci GPU; potrzebna większa karta albo wyślij zadanie z `NUM_CTX=16384` |
| `CUDA` / `out of memory`                                          | jak wyżej                                                                                                                             |
| bardzo wolne gry                                                  | podczas zadania na węźle: `ollama ps`; kolumna `PROCESSOR` powinna pokazywać `100% GPU`                                               |
| zadanie gra wszystkie gry zamiast wybranych (`GAMES` zignorowane) | klaster nie przekazuje zmiennych do zadań; użyj `sbatch --export=ALL,GAMES=1,VARIANTS=talk ...`                                       |

Zmienne, które można podać przed `sbatch` (wszystkie mają sensowne wartości domyślne):

| zmienna         | domyślnie             | znaczenie                                           |
| --------------- | --------------------- | --------------------------------------------------- |
| `GAMES`         | `all`                 | numery gier, np. `1-10` albo `3,7,29-31`            |
| `VARIANTS`      | `talk,nocom`          | wariant gier                                        |
| `NUM_CTX`       | `32768`               | pamięć kontekstu modelu; mniejsza = mniej VRAM      |
| `CONCURRENT`    | `1`                   | gry naraz na jednym GPU; `2` tylko na kartach 80 GB |
| `OLLAMA_MODELS` | `$HOME/ollama_models` | katalog modeli z kroku 3                            |

## Inny harmonogram niż SLURM

Tylko `scripts/slurm_grid.sh` zależy od SLURM-a. Pozostałe linie skryptu to zwykły bash:
uruchomienie `ollama serve`, odczekanie, uruchomienie `run_grid.py`, zamknięcie serwera. Na PBS
wystarczy zamienić nagłówek `#SBATCH` na `#PBS` i `SLURM_JOB_ID` na `PBS_JOBID`.

Na maszynie z GPU bez harmonogramu (dostęp przez SSH) uruchom w `tmux`:

```bash
ollama serve &
.venv/bin/python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --offline
```

W razie pytań pisz do nas: wolimy odpowiedzieć na pytanie niż stracić kilka dni kolejki.
