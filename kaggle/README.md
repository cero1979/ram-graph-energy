# Kaggle (GPU T4 x2, float32) — step-by-step guide

Protocol `RAM-2026-10-13-v1`, profile `float32-train_float32-cpu-projection`.

```text
 Your PC                              Kaggle
 ───────                              ──────
 upload-code ──► private dataset energia-2-code (the code + frozen manifests)
 push e0     ──► 01 E0/E1 (CPU, uses no GPU quota)             ─► download e0
 push pilot  ──► 02 pilot, T4 x2 (36 runs, ~30–60 min)         ─► download pilot  (hours and sessions)
 push main   ──► 03 session s01, T4 x2 (up to ~8 h)            ─┐
 push main   ──► 03 session s02 (attaches the output of s01)   ─┤ … until "BENCHMARK FINISHED"
 push main   ──► 03 session s03 (attaches the output of s02)   ─┘
 download main ◄─ results of the last session (SHA-256 verified)
```

## How it uses the two GPUs

Each session launches **4 independent workers, 2 per GPU** (`scripts/run_parallel.py`),
which take runs from a **shared queue** with atomic claims: no run is trained
twice and fast workers keep taking work. The 30 STD references go first and then the
rest, from longest to shortest. E2 and E4 go in the same queue; the dependencies
(STD for each τ, parent ADMM for each 25→100 continuation) resolve on their own.

It is not `DataParallel` or DDP: each run keeps batch 64, its seed, the minibatch
order and the float32 profile. That is why the result of a run does not depend on the GPU,
the worker or the session in which it was interrupted (tested: interrupted and resumed runs
yield `final.pt` bit-for-bit identical to an uninterrupted run).

## How long it takes

Estimate before the pilot, with 4 workers on T4 x2: **9–23 h of compute (12–30 h with
the protocol margin, +20 % and +10 %), i.e. 2–4 sessions of ~8 h.** The bottleneck
is not the GPUs but the CPU (≈ 4 vCPU): the 1.55 million PSGD-M projections
are done on the CPU. The free GPU quota is about 30 h per week: if the
pilot gives more, the benchmark spreads over two weeks. **The pilot computes the real
number** (`download pilot` prints hours and sessions).

## 1. Once only: prepare your PC and your account

1. **Phone-verified Kaggle account** (Settings → Phone verification). Without that
   there is no GPU or internet in the notebooks.
2. **Kaggle CLI** (on WSL/Ubuntu or on Windows, with Python 3.11 or newer):
   ```bash
   pip install -U kaggle
   ```
3. **API token**: kaggle.com → your photo → **Settings** → **API** → **Generate New Token**.
   Save the value in the file `~/.kaggle/access_token` (on Windows,
   `C:\Users\<your-user>\.kaggle\access_token`) or in the `KAGGLE_API_TOKEN` variable.
   The old `kaggle.json` (`~/.kaggle/kaggle.json`) also works.
4. **The code**: unzip the zip (or apply the patch in your clone) and enter the folder:
   ```bash
   cd energia-2
   python scripts/kaggle_ops.py check --user YOUR_USERNAME
   ```
   It must say "credentials OK" and that both manifests **match** the code.
   You do not need PyTorch installed on your PC to operate Kaggle.

## 2. Upload the code (private dataset)

```bash
python scripts/kaggle_ops.py upload-code
```

Creates the private dataset `YOUR_USERNAME/energia-2-code` with `energia-2-code.zip` (code and
frozen manifests, no data or results). Kaggle takes 1–3 minutes to process it.

> **Do not change the code during the benchmark.** If you change `src/`, `pyproject.toml` or
> `uv.lock`, the code fingerprint changes: the subsequent sessions refuse to restore
> the state (the `run_id`s would no longer match). `upload-code` prevents this if you
> already launched sessions (`--force` only for starting from scratch).

## 3. E0/E1 (mandatory gate, CPU)

```bash
python scripts/kaggle_ops.py push e0
python scripts/kaggle_ops.py status e0 --wait     # polls every 10 min
python scripts/kaggle_ops.py download e0          # must print "E0/E1: passed"
```

If it does not say `passed`, **do not continue**: the notebook also fails on purpose.

## 4. Pilot (T4 x2)

```bash
python scripts/kaggle_ops.py push pilot
python scripts/kaggle_ops.py status pilot --wait
python scripts/kaggle_ops.py download pilot
```

`download pilot` prints the budget table (hours per method, min–max range,
with margin) and **how many sessions** the benchmark needs. Per the protocol, that
budget is agreed upon with the coauthors before launching the benchmark. The data (MNIST
and Fashion-MNIST) are downloaded inside the notebook with internet enabled; their hashes
are stored in `summary/*_manifest.json`.

## 5. Benchmark: one session after another

```bash
python scripts/kaggle_ops.py push main            # session 1
python scripts/kaggle_ops.py status main --wait   # wait for it to finish (~8–9 h)
python scripts/kaggle_ops.py push main            # session 2: attaches the output of 1
python scripts/kaggle_ops.py status main --wait
# … repeat until the notebook says "BENCHMARK FINISHED"
```

What each session does:

1. Copies the code from the dataset and checks the fingerprint against the manifest.
2. Checks that a GPU is present (if not, it stops before spending quota).
3. Looks for the previous session's output, **verifies its SHA-256** and restores all
   runs; completed ones are reused and interrupted ones resume from their checkpoint.
4. Trains until `limit − 45 min` (default limit: 9 h).
5. **Always** packs the accumulated state (`ram_state.tar`, ~7–8 GB at the end), a
   lightweight archive without checkpoints (`results_light.tar`) and a summary (`summary/`).

Useful options:

- If your account allows 12 h sessions: `push main --session-hours 12`.
- `push main` refuses if the previous session did not finish (`--force` to skip it).
- Do not launch two `main` sessions at once: each needs the output of the previous one.
- A run with `numerical_failure` is not automatically retried (protocol); it stays in
  the failure report.

Monitoring: `status main`, or on the web the notebook `energia-2-main-sNN` → **Logs**. When
done, `summary/progress.json` says how many runs remain.

## 6. Download the results

```bash
python scripts/kaggle_ops.py download main --light   # without checkpoints (~100–300 MB)
python scripts/kaggle_ops.py download main           # everything, with checkpoints (~7–8 GB)
```

Downloads the output of the **last** session (it contains everything accumulated), verifies
the SHA-256, extracts the runs into `results/energia-2-main-sNN/runs` and prints the progress.
With `--light` you have all metrics, spectra, certificates and final evaluations;
the `.pt` files (weights and checkpoints) are only needed for E5/E6 and for evaluating the test.

Analysis on your PC:

```bash
uv run python -m ram_experiments.cli analyze --manifest configs/main_manifest.jsonl \
  --run-root results/energia-2-main-sNN/runs --out analysis/main
```

The test set is evaluated **only once**, after freezing the validation-based selection
(`evaluate-test --confirm-frozen`, needs the full download and the data locally:
`prepare-data`).

## 7. Without the CLI: everything from the web

1. **Code**: `python scripts/kaggle_ops.py build-code` creates
   `dist/kaggle/code-dataset/energia-2-code.zip`. On kaggle.com → **Datasets** → **New
   Dataset** → upload that zip, title `energia-2-code`, private.
2. **Each notebook**: **Create** → **New Notebook** → **File** → **Import Notebook** →
   choose `kaggle/01_e0_e1/01_e0_e1.ipynb` (or `02_pilot`, `03_main_session`).
3. Right panel → **Settings**: **Accelerator = GPU T4 x2** (E0: None) and
   **Internet = On**.
4. **Add Input** → **Datasets** → **Your Datasets** → `energia-2-code`.
5. Sessions 2, 3… only: **Add Input** → **Notebooks** → **Your Work** → the previous
   session. Each session is a new notebook (copy the previous one with **Copy & Edit**,
   remove the old input and add the output of the session that just finished).
6. **Save Version** → **Save & Run All (Commit)**. You can close the browser.
7. Download: open the notebook → **Output** tab → download `results_light.tar` (or
   `ram_state.tar`) and `ram_state_meta.json`.

## 8. Common problems

| Symptom | Cause | What to do |
|---|---|---|
| "No GPU" at the start | Accelerator not chosen or quota exhausted | Settings → GPU T4 x2; check the quota on your profile. |
| "only 1 GPU visible" | You were given a P100 | Works the same but slower; for T4 x2 use `machine_shape`/`--accelerator` (`push` already does this). |
| "The manifest does not correspond to this code" | You changed code without regenerating manifests | Regenerate (`manifest --stage pilot/main`), `upload-code`. |
| "the previous session ran different code" | You uploaded another code version mid-benchmark | Go back to the previous dataset version or start from scratch. |
| `SHA-256 mismatch` | Corrupt download or output | Repeat `download`; if it persists, the next session will not restore. |
| The CLI rejects `--accelerator` | Old CLI | `pip install -U kaggle` (the script already retries without that flag). |
| `prepare-data` fails | MNIST servers down | Retry the session, or upload `data/processed` as a dataset. |
| The session was cut off without output | The real limit was exceeded | Lower `--session-hours` (e.g. 8.5) and relaunch: only that session is lost. |

## 9. Rules that do not change

- E0/E1 before training; test locked until the selection is frozen.
- Seeds 42, 123, 456, 789, 1024; no seeds or failures are discarded.
- The whole benchmark on a single platform (do not mix Kaggle and Legion runs: E6
  compares costs on the same machine).
- Each run's `environment.json`/`config.json` record GPU, CPU, versions and
  `concurrent_workers`; timings with 4 workers are not isolated timings.

> These notebooks were tested in a local Kaggle simulation (same `/kaggle/input` and
> `/kaggle/working` structure, on CPU): E0, pilot and two chained sessions
> with a cut in the middle of a run. They have not yet been executed on Kaggle; the first
> execution records the real hardware in `summary/hardware.json`.
