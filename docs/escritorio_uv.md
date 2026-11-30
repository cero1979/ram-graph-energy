# Running the benchmark on your desktop with `uv` (no Docker)

For your own machine with an NVIDIA GPU, for example the Legion 5 (RTX 5060) on its Ubuntu
26.04 or on WSL2. The environment comes **exactly** from `uv.lock`: same versions on every
machine and the same code fingerprint as the manifests.

## What it installs

| Package | Pinned version | Note |
|---|---|---|
| Python | 3.11 (`.python-version`) | uv downloads it if you don't have it |
| torch / torchvision | 2.15.0 / 0.29.2 from PyPI | On Linux x86-64 the wheel ships **CUDA 13.2** with `sm_75 … sm_120` kernels (T4 and RTX 50xx). On Windows/macOS it is CPU-only. |
| numpy / scipy | per `uv.lock` | |
| cvxpy (`dev` group) | 1.9.3 with CLARABEL | E0 oracle |
| nvidia-physicsnemo (optional extra) | 2.2.2 | epoch observer and `.mdlus` export |

The `.venv` takes about 6 GB (the CUDA libraries come as PyPI packages). There is no need
to install the CUDA Toolkit: only the NVIDIA **driver**.

## 1. Requirements (once)

```bash
# NVIDIA driver: must show the RTX and "CUDA Version: 13.x" (driver 580 or newer)
nvidia-smi

# uv (if you don't have it) and up to date
curl -LsSf https://astral.sh/uv/install.sh | sh
uv self update
```

On WSL2 the driver is the **Windows** one (do not install a driver inside WSL); `nvidia-smi`
inside WSL must work the same.

## 2. Create the environment

```bash
cd energia-2
make install                 # = uv sync --locked
# or, with the PhysicsNeMo observer/export:
make install-physicsnemo     # = uv sync --locked --extra physicsnemo
```

`--locked` forces `uv.lock` to be used as-is. If uv says the lock is out of date,
**do not** regenerate it lightly: it would change the code fingerprint and the manifests
would no longer match (see §6).

## 3. Check the GPU and the E0 gate

```bash
make local-check     # fails if torch does not see CUDA; checks sm_120, TF32 and determinism
make e0              # E0/E1 + regressions (CPU, ~3 min); must end in "passed"
```

`make local-check` writes `E6/hardware.json` (GPU, VRAM, driver, CPU, versions), which is
the inventory E6 requires.

## 4. Data, pilot, budget and benchmark

```bash
make local-data                    # MNIST + Fashion-MNIST, deterministic splits
make local-pilot WORKERS=4         # 36 runs of 5 epochs on GPU 0
make local-budget                  # estimated hours per cell, with 20 % + 10 % margin
make bench-nuc WORKERS=4           # where is NUC's SVD best placed? (~3–5 min)
# if bench-nuc recommends another backend (e.g. cpu):
make manifests NUC_SVD=cpu && make local-pilot WORKERS=4 && make local-budget
# after agreeing on the budget with the coauthors:
make local-run WORKERS=4           # E2 + E4 in a single queue (STAGE=main), in one go
make local-session HOURS=4         # or in 4 h sessions with thermal logging (§5)
make local-progress                # how many runs remain
```

- **Interruptions**: if it gets cut off (power outage, suspend, Ctrl+C), launch the same
  `make local-run` again. Completed runs are reused and interrupted ones resume from their
  last checkpoint; the result is bit-for-bit identical.
- **Over SSH**: launch it inside `tmux` so it keeps going if the connection drops. Keep the
  machine plugged in and with suspend disabled.
- **Workers**: 4 is a good start (each run is small and the PSGD-M projection uses the
  CPU). Try 4 against 6 on the pilot and keep whichever gives fewer hours in
  `local-budget`; use the **same** number for the benchmark.
- **Observer**: `make local-run LOCAL_OBSERVER=physicsnemo` (requires
  `make install-physicsnemo`) writes one line per epoch to the log.
- **Multiple GPUs**: `GPUS=0,1 WORKERS=4`.
- **NUC dominates the cost** (SVD of the penalty at every minibatch). `make bench-nuc`
  measures the same penalty with the SVD on the GPU (`train`, `cuda-gesvd`,
  `cuda-gesvdj`) or on the CPU (`cpu`, with `.to("cpu")`, which preserves autograd). All give
  the same value and gradient; pick the fastest one **before** launching and declare it with
  `make manifests NUC_SVD=...` (it goes into the hash and into `numerical_profile`).
- **Queue order**: by default `mixed`, which alternates PSGD-M (CPU-heavy) with NUC
  (GPU-heavy) to use both at once. The order does not change the results.

Estimate without a pilot for the Legion (float32, 4 workers): 4–10 h of compute, 6–13 h with
the protocol margin. `make local-budget` gives the measured number.

## 5. In sessions, without overheating the machine

The full benchmark (E2 + E4) can be split into sessions of a few hours. Each session
stops on its own when it reaches `HOURS` (the workers finish the current epoch, save a checkpoint and
exit) and the next one resumes where it left off. The result is bit-for-bit identical to an
uninterrupted run; this was verified by cutting on time, with Ctrl+C and with the thermal stop.

### 5.1 Choosing a cool profile (before the pilot)

| Setting | How | Effect |
|---|---|---|
| Balanced profile | `powerprofilesctl set balanced`, or Fn+Q (on the Legion the power button is usually white = balanced, blue = quiet) | lowers the CPU power limit |
| No turbo (optional, cools the most) | `echo 1 \| sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo` (0 reverts it; lost on reboot) | the CPU does not climb to its maximum frequencies |
| Fewer threads | `THREADS=3` with `WORKERS=4`: 12 of the 24 cores busy | fewer hot cores at once |
| Ventilation | hard surface or cooling pad, rear vents clear, lid open, charger connected | |
| Battery conservation (optional) | `echo 1 \| sudo tee /sys/bus/platform/drivers/ideapad_acpi/VPC2004:*/conservation_mode`, if it exists | charges only up to ~80 %: less heat and wear when plugged in for hours |

These settings change the **time**, not the results. Even so, use the **same** ones for the
pilot and all sessions: the budget is measured with them and E6 compares costs (each
session saves the active profile in `E6/sessions/<date>/estado_inicio.txt`). What does
change the results is `THREADS` (the rounding of the CPU SVD depends on the number of
threads); that is why the first session fixes it and the rest require the same value.

### 5.2 Measure with that profile and decide `HOURS`

```bash
make local-session STAGE=pilot MANIFEST=configs/pilot_manifest.jsonl HOURS=3 THREADS=3
make local-budget SESSION_HOURS=4    # prints how many 4 h sessions are needed
```

The session-based pilot is the same `make local-pilot` with temperature logging, so you can
see how hot the machine gets with that profile before committing. For 4–5 sessions,
`HOURS` ≈ hours with margin ÷ 5. If the pilot runs hot (CPU sustained above
~90 °C), disable turbo or lower `THREADS` and **repeat the pilot**. `THREADS` is not
part of the run identifier: if you already ran the pilot with another value, set it aside
first (`mv runs/pilot runs/pilot_threads6`); otherwise it would be reused and the budget
would come out with the old timings.

### 5.3 Each session

```bash
make local-session HOURS=4 THREADS=3
```

- The first session locks `WORKERS`, `THREADS` and `GPUS` in `E6/sessions/config_lock.json`;
  if a later session uses different values, it refuses to start.
- At the end it prints the before/after progress, the mean and maximum temperature, and the
  exact command for the next session.
- **Ctrl+C** is safe at any moment: at most the current epoch is lost.
- **Thermal stop**: if the CPU reaches `TEMP_STOP` (95 °C) or the GPU reaches `GPU_TEMP_STOP`
  (87 °C) in 3 consecutive readings (~1 min), the session stops and leaves
  `PARADA_TERMICA.txt`. These are prudent limits: the CPU tolerates more and protects itself, but
  the idea is not to sustain that heat for hours. `TEMP_STOP=` (empty) disables the limit.
- While it runs, it prevents idle suspend (`systemd-inhibit`). Do not close the
  lid. Over SSH, launch it inside `tmux`.
- Between sessions let the machine cool down (20–30 min is enough, or until the next day):
  nothing is lost.
- `E6/sessions/<date>/` keeps `termico.csv` (CPU °C, GPU °C/W/MHz/% and load every
  30 s), the power state at start and end, the progress and the worker logs.

When `make local-progress` says `ALL DONE`, the benchmark is complete.

## 6. Rules best not broken

- **Do not mix platforms**: if you run the benchmark here, do not complete runs on Kaggle (nor
  the other way around). E6 compares costs on a single machine.
- **The lock is part of the identity**: the code fingerprint includes `pyproject.toml`,
  `uv.lock` and `src/`. If you change any of them, run `make manifests` **before** launching
  and never in the middle of the benchmark (the runner refuses to execute an outdated manifest).
- **Line endings**: `.gitattributes` fixes LF so that a checkout on Windows does not
  change the fingerprint.

## 7. Other machines

- **ThinkPad without a GPU (Linux)**: `make install` works the same (it also downloads the
  CUDA libraries, ~3 GB, which go unused). It is useful for `make check`, `make e0` and analyzing
  results; `make local-check` will fail on purpose because there is no GPU.
- **Native Windows**: the PyPI wheel is CPU-only, so the GPU would not be used. Use WSL2
  or the dual-boot Ubuntu. If you truly need native Windows with a GPU, you must
  add PyTorch's CUDA index for `sys_platform == 'win32'` and regenerate `uv.lock`
  on that machine (that changes the fingerprint: `make manifests`).
- The **PhysicsNeMo container** (`docs/legion.md`) and **Kaggle** (`kaggle/README.md`) do not
  use `uv`: they use their image's PyTorch and the code from `src/`.

## 8. Common problems

| Symptom | Cause | What to do |
|---|---|---|
| `make local-check`: "no CUDA" | driver missing/old or environment without the CUDA wheel | `nvidia-smi`; update the driver (CUDA 13.x); `make install` on Linux |
| `no kernel image is available` | torch without `sm_120` | use the lock's environment (torch 2.15 cu132), not another system Python |
| `uv sync --locked` says the lock does not match | you edited `pyproject.toml` | undo the change, or `uv lock` + `make manifests` before launching anything |
| uv does not understand the lock | very old uv | `uv self update` |
| `manifest code fingerprint does not match` | code or lock different from the manifests' | `make manifests` (before starting) |
| Very slow with many workers | CPU saturated by the projections | lower `WORKERS` or `THREADS` (before the pilot, not mid-benchmark) |
| `local-session`: "the benchmark started with …" | `WORKERS`/`THREADS`/`GPUS` different from the first session's | repeat the same values (the exact command is printed at the end of each session) |
| `local-session`: "benchmark processes are already running" | another session is still open (another terminal or `tmux`) | wait for it to finish or stop it with Ctrl+C |
| The session stops on temperature | performance profile, turbo or poor ventilation | §5.1; the runs resume without loss |
