# Running on the Legion 5 with PhysicsNeMo

Guide for running protocol `RAM-2026-10-13-v1` on the Lenovo Legion 5 16IAX10
(Core Ultra 9 275HX, 24 cores, 32 GB, RTX 5060 Laptop 8 GB, Blackwell architecture
`sm_120`) using the **NVIDIA PhysicsNeMo** container as the execution environment.

> The algorithm does not change. Same batch 64, same seeds, float32 without AMP or TF32,
> projection on CPU (float32 per the amendment of 2026-10-30, with a float64 audit). What
> changes is where and how it is launched.

## 1. What PhysicsNeMo does here (and what it does not)

| We use | For what |
|---|---|
| Container `nvcr.io/nvidia/physicsnemo/physicsnemo:26.08` | Pinned PyTorch + CUDA compatible with Blackwell (base: PyTorch NGC 26.07, CUDA 13.3, Python 3.12). Avoids fighting with PyTorch wheels for `sm_120`. |
| `physicsnemo.utils.logging.PythonLogger` | Optional observer: one line per epoch and run (`--observer physicsnemo`), to follow the workers over SSH. |
| `physicsnemo.core.Module` (`.mdlus`) | Exporting the final W/Z/P(W) models for reuse in other PhysicsNeMo tools (`make legion-export`). Bit-for-bit round trip is verified. |

| We do not use | Why |
|---|---|
| `StaticCaptureTraining`, AMP, CUDA graphs | The protocol forbids AMP/TF32; the captures also clash with the per-minibatch CPU projection. |
| `physicsnemo.models.mlp.FullyConnected` | Changes initialization and architecture; it would break the pairing of initializations between methods. |
| `DistributedManager`, DDP | They change the effective batch size (64). We parallelize with **independent processes**, one per run. |

## 2. Preparing the host (once)

Recommended: the **native Ubuntu 26.04** on the second disk. WSL2 works, but adds a
layer and by default limits the visible RAM; for the E6 timings the native one is better.

```bash
# 1) NVIDIA driver (open modules; Blackwell requires them)
sudo ubuntu-drivers list            # choose the most recent "-open" branch
sudo ubuntu-drivers install         # or: sudo apt install nvidia-driver-<branch>-open
sudo reboot
nvidia-smi                          # must list the RTX 5060 and "CUDA Version" >= 13.x

# 2) Docker Engine (official Docker repository) and your user in the docker group
sudo usermod -aG docker "$USER" && newgrp docker

# 3) NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi    # test
```

Official guide (pinned versions and other distributions):
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>.

**Driver and CUDA 13.3.** The 26.08 container ships CUDA 13.3. On GeForce GPUs there is no
forward compatibility: if the container warns that the driver is insufficient,
update the driver or use an earlier tag whose CUDA matches your driver
(`RAM_IMAGE=nvcr.io/nvidia/physicsnemo/physicsnemo:<tag> make legion-up`). `make
legion-check` detects it.

**Power and long sessions.** Keep the Legion plugged in, in performance mode and with
suspend disabled during the runs. Launch the commands inside `tmux` when you come in over SSH:
if the connection drops, the workers keep going.

## 3. Workflow

```bash
git clone git@github.com:abelalv/energia-2.git && cd energia-2
git checkout feat/legion-physicsnemo        # while not yet merged

make legion-up        # downloads the image, creates the "ram-legion" container and prepares the package
make legion-check     # GPU, sm_120, TF32, cuBLAS, bit-for-bit determinism -> E6/hardware.json
make legion-e0        # E0/E1 gate + audit regressions; if it fails, do not continue
make legion-data      # downloads MNIST and Fashion-MNIST and creates the deterministic splits

make legion-pilot WORKERS=4                 # 36 runs of 5 epochs
make legion-budget                          # estimated hours per cell, with margin -> analysis/budget.json

# After agreeing on the budget with the authors:
make legion-run STAGE=E2 WORKERS=4
make legion-run STAGE=E4 WORKERS=4          # needs E2 complete (STD and parent ADMM 9L)
make legion-export                          # optional: PhysicsNeMo .mdlus
make legion-down                            # does not delete runs/, data/ or logs/
```

Monitoring over SSH: `tail -f logs/E2-w0-observer.log`, `make legion-status` (GPU usage),
`ls runs/.claims` (runs in progress).

### How long it takes

Estimate before the pilot (float32 profile, 4 workers): **4–10 h wall clock, 6–13 h with
the protocol margin** (20 % operational + 10 % reserve). With float64 it would be 6–13 h
(8–17 h with margin). PSGD-M (≈1.55 million projections) and NUC (≈2.9 million
steps with SVD) are almost the entire cost; the rest adds 2–5 worker-hours. The real number
comes from `make legion-budget` with the pilot timings. Details in
[`ENMIENDA_2026-10-30_proyeccion_float32.md`](./ENMIENDA_2026-10-30_proyeccion_float32.md).

### How many workers

Each run is small: with batch 64 the GPU sits almost idle and the PSGD-M and ADMM
projection runs on the CPU. That is why **several processes on the same GPU**
(`scripts/run_parallel.py`) make sense, each with its full run, in a shared queue with
atomic claims (`runs/.claims/`):

- Start with `WORKERS=4` on the pilot and watch `make legion-status`. Estimate, not
  measurement: ~0.6–0.8 GB of VRAM per worker (CUDA context + resident data), so GPU
  memory is not the limit; the CPU is.
- The BLAS threads divide up on their own: 24 cores / `WORKERS`.
- Concurrency does not change each run's results (deterministic kernels, see
  `make legion-check`), but it **does** change the timings. For the E6 costs measure a
  separate profiled pilot with `WORKERS=1`. Each run saves `concurrent_workers` in its environment.

## 4. Rules that do not change

- **A single platform for the whole benchmark.** Do not mix Legion and Kaggle runs
  in E2–E4: E6 requires the same machine and the numerical profile must be a single one.
- **Frozen manifest.** The runner compares the manifest's code fingerprint with the
  sources and refuses to execute if they do not match. If you change `src/`, `pyproject.toml` or
  `uv.lock`, regenerate with `make legion-manifests` (before launching, never midway).
- **Test locked.** Do not use `--allow-test`; the test set is evaluated once with
  `evaluate-test --confirm-frozen` after freezing the selection.
- **Disk.** Each run saves snapshots at epochs 0, 3, 8, 15 and 25. Estimate for the
  full suite: 10–15 GB.

## 5. Inside the container

`legion/container.sh up` creates a persistent container (`sleep infinity`) that:

- mounts the repository at `/workspace/energia-2` and runs with your UID/GID (files
  stay owned by you on the host);
- imports the package from `src/` via `PYTHONPATH`, without installing anything on top of the
  image's torch; it only adds CVXPY to the user site (`.container-home/`, ignored by Git)
  for the E0 oracle. It is the same exception to `uv` as Kaggle/Colab
  (`CONSTITUTION.md` §3);
- sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA starts and records
  `RAM_CONTAINER_IMAGE` and `RAM_EXECUTION_HOST` in each run's `environment`.

One-off commands: `legion/container.sh exec <cmd>`, `legion/container.sh shell`.

## 6. Common problems

| Symptom | Likely cause | What to do |
|---|---|---|
| `no kernel image is available for execution on the device` | PyTorch without `sm_120` kernels | Use the container (not an old system torch); `make legion-check` flags it as `fail`. |
| `CUDA driver version is insufficient` | Driver older than the image's CUDA | Update the driver or pin an earlier tag with `RAM_IMAGE`. |
| `could not select device driver "" with capabilities: [[gpu]]` | Container Toolkit missing or Docker not restarted | Repeat step 3 of §2. |
| `permission denied ... docker.sock` | User outside the `docker` group | `sudo usermod -aG docker $USER` and log back in. |
| `manifest code fingerprint does not match` | You changed code after generating the manifest | `make legion-manifests` (and document the change). |
| `determinism: fail` in `legion-check` | Non-deterministic kernels or missing cuBLAS variable | Do not launch the benchmark; review the environment first. |

## 7. Alternative without Docker: native `uv` (applied)

Since 2026-10-30, `uv.lock` installs torch 2.15 from PyPI, whose Linux wheel ships
CUDA 13.2 with `sm_120` kernels. On the Legion's Ubuntu (or on WSL2),
`make install` and the `make local-*` targets are enough. Full guide:
[`escritorio_uv.md`](./escritorio_uv.md).
