# Implementation — map, status and limits

Protocol: `RAM-2026-10-13-v1`. This document precisely distinguishes what is **implemented
and tested** from what remains **pending execution** or implementation.

## Actual status (October 29, 2026, after the audit)

| Block | Status | Evidence |
|--------|:------:|-----------|
| Project structure (`uv`, Ruff, pre-commit, Makefile) | ✅ | `make check` green on CPU. |
| Mathematical core (Ω, graph energy, D, effective rank) | ✅ | `tests/test_e0.py`. |
| Joint nuclear projection (sort + float64, tau=0, interior, idempotence) | ✅ | `tests/test_e0.py`; CVXPY/CLARABEL oracle. |
| Spectral and layerwise projection | ✅ | `tests/test_e0.py`. |
| NUC gradient via autograd | ✅ | `tests/test_e0.py`. |
| Spectral norm (effective vs original weights) | ✅ | `tests/test_e0.py`. |
| ADMM rules: phases, `tau0`, `rho`, double rescaling | ✅ | `tests/test_e0.py`, `tests/test_training.py`. |
| PSGD-M (projection at epoch entry and after each minibatch) | ✅ | `tests/test_training.py`. |
| N workers on 1–2 GPUs with a shared queue | ✅ | `scripts/run_parallel.py` (`run_dual_gpu.py` forwards to it); no `DataParallel`. |
| Warmup of STD references | ✅ | `run --methods STD` + phase 1 of the script. |
| Deterministic split, pilot prefixes, normalization | ✅ | `tests/test_training.py`. |
| Manifest 36 pilot / 540 E2 + 60 E4 + 10 continuations | ✅ | `tests/test_training.py`. |
| Checkpoint resumption ↔ continuous run | ✅ | `tests/test_training.py`; ADMM with active budget in `tests/test_audit_fixes.py`. |
| Manifest code-fingerprint guard | ✅ | `runner.fingerprint_report`; previously never evaluated (A01). |
| SN measurement without power iterations | ✅ | `models.measurement_mode` (A02). |
| Snapshots 0/3/8/15/25, `failure_state.pt`, pre-adaptation state | ✅ | `train.py` (A03, A06). |
| float32 remeasurement + projection retry | ✅ | `projection.project_joint_torch` (A05). |
| Per-epoch E3 logging (both τ, certificates, full gradient as a diagnostic) | 🟡 | `epochs.jsonl`; CSVs and figures missing (A07, P03). |
| Legion: PhysicsNeMo container, `env-check`, N workers with a shared queue | ✅ (no real GPU yet) | `legion/`, `hardware.py`, `scripts/run_parallel.py`. |
| PhysicsNeMo `.mdlus` export | ✅ | `integrations/physicsnemo.py`; bit-for-bit round trip. |
| Local `uv` environment with GPU (`uv.lock` with CUDA torch from PyPI) and `make local-*` | ✅ (no real GPU yet) | `docs/escritorio_uv.md`; `env-check --require-cuda`. |
| Bounded sessions on the desktop (`make local-session`): hour limit, thermal logging, temperature stop, `WORKERS`/`THREADS` lock | ✅ (tested on CPU: time cutoff, Ctrl+C and thermal stop yield weights and metrics bit-for-bit identical to an uninterrupted run) | `scripts/legion_session.sh`; `docs/escritorio_uv.md` §5. |
| Kaggle T4 x2: 4 workers, chained sessions, `kaggle_ops.py` operator | ✅ (simulated locally, not run on Kaggle) | `sessions.py`, `scripts/kaggle_ops.py`, `tests/test_kaggle_sessions.py`; chained = bit-for-bit identical to uninterrupted. |
| E1: SC, QG without uniqueness, sharpness case | ✅ (analytical cases) | `tests/test_e1.py`. |
| E1: controlled ADMM diagnostic with an oracle solution | ⏳ | Pending; requires implementing the full quadratic case. |
| 36-run pilot | ⏳ | Code ready; **not executed** (requires data/GPU). |
| E2–E4 (benchmark) | ⏳ | Runner ready; **not executed**. |
| E3/E5/E6 (analysis, figures, compression) | 🟡 | Metrics and certificates are exported; figures and compression missing. |
| Final test evaluation | 🔒 | Blocked by design (`evaluate-test` requires a frozen selection). |
| Kaggle notebooks | ✅ (generated) | `kaggle/`; not executed on Kaggle from this machine. |

**There are no benchmark results in this repository.** Any table or figure in the
manuscript remains provisional until E0/E1, the pilot and the benchmark are executed.

## Specification → modules map

| Specification section | Module | Key functions |
|------------------------------|--------|-----------------|
| §1 Objects, Ω, A(W), E(A), D | `energy.py` | `omega`, `graph_adjacency`, `graph_energy`, `spectral_dimension` |
| §2 Joint projection | `projection.py` | `project_joint`, `project_joint_torch`, `ProjectionPolicy` |
| §3 Spectral operations | `projection.py`, `energy.py` | `project_spectral`, `spectral_summary`, `effective_rank` |
| §4 ADMM and schedule | `methods.py`, `train.py` | `budget_phase`, `adapt_rho`, `initial_tau0`, `train_run` |
| §5 PSGD-M and layerwise allocation | `projection.py`, `train.py` | `allocate_radii`, `project_layerwise` |
| §6 Models and certificates | `evaluate.py` | `spectral_report`, `feasibility_report`, `evaluation_record` |
| §7 KKT / stability | `evaluate.py`, `tests/test_e1.py` | perturbation and QG bounds |
| §8 Pending interface | `train.py`, `runner.py`, `cli.py` | `train_run`, `execute_manifest` |
| Split and data | `data.py` | `prepare_dataset`, `build_bundles`, `load_bundle` |
| Inventory and deduplication | `manifest.py` | `generate_main_manifest`, `validate_manifest` |
| Budgeted execution | `runner.py` | `execute_manifest`, `RunOutcome` |
| Two GPUs | `scripts/run_parallel.py` | per-GPU workers, `CUDA_VISIBLE_DEVICES`, `--claim-dir`, `--order cost` |

## Numerical conventions

- Training in `float32`, without AMP and with TF32 disabled; `set_determinism` fixes
  seeds and `torch.use_deterministic_algorithms(..., warn_only=True)`.
- Projection on CPU with the `float32` profile by default (amendment 2026-10-30; `float64`
  available with `manifest --projection-dtype float64`). Threshold always accumulated in
  float64; spectral audit always in float64. Previously: projection in `float64`, then
  conversion back to the training dtype/device. This profile is recorded in every run.
- Primary tolerance: `1e-6 + 1e-5 * max(1, |tau|)`. In float64 E0:
  `1e-10 + 1e-10 * max(1, tau)`.
- The projection is a floating-point approximation, **not** a rigorous rounding bound.
  If the float32 result is not feasible, one retry is made in float64 and it is
  recorded; if it persists, the run fails as `numerical_failure`.
- Truncated SVD is never used in the main suite.

## Implementation decisions to review before the benchmark

1. **`tau` for methods without a budget.** STD, WD, NUC and SN are trained once
   (they do not depend on `alpha`) and are evaluated against `Omega(W_STD)` (scale `alpha=1`). The
   multi-`alpha` analysis will be done reusing checkpoints, without retraining.
2. **PSGD-M's `tau0`.** It is initialized at the end of epoch 3 as
   `max(Omega(W^3), tau_final)`, same as ADMM; this makes the 4–8 transition well defined.
3. **PSGD-M projection on CPU, float32 profile.** The specification asked for float64; the
   amendment of 2026-10-30 adopts float32 (threshold in float64, per-minibatch certified
   bound, exact float64 measurement per epoch), 1.6–2.0× faster per projection. See
   `docs/ENMIENDA_2026-10-30_proyeccion_float32.md`. GPU projection is not
   implemented: it would be another profile and would require E0 on that device.
4. **WD/NUC selection.** `analyze` selects one coefficient per
   dataset/architecture/alpha using the mean of `|Omega/tau - 1|` over the five seeds,
   ties within 1e-12 → lower validation loss → lower coefficient, and flags
   `energy_match_within_5pct`. The paired E2 comparisons remain pending.
5. **E4 continuation 25→100.** Copies the parent checkpoint and resumes with `epochs=100`; requires
   E2 to be complete. The runner fails with a clear message if the parent is missing.

## What remains to close out the work

- Run `make e0` on float64 CPU and archive `E0/E0_E1_report.json`.
- Run the 36-run pilot and measure time/memory per cell.
- Agree on the budget and freeze `configs/main_manifest.jsonl`.
- Run E2 (540), E4 (60 + 10 continuations) in Kaggle shards.
- Implement E3/E5/E6: figures, per-epoch certificates, E(A)/Ω ratios, real compression.
- Close the validation-based selection and **only then** evaluate test once.
- Update the manuscript with results; do not anticipate conclusions.
