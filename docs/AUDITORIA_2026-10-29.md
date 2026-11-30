# Code ↔ paper audit — October 29, 2026

Protocol `RAM-2026-10-13-v1`. Branch `feat/legion-physicsnemo`, on top of `main@bcd77eb`.

**Audited question.** Does the `ram_experiments` package implement what the revised
manuscript claims (`manuscript/manuscrito_RAM.tex` and `sections/01–03`) and what is
fixed by the documents that operationalize it (`MATHEMATICAL_IMPLEMENTATION_SPECIFICATION.md`,
`EXPERIMENTAL_PROTOCOL.md`, `CLAIMS_AND_EVIDENCE_MATRIX.md`)?

**Short verdict.** The mathematical core matches the paper: Ω, A(W), E(A), the
joint projection (Prop. 6), the spectral projection (Prop. 7), the scaled ADMM with its
update order and the dual rescaling (§5), the certificates of Prop. 9, the
3/5/17 schedule and the 540 + 60 + 10 inventory. The deviations found were in the
**instrumentation** (measurement, checkpoints, failures, run identity) and in the
**severity of E0**, not in the formulas. Those of high or medium impact were corrected
on this branch; what remains is analysis work (E3–E6) already marked as pending.

There are no benchmark results: nothing in this audit is evidence about ADMM.

---

## 1. What was done and with what

| Step | Detail |
|---|---|
| Handoff-package integrity | All 41 files in `SHA256SUMS.json` match; `recorded_results.json` records 227/227 checks passed. |
| Cross-reading | Manuscript (sections 1–7), specification §1–§8, protocol E0–E6, matrix AF01–AF15 against the 12 modules in `src/`. |
| Original suite | 39/39 tests passed on `bcd77eb`. |
| Targeted probes | Script that runs every suspicion against the original code (SN, NaN, float32 copy, numerical failure, checkpoints). Results in §4. |
| Suite after the changes | 59/59 tests: E0 24 (4 CVXPY oracle cases), E1 4, audit regressions 17, training 13, smoke 1. Ruff clean. |
| Verification environment | x86-64 CPU, Python 3.11, PyTorch 2.15.0 (PyPI wheel; the CPU index of `uv.lock` was not reachable from the audit environment), NumPy 2.4.6, CVXPY 1.9.3, nvidia-physicsnemo 2.2.2. |
| **Not verified** | Execution on the RTX 5060, the PhysicsNeMo Docker container and real MNIST/Fashion-MNIST data. That is covered by `make legion-check` + `make legion-e0` on the Legion (see `docs/legion.md`). |

---

## 2. What matches the paper

| Element of the paper | Where | Code | Status |
|---|---|---|---|
| Ω(W) = 2 Σ‖W_ℓ‖_*, τ = 2 ⇒ Σ‖W_ℓ‖_* ≤ 1 | eq. (2), §3 | `energy.omega`, `test_factor_of_two_in_budget` | ✅ |
| A(W) symmetric, signed, consecutive blocks, no biases; E(A) = ‖A‖_* | eq. (1)–(2) | `energy.graph_adjacency`, `graph_energy` | ✅ |
| Ω/2 ≤ E(A) ≤ Ω; counterexample E = 2√2, Ω = 4 | Prop. 1 | `test_graph_energy_counterexample`, `test_energy_bounds_and_dimension_counts` | ✅ |
| D = 394, 554, 730; parameters 235 146 / 248 682 / 266 618 | §3, Table 1 | `energy.dimension_counts` (recomputed) | ✅ |
| Joint projection: common threshold, interior / τ = 0 / boundary cases, j\* by sorting | Prop. 6 and the j\* equation | `projection._project_singular_values` | ✅ |
| t = 2ν/ρ and recorded convention | §4 | `threshold_convention` in every record | ✅ |
| Spectral projection = singular-value clipping, ≠ rescaling | Prop. 7 | `project_spectral`, `test_spectral_projection_diag_2_1` | ✅ |
| Effective rank via entropy, r_eff(0) = 0 | §4 | `energy.spectral_summary` | ✅ |
| Scaled Lagrangian; order W,b → Z = Π(W+u) → u ← u + r; no W ← Z | eq. (augmented), Alg. 1 | `train_run` (ADMM block) | ✅ |
| r = W − Z, s = ρ(Z − Z_old) with the ρ used in the epoch | Alg. 1 | `methods.residual_norms` | ✅ |
| u ← (ρ_k/ρ_{k+1})·(u + r) with the actual ρ after clipping | §5 | `methods.adapt_rho` + `test_rho_limits_preserve_scaled_dual` | ✅ |
| Feasibility bounds: direct ≤ nuclear ≤ dimensional | Prop. 9 | `evaluate.feasibility_report` (now in float64, see A08) | ✅ |
| PSGD-M: momentum 0.9, projection at the entry of each active epoch and after each minibatch, no projection of the buffer | §5, E2 | `train_run` (PSGD-M block) | ✅ |
| WD on weights **and** biases; NUC with autograd and without biases; SN with 1 power iteration, eps 1e-12 | protocol, methods | `methods.py`, `models.apply_spectral_norm` | ✅ |
| Schedule 3 warmup / 5 transition / 17 fixed; τ0 = max(Ω(W³), τ_final) frozen | spec. §4 | `methods.budget_phase`, `initial_tau0` | ✅ |
| Seeds 42, 123, 456, 789, 1024; split PCG64(20261013); normalization with train only | protocol | `config.py`, `data.py` | ✅ |
| Batch 64, LR 0.01, momentum 0.9, no Nesterov, float32 without AMP or TF32 | protocol | `TrainConfig`, `set_determinism` | ✅ |
| Tolerances 1e-6 + 1e-5·max(1,\|τ\|) (float32) and 1e-10 + 1e-10·max(1,τ) (E0) | §6, spec. §2 | `config.feasibility_tolerance`, `strict_tolerance` | ✅ |
| Inventory 540 E2 + 60 E4 + 10 continuations; pilot 36 | §6.3, protocol | `manifest.py` | ✅ |
| Primary model = W from the last epoch; Z and P(W) secondary with the same biases | §6.3, E3 | `_write_final_artifacts` | ✅ |

---

## 3. Deviations found

Severity: **High** = may invalidate the identity or traceability of the runs;
**Medium** = violates the specification and alters artifacts or diagnostics;
**Low** = violation without a relevant numerical effect, or a robustness improvement.

| ID | Sev. | Finding (original code) | Reference | Status |
|---|---|---|---|---|
| A01 | High | The manifest's code fingerprint was **never checked**: `execute_manifest` passed a fixed `fingerprint_mismatch=False` and `skip_fingerprint_check` was unused. An old manifest could run with different code under the same `run_id`. | protocol, "Identity…" | ✅ Fixed: compared before execution; `--skip-fingerprint-check` explicit and recorded. |
| A02 | Medium | SN: reading `layer.weight` in `train` mode executes a power iteration. The per-epoch logging (Ω(W), spectra) mutated `_u`/`_v` and altered the SN trajectory. Confirmed by probe. | spec. §3; E3 ("logging does not alter state") | ✅ Fixed: `measurement_mode` (eval + no_grad, restores the mode). |
| A03 | Medium | On `numerical_failure` or OOM, `checkpoint.pt` was overwritten with the mid-epoch state, labeled as the last complete epoch. Resuming started from a mislabeled state. | failure table | ✅ Fixed: separate `failure_state.pt`; `checkpoint.pt` stays at the last valid boundary. |
| A04 | Medium | A non-converging SVD or a NaN in the projection ended up as a generic `status="error"`; an infeasible Z in ADMM was not declared a failure. | failure table; spec. §2 | ✅ Fixed: `ProjectionError` → `numerical_failure`; infeasible Z after the retry → failure. |
| A05 | Medium | The float32 copy actually returned was not remeasured and there was no retry (`retry_on_violation` existed but was unused); the float64 output was measured instead. | spec. §2, "Numerical implementation" | ✅ Fixed. Practical risk was low (§4: excess 1.7e-8–5.3e-7 versus tolerances 2.6e-3–6.2e-3). As a bonus a redundant SVD is removed: 2 per projection instead of 3. |
| A06 | Medium | Only `checkpoint.pt` existed (overwritten): no checkpoints at 0, 3, 8, 15, 25 and no spectra for epoch 0; the checkpoint did not save Z_old, u_old, ρ_used. E3 (diagnostics at 3, 8, 15, 25) and E5 (epochs 0 and 25) were not feasible. | protocol "Identity…", E3, E5; spec. §4 | ✅ Fixed: `checkpoints/epoch_XXX.pt` + epoch-0 spectra + pre-adaptation state. |
| A07 | Medium | Incomplete per-epoch E3 logging: missing W and Z violations against both τ, Σ‖W−Z‖_*, the two Prop. 9 certificates, the maximum violation after the PSGD-M projections and the full gradient with e, s, r (Prop. 10). | E3; Prop. 9–10 | 🟡 Partial: all of that is logged in `epochs.jsonl` (full gradient at 3, 8, 15, 25 as a **diagnostic**, `stationarity_certificate_applicable=false`). E3 CSVs/figures and evaluating Z and P(W) on train/val every epoch are still missing. |
| A08 | Low | `feasibility_report` computed Σ‖W−Z‖_* in float32 (the rest in float64). | spec. §2 (spectral audit in float64) | ✅ Fixed. |
| A09 | Low | A crash between writing `epochs.jsonl` and saving the checkpoint duplicated records on resume. | resumption | ✅ Fixed. |
| A10 | Low | On CUDA, `use_deterministic_algorithms(warn_only=True)` without `CUBLAS_WORKSPACE_CONFIG` leaves cuBLAS non-deterministic with only a warning. | numerical profile | ✅ Fixed + `env-check` checks bit-for-bit equality over 20 steps. |
| A11 | Low | WD/NUC calibration: exact ties (not "within 1e-12") and `no_energy_match` only when there were no eligible candidates, without the 5 % band. | protocol, calibration | ✅ Fixed: tolerance-based rule and `energy_match_within_5pct` flag over the mean of \|Ω/τ − 1\|. The per-pair/per-seed comparisons remain pending in E2. |
| A12 | Low | `ProjectionPolicy.device` was recorded, but the SVD always ran on NumPy/CPU: a "cuda" profile would have been mislabeled. | spec. §8 (profiles) | ✅ Fixed: only `cpu` is accepted. |
| A13 | Low | E4: the null-reference case (q_ℓ = 1/m) was not recorded; the layerwise projection neither remeasured the returned copy nor checked per-layer feasibility. | spec. §5 | ✅ Fixed. |
| A14 | Low | E0 laxer than the specification: ×10 slack on the strict tolerance; the oracle accepted `OPTIMAL_INACCURATE` with tolerance 1e-6 and a single case. | protocol E0; spec. §2 | ✅ Fixed: strict tolerance, idempotence, exact zeros; oracle with `OPTIMAL` status, 1e-7·max(1,‖Y‖_F) and 4 cases (≤ 4×4). |
| A15 | — | Performance: per-sample `DataLoader` and 4–5 GPU synchronizations per minibatch. | — | ✅ Device-resident batches, **bit-for-bit identical** to those of the `DataLoader` (tested) and 1 synchronization per step. Does not change the algorithm. |

### Pending (not fixed on this branch)

| ID | What is missing | Reference |
|---|---|---|
| P01 | `verify` saves only the pytest output; `E0/projection_oracle.csv`, `counterexamples.csv`, `gradient_check.csv` are missing. | protocol E0, "Outputs" |
| P02 | Controlled ADMM E1 case with oracle P_C(W\*). | protocol E1 (already marked ⏳) |
| P03 | E3: `dynamics`, `feasibility_certificates`, `stationarity_applicability` CSVs and figures; evaluating Z and P_final(W) on train/val every epoch. | E3 |
| P04 | STD/WD/NUC/SN are evaluated in `final_evaluation.json` only against τ(α=1). The analysis must compute the violation against the three τ (the weights are saved; no retraining required). | spec. §6 ("All methods … against the three final budgets") |
| P05 | E5 over checkpoints (E(A)/Ω ratios) and E6 (per-stage costs and compression with a real artifact). | E5, E6 |
| P06 | `run --allow-test` allows evaluating test during training without a frozen selection. Recommendation: remove it or require `--confirm-frozen`. | protocol, step 6 |
| P07 | Per-epoch snapshots increase disk usage (estimate: 10–15 GB for the full suite). Not a problem on the Legion; watch the `/kaggle/working` limit. | — |

### Observations on the manuscript (editorial)

| ID | Observation |
|---|---|
| M01 | §6.1 cites `comprobaciones/verificar_matematica.py`; in the repository the script is `mathematical_checks/verify_mathematics.py`. |
| M02 | τ0 = max(Ω(W³), τ_final) is also used in PSGD-M (implementation decision, `CONSTITUTION.md` §9). It is written neither in the specification nor in the manuscript, and it defines the PSGD-M transition; it should be stated. |
| M03 | Alg. 1 initializes Z⁰ = Π_{C_τ}(W⁰). The implementation initializes Z = W³ with τ0 ≥ Ω(W³), which is exactly Π_{C_τ0}(W³): it is consistent, but the text should describe the warmup and the τ0 rule so the experiment is reproducible from the paper. |
| M04 | The per-epoch training loss in `epochs.jsonl` is a running average during the epoch (now labeled `train_loss_kind`). The generalization gap must use the full pass from `final_evaluation.json`, as required by §6.3. |
| M05 | The manuscript's AI statement describes the mathematical review. If the code and the experimental audit also rely on AI assistants, the authors may want to mention it when updating that statement. |

---

## 4. Probe evidence (original code `bcd77eb`)

| Probe | Result |
|---|---|
| Manifest fingerprint vs. sources | matched (`b2bc92b1…`), but the guard that would check it never ran (A01). |
| SN: reading weights in `train` mode | `_u` changes (**yes**); in `eval` it does not change. |
| NaN in `project_joint` | `LinAlgError: SVD did not converge` (not traced as `numerical_failure`). |
| float32 copy after projecting (3L/9L, α = 0.6/0.8, initial weights) | excess over τ from 1.7e-8 to 5.3e-7; tolerances 2.6e-3 to 6.2e-3. |
| Forced numerical failure (LR = 1e6) | `checkpoint.pt` with `epoch=0` but weights from the middle of epoch 1. |
| Files after 3 epochs | no `spectra_epoch_000`, no per-epoch checkpoints. |

---

## 5. How to reproduce this audit

```bash
make check                                  # lint + formatting + tests
uv run python -m ram_experiments.cli verify --suite E0,E1,AUDIT --out E0
# On the Legion, additionally, the part that could not be executed here:
make legion-up && make legion-check && make legion-e0
```

**Update 2026-10-30.** The projection moved to the float32 profile (see
`docs/ENMIENDA_2026-10-30_proyeccion_float32.md`); E0 was repeated for that profile and the
suite now has 90 tests (including the Kaggle ones and those of the GPU-enabled `uv`
environment). The manifests were regenerated again.

The `configs/*.jsonl` manifests were regenerated with this branch's code fingerprint
(`36200f4a…`). Any later change to `src/`, `pyproject.toml` or `uv.lock` requires
regenerating them: the runner now refuses to execute an outdated manifest.
