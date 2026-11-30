# Amendment 2026-10-30 — nuclear projection in float32

Protocol `RAM-2026-10-13-v1`. Amendment to the **numerical profile**, made before
any benchmark training and before any access to the test set.

## What changes

| | Before (specification §2) | Now (default profile) |
|---|---|---|
| Training | float32, no AMP or TF32 | **same** |
| SVD and reconstruction of the joint projection (PSGD-M, ADMM Z step, final P(W), layerwise E4) | float64, NumPy/LAPACK, CPU | **float32**, PyTorch/LAPACK, CPU |
| Computation of the common threshold `t` | float64 accumulation | **same** (float64) |
| Feasibility after each PSGD-M minibatch | float64 SVD of the returned copy | **certified float64 upper bound**, no second SVD; if insufficient, exact float64 measurement |
| Feasibility at the entry of each active epoch, ADMM Z step, final P(W) | float64 SVD of the returned copy | **same** (exact float64 measurement) |
| Spectral audit: Ω(W), Ω(Z), E(A), spectra, Prop. 9 certificates, final evaluation | float64 | **same** (float64) |
| Primary tolerance | `1e-6 + 1e-5·max(1,|τ|)` | **same** |
| Profile label (`numerical_profile`) | `float32-train_float64-cpu-projection` | `float32-train_float32-cpu-projection` |

The profile is part of the `config_hash`: all `run_id`s change and the manifests
were regenerated. The float64 profile remains available and tested:

```bash
python -m ram_experiments.cli manifest --stage main --projection-dtype float64 --out configs/main_manifest.jsonl
```

## Why

The dominant cost of the benchmark is the PSGD-M projection: about 1.55 million
joint projections (90 runs × 22 active epochs × 783). Measured on a 2.8 GHz Xeon CPU
with 1 thread, a full projection (SVD + reconstruction + measurement) costs:

| Architecture | float64 (before) | float32 + bound (now) | Speedup |
|---|---:|---:|---:|
| 3L | 77.6 ms | 38.8 ms | 2.0× |
| 6L | 74.3 ms | 41.2 ms | 1.8× |
| 9L | 77.4 ms | 49.7 ms | 1.6× |

Half of the gain comes from PyTorch's float32 SVD; the other half from replacing
the second verification SVD with the certified bound. With matrices of this size
(the largest is 784×256), switching to float32 with NumPy/OpenBLAS does **not** speed up
the SVD.

## The certified bound

For each layer, with the actually used factors `Q`, `c`, `Vh` (float32) and the returned
copy `Z`, `Ẑ = Q·diag(c)·Vh` is reconstructed in float64 and the bound

$$
\|Z\|_* \le \sum_i c_i\,\|q_i\|_2\,\|v_i\|_2 + \sqrt{\min(m,n)}\,\|Z-\hat Z\|_F ,
$$

is used, which follows from the triangle inequality over the rank-one terms and from
$\|M\|_* \le \sqrt{\operatorname{rank} M}\,\|M\|_F$. It does not assume that the float32
factors are exactly orthogonal and needs no further SVD. A slack of `1e-12`
(relative and absolute) is added for the rounding of the float64 evaluation itself. If
`bound − τ` exceeds the tolerance, Ω is measured exactly in float64 and, if it still
exceeds it, one retry is made with a conservative radius (`τ − 2·violation`), as before.

This complies with protocol E3: "after every PSGD-M projection, save the violation…; at
least at the beginning/end of each phase, perform a complete float64 measurement". The
per-minibatch violation is a (conservative) upper bound and is measured exactly in
float64 at the entry of each active epoch and at the end of all epochs.

## Evidence (E0 repeated for the new profile)

`tests/test_e0.py` (block "Enmienda 2026-10-30") and `tests/test_audit_fixes.py`:

- The 6 E0 shapes × 5 radii (0, 0.1, 0.8, 1.0, 1.2 Ω) × 2 measurement modes:
  distance to the float64 reference projection ≤ `1e-5·max(1,‖Y‖_F)`, feasibility
  measured in float64 within the primary tolerance, exact zeros with τ = 0 and
  bit-for-bit identity in the interior.
- 3L, 6L and 9L with initial weights and α ∈ {0.6, 0.8, 1.0, 1.1}: the bound never falls
  below the exact Ω. On the boundary, the float32 copy exceeds τ by 1–4·10⁻⁵, about
  1 % of the tolerance, and the bound stays at ≈ 3 % of the tolerance, independent of
  the scale of the weights (also tested with weights ×3).
- 50 cases with random non-orthogonal factors: the bound remains an upper bound.
- Layerwise projection (E4) in float32 versus float64.
- Retry path, profile-label validation, float32/float64 manifests
  with disjoint identities, PSGD-M with an active budget feasible after every
  projection in both profiles, and close float32/float64 trajectories.

The CVXPY oracle of E0 still compares the float64 reference implementation; the
float32 profile is validated against it.

## What does not change in the paper

The manuscript (§6.3) says: "For the primary float32 training outputs, spectral
measurements are reevaluated in float64 and feasibility uses 1e-6+1e-5 max(1,|τ|)". That
remains true. It would be worth adding a sentence like the following to the description
of the evaluation:
"The projection is computed in single precision with a common threshold accumulated in
double precision; feasibility after each projection is certified by a double-precision
upper bound on Ω, and an exact double-precision measurement is taken at every epoch."

`MATHEMATICAL_IMPLEMENTATION_SPECIFICATION.md` (§2, "Numerical implementation") belongs
to the hashed handoff package (`SHA256SUMS.json`) and is not modified: this amendment
complements it.
