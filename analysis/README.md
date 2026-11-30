# analysis/

Aggregated metrics for the paper's 610 runs (540 from E2 and 70 from E4).

| File | Origin |
|---|---|
| `runs.csv` | Output of `ram-experiments analyze` over the run directories. One row per run with `W`, `Z` and `Π_{C_τ}(W)` (columns `w_*`, `z_*`, `pw_*`). |

`runs.csv` is the input artifact for `scripts/resultados_articulo.py`. The raw directories
of each run (checkpoints and histories, ~9.8 GB) are not versioned; they are regenerated
by training, and `ram-experiments analyze` rewrites this CSV.

Main columns of `runs.csv`:

- `run_id`, `stage` (`E2`/`E4`), `dataset`, `architecture`, `seed`, `method`, `alpha`,
  `reg_lambda`, `allocation`, `epochs`;
- `w_*`: primary (ADMM) or only model;
- `z_*` and `pw_*`: iterate `Z` and projection `Π_{C_τ}(W)` in ADMM;
- `*_val_loss`, `*_val_accuracy`, `*_omega`, `*_violation`, `*_feasible`.

All metrics are **validation** metrics; the official test set was not evaluated.
