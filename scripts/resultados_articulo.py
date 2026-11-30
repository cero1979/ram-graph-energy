"""Tables, numbers and figures of the results (E2 and E4) from ``analysis/runs.csv``.

Usage, from the repository root::

    uv run python scripts/resultados_articulo.py

or, equivalently, ``make reproduce``.

Writes:

* ``results/numbers/results_numbers.tex``: ``\\Res...`` macros with every number cited in the text.
* ``results/numbers/results_numbers.json``: the same numbers as a JSON dictionary.
* ``results/tables/tab_*.tex``: tables (booktabs) ready to include with ``\\input``.
* ``results/figures/fig_*.pdf`` (and ``.png`` previews).
* ``results/csv/E2_paired_differences.csv``, ``results/csv/E2_calibration.csv``,
  ``results/csv/E4_paired_differences.csv``: the data behind each table.

This repository does not contain the manuscript: the output paths are independent of
LaTeX and the generated tables are data fragments, not the article document.

Protocol rules it applies: validation data (the test set is not used); seed-paired
differences with mean ± sample SD and t 95% CI per cell (n = 5); practical band of
±0.5 pp without speaking of equivalence; in ADMM the primary model is W (Z and P(W)
secondary); feasibility of all methods with tolerance 1e-6 + 1e-5·max(1, |τ|); the
WD/NUC calibration is recomputed with the preregistered rule (minimum mean of
|Ω/τ − 1|; tie ≤ 1e-12 → lower validation loss → lower λ; "similar energy" if the
mean ≤ 0.05).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

DATASETS = ("mnist", "fashion_mnist")
DS_LABEL = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
ARCHS = ("3L", "6L", "9L")
CELLS = [(ds, ar) for ds in DATASETS for ar in ARCHS]
SEEDS = (42, 123, 456, 789, 1024)
ALPHAS = (1.0, 0.8, 0.6)
GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
WIDTHS = {  # Table 1 of the manuscript
    "3L": (784, 256, 128, 10),
    "6L": (784, 256, 128, 64, 64, 32, 10),
    "9L": (784, 256, 128, 128, 64, 64, 32, 32, 16, 10),
}
BAND = 0.05  # similar energy: mean of |Ω/τ − 1| ≤ 5 %
TIE = 1e-12
PRACTICAL_PP = 0.5
COLLAPSE_ACC = 0.20  # chance = 0.10 with 10 classes


def tol(tau: float) -> float:
    return 1e-6 + 1e-5 * max(1.0, abs(tau))


# ------------------------------------------------------------------------------- reading
def _num(text: str) -> float | None:
    return None if text in ("", "nan", "None") else float(text)


def _bool(text: str) -> bool | None:
    return {"True": True, "False": False}.get(text)


def load_runs(path: Path) -> list[dict]:
    runs = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            runs.append(
                {
                    "stage": row["stage"],
                    "method": row["method"],
                    "dataset": row["dataset"],
                    "arch": row["architecture"],
                    "seed": int(row["seed"]),
                    "alpha": _num(row["alpha"]),
                    "lam": _num(row["reg_lambda"]),
                    "alloc": row["allocation"] or None,
                    "cont": "-cont-" in row["run_id"],
                    "epochs": int(float(row["epochs"])),
                    "run_id": row["run_id"],
                    **{
                        f"{v}_{k}": (
                            _bool(row[f"{v}_{k}"]) if k == "feasible" else _num(row[f"{v}_{k}"])
                        )
                        for v in ("w", "z", "pw")
                        for k in ("val_accuracy", "val_loss", "omega", "feasible", "violation")
                    },
                }
            )
    return runs


class Index:
    def __init__(self, runs: list[dict]) -> None:
        self.runs = runs
        self.by = {}
        for r in runs:
            key = (
                r["stage"],
                r["method"],
                r["dataset"],
                r["arch"],
                r["seed"],
                r["alpha"],
                r["lam"],
                r["alloc"],
                r["cont"],
            )
            if key in self.by:
                raise SystemExit(f"duplicate run: {key}")
            self.by[key] = r
        self.std = {
            (r["dataset"], r["arch"], r["seed"]): r
            for r in runs
            if r["stage"] == "E2" and r["method"] == "STD"
        }

    def get(
        self, method, ds, ar, seed, *, stage="E2", alpha=None, lam=None, alloc=None, cont=False
    ):
        return self.by.get((stage, method, ds, ar, seed, alpha, lam, alloc, cont))

    def omega_std(self, ds, ar, seed):
        return self.std[(ds, ar, seed)]["w_omega"]

    def tau(self, ds, ar, seed, alpha):
        return alpha * self.omega_std(ds, ar, seed)


# ------------------------------------------------------------------------------- statistics
def describe(values: list[float]) -> dict:
    x = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    n = len(x)
    out = {
        "n": n,
        "mean": float(x.mean()) if n else math.nan,
        "sd": float(x.std(ddof=1)) if n > 1 else math.nan,
    }
    out["ci"] = float(stats.t.ppf(0.975, n - 1) * out["sd"] / math.sqrt(n)) if n > 1 else math.nan
    out["min"] = float(x.min()) if n else math.nan
    out["max"] = float(x.max()) if n else math.nan
    out["excludes0"] = bool(n > 1 and abs(out["mean"]) > out["ci"])
    return out


# ------------------------------------------------------------------------------- calibration
def calibrate(ix: Index) -> dict:
    selection = {}
    for ds, ar in CELLS:
        for method in ("WD", "NUC"):
            for alpha in ALPHAS:
                candidates = []
                for lam in GRID:
                    dist, loss = [], []
                    for seed in SEEDS:
                        r = ix.get(method, ds, ar, seed, lam=lam)
                        if r is None or r["w_omega"] is None:
                            continue
                        dist.append(abs(r["w_omega"] / ix.tau(ds, ar, seed, alpha) - 1.0))
                        loss.append(r["w_val_loss"])
                    if len(dist) == len(SEEDS):
                        candidates.append((float(np.mean(dist)), float(np.mean(loss)), lam))
                best_d = min(c[0] for c in candidates)
                tied = [c for c in candidates if c[0] - best_d <= TIE]
                d, loss, lam = min(tied, key=lambda c: (c[1], c[2]))
                selection[(ds, ar, method, alpha)] = {
                    "lam": lam,
                    "dist": d,
                    "match": d <= BAND,
                    "n_candidates": len(candidates),
                }
    return selection


# ------------------------------------------------------------------------------- compared configurations
def configs(selection: dict):
    """(label, run function(ds, ar, seed) -> run, variant, α) in the order of the tables."""
    rows = [("SN", lambda ix, ds, ar, s: ix.get("SN", ds, ar, s), "w", None)]
    for alpha in ALPHAS:
        rows += [
            (
                "WD*",
                (
                    lambda a: (
                        lambda ix, ds, ar, s: ix.get(
                            "WD", ds, ar, s, lam=selection[(ds, ar, "WD", a)]["lam"]
                        )
                    )
                )(alpha),
                "w",
                alpha,
            ),
            (
                "NUC*",
                (
                    lambda a: (
                        lambda ix, ds, ar, s: ix.get(
                            "NUC", ds, ar, s, lam=selection[(ds, ar, "NUC", a)]["lam"]
                        )
                    )
                )(alpha),
                "w",
                alpha,
            ),
            (
                "ADMM (W)",
                (lambda a: lambda ix, ds, ar, s: ix.get("ADMM", ds, ar, s, alpha=a))(alpha),
                "w",
                alpha,
            ),
            (
                "ADMM (Z)",
                (lambda a: lambda ix, ds, ar, s: ix.get("ADMM", ds, ar, s, alpha=a))(alpha),
                "z",
                alpha,
            ),
            (
                "PSGD-M",
                (lambda a: lambda ix, ds, ar, s: ix.get("PSGD-M", ds, ar, s, alpha=a))(alpha),
                "w",
                alpha,
            ),
        ]
    return rows


def paired_vs_std(ix: Index, getter, variant: str):
    """Δ accuracy (pp) versus STD per cell: {cell: [Δ per seed]}."""
    out = {}
    for ds, ar in CELLS:
        diffs = []
        for seed in SEEDS:
            r = getter(ix, ds, ar, seed)
            base = ix.std[(ds, ar, seed)]
            if r is not None and r[f"{variant}_val_accuracy"] is not None:
                diffs.append(100 * (r[f"{variant}_val_accuracy"] - base["w_val_accuracy"]))
        out[(ds, ar)] = diffs
    return out


# ------------------------------------------------------------------------------- LaTeX formatting
def f(x: float, d: int = 2, sign: bool = False) -> str:
    if x is None or not math.isfinite(x):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    # \\ensuremath: the number works the same in text and inside $...$
    if s.startswith("-"):
        return "\\ensuremath{-}" + s[1:]
    return ("\\ensuremath{+}" + s[1:]) if sign else s


def sci(x: float) -> str:
    e = round(math.log10(x))
    return f"\\ensuremath{{10^{{{e}}}}}"


def sci_num(x: float, digits: int = 1) -> str:
    e = math.floor(math.log10(abs(x)))
    return f"\\ensuremath{{{x / 10**e:.{digits}f}\\times10^{{{e}}}}}"


class Macros:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def add(self, name: str, value: str) -> None:
        if not name.isalpha():
            raise ValueError(f"invalid macro name: {name}")
        self.items.append((name, value))

    def write(self, path: Path) -> None:
        lines = [
            "% Generated by scripts/resultados_articulo.py from analysis/runs.csv. Do not edit by hand."
        ]
        lines += [f"\\newcommand{{\\Res{name}}}{{{value}}}" for name, value in self.items]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_json(self, path: Path) -> None:
        """Write the numbers as a JSON dictionary, without depending on LaTeX."""
        payload = {
            "_source": "scripts/resultados_articulo.py from analysis/runs.csv",
            "n_numbers": len(self.items),
            "numbers": dict(self.items),
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


ALPHA_WORD = {1.0: "One", 0.8: "Eight", 0.6: "Six"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="analysis/runs.csv")
    parser.add_argument("--tex-dir", default="results/tables")
    parser.add_argument("--fig-dir", default="results/figures")
    parser.add_argument("--csv-dir", default="results/csv")
    parser.add_argument("--numbers-dir", default="results/numbers")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    runs = load_runs(Path(args.runs))
    ix = Index(runs)
    tex_dir = Path(args.tex_dir)
    fig_dir = Path(args.fig_dir)
    csv_dir = Path(args.csv_dir)
    numbers_dir = Path(args.numbers_dir)
    for d in (tex_dir, fig_dir, csv_dir, numbers_dir):
        d.mkdir(parents=True, exist_ok=True)
    M = Macros()
    e2 = [r for r in runs if r["stage"] == "E2"]
    e4 = [r for r in runs if r["stage"] == "E4"]
    M.add("NRuns", str(len(runs)))
    M.add("NEtwo", str(len(e2)))
    M.add("NEfour", str(len(e4)))
    M.add("NConstrained", str(sum(r["method"] in ("ADMM", "PSGD-M") for r in e2)))
    std_acc = {
        c: describe([100 * ix.std[(c[0], c[1], s)]["w_val_accuracy"] for s in SEEDS]) for c in CELLS
    }
    M.add("StdAccMin", f(min(v["mean"] for v in std_acc.values())))
    M.add("StdAccMax", f(max(v["mean"] for v in std_acc.values())))

    # ---------------------------------------------------------------- calibration
    selection = calibrate(ix)
    with (csv_dir / "E2_calibration.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(
            [
                "dataset",
                "architecture",
                "method",
                "alpha",
                "selected_lambda",
                "mean_abs_omega_over_tau_minus_1",
                "energy_match",
                "n_candidates",
            ]
        )
        for (ds, ar, m, a), s in sorted(selection.items()):
            w.writerow([ds, ar, m, a, s["lam"], f"{s['dist']:.6f}", s["match"], s["n_candidates"]])
    n_match = sum(s["match"] for s in selection.values())
    M.add("CalMatch", str(n_match))
    M.add("CalCells", str(len(selection)))
    for m in ("WD", "NUC"):
        for a in ALPHAS:
            sel = [selection[(ds, ar, m, a)] for ds, ar in CELLS]
            M.add(f"{m.title()}Match{ALPHA_WORD[a]}", str(sum(s["match"] for s in sel)))
            M.add(f"{m.title()}DistMin{ALPHA_WORD[a]}", f(100 * min(s["dist"] for s in sel), 1))
            M.add(f"{m.title()}DistMax{ALPHA_WORD[a]}", f(100 * max(s["dist"] for s in sel), 1))
            lams = sorted({s["lam"] for s in sel})
            M.add(f"{m.title()}Lam{ALPHA_WORD[a]}", ", ".join(sci(x) for x in lams))
    # range of Ω/Ω_STD at each λ (seed mean per cell): shows the jump of the grid
    ratio_by_lam = {}
    for m in ("WD", "NUC"):
        for lam in GRID:
            means = [
                np.mean(
                    [
                        ix.get(m, ds, ar, s, lam=lam)["w_omega"] / ix.omega_std(ds, ar, s)
                        for s in SEEDS
                    ]
                )
                for ds, ar in CELLS
            ]
            ratio_by_lam[(m, lam)] = (min(means), max(means))
        for lam, word in ((1e-4, "Four"), (1e-3, "Three")):
            lo, hi = ratio_by_lam[(m, lam)]
            M.add(f"{m.title()}RatioLo{word}", f(lo, 2))
            M.add(f"{m.title()}RatioHi{word}", f(hi, 2))

    # ---------------------------------------------------------------- E2: paired differences
    rows = configs(selection)
    paired = {}
    with (csv_dir / "E2_paired_differences.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(
            [
                "config",
                "variant",
                "alpha",
                "dataset",
                "architecture",
                "n",
                "mean_pp",
                "sd_pp",
                "ci95_halfwidth_pp",
                "values_pp",
            ]
        )
        for label, getter, variant, alpha in rows:
            p = paired_vs_std(ix, getter, variant)
            paired[(label, alpha)] = p
            for (ds, ar), diffs in p.items():
                d = describe(diffs)
                w.writerow(
                    [
                        label,
                        variant,
                        alpha,
                        ds,
                        ar,
                        d["n"],
                        f"{d['mean']:.4f}",
                        f"{d['sd']:.4f}",
                        f"{d['ci']:.4f}",
                        " ".join(f"{x:.3f}" for x in diffs),
                    ]
                )

    def cell_means(label, alpha):
        return [describe(paired[(label, alpha)][c])["mean"] for c in CELLS]

    for label, word in (
        ("PSGD-M", "Psgd"),
        ("ADMM (W)", "Admm"),
        ("ADMM (Z)", "AdmmZ"),
        ("WD*", "Wd"),
        ("NUC*", "Nuc"),
    ):
        for a in ALPHAS:
            cm = cell_means(label, a)
            ex = sum(describe(paired[(label, a)][c])["excludes0"] for c in CELLS)
            inband = sum(abs(x) <= PRACTICAL_PP for x in cm)
            M.add(f"{word}DMin{ALPHA_WORD[a]}", f(min(cm), 2, sign=True))
            M.add(f"{word}DMax{ALPHA_WORD[a]}", f(max(cm), 2, sign=True))
            M.add(f"{word}DAvg{ALPHA_WORD[a]}", f(float(np.mean(cm)), 2, sign=True))
            M.add(f"{word}Excl{ALPHA_WORD[a]}", str(ex))
            M.add(f"{word}InBand{ALPHA_WORD[a]}", str(inband))
    M.add(
        "PsgdExclTotal",
        str(sum(describe(paired[("PSGD-M", a)][c])["excludes0"] for a in ALPHAS for c in CELLS)),
    )
    M.add("PsgdOneMaxAbs", f(max(abs(x) for c in CELLS for x in paired[("PSGD-M", 1.0)][c]), 2))
    sn = cell_means("SN", None)
    M.add("SnDAvg", f(float(np.mean(sn)), 2, sign=True))
    M.add("SnDMin", f(min(sn), 2, sign=True))
    M.add("SnDMax", f(max(sn), 2, sign=True))
    M.add(
        "SnRatio",
        f(
            float(
                np.mean(
                    [
                        ix.get("SN", ds, ar, s)["w_omega"] / ix.omega_std(ds, ar, s)
                        for ds, ar in CELLS
                        for s in SEEDS
                    ]
                )
            ),
            2,
        ),
    )
    for ds, word in (("mnist", "Mnist"), ("fashion_mnist", "Fashion")):
        M.add(
            f"SnAccNine{word}",
            f(100 * np.mean([ix.get("SN", ds, "9L", s)["w_val_accuracy"] for s in SEEDS]), 2),
        )
        M.add(f"StdAccNine{word}", f(std_acc[(ds, "9L")]["mean"], 2))

    # ---------------------------------------------------------------- feasibility and energy (all methods)
    def energy_rows():
        out = []
        for a in ALPHAS:
            for label, method, variant, lamkey in (
                ("STD", "STD", "w", None),
                ("SN", "SN", "w", None),
                ("WD*", "WD", "w", "WD"),
                ("NUC*", "NUC", "w", "NUC"),
                ("ADMM (W)", "ADMM", "w", None),
                ("ADMM (Z)", "ADMM", "z", None),
                ("PSGD-M", "PSGD-M", "w", None),
            ):
                ratios, feas, collapsed, n = [], 0, 0, 0
                for ds, ar in CELLS:
                    for s in SEEDS:
                        if lamkey:
                            r = ix.get(method, ds, ar, s, lam=selection[(ds, ar, lamkey, a)]["lam"])
                        elif method in ("ADMM", "PSGD-M"):
                            r = ix.get(method, ds, ar, s, alpha=a)
                        else:
                            r = ix.get(method, ds, ar, s)
                        omega = r[f"{variant}_omega"]
                        tau = ix.tau(ds, ar, s, a)
                        ratios.append(omega / tau)
                        feas += omega <= tau + tol(tau)
                        collapsed += r[f"{variant}_val_accuracy"] < COLLAPSE_ACC
                        n += 1
                lam = "--"
                matched = "--"
                if lamkey:
                    sel = [selection[(ds, ar, lamkey, a)] for ds, ar in CELLS]
                    lam = ", ".join(sci(x) for x in sorted({s["lam"] for s in sel}))
                    matched = f"{sum(s['match'] for s in sel)}/6"
                out.append((a, label, lam, matched, describe(ratios), feas, collapsed, n))
        return out

    erows = energy_rows()
    for a, label, _lam, _m, d, feas, _col, _n in erows:
        key = {
            "ADMM (W)": "AdmmW",
            "ADMM (Z)": "AdmmZ",
            "PSGD-M": "Psgd",
            "WD*": "Wd",
            "NUC*": "Nuc",
            "STD": "Std",
            "SN": "Sn",
        }[label]
        M.add(f"{key}Feas{ALPHA_WORD[a]}", str(feas))
        M.add(f"{key}RatioMean{ALPHA_WORD[a]}", f(d["mean"], 3))
        M.add(f"{key}RatioMin{ALPHA_WORD[a]}", f(d["min"], 3))
        M.add(f"{key}RatioMax{ALPHA_WORD[a]}", f(d["max"], 3))
    M.add("AdmmWFeasTotal", str(sum(e[5] for e in erows if e[1] == "ADMM (W)")))
    M.add("AdmmZFeasTotal", str(sum(e[5] for e in erows if e[1] == "ADMM (Z)")))
    M.add("PsgdFeasTotal", str(sum(e[5] for e in erows if e[1] == "PSGD-M")))
    M.add("AdmmWViolMax", f(max(r["w_violation"] for r in e2 if r["method"] == "ADMM"), 2))
    M.add("AdmmZViolMax", sci_num(max(r["z_violation"] for r in e2 if r["method"] == "ADMM")))
    admm = [r for r in e2 if r["method"] == "ADMM"]
    M.add(
        "AdmmZWMaxDiff",
        f(max(100 * abs(r["z_val_accuracy"] - r["w_val_accuracy"]) for r in admm), 2),
    )
    M.add(
        "AdmmPWWMaxDiff",
        f(max(100 * abs(r["pw_val_accuracy"] - r["w_val_accuracy"]) for r in admm), 2),
    )
    M.add("PwFeasTotal", str(sum(bool(r["pw_feasible"]) for r in e2 if r["method"] == "ADMM")))

    # collapses
    col = [r for r in e2 if r["w_val_accuracy"] < COLLAPSE_ACC]
    M.add("NCollapsed", str(len(col)))
    M.add("NCollapsedBudget", str(sum(r["method"] in ("ADMM", "PSGD-M") for r in col)))
    M.add("NBudgetRuns", str(sum(r["method"] in ("ADMM", "PSGD-M") for r in e2)))
    M.add("NCollapsedLargeLam", str(sum(r["lam"] is not None and r["lam"] >= 1e-2 for r in col)))
    M.add("NCollapsedNucThree", str(sum(r["method"] == "NUC" and r["lam"] == 1e-3 for r in col)))
    M.add("CollapseAcc", f"{100 * COLLAPSE_ACC:.0f}")

    # ---------------------------------------------------------------- ADMM: α = 0.8 versus α = 1.0
    identical = defaultdict(int)
    for ds, ar in CELLS:
        for s in SEEDS:
            a8, a1 = ix.get("ADMM", ds, ar, s, alpha=0.8), ix.get("ADMM", ds, ar, s, alpha=1.0)
            if (
                abs(a8["w_omega"] - a1["w_omega"]) <= 1e-9 * a1["w_omega"]
                and a8["w_val_accuracy"] == a1["w_val_accuracy"]
                and a8["w_val_loss"] == a1["w_val_loss"]
            ):
                identical[ds] += 1
    M.add("AdmmIdenticalFashion", str(identical["fashion_mnist"]))
    M.add("AdmmIdenticalMnist", str(identical["mnist"]))
    for ds, word in (("mnist", "Mnist"), ("fashion_mnist", "Fashion")):
        rr = [
            ix.get("ADMM", ds, ar, s, alpha=0.8)["w_omega"] / ix.tau(ds, ar, s, 0.8)
            for ar in ARCHS
            for s in SEEDS
        ]
        M.add(f"AdmmRatioEight{word}Min", f(min(rr), 3))
        M.add(f"AdmmRatioEight{word}Max", f(max(rr), 3))
    budget_cost = [
        describe(
            [
                100
                * (
                    ix.get("ADMM", ds, ar, s, alpha=0.6)["w_val_accuracy"]
                    - ix.get("ADMM", ds, ar, s, alpha=1.0)["w_val_accuracy"]
                )
                for s in SEEDS
            ]
        )["mean"]
        for ds, ar in CELLS
    ]
    M.add("AdmmSixVsOne", f(float(np.mean(budget_cost)), 2, sign=True))

    # ---------------------------------------------------------------- similar energy at α = 0.8
    matched_cells = [(ds, ar) for ds, ar in CELLS if selection[(ds, ar, "NUC", 0.8)]["match"]]
    M.add("NMatchedCells", str(len(matched_cells)))
    matched = {}
    for label, getter, variant in (
        ("PSGD-M − NUC*", lambda ds, ar, s: ix.get("PSGD-M", ds, ar, s, alpha=0.8), "w"),
        ("ADMM (W) − NUC*", lambda ds, ar, s: ix.get("ADMM", ds, ar, s, alpha=0.8), "w"),
        ("ADMM (Z) − NUC*", lambda ds, ar, s: ix.get("ADMM", ds, ar, s, alpha=0.8), "z"),
    ):
        per = {}
        for ds, ar in matched_cells:
            lam = selection[(ds, ar, "NUC", 0.8)]["lam"]
            per[(ds, ar)] = [
                100
                * (
                    getter(ds, ar, s)[f"{variant}_val_accuracy"]
                    - ix.get("NUC", ds, ar, s, lam=lam)["w_val_accuracy"]
                )
                for s in SEEDS
            ]
        matched[label] = per
    for label, word in (
        ("PSGD-M − NUC*", "Psgd"),
        ("ADMM (W) − NUC*", "Admm"),
        ("ADMM (Z) − NUC*", "AdmmZ"),
    ):
        per = matched[label]
        cm = [describe(v)["mean"] for v in per.values()]
        allv = [x for v in per.values() for x in v]
        pooled = describe(allv)
        M.add(f"Match{word}Min", f(min(cm), 2, sign=True))
        M.add(f"Match{word}Max", f(max(cm), 2, sign=True))
        M.add(f"Match{word}Avg", f(float(np.mean(cm)), 2, sign=True))
        M.add(f"Match{word}Excl", str(sum(describe(v)["excludes0"] for v in per.values())))
        M.add(f"Match{word}Wins", str(sum(x > 0 for x in allv)))
        M.add(f"Match{word}N", str(len(allv)))
        M.add(f"Match{word}PooledCI", f(pooled["ci"], 2))
    admm_w_feas_matched = sum(
        ix.get("ADMM", ds, ar, s, alpha=0.8)["w_omega"]
        <= ix.tau(ds, ar, s, 0.8) + tol(ix.tau(ds, ar, s, 0.8))
        for ds, ar in matched_cells
        for s in SEEDS
    )
    M.add("MatchAdmmWFeas", str(admm_w_feas_matched))

    # ---------------------------------------------------------------- E4
    e4_paired = {}
    with (csv_dir / "E4_paired_differences.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(
            [
                "comparison",
                "variant",
                "dataset",
                "architecture",
                "n",
                "mean_pp",
                "sd_pp",
                "ci95_halfwidth_pp",
                "mean_omega_over_tau",
                "feasible_W",
                "feasible_Z",
            ]
        )
        for alloc in ("reference", "weights"):
            for ds, ar in CELLS:
                diffs, diffs_z, ratios, fw, fz = [], [], [], 0, 0
                for s in SEEDS:
                    r = ix.get("ADMM", ds, ar, s, stage="E4", alpha=0.8, alloc=alloc)
                    base = ix.get("ADMM", ds, ar, s, alpha=0.8)
                    tau = ix.tau(ds, ar, s, 0.8)
                    diffs.append(100 * (r["w_val_accuracy"] - base["w_val_accuracy"]))
                    diffs_z.append(100 * (r["z_val_accuracy"] - base["z_val_accuracy"]))
                    ratios.append(r["w_omega"] / tau)
                    fw += r["w_omega"] <= tau + tol(tau)
                    fz += r["z_omega"] <= tau + tol(tau)
                d = describe(diffs)
                e4_paired[(alloc, ds, ar)] = {
                    **d,
                    "ratio": float(np.mean(ratios)),
                    "fw": fw,
                    "fz": fz,
                    "values": diffs,
                    "z": describe(diffs_z),
                }
                w.writerow(
                    [
                        f"per-layer {alloc} − joint",
                        "W",
                        ds,
                        ar,
                        d["n"],
                        f"{d['mean']:.4f}",
                        f"{d['sd']:.4f}",
                        f"{d['ci']:.4f}",
                        f"{np.mean(ratios):.4f}",
                        fw,
                        fz,
                    ]
                )
        cont = {}
        for ds in DATASETS:
            diffs, fw, fz, acc100 = [], 0, 0, []
            for s in SEEDS:
                r = ix.get("ADMM", ds, "9L", s, stage="E4", alpha=0.8, cont=True)
                base = ix.get("ADMM", ds, "9L", s, alpha=0.8)
                tau = ix.tau(ds, "9L", s, 0.8)
                diffs.append(100 * (r["w_val_accuracy"] - base["w_val_accuracy"]))
                acc100.append(100 * r["w_val_accuracy"])
                fw += r["w_omega"] <= tau + tol(tau)
                fz += r["z_omega"] <= tau + tol(tau)
            d = describe(diffs)
            cont[ds] = {**d, "fw": fw, "fz": fz, "acc100": float(np.mean(acc100))}
            w.writerow(
                [
                    "continuation 100 − 25 epochs (same seed)",
                    "W",
                    ds,
                    "9L",
                    d["n"],
                    f"{d['mean']:.4f}",
                    f"{d['sd']:.4f}",
                    f"{d['ci']:.4f}",
                    "",
                    fw,
                    fz,
                ]
            )
    for alloc, word in (("reference", "Ref"), ("weights", "Count")):
        cm = [e4_paired[(alloc, ds, ar)]["mean"] for ds, ar in CELLS]
        M.add(f"Efour{word}Min", f(min(cm), 2, sign=True))
        M.add(f"Efour{word}Max", f(max(cm), 2, sign=True))
        M.add(
            f"Efour{word}Excl",
            str(sum(e4_paired[(alloc, ds, ar)]["excludes0"] for ds, ar in CELLS)),
        )
        M.add(f"Efour{word}InBand", str(sum(abs(x) <= PRACTICAL_PP for x in cm)))
        for ar, aw in (("3L", "Three"), ("6L", "Six"), ("9L", "Nine")):
            M.add(
                f"Efour{word}Arch{aw}",
                f(
                    float(np.mean([e4_paired[(alloc, ds, ar)]["mean"] for ds in DATASETS])),
                    1,
                    sign=True,
                ),
            )
            M.add(
                f"Efour{word}ZArch{aw}",
                f(
                    float(np.mean([e4_paired[(alloc, ds, ar)]["z"]["mean"] for ds in DATASETS])),
                    1,
                    sign=True,
                ),
            )
        M.add(
            f"Efour{word}RatioMin",
            f(min(e4_paired[(alloc, ds, ar)]["ratio"] for ds, ar in CELLS), 2),
        )
        M.add(
            f"Efour{word}RatioMax",
            f(max(e4_paired[(alloc, ds, ar)]["ratio"] for ds, ar in CELLS), 2),
        )
        M.add(f"Efour{word}FeasW", str(sum(e4_paired[(alloc, ds, ar)]["fw"] for ds, ar in CELLS)))
        M.add(f"Efour{word}FeasZ", str(sum(e4_paired[(alloc, ds, ar)]["fz"] for ds, ar in CELLS)))
    for ds, word in (("mnist", "Mnist"), ("fashion_mnist", "Fashion")):
        M.add(f"Cont{word}D", f(cont[ds]["mean"], 2, sign=True))
        M.add(f"Cont{word}SD", f(cont[ds]["sd"], 2))
        M.add(f"Cont{word}Acc", f(cont[ds]["acc100"], 2))
        M.add(f"Cont{word}FeasW", str(cont[ds]["fw"]))
        M.add(f"Cont{word}FeasZ", str(cont[ds]["fz"]))
    # output layer's share in the allocation by parameter count
    for ar, aw in (("3L", "Three"), ("6L", "Six"), ("9L", "Nine")):
        w_ = WIDTHS[ar]
        sizes = [w_[i] * w_[i + 1] for i in range(len(w_) - 1)]
        M.add(f"OutShare{aw}", f(100 * sizes[-1] / sum(sizes), 2))
        M.add(f"FirstShare{aw}", f(100 * sizes[0] / sum(sizes), 1))

    # ---------------------------------------------------------------- tables
    def cell_header():
        return " & ".join(f"{ar}" for _ds, ar in CELLS)

    def ds_header():
        return "& \\multicolumn{3}{c}{MNIST} & \\multicolumn{3}{c}{Fashion-MNIST} & \\\\"

    lines = [
        "% Generated by scripts/resultados_articulo.py. Do not edit by hand.",
        "\\begin{tabular}{l rrr rrr r}",
        "\\toprule",
        ds_header(),
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        f"Configuration & {cell_header()} & Mean \\\\",
        "\\midrule",
        "STD accuracy (\\%) & "
        + " & ".join(f"{std_acc[c]['mean']:.2f}" for c in CELLS)
        + " & "
        + f"{np.mean([std_acc[c]['mean'] for c in CELLS]):.2f}"
        + " \\\\",
        "\\quad SD & " + " & ".join(f"({std_acc[c]['sd']:.2f})" for c in CELLS) + " & \\\\",
        "\\midrule",
    ]

    def drow(label, alpha, name):
        cells = []
        for c in CELLS:
            d = describe(paired[(label, alpha)][c])
            mark = "$^{*}$" if d["excludes0"] else ""
            cells.append(f"{f(d['mean'], 2, sign=True)}{mark}")
        sds = " & ".join(f"({describe(paired[(label, alpha)][c])['sd']:.2f})" for c in CELLS)
        mean = f(
            float(np.mean([describe(paired[(label, alpha)][c])["mean"] for c in CELLS])),
            2,
            sign=True,
        )
        return [f"{name} & " + " & ".join(cells) + f" & {mean} \\\\", f"\\quad SD & {sds} & \\\\"]

    lines += drow("SN", None, "SN")
    for a in ALPHAS:
        lines += ["\\midrule", f"\\multicolumn{{8}}{{l}}{{\\emph{{Budget $\\alpha={a:g}$}}}} \\\\"]
        lines += drow("WD*", a, "WD$^\\star$")
        lines += drow("NUC*", a, "NUC$^\\star$")
        lines += drow("ADMM (W)", a, "ADMM, $W$")
        lines += drow("PSGD-M", a, "PSGD-M")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (tex_dir / "tab_e2_accuracy.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "% Generated by scripts/resultados_articulo.py. Do not edit by hand.",
        "\\begin{tabular}{l l c r r r}",
        "\\toprule",
        "Method & $\\lambda^\\star$ & Energy match & $\\Omega/\\tau$: mean [min, max] & Feasible & Collapsed \\\\",
        "\\midrule",
    ]
    names = {
        "STD": "STD",
        "SN": "SN",
        "WD*": "WD$^\\star$",
        "NUC*": "NUC$^\\star$",
        "ADMM (W)": "ADMM, $W$",
        "ADMM (Z)": "\\quad ADMM, $Z$",
        "PSGD-M": "PSGD-M",
    }
    last_alpha = None
    for a, label, lam, matched_, d, feas, collapsed, n in erows:
        if a != last_alpha:
            if last_alpha is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{Budget $\\alpha={a:g}$}}}} \\\\")
            last_alpha = a
        lines.append(
            f"{names[label]} & {lam} & {matched_} & {d['mean']:.3f} [{d['min']:.3f}, {d['max']:.3f}] & {feas}/{n} & {collapsed}/{n} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (tex_dir / "tab_e2_energy.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "% Generated by scripts/resultados_articulo.py. Do not edit by hand.",
        "\\begin{tabular}{l rrr rrr}",
        "\\toprule",
        "& \\multicolumn{3}{c}{MNIST} & \\multicolumn{3}{c}{Fashion-MNIST} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        f"Per-layer allocation & {cell_header()} \\\\",
        "\\midrule",
    ]
    for alloc, name in (("reference", "Reference nuclear norms"), ("weights", "Parameter counts")):
        cells = []
        for c in CELLS:
            d = e4_paired[(alloc, *c)]
            cells.append(f"{f(d['mean'], 2, sign=True)}{'$^{*}$' if d['excludes0'] else ''}")
        lines.append(f"{name}: $\\Delta$ accuracy (pp) & " + " & ".join(cells) + " \\\\")
        lines.append(
            "\\quad SD & "
            + " & ".join(f"({e4_paired[(alloc, *c)]['sd']:.2f})" for c in CELLS)
            + " \\\\"
        )
        lines.append(
            "\\quad $\\Delta$ for $Z$ (secondary) & "
            + " & ".join(f(e4_paired[(alloc, *c)]["z"]["mean"], 2, sign=True) for c in CELLS)
            + " \\\\"
        )
        lines.append(
            "\\quad $\\Omega(W)/\\tau$ & "
            + " & ".join(f"{e4_paired[(alloc, *c)]['ratio']:.3f}" for c in CELLS)
            + " \\\\"
        )
        lines.append(
            "\\quad Runs with $\\Omega\\le\\tau$, $W$\\,/\\,$Z$ (of 5) & "
            + " & ".join(
                f"{e4_paired[(alloc, *c)]['fw']}\\,/\\,{e4_paired[(alloc, *c)]['fz']}"
                for c in CELLS
            )
            + " \\\\"
        )
        lines.append("\\midrule" if alloc == "reference" else "\\bottomrule")
    lines.append("\\end{tabular}")
    (tex_dir / "tab_e4.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    M.write(numbers_dir / "results_numbers.tex")
    M.write_json(numbers_dir / "results_numbers.json")

    # ---------------------------------------------------------------- figures
    if not args.no_figures:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("NOTE: without matplotlib no figures are generated (install it with: uv sync)")
        else:
            make_figures(plt, ix, selection, paired, matched, matched_cells, fig_dir, ratio_by_lam)
    print(f"{len(M.items)} numbers, 3 tables and figures written to {tex_dir} and {fig_dir}")
    print(f"Calibration recomputed: {n_match}/{len(selection)} cells with similar energy")
    return 0


# ------------------------------------------------------------------------------- figures
COLORS = {
    "STD": "#000000",
    "WD": "#0072B2",
    "NUC": "#CC79A7",
    "SN": "#009E73",
    "ADMM": "#E69F00",
    "PSGD-M": "#D55E00",
}
MARKERS = {"STD": "*", "WD": "s", "NUC": "D", "SN": "X", "ADMM": "^", "PSGD-M": "o"}


def _style(plt):
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
            "savefig.dpi": 200,
        }
    )


def _cell_point(ix, ds, ar, r_list, variant="w"):
    """Mean (and per-seed values) of Ω/Ω_STD and Δ accuracy versus STD in one cell."""
    xs = [r[f"{variant}_omega"] / ix.omega_std(ds, ar, r["seed"]) for r in r_list]
    ys = [
        100 * (r[f"{variant}_val_accuracy"] - ix.std[(ds, ar, r["seed"])]["w_val_accuracy"])
        for r in r_list
    ]
    return float(np.mean(xs)), float(np.mean(ys)), xs, ys


def _plot_series(ax, ix, ds, ar, method, run_lists, floor, *, connect=True, label=None):
    """One series of figure 1; points below ``floor`` are drawn as ▼ at the edge."""
    pts = [_cell_point(ix, ds, ar, rl) for rl in run_lists]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    clipped = [y < floor for y in ys]
    yplot = [max(y, floor) for y in ys]
    for p in pts:  # seeds
        ax.scatter(
            p[2],
            [max(y, floor) for y in p[3]],
            s=4,
            color=COLORS[method],
            alpha=0.25,
            lw=0,
            zorder=2,
        )
    if connect:
        ax.plot(xs, yplot, color=COLORS[method], lw=0.9, zorder=3)
    for x, y, c in zip(xs, yplot, clipped, strict=True):
        ax.scatter(
            [x],
            [y],
            s=16,
            marker="v" if c else MARKERS[method],
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.4,
            zorder=4,
            label=label,
        )
        label = None


def make_figures(plt, ix, selection, paired, matched, matched_cells, fig_dir, ratio_by_lam):
    _style(plt)
    # ---- Figure 1: accuracy versus energy, per cell
    ylo, yhi = -3.6, 1.2
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.1), sharex=True, sharey=True)
    for i, ds in enumerate(DATASETS):
        for j, ar in enumerate(ARCHS):
            ax = axes[i, j]
            ax.axhspan(-PRACTICAL_PP, PRACTICAL_PP, color="0.92", zorder=0, lw=0)
            ax.axhline(0, color="0.5", lw=0.6, zorder=1)
            for a in (0.6, 0.8):
                ax.axvline(a, color="0.7", lw=0.6, ls=":", zorder=1)

            _plot_series(
                ax,
                ix,
                ds,
                ar,
                "WD",
                [[ix.get("WD", ds, ar, s, lam=lam) for s in SEEDS] for lam in GRID],
                ylo + 0.2,
                label="WD ($\\lambda$ path)",
            )
            _plot_series(
                ax,
                ix,
                ds,
                ar,
                "NUC",
                [[ix.get("NUC", ds, ar, s, lam=lam) for s in SEEDS] for lam in GRID],
                ylo + 0.2,
                label="NUC ($\\lambda$ path)",
            )
            _plot_series(
                ax,
                ix,
                ds,
                ar,
                "ADMM",
                [[ix.get("ADMM", ds, ar, s, alpha=a) for s in SEEDS] for a in (0.6, 0.8, 1.0)],
                ylo + 0.2,
                label="ADMM, $W$ ($\\alpha$)",
            )
            _plot_series(
                ax,
                ix,
                ds,
                ar,
                "PSGD-M",
                [[ix.get("PSGD-M", ds, ar, s, alpha=a) for s in SEEDS] for a in (0.6, 0.8, 1.0)],
                ylo + 0.2,
                label="PSGD-M ($\\alpha$)",
            )
            _plot_series(
                ax,
                ix,
                ds,
                ar,
                "SN",
                [[ix.get("SN", ds, ar, s) for s in SEEDS]],
                ylo + 0.2,
                connect=False,
                label="SN",
            )
            ax.scatter([1.0], [0.0], s=40, marker="*", color=COLORS["STD"], zorder=5, label="STD")
            ax.set_xlim(-0.03, 1.08)
            ax.set_ylim(ylo, yhi)
            ax.set_title(f"{DS_LABEL[ds]}, {ar}", pad=3)
            if i == 1:
                ax.set_xlabel(r"$\Omega(W)/\Omega(W_{\rm STD})$")
            if j == 0:
                ax.set_ylabel("Accuracy $-$ STD (pp)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        handletextpad=0.3,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.4)
    _save(fig, fig_dir / "fig_tradeoff")
    plt.close(fig)

    # ---- Figure 2: calibration trajectories
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), sharey=True)
    arch_color = {"3L": "#56B4E9", "6L": "#0072B2", "9L": "#001F3F"}
    for ax, method in zip(axes, ("WD", "NUC"), strict=True):
        for a in ALPHAS:
            ax.axhspan(a * (1 - BAND), a * (1 + BAND), color="#009E73", alpha=0.15, lw=0)
            ax.text(1.4e-1, a, f"$\\alpha={a:g}$", va="center", ha="left", fontsize=7, color="0.3")
        for ds, ls in (("mnist", "-"), ("fashion_mnist", "--")):
            for ar in ARCHS:
                ys = [
                    np.mean(
                        [
                            ix.get(method, ds, ar, s, lam=lam)["w_omega"] / ix.omega_std(ds, ar, s)
                            for s in SEEDS
                        ]
                    )
                    for lam in GRID
                ]
                ax.plot(
                    GRID,
                    ys,
                    ls=ls,
                    marker=MARKERS[method],
                    ms=3,
                    color=arch_color[ar],
                    lw=1,
                    label=f"{DS_LABEL[ds]} {ar}",
                )
        ax.set_xscale("log")
        ax.set_xlim(7e-6, 1.4e-1)
        ax.set_xlabel(r"$\lambda$")
        ax.set_title(f"{method}", pad=3)
        ax.set_ylim(-0.03, 1.08)
    axes[0].set_ylabel(r"$\Omega(W)/\Omega(W_{\rm STD})$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        fontsize=7,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0, 0.97, 0.9), w_pad=1.5)
    _save(fig, fig_dir / "fig_calibration")
    plt.close(fig)

    # ---- Figure 3: comparison at similar energy (α = 0.8)
    fig, ax = plt.subplots(figsize=(6.5, 2.3))
    labels = [f"{DS_LABEL[ds]}, {ar}" for ds, ar in matched_cells] + ["All matched pairs"]
    ypos = np.arange(len(labels))[::-1].astype(float)
    ax.axvspan(-PRACTICAL_PP, PRACTICAL_PP, color="0.92", lw=0, zorder=0)
    ax.axvline(0, color="0.5", lw=0.6)
    for series, method, off in (
        ("PSGD-M − NUC*", "PSGD-M", 0.14),
        ("ADMM (W) − NUC*", "ADMM", -0.14),
    ):
        per = matched[series]
        allv = []
        for yy, cell in zip(ypos[:-1], matched_cells, strict=True):
            vals = per[cell]
            allv += vals
            d = describe(vals)
            ax.scatter(
                vals, [yy + off] * len(vals), s=7, color=COLORS[method], alpha=0.45, lw=0, zorder=2
            )
            ax.errorbar(
                [d["mean"]],
                [yy + off],
                xerr=[[d["ci"]], [d["ci"]]],
                fmt=MARKERS[method],
                ms=4,
                color=COLORS[method],
                elinewidth=1,
                capsize=2,
                zorder=3,
                label=(
                    series.replace("*", "$^\\star$").replace("(W)", "$W$")
                    if yy == ypos[0]
                    else None
                ),
            )
        d = describe(allv)
        ax.errorbar(
            [d["mean"]],
            [ypos[-1] + off],
            xerr=[[d["ci"]], [d["ci"]]],
            fmt=MARKERS[method],
            ms=5,
            color=COLORS[method],
            elinewidth=1.4,
            capsize=2.5,
            zorder=3,
        )
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.axhline(ypos[-1] + 0.5, color="0.8", lw=0.6)
    ax.set_xlabel(r"Paired accuracy difference at $\alpha=0.8$ (pp)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    _save(fig, fig_dir / "fig_matched")
    plt.close(fig)


def _save(fig, stem: Path) -> None:
    # No dates in the PDF: regeneration must not dirty the repository.
    fig.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        stem.with_suffix(".png"),
        bbox_inches="tight",
        dpi=200,
        metadata={"Software": None},
    )


if __name__ == "__main__":
    raise SystemExit(main())
