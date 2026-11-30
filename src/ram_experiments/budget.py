"""Compute budget measured from the pilot (protocol, "Work inventory and cost").

The protocol asks to estimate the cost per dataset/architecture/method cell from the
pilot timings, add the remaining epochs using the measured time of a comparable phase,
add a 20% operational margin and reserve 10% for retries, and present a range with the
measured minimum and maximum. This module does exactly that:

* Reads ``epochs.jsonl`` from each pilot run and takes the duration of each epoch as
  the difference of ``elapsed_seconds`` between consecutive epochs (epoch 1 is
  discarded because it includes run setup).
* Separates budget-free epochs (warmup, or all of them for STD/WD/NUC/SN) from active
  epochs (ADMM/PSGD-M with ``tau``), which cost differently.
* Scales by the number of minibatches: ``ceil(50000/64) / ceil(10000/64)``.
* Divides the serial time by the concurrency the pilot was measured with
  (``RAM_CONCURRENT_WORKERS``), because each timing already includes that contention.

It is an estimate, not a guaranteed duration: the pilot does not reach the fixed phase
(epoch 9 onward) and an active epoch is assumed to cost the same in the transition
phase as in the fixed phase.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from ram_experiments.config import MAIN_TRAIN_SIZE, PILOT_TRAIN_SIZE, RunConfig
from ram_experiments.manifest import read_manifest

OPERATIONAL_MARGIN = 0.20
INFRASTRUCTURE_RESERVE = 0.10
STATISTICS = ("min", "mean", "max")


def _reduce(values: list[float], statistic: str) -> float:
    if statistic == "min":
        return min(values)
    if statistic == "max":
        return max(values)
    return mean(values)


def _epoch_durations(run_dir: Path) -> list[tuple[int, bool, float]]:
    """``(epoch, active, seconds)`` from epoch 2 onward; empty if the run does not exist."""
    path = run_dir / "epochs.jsonl"
    if not path.exists():
        return []
    records = sorted(
        (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ),
        key=lambda record: int(record["epoch"]),
    )
    durations = []
    for previous, current in itertools.pairwise(records):
        seconds = float(current["elapsed_seconds"]) - float(previous["elapsed_seconds"])
        durations.append((int(current["epoch"]), current.get("tau") is not None, seconds))
    return durations


def _concurrency(run_dir: Path) -> int:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return 1
    environment = json.loads(config_path.read_text(encoding="utf-8")).get("environment", {})
    value = environment.get("concurrent_workers")
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def pilot_cell_costs(pilot_runs: list[RunConfig], run_root: Path) -> dict[tuple, dict]:
    """Per-cell ``(dataset, architecture, method)`` durations measured in the pilot."""
    cells: dict[tuple, dict] = {}
    for run in pilot_runs:
        run_dir = run_root / run.stage / run.run_id()
        durations = _epoch_durations(run_dir)
        plain = [seconds for _epoch, active, seconds in durations if not active]
        active = [seconds for _epoch, active, seconds in durations if active]
        cells[(run.dataset, run.architecture, run.method)] = {
            "run_id": run.run_id(),
            "plain_epoch_seconds": plain,
            "active_epoch_seconds": active,
            "concurrent_workers": _concurrency(run_dir),
            "batch_size": run.train.batch_size,
            "measured": bool(durations),
        }
    return cells


def _epoch_plan(run: RunConfig) -> tuple[int, int]:
    """Epochs ``(budget-free, active)`` that the main run still has to train."""
    if run.parent_run_id is not None:
        # 25 -> 100 continuation: reuses the parent's 25 epochs, all remaining are active.
        return 0, run.train.epochs - 25
    if run.uses_budget:
        warmup = min(run.train.warmup_epochs, run.train.epochs)
        return warmup, run.train.epochs - warmup
    return run.train.epochs, 0


def estimate_budget(
    pilot_manifest: str | Path,
    main_manifest: str | Path,
    run_root: str | Path = "runs",
    session_hours: float | None = None,
) -> dict[str, Any]:
    """Hour estimate for the main manifest based on the pilot."""
    run_root = Path(run_root)
    pilot_runs = read_manifest(pilot_manifest)
    main_runs = read_manifest(main_manifest)
    cells = pilot_cell_costs(pilot_runs, run_root)
    missing = sorted({key for key, cell in cells.items() if not cell["measured"]})
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} pilot cells have no epochs.jsonl under {run_root}/pilot; "
            f"run the pilot first (missing e.g. {missing[0]})"
        )

    batch = pilot_runs[0].train.batch_size
    scale = math.ceil(MAIN_TRAIN_SIZE / batch) / math.ceil(PILOT_TRAIN_SIZE / batch)
    workers = max(cell["concurrent_workers"] for cell in cells.values())

    serial = dict.fromkeys(STATISTICS, 0.0)
    by_method: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(STATISTICS, 0.0))
    by_cell: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(STATISTICS, 0.0))
    unmatched = []
    for run in main_runs:
        cell = cells.get((run.dataset, run.architecture, run.method))
        if cell is None:
            unmatched.append(run.run_id())
            continue
        plain_epochs, active_epochs = _epoch_plan(run)
        plain = cell["plain_epoch_seconds"]
        active = cell["active_epoch_seconds"] or plain
        for statistic in STATISTICS:
            seconds = scale * (
                plain_epochs * _reduce(plain, statistic)
                + active_epochs * _reduce(active, statistic)
            )
            serial[statistic] += seconds
            by_method[run.method][statistic] += seconds
            by_cell[f"{run.dataset}/{run.architecture}/{run.method}"][statistic] += seconds

    def hours(seconds: float) -> float:
        return seconds / 3600.0

    wall = {statistic: hours(serial[statistic]) / workers for statistic in STATISTICS}
    with_margin = {
        statistic: wall[statistic] * (1.0 + OPERATIONAL_MARGIN) * (1.0 + INFRASTRUCTURE_RESERVE)
        for statistic in STATISTICS
    }
    pilot_hours = 0.0
    for run in pilot_runs:
        status_path = run_root / run.stage / run.run_id() / "status.json"
        if status_path.exists():
            pilot_hours += hours(
                float(json.loads(status_path.read_text(encoding="utf-8"))["elapsed_seconds"])
            )
    sessions = None
    if session_hours:
        sessions = {
            statistic: max(1, math.ceil(with_margin[statistic] / session_hours))
            for statistic in STATISTICS
        }
    return {
        "session_hours": session_hours,
        "sessions_needed": sessions,
        "pilot_manifest": str(pilot_manifest),
        "main_manifest": str(main_manifest),
        "n_main_runs": len(main_runs),
        "unmatched_runs": unmatched,
        "minibatch_scale_main_over_pilot": scale,
        "pilot_concurrent_workers": workers,
        "numerical_profiles": sorted({run.numerical_profile for run in main_runs}),
        "serial_worker_hours": {k: hours(v) for k, v in serial.items()},
        "wall_hours": wall,
        "wall_hours_with_margin_and_reserve": with_margin,
        "pilot_hours_spent_serial": pilot_hours,
        "by_method_serial_hours": {
            method: {k: hours(v) for k, v in values.items()}
            for method, values in sorted(by_method.items())
        },
        "by_cell_serial_hours": {
            cell: {k: hours(v) for k, v in values.items()}
            for cell, values in sorted(by_cell.items())
        },
        "assumptions": [
            "epoch 1 of each pilot run is excluded (setup); durations are differences of "
            "elapsed_seconds between consecutive epochs",
            "main epochs scale with the number of minibatches (ceil(50000/64)/ceil(10000/64))",
            "an active epoch costs the same in transition and fixed phases (the pilot stops "
            "at epoch 5)",
            "wall time = serial time / concurrency used during the pilot; run the main "
            "benchmark with the same --workers",
            "margin: +20% operational, then +10% infrastructure reserve (protocol)",
            "WD/NUC grid coefficients share the cost measured at lambda=1e-3",
        ],
    }


def format_budget(report: dict[str, Any]) -> str:
    """Human-readable budget table."""
    lines = [
        f"Profile: {', '.join(report['numerical_profiles'])}",
        f"Concurrent workers in the pilot: {report['pilot_concurrent_workers']}",
        f"Minibatch scale main/pilot: {report['minibatch_scale_main_over_pilot']:.3f}",
        "",
        f"{'method':<8} {'min h':>8} {'mean h':>8} {'max h':>8}   (worker-hours, serial)",
    ]
    for method, values in report["by_method_serial_hours"].items():
        lines.append(f"{method:<8} {values['min']:8.2f} {values['mean']:8.2f} {values['max']:8.2f}")
    serial = report["serial_worker_hours"]
    wall = report["wall_hours"]
    margin = report["wall_hours_with_margin_and_reserve"]
    lines += [
        f"{'total':<8} {serial['min']:8.2f} {serial['mean']:8.2f} {serial['max']:8.2f}",
        "",
        f"Wall clock (÷ workers):            {wall['min']:.1f} to {wall['max']:.1f} h "
        f"(mean {wall['mean']:.1f} h)",
        f"With 20% margin + 10% reserve: {margin['min']:.1f} to {margin['max']:.1f} h "
        f"(mean {margin['mean']:.1f} h)",
        f"Hours already spent on the pilot (serial): {report['pilot_hours_spent_serial']:.2f} h",
    ]
    if report.get("sessions_needed"):
        sessions = report["sessions_needed"]
        lines.append(
            f"Sessions of {report['session_hours']:.1f} usable h: "
            f"{sessions['min']} to {sessions['max']} (mean {sessions['mean']})"
        )
    return "\n".join(lines)
