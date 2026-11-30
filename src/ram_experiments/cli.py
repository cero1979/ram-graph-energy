"""Command-line interface for protocol RAM-2026-10-13-v1."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import torch

from ram_experiments.config import (
    ALPHAS,
    DATASETS,
    NUC_GRID,
    PROTOCOL_VERSION,
    SEEDS,
    WD_GRID,
    RunConfig,
    code_fingerprint,
    protocol_summary,
)
from ram_experiments.data import load_bundle, prepare_dataset
from ram_experiments.energy import omega, spectral_summary
from ram_experiments.evaluate import evaluate_model, feasibility_report
from ram_experiments.manifest import (
    expected_counts,
    generate_main_manifest,
    generate_pilot_manifest,
    read_manifest,
    validate_manifest,
    write_manifest,
)
from ram_experiments.models import MLP
from ram_experiments.runner import execute_manifest


def _cmd_manifest(args: argparse.Namespace) -> int:
    if args.stage == "pilot":
        runs = generate_pilot_manifest(projection_dtype=args.projection_dtype, nuc_svd=args.nuc_svd)
    elif args.stage == "main":
        runs = generate_main_manifest(projection_dtype=args.projection_dtype, nuc_svd=args.nuc_svd)
    else:
        raise ValueError("stage must be 'pilot' or 'main'")
    path = write_manifest(runs, args.out)
    report = validate_manifest(runs)
    print(json.dumps({"manifest": str(path), **report}, indent=2, sort_keys=True))
    return 0


def _cmd_inventory(args: argparse.Namespace) -> int:
    runs = read_manifest(args.manifest)
    report = validate_manifest(runs)
    report["expected"] = expected_counts()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


def _parse_set(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def _build_observer(args: argparse.Namespace) -> Any:
    if getattr(args, "observer", "none") == "none":
        return None
    if args.observer == "physicsnemo":
        from ram_experiments.integrations.physicsnemo import PhysicsNeMoEpochLogger

        return PhysicsNeMoEpochLogger(name="ram", log_file=args.observer_log)
    raise ValueError(f"unknown observer {args.observer!r}")


def _cmd_run(args: argparse.Namespace) -> int:
    summary = execute_manifest(
        args.manifest,
        stages=_parse_set(args.stage),
        methods=_parse_set(args.methods),
        run_root=args.run_root,
        data_dir=args.data_dir,
        device=args.device,
        shard=args.shard,
        total_shards=args.total_shards,
        max_seconds=args.max_seconds,
        resume=args.resume,
        allow_test=args.allow_test,
        limit=args.limit,
        dry_run=args.dry_run,
        skip_fingerprint_check=args.skip_fingerprint_check,
        claim_dir=args.claim_dir,
        epoch_callback=_build_observer(args),
        order=args.order,
        retry_failed=args.retry_failed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_budget(args: argparse.Namespace) -> int:
    from ram_experiments.budget import estimate_budget, format_budget

    report = estimate_budget(
        args.pilot_manifest,
        args.manifest,
        run_root=args.run_root,
        session_hours=args.session_hours,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(format_budget(report))
    print(f"per-cell detail -> {out}")
    return 0


def _cmd_progress(args: argparse.Namespace) -> int:
    from ram_experiments.sessions import progress_report

    report = progress_report(args.manifest, args.run_root)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    counts = report["by_status"]
    print(
        f"{counts.get('completed', 0)}/{report['n_runs']} completed "
        f"({100 * report['fraction_completed']:.1f} %), "
        f"incomplete {counts.get('incomplete', 0)}, not started {counts.get('not_started', 0)}, "
        f"failures {len(report['failures'])}; remaining epochs {report['remaining_epochs']}"
    )
    print("ALL DONE" if report["all_terminal"] else "runs remaining: launch another session")
    return 0


def _cmd_pack_state(args: argparse.Namespace) -> int:
    from ram_experiments.sessions import pack_state

    meta = pack_state(
        args.run_root,
        args.out,
        session=args.session,
        manifest=args.manifest,
        limit_bytes=args.limit_gb * 1e9,
        light=not args.no_light,
    )
    print(
        json.dumps(
            {key: meta[key] for key in ("session", "state_bytes", "n_files", "pack_seconds")},
            indent=2,
        )
    )
    return 0


def _cmd_restore_state(args: argparse.Namespace) -> int:
    from ram_experiments.sessions import restore_state

    result = restore_state(
        args.search,
        args.run_root,
        verify=not args.no_verify,
        allow_code_change=args.allow_code_change,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "previous_progress"}, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def _cmd_env_check(args: argparse.Namespace) -> int:
    from ram_experiments.hardware import hardware_report

    report = hardware_report(
        device="auto" if args.require_cuda and args.device == "cuda" else args.device,
        run_smoke=not args.no_smoke,
        require_cuda=args.require_cuda,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    for item in report["checks"]:
        print(f"[{item['status']:>4}] {item['check']}: {item['detail']}")
    print(f"status: {report['status']} -> {out}")
    return 1 if report["status"] == "fail" else 0


def _cmd_export_physicsnemo(args: argparse.Namespace) -> int:
    from ram_experiments.integrations.physicsnemo import export_run_root

    manifest = export_run_root(args.run_root, args.out, stages=_parse_set(args.stage))
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in ("physicsnemo", "n_exported", "all_roundtrips_identical")
            },
            indent=2,
        )
    )
    return 0 if manifest["all_roundtrips_identical"] else 1


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    outputs: dict[str, Any] = {}
    for name in args.datasets.split(","):
        name = name.strip()
        paths = prepare_dataset(
            name,
            root=args.raw_dir,
            out_dir=args.processed_dir,
            download=not args.no_download,
        )
        outputs[name] = {key: str(value) for key, value in paths.items()}
    print(json.dumps({"processed": outputs}, indent=2, sort_keys=True))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    suites = (args.suite or "E0,E1").split(",")
    selected: list[str] = []
    for suite in suites:
        mapping = {
            "E0": "tests/test_e0.py",
            "E1": "tests/test_e1.py",
            "AUDIT": "tests/test_audit_fixes.py",
        }
        path = mapping.get(suite.strip().upper())
        if path is None:
            raise ValueError(f"unknown suite {suite!r}")
        selected.append(path)
    command = [sys.executable, "-m", "pytest", *selected, "-q"]
    completed = subprocess.run(command, cwd=args.root, text=True, capture_output=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "suite": suites,
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "status": "passed" if completed.returncode == 0 else "failed",
    }
    (out_dir / "E0_E1_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return completed.returncode


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _cmd_analyze(args: argparse.Namespace) -> int:
    runs = read_manifest(args.manifest)
    rows: list[dict[str, Any]] = []
    for run in runs:
        run_dir = Path(args.run_root) / run.stage / run.run_id()
        evaluation = _read_json(run_dir / "final_evaluation.json")
        if not evaluation:
            continue
        row: dict[str, Any] = {
            "run_id": run.run_id(),
            "stage": run.stage,
            "dataset": run.dataset,
            "architecture": run.architecture,
            "seed": run.seed,
            "method": run.method,
            "alpha": run.alpha,
            "reg_lambda": run.reg_lambda,
            "allocation": run.allocation,
            "epochs": run.train.epochs,
        }
        for variant in ("W", "Z", "PW"):
            payload = evaluation.get(variant)
            if not payload:
                continue
            prefix = variant.lower()
            row[f"{prefix}_val_loss"] = payload["validation"]["loss"]
            row[f"{prefix}_val_accuracy"] = payload["validation"]["accuracy"]
            row[f"{prefix}_omega"] = payload["spectral"]["omega"]
            feasibility = payload.get("feasibility", {})
            row[f"{prefix}_violation"] = feasibility.get("violation")
            row[f"{prefix}_feasible"] = feasibility.get("feasible")
        rows.append(row)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    selection = _select_calibration(runs, Path(args.run_root))
    (out_dir / "calibration_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"rows": len(rows), "selection": selection}, indent=2, sort_keys=True))
    return 0


#: Protocol: ties within 1e-12 in the energy distance.
SELECTION_TIE_TOLERANCE = 1e-12
#: Protocol: "similar energy" only if the difference is <= 5% of tau.
ENERGY_MATCH_BAND = 0.05


def _apply_selection_rule(
    candidates: list[tuple[float, float, float]],
) -> tuple[float, float, float] | None:
    """min distance; tie (<=1e-12) -> lower validation loss -> smaller coefficient."""
    if not candidates:
        return None
    best_distance = min(candidate[0] for candidate in candidates)
    tied = [c for c in candidates if c[0] - best_distance <= SELECTION_TIE_TOLERANCE]
    return min(tied, key=lambda candidate: (candidate[1], candidate[2]))


def _select_calibration(runs, run_root: Path) -> dict[str, Any]:
    """Select one WD/NUC coefficient per dataset/architecture/alpha.

    Implements the protocol rule: minimize the mean over the five seeds of
    ``|Omega/tau - 1|``; ties go to lower mean validation loss, then to the smaller
    coefficient. A candidate is eligible only if all five seeds finished.
    """
    std_omega: dict[tuple[str, str, int], float] = {}
    records: dict[tuple[str, str, str, float, int], dict[str, float]] = {}
    for run in runs:
        run_dir = run_root / run.stage / run.run_id()
        evaluation = _read_json(run_dir / "final_evaluation.json")
        if not evaluation or "W" not in evaluation:
            continue
        tau_key = (run.dataset, run.architecture, run.seed)
        if run.method == "STD":
            std_omega[tau_key] = float(evaluation["W"]["spectral"]["omega"])
        if run.method in {"WD", "NUC"} and run.reg_lambda is not None:
            records[(run.dataset, run.architecture, run.method, run.reg_lambda, run.seed)] = {
                "omega": float(evaluation["W"]["spectral"]["omega"]),
                "val_loss": float(evaluation["W"]["validation"]["loss"]),
            }

    selection: dict[str, Any] = {}
    for dataset in DATASETS:
        for architecture in sorted({run.architecture for run in runs}):
            for method, grid in (("WD", WD_GRID), ("NUC", NUC_GRID)):
                for alpha in ALPHAS:
                    candidates: list[tuple[float, float, float]] = []
                    for coefficient in grid:
                        distances: list[float] = []
                        losses: list[float] = []
                        for seed in SEEDS:
                            record = records.get((dataset, architecture, method, coefficient, seed))
                            key = (dataset, architecture, seed)
                            if record is None or key not in std_omega:
                                continue
                            tau = alpha * std_omega[key]
                            if tau <= 0.0:
                                continue
                            distances.append(abs(record["omega"] / tau - 1.0))
                            losses.append(record["val_loss"])
                        if len(distances) != len(SEEDS):
                            continue
                        mean_distance = sum(distances) / len(distances)
                        mean_loss = sum(losses) / len(losses)
                        candidates.append((mean_distance, mean_loss, coefficient))
                    label = f"{dataset}/{architecture}/{method}/alpha={alpha}"
                    best = _apply_selection_rule(candidates)
                    if best is None:
                        selection[label] = {"status": "no_eligible_candidate", "n_seeds": 0}
                    else:
                        energy_match = best[0] <= ENERGY_MATCH_BAND
                        selection[label] = {
                            "status": "energy_match" if energy_match else "no_energy_match",
                            "energy_match_within_5pct": energy_match,
                            "coefficient": best[2],
                            "mean_energy_distance": best[0],
                            "mean_val_loss": best[1],
                            "n_seeds": len(SEEDS),
                            "n_eligible_candidates": len(candidates),
                        }
    return {
        "rule": (
            "min mean |Omega/tau-1| over five seeds; ties within 1e-12 -> lower mean val "
            "loss -> smaller coefficient; energy match only if mean distance <= 0.05"
        ),
        "selection": selection,
    }


def _cmd_export(args: argparse.Namespace) -> int:
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(args.run_root).rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(Path(args.run_root).parent))
        if Path(args.manifest).exists():
            archive.write(args.manifest, Path(args.manifest).name)
    print(json.dumps({"archive": str(output), "bytes": output.stat().st_size}, indent=2))
    return 0


def _cmd_kaggle_plan(args: argparse.Namespace) -> int:
    runs = read_manifest(args.manifest)
    total_epochs = sum(run.train.epochs for run in runs)
    seconds_per_epoch = args.seconds_per_epoch
    single_gpu_seconds = total_epochs * seconds_per_epoch
    efficiency = min(max(args.efficiency, 0.1), 1.0)
    speedup = max(1.0, args.gpus * efficiency) if args.gpus > 1 else 1.0
    estimate = single_gpu_seconds / speedup
    sessions = max(1, int(-(-estimate // args.session_seconds)))
    plan = {
        "n_runs": len(runs),
        "total_epochs": total_epochs,
        "seconds_per_epoch": seconds_per_epoch,
        "gpus": args.gpus,
        "efficiency": efficiency,
        "speedup_vs_single": speedup,
        "single_gpu_hours": single_gpu_seconds / 3600,
        "estimated_hours": estimate / 3600,
        "session_seconds": args.session_seconds,
        "sessions": sessions,
        "runs_per_session": max(1, int(-(-len(runs) // sessions))),
        "note": (
            "Estimate only. Replace seconds_per_epoch with the measured pilot value; "
            "efficiency < 1 accounts for imbalance, CPU-bound projections and overhead."
        ),
    }
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "protocol": protocol_summary(),
        "code_fingerprint": code_fingerprint(args.root),
        "expected_counts": expected_counts(),
    }
    if args.manifest:
        report["manifest"] = validate_manifest(read_manifest(args.manifest))
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0


def _cmd_evaluate_test(args: argparse.Namespace) -> int:
    """Guarded test-set evaluation. Requires a frozen selection file."""
    if not args.confirm_frozen:
        raise SystemExit(
            "Refusing to touch the test set: pass --confirm-frozen after freezing "
            "the validation-based selection."
        )
    selection_path = Path(args.selection)
    if not selection_path.exists():
        raise SystemExit(f"selection file not found: {selection_path}")
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    entries = payload.get("entries", payload.get("selection", payload))
    if not isinstance(entries, list) or not entries:
        raise SystemExit("selection must be a non-empty list (or contain 'entries')")

    run_root = Path(args.run_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for entry in entries:
        run_id = entry["run_id"]
        stage = entry.get("stage", args.stage)
        variant = entry.get("variant", "W")
        run_dir = run_root / stage / run_id
        final_path = run_dir / "final.pt"
        if not final_path.exists():
            raise SystemExit(f"missing final artifact: {final_path}")
        artifact = torch.load(final_path, map_location="cpu", weights_only=False)
        if variant not in artifact:
            raise SystemExit(f"variant {variant!r} not present in {final_path}")
        config = RunConfig.from_dict(artifact["config"])
        model = MLP(config.dims)
        model.load_state_dict(artifact[variant])
        bundle = load_bundle(config.dataset, split="main", processed_dir=args.data_dir)
        metrics = evaluate_model(
            model,
            bundle.test_x,
            bundle.test_y,
            device=args.device,
        )
        weights = [layer.weight.detach().clone() for layer in model.layers]
        tau_final = artifact.get("tau_final")
        record = {
            "run_id": run_id,
            "stage": stage,
            "variant": variant,
            "dataset": config.dataset,
            "architecture": config.architecture,
            "seed": config.seed,
            "method": config.method,
            "alpha": config.alpha,
            "reg_lambda": config.reg_lambda,
            "tau_final": tau_final,
            "test": metrics,
            "omega": omega([weight.cpu().numpy() for weight in weights]),
            "layers": [spectral_summary(weight.cpu().numpy()) for weight in weights],
            "feasibility": (
                feasibility_report(weights, float(tau_final)) if tau_final is not None else None
            ),
        }
        records.append(record)

    (out_dir / "test_evaluation.json").write_text(
        json.dumps({"records": records}, indent=2, sort_keys=True), encoding="utf-8"
    )
    fieldnames = [
        "run_id",
        "stage",
        "variant",
        "dataset",
        "architecture",
        "seed",
        "method",
        "alpha",
        "reg_lambda",
        "tau_final",
        "test_loss",
        "test_accuracy",
        "omega",
        "violation",
        "feasible",
    ]
    with (out_dir / "test_evaluation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            feasibility = record["feasibility"] or {}
            writer.writerow(
                {
                    **{key: record.get(key) for key in fieldnames if key in record},
                    "test_loss": record["test"]["loss"],
                    "test_accuracy": record["test"]["accuracy"],
                    "violation": feasibility.get("violation"),
                    "feasible": feasibility.get("feasible"),
                }
            )
    print(
        json.dumps(
            {
                "status": "evaluated",
                "n_records": len(records),
                "output": str(out_dir),
                "note": "Test evaluated once against the frozen selection.",
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ram-experiments",
        description=f"Protocol {PROTOCOL_VERSION}: graph-energy bounds and nuclear-norm budgets.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("manifest", help="Generate a frozen run manifest")
    manifest_parser.add_argument("--stage", choices=("pilot", "main"), required=True)
    manifest_parser.add_argument("--out", required=True)
    manifest_parser.add_argument(
        "--projection-dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Numerical profile of the projection (float32 per the 2026-10-30 amendment)",
    )
    manifest_parser.add_argument(
        "--nuc-svd",
        choices=("train", "cpu", "cuda-gesvd", "cuda-gesvdj"),
        default="train",
        help="Where the SVD of the NUC penalty runs (measure it with scripts/bench_nuc.py)",
    )
    manifest_parser.set_defaults(func=_cmd_manifest)

    inventory_parser = subparsers.add_parser("inventory", help="Validate and summarize a manifest")
    inventory_parser.add_argument("--manifest", required=True)
    inventory_parser.set_defaults(func=_cmd_inventory)

    prepare_parser = subparsers.add_parser(
        "prepare-data", help="Build deterministic dataset splits"
    )
    prepare_parser.add_argument("--datasets", default="mnist,fashion_mnist")
    prepare_parser.add_argument("--raw-dir", default="data/raw")
    prepare_parser.add_argument("--processed-dir", default="data/processed")
    prepare_parser.add_argument("--no-download", action="store_true")
    prepare_parser.set_defaults(func=_cmd_prepare_data)

    run_parser = subparsers.add_parser("run", help="Execute a manifest shard with resume")
    run_parser.add_argument("--manifest", required=True)
    run_parser.add_argument("--stage", default=None)
    run_parser.add_argument("--methods", default=None, help="Filter, e.g. STD")
    run_parser.add_argument("--run-root", default="runs")
    run_parser.add_argument("--data-dir", default="data/processed")
    run_parser.add_argument("--device", default="auto")
    run_parser.add_argument("--shard", type=int, default=0)
    run_parser.add_argument("--total-shards", type=int, default=1)
    run_parser.add_argument("--max-seconds", type=float, default=None)
    run_parser.add_argument("--limit", type=int, default=None)
    resume_group = run_parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume", dest="resume", action="store_true", default=True, help="Resume (default)"
    )
    resume_group.add_argument(
        "--no-resume", dest="resume", action="store_false", help="Start from scratch"
    )
    run_parser.add_argument("--allow-test", action="store_true")
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument(
        "--skip-fingerprint-check",
        action="store_true",
        help="Run even if the manifest fingerprint does not match (it is recorded)",
    )
    run_parser.add_argument(
        "--claim-dir",
        default=None,
        help="Shared queue between workers: atomic claim of each run (e.g. runs/.claims)",
    )
    run_parser.add_argument(
        "--observer",
        choices=("none", "physicsnemo"),
        default="none",
        help="Mirror epochs to the PhysicsNeMo PythonLogger (does not alter artifacts)",
    )
    run_parser.add_argument("--observer-log", default=None, help="Observer log file")
    run_parser.add_argument(
        "--order",
        choices=("manifest", "cost", "mixed"),
        default="manifest",
        help="cost: longest first; mixed: also alternates methods (does not change results)",
    )
    run_parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Repeat runs with numerical_failure/resource_failure (off by default)",
    )
    run_parser.set_defaults(func=_cmd_run)

    progress_parser = subparsers.add_parser("progress", help="Completed/pending runs")
    progress_parser.add_argument("--manifest", default="configs/main_manifest.jsonl")
    progress_parser.add_argument("--run-root", default="runs")
    progress_parser.add_argument("--out", default=None)
    progress_parser.set_defaults(func=_cmd_progress)

    pack_parser = subparsers.add_parser("pack-state", help="Pack runs for the next session")
    pack_parser.add_argument("--run-root", default="runs")
    pack_parser.add_argument("--out", required=True)
    pack_parser.add_argument("--session", type=int, required=True)
    pack_parser.add_argument("--manifest", default=None)
    pack_parser.add_argument("--limit-gb", type=float, default=19.0)
    pack_parser.add_argument("--no-light", action="store_true")
    pack_parser.set_defaults(func=_cmd_pack_state)

    restore_parser = subparsers.add_parser(
        "restore-state", help="Restore the previous session's state"
    )
    restore_parser.add_argument("--search", nargs="+", default=["/kaggle/input"])
    restore_parser.add_argument("--run-root", default="runs")
    restore_parser.add_argument("--out", default=None)
    restore_parser.add_argument("--no-verify", action="store_true")
    restore_parser.add_argument("--allow-code-change", action="store_true")
    restore_parser.set_defaults(func=_cmd_restore_state)

    budget_parser = subparsers.add_parser(
        "budget", help="Budget measured from the pilot (per cell, with margin and range)"
    )
    budget_parser.add_argument("--pilot-manifest", default="configs/pilot_manifest.jsonl")
    budget_parser.add_argument("--manifest", default="configs/main_manifest.jsonl")
    budget_parser.add_argument("--run-root", default="runs")
    budget_parser.add_argument("--out", default="analysis/budget.json")
    budget_parser.add_argument(
        "--session-hours",
        type=float,
        default=None,
        help="Usable training hours per session (e.g. Kaggle) to count sessions",
    )
    budget_parser.set_defaults(func=_cmd_budget)

    env_parser = subparsers.add_parser(
        "env-check", help="Hardware inventory (E6/hardware.json) and checks"
    )
    env_parser.add_argument("--device", default="auto")
    env_parser.add_argument("--out", default="E6/hardware.json")
    env_parser.add_argument("--no-smoke", action="store_true", help="Skip the determinism test")
    env_parser.add_argument(
        "--require-cuda", action="store_true", help="Fail if torch does not see a CUDA GPU"
    )
    env_parser.set_defaults(func=_cmd_env_check)

    export_parser_pn = subparsers.add_parser(
        "export-physicsnemo", help="Export final.pt to PhysicsNeMo .mdlus checkpoints"
    )
    export_parser_pn.add_argument("--run-root", default="runs")
    export_parser_pn.add_argument("--stage", default=None, help="e.g. E2,E4")
    export_parser_pn.add_argument("--out", default="exports/physicsnemo")
    export_parser_pn.set_defaults(func=_cmd_export_physicsnemo)

    verify_parser = subparsers.add_parser("verify", help="Run E0/E1 checks")
    verify_parser.add_argument("--suite", default="E0,E1")
    verify_parser.add_argument("--root", default=".")
    verify_parser.add_argument("--out", default="E0")
    verify_parser.set_defaults(func=_cmd_verify)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Aggregate final metrics and calibration"
    )
    analyze_parser.add_argument("--manifest", required=True)
    analyze_parser.add_argument("--run-root", default="runs")
    analyze_parser.add_argument("--out", default="analysis")
    analyze_parser.set_defaults(func=_cmd_analyze)

    export_parser = subparsers.add_parser("export", help="Archive run directories")
    export_parser.add_argument("--manifest", required=True)
    export_parser.add_argument("--run-root", default="runs")
    export_parser.add_argument("--out", default="dist/ram_runs.zip")
    export_parser.set_defaults(func=_cmd_export)

    kaggle_parser = subparsers.add_parser("kaggle-plan", help="Estimate Kaggle sessions")
    kaggle_parser.add_argument("--manifest", required=True)
    kaggle_parser.add_argument("--seconds-per-epoch", type=float, required=True)
    kaggle_parser.add_argument("--session-seconds", type=float, default=32_400)
    kaggle_parser.add_argument("--gpus", type=int, default=1)
    kaggle_parser.add_argument("--efficiency", type=float, default=0.9)
    kaggle_parser.set_defaults(func=_cmd_kaggle_plan)

    audit_parser = subparsers.add_parser("audit", help="Print protocol and repository audit")
    audit_parser.add_argument("--manifest", default=None)
    audit_parser.add_argument("--root", default=".")
    audit_parser.set_defaults(func=_cmd_audit)

    test_parser = subparsers.add_parser("evaluate-test", help="Guarded final test evaluation")
    test_parser.add_argument("--selection", required=True)
    test_parser.add_argument("--run-root", default="runs")
    test_parser.add_argument("--data-dir", default="data/processed")
    test_parser.add_argument("--out", default="analysis/test")
    test_parser.add_argument("--device", default="cpu")
    test_parser.add_argument("--stage", default="E2")
    test_parser.add_argument("--confirm-frozen", action="store_true")
    test_parser.set_defaults(func=_cmd_evaluate_test)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Must be set before any command initializes CUDA/cuBLAS.
    from ram_experiments.train import configure_cuda_determinism_env

    configure_cuda_determinism_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
