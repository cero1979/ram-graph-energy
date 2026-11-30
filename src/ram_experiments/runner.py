"""Manifest execution with reference resolution, resume and session budgets."""

from __future__ import annotations

import json
import os
import socket
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ram_experiments.config import RunConfig, code_fingerprint
from ram_experiments.data import load_bundle
from ram_experiments.energy import omega
from ram_experiments.manifest import read_manifest, shard_manifest, validate_manifest
from ram_experiments.models import make_model
from ram_experiments.train import environment_record, resolve_device, train_run


@dataclass
class RunOutcome:
    run_id: str
    stage: str
    method: str
    dataset: str
    architecture: str
    seed: int
    status: str
    seconds: float
    run_dir: str
    message: str = ""


def _status_path(run_dir: Path) -> Path:
    return run_dir / "status.json"


def _is_complete(run_dir: Path) -> bool:
    status_path = _status_path(run_dir)
    if not status_path.exists():
        return False
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return status.get("status") == "completed" and (run_dir / "final.pt").exists()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _init_state_path(run_root: Path, run: RunConfig) -> Path:
    return run_root / "init" / f"{run.dataset}-{run.architecture}-s{run.seed}.pt"


def _ensure_init_state(run_root: Path, run: RunConfig) -> dict[str, torch.Tensor]:
    path = _init_state_path(run_root, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(run.architecture, run.seed)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
    return state


def _find_std_reference(run: RunConfig, runs: list[RunConfig]) -> RunConfig | None:
    target_stage = "pilot" if run.stage == "pilot" else "E2"
    candidates = [
        candidate
        for candidate in runs
        if candidate.stage == target_stage
        and candidate.method == "STD"
        and candidate.dataset == run.dataset
        and candidate.architecture == run.architecture
        and candidate.seed == run.seed
    ]
    return candidates[0] if candidates else None


def _std_omega(run_dir: Path) -> float:
    final_eval = run_dir / "final_evaluation.json"
    if final_eval.exists():
        payload = _read_json(final_eval)
        if "W" in payload:
            return float(payload["W"]["spectral"]["omega"])
    final_pt = run_dir / "final.pt"
    if final_pt.exists():
        payload = torch.load(final_pt, map_location="cpu", weights_only=False)
        state = payload["W"]
        weights = [value for key, value in state.items() if key.endswith(".weight")]
        return omega([weight.numpy() for weight in weights])
    raise FileNotFoundError(f"no STD artifact in {run_dir}")


def _load_std_weights(run_dir: Path, device: torch.device) -> list[torch.Tensor]:
    payload = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=False)
    state = payload["W"]
    weight_values = [value for key, value in state.items() if key.endswith(".weight")]
    return [value.to(device) for value in weight_values]


def _find_parent(run: RunConfig, runs: list[RunConfig]) -> RunConfig:
    if run.parent_run_id is None:
        raise ValueError("a continuation requires parent_run_id")
    parents = [candidate for candidate in runs if candidate.run_id() == run.parent_run_id]
    if not parents:
        raise ValueError(f"parent {run.parent_run_id} is not in the manifest")
    return parents[0]


def _prepare_continuation(run: RunConfig, runs: list[RunConfig], run_root: Path) -> None:
    parent = _find_parent(run, runs)
    parent_dir = run_root / parent.stage / parent.run_id()
    parent_checkpoint = parent_dir / "checkpoint.pt"
    # Only a COMPLETE parent (epoch 25 with final.pt): an intermediate checkpoint would
    # make the continuation include epochs that belong to the parent.
    if not _is_complete(parent_dir) or not parent_checkpoint.exists():
        raise FileNotFoundError(
            f"parent {parent.run_id()} is not complete; it must finish epoch 25 first"
        )
    target_dir = run_root / run.stage / run.run_id()
    target_dir.mkdir(parents=True, exist_ok=True)
    target_checkpoint = target_dir / "checkpoint.pt"
    if not target_checkpoint.exists():
        target_checkpoint.write_bytes(parent_checkpoint.read_bytes())


def _pid_alive(pid: int | None) -> bool:
    """Is the process still alive? No side effects on any system.

    On Windows ``os.kill(pid, 0)`` does not probe: 0 is ``CTRL_C_EVENT`` and would send
    Ctrl+C to the process group (interrupting the workers). The process API is used there.
    """
    if not pid:
        return False
    if os.name == "nt":  # pragma: no cover - Windows only
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _try_claim(claim_dir: Path, run_id: str) -> Path | None:
    """Atomic claim of a run among workers on the same machine/container.

    Implements "if it is running, do not duplicate it" (protocol, identity and
    resume). A claim from a dead process on this same host is recovered.
    """
    claim_dir.mkdir(parents=True, exist_ok=True)
    path = claim_dir / f"{run_id}.claim"
    host = socket.gethostname()
    for _attempt in range(2):
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                owner = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            if owner.get("host") == host and not _pid_alive(owner.get("pid")):
                path.unlink(missing_ok=True)
                continue
            return None
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "host": host, "claimed_at": time.time()}, handle)
        return path
    return None


def _release_claim(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


class ReferenceBusy(RuntimeError):
    """The STD reference (or the parent) is being trained by another worker."""


class TimeBudgetExhausted(RuntimeError):
    """A dependency was left unfinished because of the session budget."""


#: Statuses that the protocol mandates not to repeat automatically (failure table).
TERMINAL_FAILURES = frozenset({"numerical_failure", "resource_failure"})


def _previous_status(run_dir: Path) -> str | None:
    path = _status_path(run_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status")
    except (OSError, json.JSONDecodeError):
        return None


#: Relative weight per method to order the queue (longest first).
COST_WEIGHTS = {"PSGD-M": 8.0, "NUC": 5.0, "SN": 1.3, "ADMM": 1.1, "WD": 1.1, "STD": 1.0}
ARCH_WEIGHTS = {"3L": 1.0, "6L": 1.1, "9L": 1.25}


def interleave_by_method(runs: list[RunConfig]) -> list[RunConfig]:
    """Distribute the methods round-robin (each group in its order) to mix resources.

    PSGD-M loads the CPU (per-minibatch projection) and NUC the GPU (SVD of the
    penalty): alternating them keeps both busy at once instead of exhausting one
    first and then the other.
    """
    groups: dict[str, list[RunConfig]] = {}
    for run in runs:
        groups.setdefault(run.method, []).append(run)
    ordered_groups = sorted(
        groups.values(), key=lambda group: -sum(estimated_cost(item) for item in group)
    )
    mixed: list[RunConfig] = []
    for index in range(max(len(group) for group in ordered_groups) if ordered_groups else 0):
        mixed.extend(group[index] for group in ordered_groups if index < len(group))
    return mixed


def estimated_cost(run: RunConfig) -> float:
    """Approximate relative cost to order the queue; does not affect the results."""
    epochs = run.train.epochs - (25 if run.parent_run_id is not None else 0)
    return COST_WEIGHTS.get(run.method, 1.0) * ARCH_WEIGHTS.get(run.architecture, 1.0) * epochs


def fingerprint_report(runs: list[RunConfig]) -> dict[str, Any]:
    """Compare the fingerprint of each manifest run with the current sources."""
    current = code_fingerprint()
    recorded = sorted({run.code_fingerprint for run in runs})
    mismatched = [run.run_id() for run in runs if run.code_fingerprint != current]
    return {
        "current": current,
        "recorded": recorded,
        "n_mismatched": len(mismatched),
        "matches": not mismatched,
    }


def _run_single(
    run: RunConfig,
    runs: list[RunConfig],
    *,
    run_root: Path,
    data_dir: Path,
    split: str,
    device: str,
    resume: bool,
    remaining_seconds: float | None,
    allow_test: bool,
    fingerprint_mismatch: bool = False,
    claim_dir: Path | None = None,
    epoch_callback: Any | None = None,
    retry_failed: bool = False,
) -> RunOutcome:
    started = time.monotonic()
    run_dir = run_root / run.stage / run.run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    if fingerprint_mismatch:
        raise RuntimeError(
            "manifest code fingerprint does not match the current sources; "
            "regenerate the manifest or check out the recorded commit"
        )

    def outcome(status: str, message: str = "") -> RunOutcome:
        return RunOutcome(
            run_id=run.run_id(),
            stage=run.stage,
            method=run.method,
            dataset=run.dataset,
            architecture=run.architecture,
            seed=run.seed,
            status=status,
            seconds=time.monotonic() - started,
            run_dir=str(run_dir),
            message=message,
        )

    if _is_complete(run_dir):
        return outcome("reused")
    previous = _previous_status(run_dir)
    if previous in TERMINAL_FAILURES and not retry_failed:
        # Protocol: a numerical or resource failure is recorded and not silently
        # repeated (a diagnostic retry is a separate decision, with --retry-failed).
        return outcome("skipped_previous_failure", f"previous status: {previous}")

    def ensure_complete(dependency: RunConfig) -> Path:
        dependency_dir = run_root / dependency.stage / dependency.run_id()
        if _is_complete(dependency_dir):
            return dependency_dir
        if _previous_status(dependency_dir) in TERMINAL_FAILURES and not retry_failed:
            raise RuntimeError(f"dependency {dependency.run_id()} ended in a terminal failure")
        claim: Path | None = None
        if claim_dir is not None:
            claim = _try_claim(claim_dir, dependency.run_id())
            if claim is None:
                raise ReferenceBusy(dependency.run_id())
        try:
            if not _is_complete(dependency_dir):
                dependency_outcome = _run_single(
                    dependency,
                    runs,
                    run_root=run_root,
                    data_dir=data_dir,
                    split="pilot" if dependency.stage == "pilot" else "main",
                    device=device,
                    resume=resume,
                    remaining_seconds=remaining_seconds,
                    allow_test=False,
                    fingerprint_mismatch=fingerprint_mismatch,
                    claim_dir=claim_dir,
                    epoch_callback=epoch_callback,
                    retry_failed=retry_failed,
                )
                if dependency_outcome.status == "incomplete_time_budget":
                    raise TimeBudgetExhausted(dependency.run_id())
                if dependency_outcome.status not in {"completed", "reused"}:
                    raise RuntimeError(
                        f"dependency {dependency.run_id()} ended with {dependency_outcome.status}"
                    )
        finally:
            _release_claim(claim)
        return dependency_dir

    bundle = load_bundle(run.dataset, split=split, processed_dir=data_dir)
    torch_device = resolve_device(device)
    tau_final: float | None = None
    reference_weights: list[torch.Tensor] | None = None

    if run.method != "STD" and (run.uses_budget or run.tau_source is not None):
        if run.tau_source == "parent":
            parent_dir = ensure_complete(_find_parent(run, runs))
            _prepare_continuation(run, runs, run_root)
            parent_config = _read_json(parent_dir / "config.json")
            tau_final = float(parent_config["tau_final"])
            # A continuation always starts from the parent's checkpoint (epoch 25).
            resume = True
        else:
            reference_spec = _find_std_reference(run, runs)
            if reference_spec is None:
                raise ValueError(f"no STD reference found for {run.run_id()}")
            reference_dir = ensure_complete(reference_spec)
            scale = float(run.alpha) if run.alpha is not None else 1.0
            tau_final = scale * _std_omega(reference_dir)
            if run.allocation in {"weights", "reference"}:
                reference_weights = _load_std_weights(reference_dir, torch_device)

    if run.uses_budget and tau_final is None:
        raise ValueError(f"{run.method} requires a budget")

    init_state = _ensure_init_state(run_root, run)
    run_callback = None
    if epoch_callback is not None:
        run_identifier = run.run_id()

        def run_callback(record: dict[str, Any]) -> None:
            epoch_callback({"run_id": run_identifier, **record})

    run_dir.mkdir(parents=True, exist_ok=True)
    result = train_run(
        bundle,
        run,
        run_dir,
        device=device,
        tau_final=tau_final,
        resume=resume,
        max_seconds=remaining_seconds,
        allow_test=allow_test,
        init_state=init_state,
        reference_weights=reference_weights,
        epoch_callback=run_callback,
    )
    return outcome(result.status, result.message)


def execute_manifest(
    manifest_path: str | Path,
    *,
    stages: set[str] | None = None,
    methods: set[str] | None = None,
    run_root: str | Path = "runs",
    data_dir: str | Path = "data/processed",
    device: str = "auto",
    shard: int = 0,
    total_shards: int = 1,
    max_seconds: float | None = None,
    resume: bool = True,
    allow_test: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
    skip_fingerprint_check: bool = False,
    claim_dir: str | Path | None = None,
    epoch_callback: Any | None = None,
    reference_wait_seconds: float = 30.0,
    order: str = "manifest",
    retry_failed: bool = False,
) -> dict[str, Any]:
    """Execute a manifest in a bounded session.

    ``methods`` filters the manifest (for example ``{"STD"}`` to pre-compute
    references before parallel workers). ``total_shards`` and ``shard`` split the
    remaining runs round-robin. With ``claim_dir`` several workers share one queue
    (useful with one GPU and N processes): each run is reserved atomically, so no
    configuration is trained twice at the same time, and fast workers keep pulling
    work instead of idling at the end of a static shard.

    Before executing, the manifest's ``code_fingerprint`` must match the current
    sources (the guard was previously never evaluated); ``skip_fingerprint_check``
    overrides it explicitly and the override is recorded in the session summary.
    """
    runs = read_manifest(manifest_path)
    all_runs = list(runs)
    if stages:
        runs = [run for run in runs if run.stage in stages]
    if methods:
        runs = [run for run in runs if run.method in methods]
    inventory = validate_manifest(runs)
    if not inventory["valid"]:
        raise ValueError(f"manifest has duplicate configurations: {inventory}")
    fingerprints = fingerprint_report(runs)
    if total_shards > 1:
        runs = shard_manifest(runs, shard, total_shards)
    if order in {"cost", "mixed"}:
        # Longest first (LPT): reduces idle time at the end of the session.
        # The order does not change results: each run is deterministic by its seed.
        runs = sorted(runs, key=lambda item: (-estimated_cost(item), item.run_id()))
        if order == "mixed":
            runs = interleave_by_method(runs)
    elif order != "manifest":
        raise ValueError("order must be 'manifest', 'cost' or 'mixed'")
    if limit is not None:
        runs = runs[:limit]

    run_root = Path(run_root)
    planned = [run.run_id() for run in runs]

    if dry_run:
        return {
            "dry_run": True,
            "n_planned": len(planned),
            "planned": planned,
            "inventory": inventory,
            "fingerprint_check": fingerprints,
        }
    if not fingerprints["matches"] and not skip_fingerprint_check:
        raise RuntimeError(
            "manifest code fingerprint does not match the current sources "
            f"({fingerprints['n_mismatched']} runs; current {fingerprints['current'][:16]}, "
            f"recorded {[value[:16] for value in fingerprints['recorded']]}); "
            "regenerate the manifest or check out the recorded commit"
        )

    run_root.mkdir(parents=True, exist_ok=True)
    claims = Path(claim_dir) if claim_dir is not None else None
    session_started = time.monotonic()
    outcomes: list[RunOutcome] = []
    queue: deque[RunConfig] = deque(runs)
    deferred_rounds = 0

    def outcome_for(run: RunConfig, status: str, message: str = "") -> RunOutcome:
        return RunOutcome(
            run_id=run.run_id(),
            stage=run.stage,
            method=run.method,
            dataset=run.dataset,
            architecture=run.architecture,
            seed=run.seed,
            status=status,
            seconds=0.0,
            run_dir=str(run_root / run.stage / run.run_id()),
            message=message,
        )

    stop = False
    while queue and not stop:
        progressed = False
        deferred: list[RunConfig] = []
        while queue:
            run = queue.popleft()
            elapsed = time.monotonic() - session_started
            if max_seconds is not None and elapsed >= max_seconds:
                outcomes.append(outcome_for(run, "not_started_time_budget"))
                continue
            run_dir = run_root / run.stage / run.run_id()
            claim: Path | None = None
            if claims is not None and not _is_complete(run_dir):
                claim = _try_claim(claims, run.run_id())
                if claim is None:
                    outcomes.append(outcome_for(run, "skipped_claimed_by_other_worker"))
                    progressed = True
                    continue
            remaining = None if max_seconds is None else max_seconds - elapsed
            try:
                outcome = _run_single(
                    run,
                    all_runs,
                    run_root=run_root,
                    data_dir=Path(data_dir),
                    split="pilot" if run.stage == "pilot" else "main",
                    device=device,
                    resume=resume,
                    remaining_seconds=remaining,
                    allow_test=allow_test,
                    claim_dir=claims,
                    epoch_callback=epoch_callback,
                    retry_failed=retry_failed,
                )
                progressed = True
            except TimeBudgetExhausted as exhausted:
                outcome = outcome_for(
                    run, "incomplete_time_budget", f"dependency {exhausted} reached the budget"
                )
                progressed = True
            except ReferenceBusy as busy:
                _release_claim(claim)
                deferred.append(run)
                note = f"reference {busy} is being trained by another worker"
                with (run_root / "deferred.log").open("a", encoding="utf-8") as handle:
                    handle.write(f"{time.time():.0f} {run.run_id()} {note}\n")
                continue
            except Exception as error:
                outcome = RunOutcome(
                    run_id=run.run_id(),
                    stage=run.stage,
                    method=run.method,
                    dataset=run.dataset,
                    architecture=run.architecture,
                    seed=run.seed,
                    status="error",
                    seconds=time.monotonic() - session_started - elapsed,
                    run_dir=str(run_dir),
                    message=f"{type(error).__name__}: {error}\n{traceback.format_exc()}",
                )
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "error.txt").write_text(outcome.message, encoding="utf-8")
                progressed = True
            finally:
                if claim is not None and claim.exists():
                    _release_claim(claim)
            outcomes.append(outcome)
            if outcome.status in {"incomplete_time_budget", "resource_failure"}:
                stop = True
                break
        if stop or not deferred:
            break
        queue.extend(deferred)
        deferred_rounds += 1
        if not progressed:
            # Only runs whose reference another worker is training remain: wait and retry.
            if max_seconds is not None and time.monotonic() - session_started >= max_seconds:
                for run in queue:
                    outcomes.append(outcome_for(run, "not_started_time_budget"))
                break
            time.sleep(reference_wait_seconds)

    summary = {
        "manifest": str(manifest_path),
        "stages": sorted(stages) if stages else None,
        "methods": sorted(methods) if methods else None,
        "shard": shard,
        "total_shards": total_shards,
        "claim_dir": str(claims) if claims is not None else None,
        "order": order,
        "retry_failed": retry_failed,
        "fingerprint_check": {**fingerprints, "skipped": bool(skip_fingerprint_check)},
        "deferred_rounds": deferred_rounds,
        "session_seconds": time.monotonic() - session_started,
        "n_planned": len(planned),
        "n_processed": len(outcomes),
        "counts": _count_statuses(outcomes),
        "environment": environment_record(resolve_device(device)),
        "runs": [asdict(outcome) for outcome in outcomes],
    }
    summary_path = run_root / f"session_{time.time_ns()}_{os.getpid()}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def _count_statuses(outcomes: list[RunOutcome]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    return counts
