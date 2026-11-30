"""Training loop, ADMM/PSGD-M schedules, checkpoints and resumption."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ram_experiments.config import RunConfig, git_revision
from ram_experiments.data import DatasetBundle
from ram_experiments.energy import omega
from ram_experiments.evaluate import (
    admm_epoch_certificates,
    evaluation_record,
    full_gradient_diagnostics,
    spectral_report,
)
from ram_experiments.methods import (
    BudgetPhase,
    adapt_rho,
    augmented_penalty,
    budget_phase,
    data_loss,
    initial_tau0,
    method_metadata,
    objective_term,
    optimizer_for,
    residual_norms,
)
from ram_experiments.models import (
    MLP,
    apply_spectral_norm,
    effective_clone,
    effective_state_dict,
    effective_weights,
    make_model,
    parameters_fingerprint,
)
from ram_experiments.projection import (
    ProjectionError,
    ProjectionPolicy,
    allocation_proportions,
    layerwise_record,
    project_joint_torch,
    project_layerwise,
)

#: cuBLAS is only deterministic with a fixed workspace; it must be set before creating
#: the CUDA context (https://docs.nvidia.com/cuda/cublas/#results-reproducibility).
CUBLAS_WORKSPACE_CONFIG = ":4096:8"


class NumericalFailure(RuntimeError):
    """Raised when a non-finite value or a projection failure is detected."""


@dataclass
class TrainResult:
    status: str
    run_dir: Path
    epochs_completed: int
    metrics: list[dict[str, Any]]
    message: str = ""


def configure_cuda_determinism_env() -> dict[str, Any]:
    """Set ``CUBLAS_WORKSPACE_CONFIG`` if not set yet and report whether it was in time."""
    previous = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    initialized = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    return {
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cublas_workspace_config_preexisting": previous is not None,
        "set_before_cuda_init": not initialized or previous is not None,
    }


def set_determinism(seed: int, tf32: bool = False) -> None:
    """Fix Python/NumPy/Torch seeds and disable nondeterministic CUDA paths."""
    configure_cuda_determinism_env()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = bool(tf32)
    # No TF32 and no reduced-precision float32 matmul reductions (declared profile).
    torch.set_float32_matmul_precision("highest" if not tf32 else "high")
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda``/``mps`` to an available device."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def environment_record(device: torch.device) -> dict[str, Any]:
    """Observed environment, not a compatibility guarantee."""
    gpu = None
    index = device.index if device.type == "cuda" and device.index is not None else 0
    if torch.cuda.is_available():
        if index >= torch.cuda.device_count():
            index = 0
        gpu = {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "capability": list(torch.cuda.get_device_capability(index)),
            "total_memory_bytes": int(torch.cuda.get_device_properties(index).total_memory),
        }

    def _package_version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "thread_env": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "concurrent_workers": os.environ.get("RAM_CONCURRENT_WORKERS"),
        "execution_host": os.environ.get("RAM_EXECUTION_HOST"),
        "container_image": os.environ.get("RAM_CONTAINER_IMAGE"),
        "nvidia_pytorch_container": os.environ.get("NVIDIA_PYTORCH_VERSION"),
        "physicsnemo": _package_version("nvidia-physicsnemo"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cudnn_version": torch.backends.cudnn.version()
        if hasattr(torch.backends, "cudnn")
        else None,
        "device": str(device),
        "gpu": gpu,
        "tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "git": git_revision(),
    }


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _json_dump(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    os.replace(temporary, path)


def _project_weights_in_place(
    model: MLP,
    tau: float,
    policy: ProjectionPolicy,
    measurement: str = "exact",
) -> dict[str, Any]:
    weights = [layer.weight for layer in model.layers]
    projected, record = project_joint_torch(weights, tau, policy=policy, measurement=measurement)
    with torch.no_grad():
        for layer, new_weight in zip(model.layers, projected, strict=True):
            layer.weight.copy_(new_weight)
    return record


def _snapshot_dir(run_dir: Path) -> Path:
    return run_dir / "checkpoints"


def _project_admm_z(
    weights: list[torch.Tensor],
    u: list[torch.Tensor],
    tau: float,
    policy: ProjectionPolicy,
    allocation: str | None,
    reference: list[torch.Tensor] | None,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    shifted = [weight.detach() + dual for weight, dual in zip(weights, u, strict=True)]
    if allocation is None:
        return project_joint_torch(shifted, tau, policy=policy)
    if reference is None:
        raise ValueError("layerwise allocation requires a reference weight list")
    proportions, fallback = allocation_proportions(
        [layer.detach().cpu().double().numpy() for layer in reference], mode=allocation
    )
    radii = [float(q * (tau / 2.0)) for q in proportions]
    projected_np, _record64 = project_layerwise(
        [layer.detach().cpu().double().numpy() for layer in shifted], radii, dtype=policy.dtype
    )
    projected = [
        torch.as_tensor(array, dtype=weight.dtype, device=weight.device)
        for array, weight in zip(projected_np, shifted, strict=True)
    ]
    # The copy actually returned (training dtype) is remeasured, as in §2.
    record = layerwise_record(
        [tensor.detach().cpu().double().numpy() for tensor in projected], radii
    )
    record.update(
        {
            "thresholds": _record64.get("thresholds"),
            "allocation": allocation,
            "allocation_proportions": proportions,
            "allocation_uniform_fallback": fallback,
            "threshold_t": None,
        }
    )
    return projected, record


def _check_finite(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise NumericalFailure(f"non-finite {label}: {value!r}")


def _evaluate_split(
    model: MLP,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    from ram_experiments.evaluate import evaluate_model

    return evaluate_model(model, inputs, targets, device=device)


def train_run(
    bundle: DatasetBundle,
    config: RunConfig,
    run_dir: str | Path,
    *,
    device: str | torch.device = "auto",
    tau_final: float | None = None,
    tau_reference: float | None = None,
    resume: bool = False,
    max_seconds: float | None = None,
    allow_test: bool = False,
    init_state: dict[str, torch.Tensor] | None = None,
    reference_weights: list[torch.Tensor] | None = None,
    epoch_callback: Any | None = None,
) -> TrainResult:
    """Run one configuration to completion or until the session time budget.

    ``tau_final`` is required for ADMM and PSGD-M; it is normally
    ``alpha * Omega(W_STD_reference)``. ``tau_reference`` is only recorded.
    ``epoch_callback(record)`` (optional) receives a copy of each epoch record for
    external observability (e.g. PhysicsNeMo/MLflow); it does not modify the state.
    """
    if config.uses_budget and tau_final is None:
        raise ValueError(f"{config.method} requires tau_final")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch_device = resolve_device(str(device))
    set_determinism(config.seed, tf32=config.train.tf32)
    started = time.monotonic()

    model = make_model(config.architecture, config.seed)
    if init_state is not None:
        model.load_state_dict(init_state)
    if config.method == "SN":
        apply_spectral_norm(
            model,
            n_power_iterations=config.train.sn_n_power_iterations,
            eps=config.train.sn_eps,
        )
    model.to(torch_device)
    optimizer = optimizer_for(model, config.train)
    policy = ProjectionPolicy(
        device=config.train.projection_device,
        dtype=config.train.projection_dtype,
    )

    z: list[torch.Tensor] | None = None
    u: list[torch.Tensor] | None = None
    rho = float(config.train.admm_rho)
    tau0: float | None = None
    start_epoch = 0
    metrics: list[dict[str, Any]] = []
    # State prior to the rho adaptation in the last active epoch (spec §4).
    z_old: list[torch.Tensor] | None = None
    u_old: list[torch.Tensor] | None = None
    rho_used = rho

    checkpoint_path = run_dir / "checkpoint.pt"
    epochs_path = run_dir / "epochs.jsonl"
    if resume and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload["epoch"])
        z = [tensor.to(torch_device) for tensor in payload["z"]] if payload.get("z") else None
        u = [tensor.to(torch_device) for tensor in payload["u"]] if payload.get("u") else None
        rho = float(payload.get("rho", rho))
        tau0 = payload.get("tau0")
        if payload.get("rng"):
            random.setstate(payload["rng"]["python"])
            np.random.set_state(payload["rng"]["numpy"])
            torch.set_rng_state(payload["rng"]["torch"])
            if torch.cuda.is_available() and payload["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
        if epochs_path.exists():
            metrics = [
                json.loads(line)
                for line in epochs_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # A crash between writing the epoch and saving the checkpoint would leave
            # records for epochs that will be repeated: they are discarded.
            kept = [record for record in metrics if int(record["epoch"]) <= start_epoch]
            if len(kept) != len(metrics):
                metrics = kept
                temporary = epochs_path.with_suffix(".jsonl.tmp")
                temporary.write_text(
                    "".join(json.dumps(record, default=str) + "\n" for record in metrics),
                    encoding="utf-8",
                )
                os.replace(temporary, epochs_path)

    config_payload = config.to_dict()
    config_payload.update(
        {
            "tau_final": tau_final,
            "tau_reference": tau_reference,
            "data": bundle.metadata(),
            "environment": environment_record(torch_device),
            "method_metadata": method_metadata(config.method),
            "started_epoch": start_epoch,
        }
    )
    _json_dump(config_payload, run_dir / "config.json")

    def checkpoint_payload(epoch: int, complete: bool) -> dict[str, Any]:
        def cpu_list(tensors: list[torch.Tensor] | None) -> list[torch.Tensor] | None:
            return [tensor.detach().cpu() for tensor in tensors] if tensors is not None else None

        return {
            "epoch": epoch,
            "complete": complete,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "z": cpu_list(z),
            "u": cpu_list(u),
            "rho": rho,
            # State before the adaptation (for E3 diagnostics).
            "z_old": cpu_list(z_old),
            "u_old": cpu_list(u_old),
            "rho_used": rho_used,
            "tau0": tau0,
            "tau_final": tau_final,
            "config_hash": config.config_hash(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }

    def save_checkpoint(epoch: int, complete: bool) -> None:
        payload = checkpoint_payload(epoch, complete)
        _atomic_torch_save(payload, checkpoint_path)
        if epoch in config.train.save_epochs or complete:
            # Immutable copies at 0,3,8,15,25 (protocol: per-epoch checkpoints).
            target = _snapshot_dir(run_dir) / f"epoch_{epoch:03d}.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".pt.tmp")
            temporary.unlink(missing_ok=True)
            try:
                # Hard link: same copy on disk until checkpoint.pt is replaced
                # (os.replace creates another inode), so it takes no extra space.
                os.link(checkpoint_path, temporary)
            except OSError:
                shutil.copyfile(checkpoint_path, temporary)
            os.replace(temporary, target)

    def save_spectra(epoch: int, weights: list[torch.Tensor]) -> None:
        spectra = spectral_report(weights)
        np.savez_compressed(
            run_dir / f"spectra_epoch_{epoch:03d}.npz",
            **{
                f"layer_{index}_spectrum": np.asarray(layer["spectrum"])
                for index, layer in enumerate(spectra["layers"])
            },
        )
        _json_dump(spectra, run_dir / f"spectra_epoch_{epoch:03d}.json")

    def save_failure_state(reason: str) -> None:
        """State at failure time, without overwriting the last valid checkpoint."""
        payload = checkpoint_payload(
            int(metrics[-1]["epoch"]) if metrics else start_epoch, complete=False
        )
        payload["failure_reason"] = reason
        payload["state_is_mid_epoch"] = True
        try:
            _atomic_torch_save(payload, run_dir / "failure_state.pt")
        except Exception as error:  # the original failure is what matters
            (run_dir / "failure_state_error.txt").write_text(repr(error), encoding="utf-8")

    if start_epoch == 0:
        save_checkpoint(0, complete=False)
        if 0 in config.train.save_epochs:
            save_spectra(0, effective_weights(model))

    status = "completed"
    message = ""
    training_config = config.train
    resident = bundle.resident_train(torch_device)
    minibatch_measurement = "bound" if policy.dtype == "float32" else "exact"

    try:
        for epoch in range(start_epoch + 1, training_config.epochs + 1):
            if max_seconds is not None and time.monotonic() - started > max_seconds:
                status = "incomplete_time_budget"
                message = f"stopped before epoch {epoch}"
                break

            if config.uses_budget:
                phase = budget_phase(
                    epoch,
                    tau0 if epoch > training_config.warmup_epochs else None,
                    tau_final,
                    training_config,
                )
            else:
                phase = BudgetPhase(epoch=epoch, phase="train", tau=None)
            rho_used = rho
            z_old = [tensor.detach().clone() for tensor in z] if z is not None else None
            u_old = [tensor.detach().clone() for tensor in u] if u is not None else None
            active = config.uses_budget and phase.tau is not None
            projection_count = 0
            projection_max_violation = 0.0
            projection_retries = 0
            projection_bound_used = 0

            if config.method == "PSGD-M" and active:
                # Epoch entry: full float64 measurement (protocol E3, "at least at the
                # start/end of each phase"); after each minibatch the certified bound
                # is enough.
                record = _project_weights_in_place(
                    model, float(phase.tau), policy, measurement="exact"
                )
                projection_count += 1
                projection_max_violation = max(projection_max_violation, record["raw_violation"])
                projection_retries += int(record["retry"] is not None)
                if not record["feasible"]:
                    raise NumericalFailure(f"PSGD-M entry projection infeasible: {record}")

            model.train()
            # Accumulators on the device: a single synchronization per step.
            sums = torch.zeros(5, dtype=torch.float64, device=torch_device)
            zero = torch.zeros((), dtype=torch.float64, device=torch_device)
            running_total = 0
            for inputs, targets in bundle.iter_train_batches(
                training_config.batch_size,
                config.seed,
                epoch,
                device=torch_device,
                resident=resident,
            ):
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                data_term = data_loss(logits, targets)
                loss = data_term
                weights = [layer.weight for layer in model.layers]
                regularization = objective_term(
                    config.method, model, weights, config.reg_lambda, training_config.nuc_svd
                )
                if regularization is not None:
                    loss = loss + regularization
                augmented = None
                if config.method == "ADMM" and active:
                    augmented = augmented_penalty(weights, z, u, rho_used)  # type: ignore[arg-type]
                    loss = loss + augmented
                batch_size = int(targets.size(0))
                step_stats = torch.stack(
                    [
                        loss.detach().double() * batch_size,
                        data_term.detach().double() * batch_size,
                        regularization.detach().double() * batch_size
                        if regularization is not None
                        else zero,
                        augmented.detach().double() * batch_size if augmented is not None else zero,
                        (logits.argmax(dim=1) == targets).sum().double(),
                    ]
                )
                # Per-minibatch finiteness check (failure table): 1 sync/step.
                _check_finite(float(step_stats[0].cpu()), "training loss")
                loss.backward()
                optimizer.step()
                if config.method == "PSGD-M" and active:
                    record = _project_weights_in_place(
                        model, float(phase.tau), policy, measurement=minibatch_measurement
                    )
                    projection_count += 1
                    projection_bound_used += int(record["measurement"] == "float64_upper_bound")
                    projection_max_violation = max(
                        projection_max_violation, record["raw_violation"]
                    )
                    projection_retries += int(record["retry"] is not None)
                    if not record["feasible"]:
                        raise NumericalFailure(f"PSGD-M minibatch projection infeasible: {record}")
                sums += step_stats
                running_total += batch_size

            totals = sums.cpu().tolist()
            denominator = max(running_total, 1)
            train_loss = totals[0] / denominator
            train_data_loss = totals[1] / denominator
            train_reg_term = totals[2] / denominator
            train_aug_term = totals[3] / denominator
            train_accuracy = totals[4] / denominator
            weights_now = effective_weights(model)
            omega_w = omega([tensor.cpu().numpy() for tensor in weights_now])
            _check_finite(omega_w, "Omega(W)")
            record: dict[str, Any] = {
                "epoch": epoch,
                "phase": phase.phase,
                "tau": phase.tau,
                "tau0": tau0,
                "tau_final": tau_final,
                "objective_id": method_metadata(config.method)["objective_id"],
                "train_loss": train_loss,
                "train_loss_kind": "running mean over minibatches during the epoch",
                "train_data_loss": train_data_loss,
                "train_reg_term": train_reg_term,
                "train_aug_term": train_aug_term,
                "train_accuracy": train_accuracy,
                "omega_W": omega_w,
                "violation_W": (
                    None
                    if tau_final is None
                    else max(omega_w - (phase.tau if phase.tau is not None else tau_final), 0.0)
                ),
                "violation_W_final_tau": (
                    None if tau_final is None else max(omega_w - tau_final, 0.0)
                ),
                "rho_used": rho_used,
                "rho_next": rho,
                "projection_count": projection_count,
                "projection_frequency": (
                    training_config.projection_frequency
                    if config.method == "PSGD-M" and active
                    else None
                ),
                "projection_max_raw_violation": (
                    projection_max_violation if config.method == "PSGD-M" and active else None
                ),
                "projection_retries": projection_retries,
                "projection_dtype": policy.dtype,
                "projection_violation_kind": (
                    f"max over projections; {projection_bound_used} by certified float64 upper "
                    "bound, the rest by exact float64 measurement"
                    if config.method == "PSGD-M" and active
                    else None
                ),
                "elapsed_seconds": time.monotonic() - started,
            }

            if config.method in {"ADMM", "PSGD-M"} and epoch == training_config.warmup_epochs:
                tau0 = initial_tau0(omega_w, float(tau_final))
                record.update({"tau0": tau0})
                if config.method == "ADMM":
                    z = [weight.clone() for weight in weights_now]
                    u = [torch.zeros_like(weight) for weight in weights_now]
                    rho = float(training_config.admm_rho)
                    record.update({"rho_next": rho, "z_initialized": True})

            z_epoch_new: list[torch.Tensor] | None = None
            if config.method == "ADMM" and active:
                assert z is not None and u is not None and z_old is not None and u_old is not None
                z_new, projection_record = _project_admm_z(
                    weights_now,
                    u_old,
                    float(phase.tau),
                    policy,
                    config.allocation,
                    reference_weights,
                )
                if not projection_record["feasible"]:
                    raise NumericalFailure(f"ADMM Z projection infeasible: {projection_record}")
                primal, dual = residual_norms(weights_now, z_new, z_old, rho_used)
                u_new = [
                    old + (weight - z_layer)
                    for old, weight, z_layer in zip(u_old, weights_now, z_new, strict=True)
                ]
                rho_next, rescale = adapt_rho(
                    primal,
                    dual,
                    rho_used,
                    balance=training_config.rho_balance,
                    factor=training_config.rho_factor,
                    rho_min=training_config.rho_min,
                    rho_max=training_config.rho_max,
                )
                u = [tensor * rescale for tensor in u_new]
                z = z_new
                z_epoch_new = z_new
                rho = rho_next
                certificates = admm_epoch_certificates(
                    weights_now, z_new, float(phase.tau), float(tau_final)
                )
                omega_z = projection_record.get("omega_after")
                record.update(
                    {
                        "rho_used": rho_used,
                        "rho_next": rho,
                        "dual_rescale_factor": rescale,
                        "primal_residual": primal,
                        "dual_residual": dual,
                        "projection_threshold": projection_record.get("threshold_t"),
                        "projection_retry": projection_record.get("retry"),
                        "omega_Z": omega_z,
                        "z_feasible": projection_record.get("feasible"),
                        "violation_Z": projection_record.get("raw_violation"),
                        "violation_Z_final_tau": (
                            None if omega_z is None else max(float(omega_z) - tau_final, 0.0)
                        ),
                        "projection_count": projection_count + 1,
                        "allocation": config.allocation,
                        "allocation_uniform_fallback": projection_record.get(
                            "allocation_uniform_fallback"
                        ),
                        "layers_feasible": projection_record.get("layers_feasible"),
                        **certificates,
                    }
                )

            if epoch in training_config.save_epochs or epoch == training_config.epochs:
                record["full_gradient"] = full_gradient_diagnostics(
                    model,
                    bundle.train_x,
                    bundle.train_y,
                    device=torch_device,
                    batch_size=training_config.eval_batch_size,
                    z_old=z_old if z_epoch_new is not None else None,
                    u_old=u_old if z_epoch_new is not None else None,
                    rho_used=rho_used if z_epoch_new is not None else None,
                    z_new=z_epoch_new,
                )

            val = _evaluate_split(model, bundle.val_x, bundle.val_y, torch_device)
            record.update({"val_loss": val["loss"], "val_accuracy": val["accuracy"]})
            metrics.append(record)
            with epochs_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")

            if epoch in training_config.save_epochs or epoch == training_config.epochs:
                save_spectra(epoch, weights_now)

            save_checkpoint(epoch, complete=epoch == training_config.epochs)
            if epoch_callback is not None:
                try:
                    epoch_callback(dict(record))
                except Exception as error:  # observability must not stop runs
                    record_note = {"epoch": epoch, "callback_error": repr(error)}
                    with (run_dir / "callback_errors.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record_note) + "\n")

    except (NumericalFailure, ProjectionError) as error:
        status = "numerical_failure"
        message = f"{type(error).__name__}: {error}"
        save_failure_state(message)
    except torch.cuda.OutOfMemoryError as error:
        status = "resource_failure"
        message = str(error)
        save_failure_state(message)

    epochs_completed = int(metrics[-1]["epoch"]) if metrics else start_epoch
    if (
        max_seconds is not None
        and status == "completed"
        and time.monotonic() - started > max_seconds
    ):
        message = "completed after exceeding the soft session budget"

    # Final artifacts only when the scheduled horizon is complete.
    if status == "completed" and epochs_completed >= training_config.epochs:
        _write_final_artifacts(
            model=model,
            config=config,
            bundle=bundle,
            run_dir=run_dir,
            tau_final=tau_final,
            z=z,
            device=torch_device,
            policy=policy,
            allow_test=allow_test,
        )

    status_payload = {
        "status": status,
        "message": message,
        "epochs_completed": epochs_completed,
        "config_hash": config.config_hash(),
        "run_id": config.run_id(),
        "parameters_fingerprint": parameters_fingerprint(model),
        "elapsed_seconds": time.monotonic() - started,
    }
    _json_dump(status_payload, run_dir / "status.json")
    _write_metrics_csv(metrics, run_dir / "metrics.csv")
    return TrainResult(
        status=status,
        run_dir=run_dir,
        epochs_completed=epochs_completed,
        metrics=metrics,
        message=message,
    )


def _write_metrics_csv(metrics: list[dict[str, Any]], path: Path) -> None:
    if not metrics:
        return
    fields = [
        "epoch",
        "phase",
        "tau",
        "tau_final",
        "objective_id",
        "train_loss",
        "train_data_loss",
        "train_reg_term",
        "train_aug_term",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "omega_W",
        "violation_W",
        "violation_W_final_tau",
        "omega_Z",
        "violation_Z",
        "violation_Z_final_tau",
        "primal_residual",
        "dual_residual",
        "r_nuclear_sum",
        "rho_used",
        "rho_next",
        "dual_rescale_factor",
        "projection_threshold",
        "projection_count",
        "projection_max_raw_violation",
        "projection_retries",
        "elapsed_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics)


def _write_final_artifacts(
    *,
    model: MLP,
    config: RunConfig,
    bundle: DatasetBundle,
    run_dir: Path,
    tau_final: float | None,
    z: list[torch.Tensor] | None,
    device: torch.device,
    policy: ProjectionPolicy,
    allow_test: bool,
) -> None:
    """Evaluate the three prespecified variants and store their state."""
    base = effective_clone(model).to(device)
    variants: dict[str, MLP] = {"W": base}

    if z is not None:
        z_model = MLP(base.dims)
        state = effective_state_dict(base)
        for index, _layer in enumerate(z_model.layers):
            state[f"layers.{index}.weight"] = z[index].detach().clone()
        z_model.load_state_dict(state)
        variants["Z"] = z_model.to(device)

    if tau_final is not None:
        weights = [layer.weight.detach().cpu() for layer in base.layers]
        projected_tensors, record = project_joint_torch(
            weights, tau_final, policy=policy, measurement="exact"
        )
        projected_model = MLP(base.dims)
        state = effective_state_dict(base)
        for index, tensor in enumerate(projected_tensors):
            state[f"layers.{index}.weight"] = tensor.detach().to(
                dtype=state[f"layers.{index}.weight"].dtype, device="cpu"
            )
        projected_model.load_state_dict(state)
        variants["PW"] = projected_model.to(device)
        _json_dump(record, run_dir / "final_projection.json")

    records = {}
    for name, variant_model in variants.items():
        records[name] = evaluation_record(
            variant=name,
            model=variant_model,
            bundle=bundle,
            tau_final=tau_final,
            device=device,
            allow_test=allow_test,
        )
    _json_dump(records, run_dir / "final_evaluation.json")

    payload = {
        "W": effective_state_dict(base),
        **{
            name: effective_state_dict(variant) for name, variant in variants.items() if name != "W"
        },
        "z": [tensor.detach().cpu() for tensor in z] if z is not None else None,
        "tau_final": tau_final,
        "config": config.to_dict(),
    }
    _atomic_torch_save(payload, run_dir / "final.pt")
