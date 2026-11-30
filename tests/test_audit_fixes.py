"""Regressions from the 2026-10-29 audit and from the Legion/PhysicsNeMo adaptation.

Each test pins a concrete defect found when comparing the code against the
manuscript, the specification and the protocol (see docs/AUDITORIA_2026-10-29.md).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from ram_experiments import projection as projection_module
from ram_experiments.cli import _apply_selection_rule
from ram_experiments.config import RunConfig, TrainConfig, feasibility_tolerance
from ram_experiments.data import synthetic_bundle
from ram_experiments.energy import omega
from ram_experiments.manifest import generate_pilot_manifest, write_manifest
from ram_experiments.models import (
    apply_spectral_norm,
    effective_state_dict,
    effective_weights,
    make_model,
)
from ram_experiments.projection import (
    ProjectionError,
    allocation_proportions,
    project_joint,
    project_joint_torch,
)
from ram_experiments.runner import _release_claim, _try_claim, execute_manifest
from ram_experiments.train import train_run


def _config(method: str, epochs: int, **kwargs) -> RunConfig:
    return RunConfig(
        protocol="RAM-2026-10-13-v1",
        stage="test",
        dataset="mnist",
        architecture="3L",
        seed=42,
        method=method,
        train=TrainConfig(epochs=epochs, batch_size=kwargs.pop("batch_size", 8), **kwargs),
        code_fingerprint="test",
    )


def _tight_tau(factor: float = 0.6) -> float:
    model = make_model("3L", 42)
    return factor * omega([layer.weight.detach().numpy() for layer in model.layers])


# --- SN: measuring must not run power iterations -----------------------------------


def test_sn_measurement_does_not_mutate_power_iteration_state():
    model = make_model("3L", 42)
    apply_spectral_norm(model)
    model.train()
    vectors = model.layers[0].parametrizations.weight[0]
    u_before = vectors._u.clone()
    v_before = vectors._v.clone()
    effective_weights(model)
    effective_state_dict(model)
    assert torch.equal(u_before, vectors._u)
    assert torch.equal(v_before, vectors._v)
    assert model.training  # the mode is restored


# --- Data: resident batches identical to the DataLoader ----------------------------


def test_device_batches_match_dataloader_exactly():
    bundle = synthetic_bundle(n_train=203, n_val=16, n_test=16, seed=9)
    loader, _ = bundle.loaders(batch_size=64, seed=123, epoch=7)
    resident = bundle.resident_train("cpu")
    fast = list(bundle.iter_train_batches(64, 123, 7, device="cpu", resident=resident))
    slow = list(loader)
    assert len(fast) == len(slow) == 4  # drop_last=False: 64+64+64+11
    for (x_fast, y_fast), (x_slow, y_slow) in zip(fast, slow, strict=True):
        assert torch.equal(x_fast, x_slow)
        assert torch.equal(y_fast, y_slow)


# --- Projection: traceable errors and remeasuring of the returned dtype ------------


def test_projection_rejects_non_finite_input():
    with pytest.raises(ProjectionError):
        project_joint([np.array([[np.nan, 1.0], [0.0, 1.0]])], 1.0)
    with pytest.raises(ProjectionError):
        project_joint_torch([torch.tensor([[np.inf, 0.0], [0.0, 1.0]])], 1.0)


def test_projection_device_label_cannot_lie():
    from ram_experiments.projection import ProjectionPolicy

    with pytest.raises(ValueError):
        project_joint([np.eye(2)], 1.0, policy=ProjectionPolicy(device="cuda"))


def test_float32_copy_is_remeasured_and_retried(monkeypatch):
    weights = [layer.weight.detach() for layer in make_model("3L", 42).layers]
    tau = _tight_tau(0.6)
    _, record = project_joint_torch(weights, tau)
    assert record["measured_dtype"].endswith("float32")
    assert record["feasible"]
    # With zero tolerance, the rounding excess of the float32 copy forces the retry.
    monkeypatch.setattr(projection_module, "feasibility_tolerance", lambda _tau: 0.0)
    outputs, record = project_joint_torch(weights, tau)
    if record["retry"] is None:  # pragma: no cover - depends on LAPACK rounding
        pytest.skip("first float32 copy was already exactly feasible on this BLAS")
    retry = record["retry"]
    assert retry["correction"] == pytest.approx(2.0 * retry["first_raw_violation"])
    assert retry["distance_from_first_output"] > 0.0
    measured = omega([tensor.double().numpy() for tensor in outputs])
    assert measured == pytest.approx(record["omega_after"], abs=1e-9)


def test_allocation_zero_reference_is_flagged():
    zeros = [np.zeros((3, 2)), np.zeros((2, 4))]
    proportions, fallback = allocation_proportions(zeros, mode="reference")
    assert fallback
    assert proportions == pytest.approx([0.5, 0.5])
    _, fallback = allocation_proportions([np.eye(2), np.eye(3)], mode="reference")
    assert not fallback


# --- Training: checkpoints, failures and resumption ---------------------------------


def test_numerical_failure_keeps_last_valid_checkpoint(tmp_path: Path):
    bundle = synthetic_bundle(n_train=32, n_val=16, n_test=16, seed=5)
    config = _config("STD", epochs=2, lr=1e6)
    result = train_run(bundle, config, tmp_path / "boom", device="cpu")
    assert result.status == "numerical_failure"
    valid = torch.load(tmp_path / "boom" / "checkpoint.pt", weights_only=False)
    initial = torch.load(tmp_path / "boom" / "checkpoints" / "epoch_000.pt", weights_only=False)
    assert valid["epoch"] == 0
    for key in valid["model"]:
        # The resume checkpoint is still the valid boundary state.
        assert torch.equal(valid["model"][key], initial["model"][key])
    failure = torch.load(tmp_path / "boom" / "failure_state.pt", weights_only=False)
    assert failure["state_is_mid_epoch"]
    assert "training loss" in failure["failure_reason"]


def test_snapshots_and_epoch_zero_spectra(tmp_path: Path):
    bundle = synthetic_bundle(n_train=32, n_val=16, n_test=16, seed=6)
    train_run(bundle, _config("STD", epochs=3), tmp_path / "s", device="cpu")
    files = {path.name for path in (tmp_path / "s").iterdir()}
    assert {"spectra_epoch_000.json", "spectra_epoch_003.json"} <= files
    snapshots = {path.name for path in (tmp_path / "s" / "checkpoints").iterdir()}
    assert snapshots == {"epoch_000.pt", "epoch_003.pt"}


def test_psgd_m_binding_budget_is_feasible_after_every_projection(tmp_path: Path):
    bundle = synthetic_bundle(n_train=48, n_val=16, n_test=16, seed=2)
    tau = _tight_tau(0.6)
    result = train_run(
        bundle, _config("PSGD-M", epochs=9), tmp_path / "p", device="cpu", tau_final=tau
    )
    assert result.status == "completed"
    active = [record for record in result.metrics if record["tau"] is not None]
    assert [record["phase"] for record in active] == ["transition"] * 5 + ["fixed"]
    assert active[-1]["tau"] == pytest.approx(tau)
    for record in active:
        assert record["projection_count"] == 1 + 6  # epoch entry + 6 minibatches
        assert record["projection_max_raw_violation"] <= feasibility_tolerance(record["tau"])
        assert record["violation_W"] <= feasibility_tolerance(record["tau"])


def test_admm_resume_matches_continuous_run_with_binding_budget(tmp_path: Path):
    bundle = synthetic_bundle(n_train=48, n_val=16, n_test=16, seed=4)
    tau = _tight_tau(0.6)
    train_run(bundle, _config("ADMM", epochs=6), tmp_path / "c", device="cpu", tau_final=tau)
    partial = train_run(
        bundle, _config("ADMM", epochs=5), tmp_path / "r", device="cpu", tau_final=tau
    )
    assert partial.status == "completed"
    resumed = train_run(
        bundle, _config("ADMM", epochs=6), tmp_path / "r", device="cpu", tau_final=tau, resume=True
    )
    assert resumed.status == "completed"
    continuous = torch.load(tmp_path / "c" / "checkpoint.pt", weights_only=False)
    restarted = torch.load(tmp_path / "r" / "checkpoint.pt", weights_only=False)
    for key in continuous["model"]:
        assert torch.equal(continuous["model"][key], restarted["model"][key])
    for name in ("z", "u", "z_old", "u_old"):
        for left, right in zip(continuous[name], restarted[name], strict=True):
            assert torch.equal(left, right)
    assert continuous["rho"] == restarted["rho"]
    assert continuous["tau0"] == restarted["tau0"]


def test_resume_discards_epoch_records_after_the_checkpoint(tmp_path: Path):
    bundle = synthetic_bundle(n_train=32, n_val=16, n_test=16, seed=8)
    run_dir = tmp_path / "dup"
    train_run(bundle, _config("STD", epochs=1), run_dir, device="cpu")
    # Simulates a crash after writing epoch 2 but before saving its checkpoint.
    with (run_dir / "epochs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"epoch": 2, "phase": "train"}) + "\n")
    result = train_run(bundle, _config("STD", epochs=2), run_dir, device="cpu", resume=True)
    epochs = [
        json.loads(line)["epoch"] for line in (run_dir / "epochs.jsonl").read_text().splitlines()
    ]
    assert epochs == [1, 2]
    assert [record["epoch"] for record in result.metrics] == [1, 2]


def test_admm_records_e3_certificates_and_full_gradient(tmp_path: Path):
    bundle = synthetic_bundle(n_train=48, n_val=16, n_test=16, seed=3)
    tau = _tight_tau(0.6)
    result = train_run(
        bundle, _config("ADMM", epochs=8), tmp_path / "a", device="cpu", tau_final=tau
    )
    last = result.metrics[-1]
    for scope in ("certificate_current_tau", "certificate_final_tau"):
        certificate = last[scope]
        # Proposition 9: direct violation <= nuclear bound <= dimensional bound.
        assert certificate["violation"] <= certificate["nuclear_bound"] + 1e-9
        assert certificate["nuclear_bound"] <= certificate["dimension_bound"] + 1e-9
    gradient = last["full_gradient"]
    assert gradient["stationarity_certificate_applicable"] is False
    assert gradient["bound"] is None
    assert gradient["r_norm"] == pytest.approx(last["primal_residual"], rel=1e-5)
    assert gradient["s_norm"] == pytest.approx(last["dual_residual"], rel=1e-5)


# --- Runner: code fingerprint and shared queue --------------------------------------


def test_fingerprint_guard_blocks_stale_manifest(tmp_path: Path):
    runs = generate_pilot_manifest(fingerprint="stale-fingerprint")
    path = write_manifest(runs, tmp_path / "pilot.jsonl")
    with pytest.raises(RuntimeError, match="fingerprint"):
        execute_manifest(path, run_root=tmp_path / "runs", data_dir=tmp_path / "data")
    summary = execute_manifest(path, run_root=tmp_path / "runs", dry_run=True)
    assert summary["fingerprint_check"]["matches"] is False


def test_claims_are_exclusive_and_stale_claims_recover(tmp_path: Path):
    first = _try_claim(tmp_path, "run-a")
    assert first is not None
    assert _try_claim(tmp_path, "run-a") is None
    _release_claim(first)
    assert _try_claim(tmp_path, "run-a") is not None
    stale = tmp_path / "run-b.claim"
    stale.write_text(json.dumps({"pid": 2**22 + 12345, "host": os.uname().nodename}))
    assert _try_claim(tmp_path, "run-b") is not None


# --- WD/NUC calibration ---------------------------------------------------------


def test_calibration_tie_tolerance_and_order():
    candidates = [(0.1, 0.50, 1e-3), (0.1 + 5e-13, 0.40, 1e-2), (0.2, 0.10, 1e-1)]
    assert _apply_selection_rule(candidates) == candidates[1]
    candidates = [(0.1, 0.40, 1e-2), (0.1, 0.40, 1e-3)]
    assert _apply_selection_rule(candidates)[2] == 1e-3
    assert _apply_selection_rule([]) is None


# --- Environment and PhysicsNeMo integration ----------------------------------------


def test_env_check_runs_on_cpu(tmp_path: Path):
    from ram_experiments.hardware import hardware_report

    report = hardware_report(device="cpu", run_smoke=True)
    assert report["determinism_smoke"]["bitwise_identical"]
    assert any(item["check"] == "tf32" and item["status"] == "pass" for item in report["checks"])


def test_physicsnemo_export_roundtrip(tmp_path: Path):
    pytest.importorskip("physicsnemo")
    from ram_experiments.integrations.physicsnemo import export_run_root

    bundle = synthetic_bundle(n_train=32, n_val=16, n_test=16, seed=1)
    config = RunConfig(
        protocol="RAM-2026-10-13-v1",
        stage="E2",
        dataset="mnist",
        architecture="3L",
        seed=42,
        method="STD",
        train=TrainConfig(epochs=1, batch_size=8),
        code_fingerprint="test",
    )
    train_run(bundle, config, tmp_path / "runs" / "E2" / config.run_id(), device="cpu")
    manifest = export_run_root(tmp_path / "runs", tmp_path / "exports")
    assert manifest["n_exported"] == 1
    assert manifest["all_roundtrips_identical"]


# --- Amendment 2026-10-30: float32 projection ---------------------------------------


def test_float32_profile_retry_path(monkeypatch):
    from ram_experiments.projection import ProjectionPolicy

    weights = [layer.weight.detach() for layer in make_model("3L", 42).layers]
    tau = _tight_tau(0.6)
    policy = ProjectionPolicy(dtype="float32")
    _, record = project_joint_torch(weights, tau, policy=policy, measurement="bound")
    assert record["measurement"] == "float64_upper_bound"
    assert record["feasible"]
    monkeypatch.setattr(projection_module, "feasibility_tolerance", lambda _tau: 0.0)
    outputs, record = project_joint_torch(weights, tau, policy=policy, measurement="bound")
    if record["retry"] is None:  # pragma: no cover - depends on LAPACK rounding
        pytest.skip("first float32 copy was already exactly feasible on this BLAS")
    retry = record["retry"]
    assert record["measurement"] == "exact_float64"
    assert retry["correction"] == pytest.approx(2.0 * retry["first_raw_violation"])
    measured = omega([tensor.double().numpy() for tensor in outputs])
    assert measured == pytest.approx(record["omega_after"], abs=1e-9)


def test_numerical_profile_label_is_derived_and_validated():
    float32 = RunConfig(
        protocol="RAM-2026-10-13-v1",
        stage="test",
        dataset="mnist",
        architecture="3L",
        seed=42,
        method="STD",
    )
    assert float32.numerical_profile == "float32-train_float32-cpu-projection"
    with pytest.raises(ValueError, match="numerical_profile"):
        RunConfig(
            protocol="RAM-2026-10-13-v1",
            stage="test",
            dataset="mnist",
            architecture="3L",
            seed=42,
            method="STD",
            numerical_profile="float32-train_float64-cpu-projection",
        )


def test_manifest_projection_dtype_changes_identity():
    from ram_experiments.manifest import generate_main_manifest

    low = generate_main_manifest(fingerprint="test")
    high = generate_main_manifest(fingerprint="test", projection_dtype="float64")
    assert {run.numerical_profile for run in low} == {"float32-train_float32-cpu-projection"}
    assert {run.numerical_profile for run in high} == {"float32-train_float64-cpu-projection"}
    assert not {run.config_hash() for run in low} & {run.config_hash() for run in high}


def test_psgd_m_float32_uses_certified_bound_and_float64_profile_still_runs(tmp_path: Path):
    bundle = synthetic_bundle(n_train=48, n_val=16, n_test=16, seed=2)
    tau = _tight_tau(0.6)
    low = train_run(
        bundle, _config("PSGD-M", epochs=5), tmp_path / "f32", device="cpu", tau_final=tau
    )
    active = [record for record in low.metrics if record["tau"] is not None]
    assert all(record["projection_dtype"] == "float32" for record in active)
    assert all(
        "6 by certified float64 upper bound" in record["projection_violation_kind"]
        for record in active
    )
    high = train_run(
        bundle,
        _config("PSGD-M", epochs=5, projection_dtype="float64"),
        tmp_path / "f64",
        device="cpu",
        tau_final=tau,
    )
    assert high.status == low.status == "completed"
    for record in high.metrics:
        if record["tau"] is not None:
            assert record["violation_W"] <= feasibility_tolerance(record["tau"])
    # Both profiles solve the same problem: close trajectories, not identical ones.
    f32 = torch.load(tmp_path / "f32" / "final.pt", weights_only=False)["W"]
    f64 = torch.load(tmp_path / "f64" / "final.pt", weights_only=False)["W"]
    for key in f32:
        assert torch.allclose(f32[key], f64[key], atol=1e-3)


# --- Budget from the pilot -------------------------------------------------------


def test_budget_from_pilot_matches_hand_calculation(tmp_path: Path):
    import math

    from ram_experiments.budget import estimate_budget
    from ram_experiments.manifest import generate_main_manifest

    pilot = generate_pilot_manifest(fingerprint="test")
    main = generate_main_manifest(fingerprint="test")
    pilot_path = write_manifest(pilot, tmp_path / "pilot.jsonl")
    main_path = write_manifest(main, tmp_path / "main.jsonl")
    for run in pilot:
        run_dir = tmp_path / "runs" / run.stage / run.run_id()
        run_dir.mkdir(parents=True)
        elapsed, lines = 5.0, []  # 5 s of setup in epoch 1 (discarded)
        for epoch in range(1, 6):
            active = run.uses_budget and epoch > 3
            elapsed += 3.0 if (run.method == "PSGD-M" and active) else 1.0
            lines.append(
                json.dumps(
                    {"epoch": epoch, "elapsed_seconds": elapsed, "tau": 1.0 if active else None}
                )
            )
        (run_dir / "epochs.jsonl").write_text("\n".join(lines) + "\n")
        (run_dir / "config.json").write_text(
            json.dumps({"environment": {"concurrent_workers": "2"}})
        )
    report = estimate_budget(pilot_path, main_path, run_root=tmp_path / "runs")
    scale = math.ceil(50_000 / 64) / math.ceil(10_000 / 64)
    # (STD+WD+NUC+SN = 360 runs + ADMM E2/E4 = 150 runs) x 25 epochs at 1 s,
    # 10 continuations x 75 epochs at 1 s, PSGD-M 90 x (3 x 1 s + 22 x 3 s).
    expected = scale * ((360 + 150) * 25 + 10 * 75 + 90 * (3 + 66)) / 3600
    assert report["serial_worker_hours"]["mean"] == pytest.approx(expected)
    assert report["wall_hours"]["mean"] == pytest.approx(expected / 2)
    assert report["wall_hours_with_margin_and_reserve"]["mean"] == pytest.approx(
        expected / 2 * 1.2 * 1.1
    )
    assert not report["unmatched_runs"]


def test_env_check_require_cuda_fails_without_gpu():
    import torch

    from ram_experiments.hardware import hardware_report

    if torch.cuda.is_available():  # pragma: no cover - on a machine with a GPU
        pytest.skip("GPU present: the no-CUDA case does not apply")
    report = hardware_report(device="auto", run_smoke=False, require_cuda=True)
    assert report["status"] == "fail"
    assert any(item["check"] == "cuda" and item["status"] == "fail" for item in report["checks"])


def test_pid_alive_probe_has_no_side_effects():
    from ram_experiments.runner import _pid_alive

    assert _pid_alive(os.getpid())
    assert not _pid_alive(2**22 + 54321)
    assert not _pid_alive(None)


# --- NUC SVD per backend and mixed order --------------------------------------------


@pytest.mark.parametrize("backend", ["train", "cpu", "cuda-gesvd", "cuda-gesvdj"])
def test_nuclear_norm_backends_agree_in_value_and_gradient(backend):
    from ram_experiments.projection import nuclear_norm_torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator().manual_seed(7)
    base = torch.randn(40, 12, generator=generator, dtype=torch.float32)
    reference = base.clone().double().requires_grad_(True)
    nuclear_norm_torch(reference).backward()
    q, _, vh = torch.linalg.svd(reference.detach(), full_matrices=False)
    assert torch.allclose(reference.grad, q @ vh, atol=1e-10)  # analytical gradient U V^T
    matrix = base.clone().to(device).requires_grad_(True)
    value = nuclear_norm_torch(matrix, backend)
    value.backward()
    assert value.device == matrix.device
    assert matrix.grad is not None and matrix.grad.device == matrix.device
    expected = float(torch.linalg.svdvals(reference.detach()).sum())
    assert float(value.detach()) == pytest.approx(expected, rel=1e-5)
    assert torch.allclose(matrix.grad.double().cpu(), reference.grad, atol=1e-4)


def test_unknown_nuc_backend_and_profile_label():
    from ram_experiments.projection import nuclear_norm_torch

    with pytest.raises(ValueError):
        nuclear_norm_torch(torch.eye(3), "gpu-magic")
    config = _config("NUC", epochs=1, nuc_svd="cpu")
    assert config.numerical_profile.endswith("-nuc_svd_cpu")
    assert _config("NUC", epochs=1).numerical_profile == "float32-train_float32-cpu-projection"
    with pytest.raises(ValueError, match="nuc_svd"):
        _config("NUC", epochs=1, nuc_svd="tpu")


def test_nuc_training_with_cpu_svd_backend(tmp_path: Path):
    bundle = synthetic_bundle(n_train=32, n_val=16, n_test=16, seed=11)
    config = RunConfig(
        protocol="RAM-2026-10-13-v1",
        stage="test",
        dataset="mnist",
        architecture="3L",
        seed=42,
        method="NUC",
        reg_lambda=1e-3,
        train=TrainConfig(epochs=2, batch_size=8, nuc_svd="cpu"),
        code_fingerprint="test",
    )
    result = train_run(bundle, config, tmp_path / "nuc", device="auto")
    assert result.status == "completed"
    assert all(record["train_reg_term"] > 0 for record in result.metrics)


def test_mixed_order_alternates_cpu_and_gpu_heavy_methods(tmp_path: Path):
    from ram_experiments.manifest import generate_main_manifest

    manifest = write_manifest(generate_main_manifest(fingerprint="t"), tmp_path / "main.jsonl")
    cost = execute_manifest(manifest, dry_run=True, order="cost")["planned"]
    mixed = execute_manifest(manifest, dry_run=True, order="mixed")["planned"]
    assert sorted(cost) == sorted(mixed) and len(mixed) == 610
    first = mixed[:6]
    assert any("PSGD-M" in run for run in first) and any("-NUC-" in run for run in first)
    assert all("PSGD-M" in run for run in cost[:6])  # the cost order groups them together
