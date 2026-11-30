"""Chained training sessions: dependencies, state packing and resumption."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ram_experiments.config import code_fingerprint
from ram_experiments.data import synthetic_bundle
from ram_experiments.manifest import generate_main_manifest, write_manifest
from ram_experiments.runner import execute_manifest
from ram_experiments.sessions import pack_state, progress_report, restore_state, run_status


def _write_data(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(("mnist", "fashion_mnist")):
        bundle = synthetic_bundle(n_train=32, n_val=16, n_test=16, seed=20 + index)
        np.savez_compressed(
            folder / f"{name}_main.npz",
            train_x=bundle.train_x.numpy(),
            train_y=bundle.train_y.numpy(),
            val_x=bundle.val_x.numpy(),
            val_y=bundle.val_y.numpy(),
            test_x=bundle.test_x.numpy(),
            test_y=bundle.test_y.numpy(),
            mean=np.asarray(0.0),
            std=np.asarray(1.0),
            indices_train=np.arange(32),
            indices_val=np.arange(16),
            hashes=json.dumps({}),
            name=name,
            split="main",
        )


def _chain_manifest(tmp_path: Path) -> Path:
    """STD, ADMM (parent) and its 25 -> 100 continuation on 3L (faster than the real 9L)."""
    from ram_experiments.manifest import _base_config

    common = {"dataset": "mnist", "architecture": "3L", "seed": 42}
    fingerprint = code_fingerprint()
    std = _base_config(stage="E2", method="STD", fingerprint=fingerprint, **common)
    parent = _base_config(
        stage="E2",
        method="ADMM",
        alpha=0.8,
        tau_source="std_ref",
        fingerprint=fingerprint,
        **common,
    )
    continuation = _base_config(
        stage="E4",
        method="ADMM",
        alpha=0.8,
        tau_source="parent",
        parent_run_id=parent.run_id(),
        epochs=100,
        fingerprint=fingerprint,
        **common,
    )
    return write_manifest([std, parent, continuation], tmp_path / "chain.jsonl")


def test_continuation_trains_parent_first_and_starts_at_epoch_25(tmp_path: Path):
    manifest = _chain_manifest(tmp_path)
    _write_data(tmp_path / "data")
    summary = execute_manifest(
        manifest,
        run_root=tmp_path / "runs",
        data_dir=tmp_path / "data",
        device="cpu",
        order="cost",  # the continuation (most expensive) goes first and pulls in its dependencies
    )
    assert summary["runs"][0]["run_id"].startswith("E4-")
    report = progress_report(manifest, tmp_path / "runs")
    assert report["by_status"] == {"completed": 3}
    continuation = next((tmp_path / "runs" / "E4").iterdir())
    config = json.loads((continuation / "config.json").read_text())
    epochs = [json.loads(line)["epoch"] for line in (continuation / "epochs.jsonl").open()]
    assert config["started_epoch"] == 25
    assert epochs == list(range(26, 101))


def test_continuation_waits_while_another_worker_owns_the_parent(tmp_path: Path):
    from ram_experiments.manifest import read_manifest
    from ram_experiments.runner import _try_claim

    manifest = _chain_manifest(tmp_path)
    _write_data(tmp_path / "data")
    parent = next(
        run for run in read_manifest(manifest) if run.method == "ADMM" and run.stage == "E2"
    )
    claims = tmp_path / "claims"
    claims.mkdir()
    # Live claim by "another worker" (this very process, so its PID exists).
    held = _try_claim(claims, parent.run_id())
    assert held is not None
    continuation = next(run for run in read_manifest(manifest) if run.parent_run_id)
    summary = execute_manifest(
        manifest,
        stages={"E4"},  # only the continuation; the parent stays in the full manifest
        run_root=tmp_path / "runs",
        data_dir=tmp_path / "data",
        device="cpu",
        claim_dir=claims,
        max_seconds=3,
        reference_wait_seconds=0.5,
    )
    assert summary["deferred_rounds"] >= 1
    assert summary["counts"] == {"not_started_time_budget": 1}
    assert not (tmp_path / "runs" / "E4" / continuation.run_id() / "checkpoint.pt").exists()


def test_previous_numerical_failure_is_not_retried(tmp_path: Path):
    manifest = _chain_manifest(tmp_path)
    _write_data(tmp_path / "data")
    from ram_experiments.manifest import read_manifest

    std = next(run for run in read_manifest(manifest) if run.method == "STD")
    run_dir = tmp_path / "runs" / std.stage / std.run_id()
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps({"status": "numerical_failure"}))
    summary = execute_manifest(
        manifest,
        methods={"STD"},
        run_root=tmp_path / "runs",
        data_dir=tmp_path / "data",
        device="cpu",
    )
    assert summary["counts"] == {"skipped_previous_failure": 1}
    assert run_status(run_dir) == "numerical_failure"


def test_cost_order_puts_longest_runs_first(tmp_path: Path):
    manifest = write_manifest(generate_main_manifest(), tmp_path / "main.jsonl")
    planned = execute_manifest(manifest, dry_run=True, order="cost")["planned"]
    assert "PSGD-M" in planned[0] and "9L" in planned[0]
    assert "STD" in planned[-1] and "3L" in planned[-1]
    assert len(planned) == 610


def test_pack_restore_roundtrip_preserves_hardlinks_and_checks_code(tmp_path: Path):
    runs = tmp_path / "runs" / "E2" / "run-a"
    (runs / "checkpoints").mkdir(parents=True)
    (runs / "checkpoint.pt").write_bytes(os.urandom(4096))
    os.link(runs / "checkpoint.pt", runs / "checkpoints" / "epoch_025.pt")
    (runs / "status.json").write_text(json.dumps({"status": "completed"}))
    (runs / "final.pt").write_bytes(b"final")
    (tmp_path / "runs" / ".claims").mkdir()
    (tmp_path / "runs" / ".claims" / "x.claim").write_text("{}")
    meta = pack_state(tmp_path / "runs", tmp_path / "out", session=3)
    assert meta["session"] == 3 and meta["code_fingerprint"] == code_fingerprint()
    # The tar does not duplicate the hard link (≈ 1 copy of 4 KiB, not 2).
    assert meta["state_bytes"] < 4096 * 2 + 10 * 1024
    restored = restore_state([tmp_path / "out"], tmp_path / "restored")
    assert restored["restored"] and restored["session"] == 3
    target = tmp_path / "restored" / "E2" / "run-a"
    assert (
        os.stat(target / "checkpoint.pt").st_ino
        == os.stat(target / "checkpoints" / "epoch_025.pt").st_ino
    )
    assert not (tmp_path / "restored" / ".claims").exists()
    # Different code: the restore refuses (the run_ids would not match).
    meta_path = tmp_path / "out" / "ram_state_meta.json"
    payload = json.loads(meta_path.read_text())
    payload["code_fingerprint"] = "other"
    meta_path.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="different code"):
        restore_state([tmp_path / "out"], tmp_path / "again")
    assert restore_state([tmp_path / "nothing"], tmp_path / "x")["session"] == 0


def test_restore_picks_the_latest_session(tmp_path: Path):
    for session in (1, 2):
        run_dir = tmp_path / f"runs{session}" / "E2" / f"run-{session}"
        run_dir.mkdir(parents=True)
        (run_dir / "status.json").write_text("{}")
        pack_state(
            tmp_path / f"runs{session}", tmp_path / "inputs" / f"s{session}", session=session
        )
    restored = restore_state([tmp_path / "inputs"], tmp_path / "restored")
    assert restored["session"] == 2
    assert (tmp_path / "restored" / "E2" / "run-2").exists()


def test_budget_counts_sessions(tmp_path: Path):
    from ram_experiments.budget import estimate_budget
    from ram_experiments.manifest import generate_pilot_manifest

    pilot = generate_pilot_manifest()
    for run in pilot:
        run_dir = tmp_path / "runs" / run.stage / run.run_id()
        run_dir.mkdir(parents=True)
        lines = [
            json.dumps({"epoch": epoch, "elapsed_seconds": 10.0 * epoch, "tau": None})
            for epoch in range(1, 6)
        ]
        (run_dir / "epochs.jsonl").write_text("\n".join(lines))
    report = estimate_budget(
        write_manifest(pilot, tmp_path / "pilot.jsonl"),
        write_manifest(generate_main_manifest(), tmp_path / "main.jsonl"),
        run_root=tmp_path / "runs",
        session_hours=8.0,
    )
    hours = report["wall_hours_with_margin_and_reserve"]["mean"]
    assert report["sessions_needed"]["mean"] == max(1, -(-hours // 8.0))
