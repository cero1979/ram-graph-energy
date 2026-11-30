"""Optional bridge to NVIDIA PhysicsNeMo (v2.x, ``pip install nvidia-physicsnemo``).

What PhysicsNeMo brings to this protocol and what it does not
-------------------------------------------------------------
* **Yes**: the ``nvcr.io/nvidia/physicsnemo/physicsnemo`` container as a pinned
  CUDA/PyTorch environment compatible with Blackwell (RTX 50xx, ``sm_120``); its
  ``PythonLogger`` to follow the runs via console/file; and packaging the final
  models as ``physicsnemo.core.Module`` (``.mdlus``) to reuse them in other
  PhysicsNeMo tools.
* **No**: ``StaticCaptureTraining``/AMP (the protocol forbids AMP and TF32), the
  ``FullyConnected`` models (they change the paired initialization and
  architecture), and ``DistributedManager``/DDP (they would change the effective
  batch of 64). The training loop remains pure PyTorch: the integration never
  touches the algorithm.

The module only imports PhysicsNeMo when used; the rest of the package does not
depend on it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ram_experiments.config import RunConfig

MIN_PHYSICSNEMO = (2, 0)


def physicsnemo_version() -> str | None:
    """Installed version of ``nvidia-physicsnemo`` or ``None``."""
    try:
        return importlib.metadata.version("nvidia-physicsnemo")
    except importlib.metadata.PackageNotFoundError:
        return None


def require_physicsnemo() -> str:
    """Check that PhysicsNeMo >= 2.0 is available (``physicsnemo.core`` API)."""
    version = physicsnemo_version()
    if version is None:
        raise RuntimeError(
            "PhysicsNeMo is not installed. Use the container "
            "nvcr.io/nvidia/physicsnemo/physicsnemo (see docs/legion.md) or "
            "`pip install nvidia-physicsnemo` in an environment with its own CUDA torch."
        )
    parts = tuple(int(piece) for piece in version.split(".")[:2] if piece.isdigit())
    if parts < MIN_PHYSICSNEMO:
        raise RuntimeError(
            f"PhysicsNeMo {version} uses the pre-v2.0 API (physicsnemo.launch); "
            ">= 2.0 is required (physicsnemo.core, physicsnemo.utils.logging)."
        )
    return version


def _module_base() -> tuple[type, type]:
    require_physicsnemo()
    from physicsnemo.core import ModelMetaData, Module

    return Module, ModelMetaData


_RAM_MLP_CLASS: type | None = None


def ram_mlp_class() -> type:
    """``RamMLP`` class: same structure and keys as :class:`ram_experiments.models.MLP`.

    Created on first use so that importing the package does not import PhysicsNeMo
    (and Warp). It is published as a module attribute so that
    ``physicsnemo.Module.from_checkpoint`` can re-import it by name.
    """
    global _RAM_MLP_CLASS
    if _RAM_MLP_CLASS is not None:
        return _RAM_MLP_CLASS
    module_base, metadata = _module_base()

    class RamMLP(module_base):  # type: ignore[misc, valid-type]
        """Protocol ReLU MLP packaged as a ``physicsnemo.core.Module``."""

        def __init__(self, dims: Sequence[int]) -> None:
            super().__init__(meta=metadata())
            self.dims = [int(value) for value in dims]
            self.layers = nn.ModuleList(
                nn.Linear(self.dims[index], self.dims[index + 1])
                for index in range(len(self.dims) - 1)
            )

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            activations = inputs
            for index, layer in enumerate(self.layers):
                activations = layer(activations)
                if index < len(self.layers) - 1:
                    activations = torch.relu(activations)
            return activations

    RamMLP.__module__ = __name__
    RamMLP.__qualname__ = "RamMLP"
    globals()["RamMLP"] = RamMLP
    _RAM_MLP_CLASS = RamMLP
    return RamMLP


def __getattr__(name: str) -> Any:  # PEP 562: lazy resolution for from_checkpoint
    if name == "RamMLP":
        return ram_mlp_class()
    raise AttributeError(name)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_final_artifact(
    final_pt: str | Path,
    out_dir: str | Path,
    variants: Sequence[str] = ("W", "Z", "PW"),
) -> list[dict[str, Any]]:
    """Convert the variants of ``final.pt`` into verified ``.mdlus`` checkpoints.

    Each export is reloaded with ``Module.from_checkpoint`` and compared bitwise
    with the original state; the record stores that result and the file's SHA-256.
    It does not replace ``final.pt`` (which remains the protocol's source of truth).
    """
    module_base, _ = _module_base()
    final_pt = Path(final_pt)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(final_pt, map_location="cpu", weights_only=False)
    config = RunConfig.from_dict(payload["config"])
    ram_mlp = ram_mlp_class()
    records = []
    for variant in variants:
        state = payload.get(variant)
        if not isinstance(state, dict):
            continue
        model = ram_mlp(list(config.dims))
        model.load_state_dict(state)
        target = out_dir / f"{config.run_id()}-{variant}.mdlus"
        model.save(str(target))
        reloaded = module_base.from_checkpoint(str(target))
        reloaded_state = reloaded.state_dict()
        identical = set(reloaded_state) == set(state) and all(
            torch.equal(reloaded_state[key].cpu(), state[key].cpu()) for key in state
        )
        records.append(
            {
                "run_id": config.run_id(),
                "variant": variant,
                "path": str(target),
                "sha256": _sha256(target),
                "roundtrip_bitwise_identical": bool(identical),
                "physicsnemo": physicsnemo_version(),
            }
        )
    return records


def export_run_root(
    run_root: str | Path,
    out_dir: str | Path,
    stages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export every complete ``final.pt`` under ``run_root``."""
    run_root = Path(run_root)
    records: list[dict[str, Any]] = []
    for final_pt in sorted(run_root.glob("*/*/final.pt")):
        stage = final_pt.parent.parent.name
        if stages and stage not in stages:
            continue
        records.extend(export_final_artifact(final_pt, Path(out_dir) / stage))
    manifest = {
        "physicsnemo": physicsnemo_version(),
        "n_exported": len(records),
        "all_roundtrips_identical": all(r["roundtrip_bitwise_identical"] for r in records),
        "records": records,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


class PhysicsNeMoEpochLogger:
    """Epoch observer using PhysicsNeMo's ``PythonLogger``.

    Receives a copy of each epoch record (``epoch_callback``) and writes a
    human-readable line to the console and, optionally, to a file (useful for
    following the workers over SSH with ``tail -f``). It does not alter artifacts
    or metrics.
    """

    FIELDS = (
        ("phase", "{}"),
        ("train_data_loss", "{:.4f}"),
        ("val_loss", "{:.4f}"),
        ("val_accuracy", "{:.4f}"),
        ("omega_W", "{:.4f}"),
        ("tau", "{:.4f}"),
        ("violation_W", "{:.3e}"),
        ("omega_Z", "{:.4f}"),
        ("primal_residual", "{:.3e}"),
        ("rho_next", "{:g}"),
        ("projection_count", "{}"),
        ("elapsed_seconds", "{:.1f}s"),
    )

    def __init__(self, name: str = "ram", log_file: str | Path | None = None) -> None:
        require_physicsnemo()
        from physicsnemo.utils.logging import PythonLogger

        self.logger = PythonLogger(name)
        base = logging.getLogger(name)
        base.setLevel(logging.INFO)
        if not any(isinstance(handler, logging.StreamHandler) for handler in base.handlers):
            stream = logging.StreamHandler()
            stream.setFormatter(logging.Formatter("[%(asctime)s %(name)s] %(message)s", "%H:%M:%S"))
            base.addHandler(stream)
        if log_file is not None:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            self.logger.file_logging(str(log_file))

    def format(self, record: dict[str, Any]) -> str:
        parts = [f"{record.get('run_id', '?')} ep {int(record.get('epoch', 0)):3d}"]
        for key, pattern in self.FIELDS:
            value = record.get(key)
            if value is None:
                continue
            try:
                parts.append(f"{key}={pattern.format(value)}")
            except (TypeError, ValueError):
                parts.append(f"{key}={value}")
        return " ".join(parts)

    def __call__(self, record: dict[str, Any]) -> None:
        self.logger.log(self.format(record))
