"""Checkpoint evaluation, spectra and feasibility certificates."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ram_experiments.config import feasibility_tolerance
from ram_experiments.energy import (
    graph_energy,
    omega,
    perturbation_bound,
    spectral_dimension,
    spectral_summary,
    violation,
    weights_sha256,
)
from ram_experiments.models import MLP, effective_weights


@torch.no_grad()
def evaluate_model(
    model: MLP,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    batch_size: int = 1024,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Mean cross-entropy and accuracy for a model on a fixed tensor split."""
    model = model.to(device)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = int(targets.numel())
    for start in range(0, total, batch_size):
        batch_x = inputs[start : start + batch_size].to(device)
        batch_y = targets[start : start + batch_size].to(device)
        logits = model(batch_x)
        loss = torch.nn.functional.cross_entropy(logits, batch_y, reduction="sum")
        total_loss += float(loss.detach().cpu())
        total_correct += int((logits.argmax(dim=1) == batch_y).sum().cpu())
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": total_correct / max(total, 1),
        "n_examples": total,
    }


def spectral_report(weights: list[torch.Tensor] | list[np.ndarray]) -> dict[str, Any]:
    """Per-layer spectra and global Omega / graph energy."""
    matrices = [
        weight.detach().cpu().numpy() if isinstance(weight, torch.Tensor) else np.asarray(weight)
        for weight in weights
    ]
    layers = [spectral_summary(matrix) for matrix in matrices]
    return {
        "omega": omega(matrices),
        "graph_energy": graph_energy(matrices),
        "energy_ratio": (
            None if omega(matrices) == 0.0 else graph_energy(matrices) / omega(matrices)
        ),
        "D": spectral_dimension(matrices),
        "weights_sha256": weights_sha256(matrices),
        "layers": layers,
    }


def feasibility_report(
    weights: list[torch.Tensor] | list[np.ndarray],
    tau: float,
    z: list[torch.Tensor] | list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Direct violation and the two dimension-based certificates."""
    # Spectral audit in float64 (also for the bound with nuclear residuals).
    matrices = [
        weight.detach().cpu().double().numpy()
        if isinstance(weight, torch.Tensor)
        else np.asarray(weight, dtype=np.float64)
        for weight in weights
    ]
    direct = violation(matrices, tau)
    report: dict[str, Any] = {
        "tau": float(tau),
        "omega": omega(matrices),
        "violation": float(direct),
        "feasible": bool(direct <= feasibility_tolerance(tau)),
    }
    if z is not None:
        z_matrices = [
            layer.detach().cpu().double().numpy()
            if isinstance(layer, torch.Tensor)
            else np.asarray(layer, dtype=np.float64)
            for layer in z
        ]
        z_violation = violation(z_matrices, tau)
        nuclear_bound = z_violation + 2.0 * sum(
            np.linalg.svd(a - b, compute_uv=False).sum()
            for a, b in zip(matrices, z_matrices, strict=True)
        )
        dimension_bound = z_violation + perturbation_bound(
            matrices, z_matrices, dimension=spectral_dimension(matrices)
        )
        report.update(
            {
                "z_violation": float(z_violation),
                "nuclear_bound": float(nuclear_bound),
                "dimension_bound": float(dimension_bound),
                "nuclear_bound_minus_direct": float(nuclear_bound - direct),
                "dimension_bound_minus_direct": float(dimension_bound - direct),
            }
        )
    return report


def evaluation_record(
    *,
    variant: str,
    model: MLP,
    bundle: Any,
    tau_final: float | None,
    device: torch.device | str,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Metrics for one model variant (W, Z or projected W)."""
    weights = effective_weights(model)
    record: dict[str, Any] = {
        "variant": variant,
        "train": evaluate_model(model, bundle.train_x, bundle.train_y, device=device),
        "validation": evaluate_model(model, bundle.val_x, bundle.val_y, device=device),
        "spectral": spectral_report(weights),
        "feasibility": (
            feasibility_report(weights, tau_final)
            if tau_final is not None
            else {"tau": None, "applicable": False, "reason": "unconstrained method"}
        ),
    }
    if allow_test:
        record["test"] = evaluate_model(model, bundle.test_x, bundle.test_y, device=device)
    return record


def admm_epoch_certificates(
    weights: list[torch.Tensor],
    z: list[torch.Tensor],
    tau_current: float,
    tau_final: float,
) -> dict[str, Any]:
    """E3 feasibility certificates in an active epoch, with both ``tau``.

    Uses the same ``W`` and ``Z`` tensors for the two bounds (nuclear and
    dimensional residual) and keeps the ``bound - direct violation`` difference.
    """
    current = feasibility_report(weights, tau_current, z=z)
    final = feasibility_report(weights, tau_final, z=z)
    w_matrices = [weight.detach().cpu().double().numpy() for weight in weights]
    z_matrices = [layer.detach().cpu().double().numpy() for layer in z]
    residual_nuclear = float(
        sum(
            np.linalg.svd(a - b, compute_uv=False).sum()
            for a, b in zip(w_matrices, z_matrices, strict=True)
        )
    )
    return {
        "r_frobenius": float(
            np.sqrt(sum(np.sum((a - b) ** 2) for a, b in zip(w_matrices, z_matrices, strict=True)))
        ),
        "r_nuclear_sum": residual_nuclear,
        "certificate_current_tau": current,
        "certificate_final_tau": final,
    }


def full_gradient_diagnostics(
    model: MLP,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    device: torch.device | str,
    batch_size: int = 1024,
    z_old: list[torch.Tensor] | None = None,
    u_old: list[torch.Tensor] | None = None,
    rho_used: float | None = None,
    z_new: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Full gradient of ``f_data`` (not minibatch) and residuals from Prop. 10.

    The gradient is obtained by summing gradients of the per-batch loss sum and
    dividing by ``N`` (equivalent to the gradient of the mean over all examples);
    the norm is computed at the end, norms are not summed. For a ReLU MLP there is
    no justified ``L``: diagnostics are reported with
    ``stationarity_certificate_applicable=False`` and ``bound=None``.
    """
    # The parametrization is checked WITHOUT reading ``layer.weight``: in train mode
    # that read would run an SN power iteration.
    if any(torch.nn.utils.parametrize.is_parametrized(layer) for layer in model.layers):
        return {
            "applicable": False,
            "reason": "parametrized weights (SN): gradient w.r.t. effective weights undefined",
        }
    parameters = [layer.weight for layer in model.layers] + [
        layer.bias for layer in model.layers if layer.bias is not None
    ]
    was_training = model.training
    model.eval()
    accumulated = [torch.zeros_like(p, dtype=torch.float64) for p in parameters]
    total = int(targets.numel())
    try:
        for start in range(0, total, batch_size):
            batch_x = inputs[start : start + batch_size].to(device)
            batch_y = targets[start : start + batch_size].to(device)
            loss = torch.nn.functional.cross_entropy(model(batch_x), batch_y, reduction="sum")
            grads = torch.autograd.grad(loss, parameters)
            for slot, grad in zip(accumulated, grads, strict=True):
                slot.add_(grad.to(torch.float64))
    finally:
        model.train(was_training)
    n_layers = len(model.layers)
    grad_w = [slot / max(total, 1) for slot in accumulated[:n_layers]]
    grad_b = [slot / max(total, 1) for slot in accumulated[n_layers:]]

    def norm(tensors: list[torch.Tensor]) -> float:
        return float(torch.sqrt(sum(torch.sum(t**2) for t in tensors)).cpu()) if tensors else 0.0

    record: dict[str, Any] = {
        "applicable": True,
        "n_examples": total,
        "grad_W_norm": norm(grad_w),
        "grad_b_norm": norm(grad_b),
        "stationarity_certificate_applicable": False,
        "bound": None,
        "note": "diagnostic only: no justified Lipschitz constant L for a ReLU MLP",
    }
    if z_old is not None and u_old is not None and rho_used is not None:
        e_w = [
            g + float(rho_used) * (layer.weight.detach().double() - zo.double() + uo.double())
            for g, layer, zo, uo in zip(grad_w, model.layers, z_old, u_old, strict=True)
        ]
        record["e_norm"] = float(np.sqrt(norm(e_w) ** 2 + record["grad_b_norm"] ** 2))
        record["rho_used"] = float(rho_used)
        if z_new is not None:
            record["s_norm"] = float(rho_used) * norm(
                [zn.double() - zo.double() for zn, zo in zip(z_new, z_old, strict=True)]
            )
            record["r_norm"] = norm(
                [
                    layer.weight.detach().double() - zn.double()
                    for layer, zn in zip(model.layers, z_new, strict=True)
                ]
            )
            record["e_plus_s_norm"] = record["e_norm"] + record["s_norm"]
    return record
