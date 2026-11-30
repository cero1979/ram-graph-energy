"""Exact joint nuclear-norm projection and related spectral operations.

Two declared numerical profiles (they are part of the ``config_hash``):

* ``float64`` (specification §2 reference): SVD and reconstruction in float64 with
  NumPy/LAPACK; every returned copy is remeasured in float64.
* ``float32`` (amendment 2026-10-30, default profile): SVD and reconstruction in
  float32 with PyTorch/LAPACK on CPU; the threshold is accumulated in float64.
  After each minibatch a **certified float64 upper bound** of Omega of the returned
  copy is recorded (without a second SVD); if the bound is not enough, it is
  measured exactly in float64. At the entry of each active epoch, in the ADMM Z
  step and in the final projection it is always measured exactly in float64.

In both cases it is a floating-point approximation of the exact projection, not a
proof with rigorous rounding bounds. Every call returns a traceable record.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ram_experiments.config import feasibility_tolerance


class ProjectionError(RuntimeError):
    """Non-convergent SVD or non-finite input.

    Never replaced by zeros, noise or the unprojected input: the training loop
    records it as a ``numerical_failure`` (protocol, failure table).
    """


@dataclass(frozen=True)
class ProjectionPolicy:
    """Numerical policy for the projection step.

    Only the CPU projection is implemented (``device="cpu"``); ``dtype`` is
    ``"float64"`` (reference) or ``"float32"``. Another device would be a different
    numerical profile that this code does not execute, so it is rejected instead of
    being recorded under a false label.
    """

    device: str = "cpu"
    dtype: str = "float64"
    retry_on_violation: bool = True
    tolerance_mode: str = "primary"


def _checked_svd(matrix: np.ndarray, *, compute_uv: bool = True, dtype: Any = np.float64) -> Any:
    """Economy SVD with all singular values and traceable errors."""
    array = np.asarray(matrix, dtype=dtype)
    if not np.all(np.isfinite(array)):
        raise ProjectionError(f"non-finite entries in a matrix of shape {array.shape}")
    try:
        return np.linalg.svd(array, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError as error:  # pragma: no cover - depends on LAPACK
        raise ProjectionError(f"SVD did not converge for shape {array.shape}: {error}") from error


def _omega_checked(matrices: Sequence[np.ndarray]) -> float:
    """``Omega`` in float64 with the same error policy as the projection."""
    return float(2.0 * sum(float(_checked_svd(m, compute_uv=False).sum()) for m in matrices))


def _frobenius_distance(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> float:
    return float(
        np.sqrt(
            sum(
                np.sum((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
                for a, b in zip(left, right, strict=True)
            )
        )
    )


def _project_singular_values(values: np.ndarray, radius: float) -> tuple[np.ndarray, float, str]:
    """Project non-negative singular values onto ``{z >= 0, sum(z) <= radius}``."""
    values = np.asarray(values, dtype=np.float64)
    if radius < 0.0:
        raise ValueError("tau must be non-negative")
    total = float(values.sum())
    if total <= radius:
        return values.copy(), 0.0, "interior"
    if radius == 0.0:
        threshold = float(values.max()) if values.size else 0.0
        return np.zeros_like(values), threshold, "zero_radius"

    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered)
    indices = np.arange(1, ordered.size + 1, dtype=np.float64)
    candidates = (cumulative - radius) / indices
    active = ordered > candidates
    j_star = 1 if not np.any(active) else int(np.nonzero(active)[0].max() + 1)
    threshold = float((cumulative[j_star - 1] - radius) / j_star)
    threshold = max(threshold, 0.0)
    projected = np.maximum(values - threshold, 0.0)
    return projected, threshold, "boundary"


PROJECTION_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _validate_policy(
    policy: ProjectionPolicy, allowed: tuple[str, ...] = ("float32", "float64")
) -> None:
    if policy.device != "cpu":
        raise ValueError(
            "only CPU/LAPACK projection is implemented; "
            f"projection_device={policy.device!r} would be an undeclared numerical profile"
        )
    if policy.dtype not in allowed:
        raise ValueError(f"projection dtype must be one of {allowed}, got {policy.dtype!r}")


def _project_joint_float64(
    matrices: Sequence[np.ndarray], tau: float
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Core float64 step: full SVD, common threshold, reconstruction.

    Does not measure the output; the caller decides in which dtype the returned
    value is measured.
    """
    singular_values = []
    decompositions = []
    for matrix in matrices:
        q, sigma, vt = _checked_svd(matrix)
        decompositions.append((q, vt))
        singular_values.append(sigma)
    concatenated = np.concatenate(singular_values) if singular_values else np.zeros(0)
    radius = tau / 2.0
    projected_values, threshold, mode = _project_singular_values(concatenated, radius)

    if mode == "interior":
        projected = [matrix.copy() for matrix in matrices]
    else:
        projected = []
        offset = 0
        for (q, vt), sigma in zip(decompositions, singular_values, strict=True):
            size = sigma.size
            clipped = projected_values[offset : offset + size]
            offset += size
            projected.append((q * clipped) @ vt)
    core = {
        "tau": float(tau),
        "radius_tau_over_2": float(radius),
        "threshold_t": float(threshold),
        "threshold_convention": "t = 2*nu/rho for objective (1/2)||Z-Y||^2",
        "mode": mode,
        # Same singular values used for the threshold: no second SVD is needed.
        "omega_before": float(2.0 * concatenated.sum()),
        "n_singular_values": int(concatenated.size),
    }
    return projected, core


def _feasibility_fields(omega_after: float, tau: float) -> dict[str, Any]:
    raw_violation = max(omega_after - tau, 0.0)
    tolerance = feasibility_tolerance(tau)
    return {
        "omega_after": float(omega_after),
        "raw_violation": float(raw_violation),
        "signed_slack": float(omega_after - tau),
        "relative_violation": float(raw_violation / max(1.0, abs(tau))),
        "feasible": bool(raw_violation <= tolerance),
        "tolerance": float(tolerance),
    }


def project_joint(
    weights: Sequence[np.ndarray],
    tau: float,
    *,
    policy: ProjectionPolicy | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Project ``W`` onto ``C_tau = {W : 2 sum_l ||W_l||_* <= tau}`` (float64 reference).

    The singular vectors are retained; only the concatenated singular values are
    projected. The output is a new list of float64 arrays and never mutates the
    input. The returned float64 matrices are remeasured in float64. This is the
    E0 reference implementation; the float32 profile uses
    :func:`project_joint_torch`.
    """
    policy = policy or ProjectionPolicy()
    _validate_policy(policy, allowed=("float64",))
    if tau < 0:
        raise ValueError("tau must be non-negative")
    matrices = [np.asarray(weight, dtype=np.float64) for weight in weights]
    if not matrices:
        raise ValueError("at least one weight matrix is required")

    projected, core = _project_joint_float64(matrices, tau)
    omega_after = core["omega_before"] if core["mode"] == "interior" else _omega_checked(projected)
    record = {
        **core,
        **_feasibility_fields(omega_after, tau),
        "distance_frobenius": _frobenius_distance(matrices, projected),
        "projection_device": policy.device,
        "projection_dtype": policy.dtype,
        "measured_dtype": "float64",
        "measurement": "exact_float64",
        "retry": None,
    }
    return projected, record


# --- float32 profile -------------------------------------------------------------


def _torch_svd(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not bool(torch.isfinite(matrix).all()):
        raise ProjectionError(f"non-finite entries in a matrix of shape {tuple(matrix.shape)}")
    try:
        return torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError as error:  # pragma: no cover - torch._C._LinAlgError
        raise ProjectionError(
            f"SVD did not converge for shape {tuple(matrix.shape)}: {error}"
        ) from error


def _project_joint_torch_core(
    inputs: Sequence[torch.Tensor], tau: float
) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict]:
    """SVD and reconstruction in the dtype of ``inputs``; threshold accumulated in float64.

    Returns the outputs, the ``(Q, c, Vh)`` factors actually used (``c`` are the
    clipped singular values in the working dtype; in the interior case, the
    originals) and the base record.
    """
    factors = [_torch_svd(matrix) for matrix in inputs]
    sigma64 = np.concatenate([s.detach().double().numpy() for _, s, _ in factors])
    radius = tau / 2.0
    projected_values, threshold, mode = _project_singular_values(sigma64, radius)
    outputs: list[torch.Tensor] = []
    used: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    offset = 0
    for matrix, (q, s, vh) in zip(inputs, factors, strict=True):
        size = int(s.numel())
        if mode == "interior":
            outputs.append(matrix.clone())
            used.append((q, s, vh))
        else:
            clipped = torch.from_numpy(projected_values[offset : offset + size].copy()).to(s.dtype)
            outputs.append((q * clipped) @ vh)
            used.append((q, clipped, vh))
        offset += size
    core = {
        "tau": float(tau),
        "radius_tau_over_2": float(radius),
        "threshold_t": float(threshold),
        "threshold_convention": "t = 2*nu/rho for objective (1/2)||Z-Y||^2",
        "mode": mode,
        "omega_before": float(2.0 * sigma64.sum()),
        "omega_before_kind": "float64 sum of working-dtype singular values",
        "n_singular_values": int(sigma64.size),
    }
    return outputs, used, core


#: Slack for float64 rounding when evaluating the bound (relative and absolute).
BOUND_SLACK = 1e-12


def omega_upper_bound(
    returned: Sequence[torch.Tensor],
    factors: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> float:
    """Upper bound of ``Omega`` of the returned matrices, evaluated in float64.

    For each layer, with ``Zhat = Q diag(c) Vh`` reconstructed in float64 from the
    factors actually used and ``d = min(m, n)``:

    ``||Z||_* <= ||Zhat||_* + ||Z - Zhat||_* <= sum_i c_i ||q_i|| ||v_i||
    + sqrt(d) ||Z - Zhat||_F``

    (triangle inequality over the rank-one terms and
    ``||M||_* <= sqrt(rank M) ||M||_F``). It does not assume exact orthogonality of
    the float32 factors nor needs another SVD. A ``BOUND_SLACK`` slack is added for
    the rounding of the float64 evaluation itself.
    """
    total = 0.0
    for matrix, (q, c, vh) in zip(returned, factors, strict=True):
        q64, c64, vh64 = q.double(), c.double(), vh.double()
        reconstruction = (q64 * c64) @ vh64
        rank_one = float(
            (
                c64 * torch.linalg.vector_norm(q64, dim=0) * torch.linalg.vector_norm(vh64, dim=1)
            ).sum()
        )
        residual = float(torch.linalg.vector_norm(matrix.double() - reconstruction))
        total += rank_one + math.sqrt(min(matrix.shape)) * residual
    bound = 2.0 * total
    return float(bound * (1.0 + BOUND_SLACK) + BOUND_SLACK)


def _omega_exact64(tensors: Sequence[torch.Tensor]) -> float:
    return _omega_checked([tensor.detach().double().numpy() for tensor in tensors])


def project_joint_torch(
    weights: Sequence[torch.Tensor],
    tau: float,
    *,
    policy: ProjectionPolicy | None = None,
    measurement: str = "exact",
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Joint projection for training tensors (float32 or float64 profile).

    * ``float64``: specification §2 as is: computation in float64, conversion to
      the training dtype and **float64 remeasurement of the returned copy**.
    * ``float32``: SVD and reconstruction in float32 (threshold in float64). With
      ``measurement="exact"`` Omega of the returned copy is measured in float64;
      with ``measurement="bound"`` :func:`omega_upper_bound` is used and, only if
      the bound exceeds the tolerance, it is measured exactly.

    If the returned copy exceeds the feasibility tolerance, the computation is
    repeated once (without noise) with a more conservative radius and the
    correction and the distance to the first output are recorded. If the violation
    persists, ``feasible`` stays ``False`` and the caller declares the failure.
    """
    policy = policy or ProjectionPolicy()
    _validate_policy(policy)
    if measurement not in {"exact", "bound"}:
        raise ValueError("measurement must be 'exact' or 'bound'")
    if tau < 0:
        raise ValueError("tau must be non-negative")
    references = list(weights)
    if not references:
        raise ValueError("at least one weight matrix is required")
    if policy.dtype == "float64":
        return _project_joint_torch_float64(references, tau, policy)

    working = PROJECTION_DTYPES[policy.dtype]
    original_dtypes = [tensor.dtype for tensor in references]
    original_devices = [tensor.device for tensor in references]
    inputs = [tensor.detach().to(device="cpu", dtype=working) for tensor in references]

    def attempt(target_tau: float, mode: str) -> tuple[list[torch.Tensor], dict[str, Any]]:
        projected, factors, core = _project_joint_torch_core(inputs, target_tau)
        returned = [
            tensor.to(dtype=dtype) for tensor, dtype in zip(projected, original_dtypes, strict=True)
        ]
        info: dict[str, Any] = {}
        if mode == "bound" and all(dtype == working for dtype in original_dtypes):
            bound = omega_upper_bound(returned, factors)
            info["omega_upper_bound"] = bound
            if bound - tau <= feasibility_tolerance(tau):
                info["omega_after"] = bound
                info["measurement"] = "float64_upper_bound"
                return returned, {**core, **info}
        info["omega_after"] = _omega_exact64(returned)
        info["measurement"] = "exact_float64"
        return returned, {**core, **info}

    returned, core = attempt(tau, measurement)
    record = {
        **{key: value for key, value in core.items() if key != "omega_after"},
        "tau": float(tau),
        **_feasibility_fields(core["omega_after"], tau),
        "distance_frobenius": _frobenius_distance(
            [x.double() for x in inputs], [y.double() for y in returned]
        ),
        "projection_device": policy.device,
        "projection_dtype": policy.dtype,
        "measured_dtype": "float64",
        "retry": None,
    }
    if not record["feasible"] and policy.retry_on_violation and tau > 0.0:
        first_violation = record["raw_violation"]
        first_threshold = record["threshold_t"]
        retry_tau = max(tau - 2.0 * first_violation, 0.0)
        retry_returned, retry_core = attempt(retry_tau, "exact")
        retry_fields = _feasibility_fields(retry_core["omega_after"], tau)
        record.update(
            {
                "threshold_t": retry_core["threshold_t"],
                "mode": retry_core["mode"],
                "measurement": retry_core["measurement"],
                **retry_fields,
                "distance_frobenius": _frobenius_distance(
                    [x.double() for x in inputs], [y.double() for y in retry_returned]
                ),
                "retry": {
                    "reason": "returned-dtype copy exceeded the feasibility tolerance",
                    "first_raw_violation": float(first_violation),
                    "first_threshold_t": float(first_threshold),
                    "conservative_tau": float(retry_tau),
                    "correction": float(tau - retry_tau),
                    "distance_from_first_output": _frobenius_distance(
                        [x.double() for x in returned], [y.double() for y in retry_returned]
                    ),
                    "feasible_after_retry": bool(retry_fields["feasible"]),
                },
            }
        )
        returned = retry_returned
    outputs = [
        tensor.to(device=device) for tensor, device in zip(returned, original_devices, strict=True)
    ]
    return outputs, record


def _project_joint_torch_float64(
    references: list[torch.Tensor], tau: float, policy: ProjectionPolicy
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Reference float64 profile (specification §2), no algorithm changes."""
    original_dtypes = [tensor.dtype for tensor in references]
    original_devices = [tensor.device for tensor in references]
    inputs = [
        tensor.detach().to(device="cpu", dtype=torch.float64).numpy() for tensor in references
    ]

    def attempt(target_tau: float) -> tuple[list[torch.Tensor], list[np.ndarray], dict[str, Any]]:
        projected64, core = _project_joint_float64(inputs, target_tau)
        outputs = [
            torch.as_tensor(array, dtype=dtype, device=device)
            for array, dtype, device in zip(
                projected64, original_dtypes, original_devices, strict=True
            )
        ]
        returned = [tensor.detach().to("cpu", torch.float64).numpy() for tensor in outputs]
        if core["mode"] == "interior":
            # The input is returned without reconstruction; float32 -> float64 ->
            # float32 is exact, so its Omega is that of the same singular values.
            omega_returned = core["omega_before"]
        else:
            omega_returned = _omega_checked(returned)
        return outputs, returned, {**core, "omega_returned": omega_returned}

    outputs, returned, core = attempt(tau)
    record = {
        **{key: value for key, value in core.items() if key != "omega_returned"},
        "tau": float(tau),
        **_feasibility_fields(core["omega_returned"], tau),
        "distance_frobenius": _frobenius_distance(inputs, returned),
        "projection_device": policy.device,
        "projection_dtype": policy.dtype,
        "measured_dtype": "float64 remeasure of "
        + ",".join(sorted({str(dtype).replace("torch.", "") for dtype in original_dtypes})),
        "measurement": "exact_float64",
        "retry": None,
    }

    if not record["feasible"] and policy.retry_on_violation and tau > 0.0:
        first_violation = record["raw_violation"]
        first_threshold = record["threshold_t"]
        retry_tau = max(tau - 2.0 * first_violation, 0.0)
        retry_outputs, retry_returned, retry_core = attempt(retry_tau)
        retry_fields = _feasibility_fields(retry_core["omega_returned"], tau)
        record.update(
            {
                "threshold_t": retry_core["threshold_t"],
                "mode": retry_core["mode"],
                **retry_fields,
                "distance_frobenius": _frobenius_distance(inputs, retry_returned),
                "retry": {
                    "reason": "returned-dtype copy exceeded the feasibility tolerance",
                    "first_raw_violation": float(first_violation),
                    "first_threshold_t": float(first_threshold),
                    "conservative_tau": float(retry_tau),
                    "correction": float(tau - retry_tau),
                    "distance_from_first_output": _frobenius_distance(returned, retry_returned),
                    "feasible_after_retry": bool(retry_fields["feasible"]),
                },
            }
        )
        outputs = retry_outputs
    return outputs, record


def project_spectral(matrix: np.ndarray, radius: float) -> np.ndarray:
    """Frobenius projection onto ``||Z||_2 <= radius`` by clipping singular values."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    array = np.asarray(matrix, dtype=np.float64)
    q, sigma, vt = np.linalg.svd(array, full_matrices=False)
    return (q * np.minimum(sigma, radius)) @ vt


def project_layerwise(
    weights: Sequence[np.ndarray],
    radii: Sequence[float],
    dtype: str = "float64",
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Project each layer onto its own nuclear-norm ball ``||Z_l||_* <= r_l``.

    ``dtype`` follows the numerical profile (SVD and reconstruction); the threshold
    is accumulated in float64 and feasibility is always measured in float64.
    """
    working = np.dtype(dtype)
    matrices = [np.asarray(weight, dtype=working) for weight in weights]
    if len(matrices) != len(radii):
        raise ValueError("one radius per layer is required")
    projected = []
    thresholds = []
    for matrix, radius in zip(matrices, radii, strict=True):
        if radius < 0:
            raise ValueError("radii must be non-negative")
        q, sigma, vt = _checked_svd(matrix, dtype=working)
        clipped, threshold, _ = _project_singular_values(sigma.astype(np.float64), radius)
        projected.append((q * clipped.astype(working)) @ vt)
        thresholds.append(float(threshold))
    record = layerwise_record(projected, radii)
    record["thresholds"] = thresholds
    return projected, record


def layerwise_record(matrices: Sequence[np.ndarray], radii: Sequence[float]) -> dict[str, Any]:
    """Measure global and per-layer feasibility of ``prod_l {||Z_l||_* <= r_l}``."""
    nuclear = [float(_checked_svd(z, compute_uv=False).sum()) for z in matrices]
    tau = 2.0 * float(sum(radii))
    raw_violation = max(2.0 * sum(nuclear) - tau, 0.0)
    tolerance = feasibility_tolerance(tau)
    layer_violations = [max(n - float(r), 0.0) for n, r in zip(nuclear, radii, strict=True)]
    layer_tolerances = [feasibility_tolerance(2.0 * float(r)) / 2.0 for r in radii]
    return {
        "radii": [float(r) for r in radii],
        "layer_nuclear_norms": nuclear,
        "layer_violations": layer_violations,
        "layers_feasible": bool(
            all(v <= t for v, t in zip(layer_violations, layer_tolerances, strict=True))
        ),
        "omega_after": float(2.0 * sum(nuclear)),
        "sum_radii": float(sum(radii)),
        "tau": tau,
        "raw_violation": float(raw_violation),
        "feasible": bool(raw_violation <= tolerance),
        "tolerance": float(tolerance),
        "mode": "layerwise",
    }


def allocation_proportions(
    reference_weights: Sequence[np.ndarray],
    mode: str = "weights",
) -> tuple[list[float], bool]:
    """E4 proportions ``q_l`` and whether the degenerate case ``q_l = 1/m`` was used.

    Specification §5: if the reference is entirely zero, ``1/m`` is used **and it
    is recorded**; that is why the flag is returned alongside the proportions.
    """
    matrices = [np.asarray(weight, dtype=np.float64) for weight in reference_weights]
    if not matrices:
        raise ValueError("at least one layer is required")
    if mode == "weights":
        scores = np.array([matrix.size for matrix in matrices], dtype=np.float64)
    elif mode == "reference":
        scores = np.array(
            [_checked_svd(matrix, compute_uv=False).sum() for matrix in matrices],
            dtype=np.float64,
        )
    elif mode == "uniform":
        scores = np.ones(len(matrices), dtype=np.float64)
    else:
        raise ValueError(f"unknown allocation mode: {mode}")
    total = float(scores.sum())
    if total == 0.0:
        return [1.0 / len(matrices)] * len(matrices), True
    return [float(value) for value in scores / total], False


def allocate_radii(
    reference_weights: Sequence[np.ndarray],
    tau: float,
    mode: str = "weights",
) -> list[float]:
    """Split ``tau/2`` across layers by parameter count or reference energy."""
    if tau < 0:
        raise ValueError("tau must be non-negative")
    proportions, _fallback = allocation_proportions(reference_weights, mode)
    return [float(value * (tau / 2.0)) for value in proportions]


#: Where/how the SVD of the NUC penalty is computed (declared numerical profile).
#: "train": ``svdvals`` on the training device (default); "cpu": the matrix is
#: copied to CPU with ``.to("cpu")`` (differentiable: the gradient flows back to the GPU);
#: "cuda-gesvd"/"cuda-gesvdj": explicit cuSOLVER driver on GPU.
NUC_SVD_BACKENDS: tuple[str, ...] = ("train", "cpu", "cuda-gesvd", "cuda-gesvdj")


def nuclear_norm_torch(matrix: torch.Tensor, backend: str = "train") -> torch.Tensor:
    """Differentiable nuclear norm for the NUC objective (autograd preserved).

    All variants compute the same quantity and the same gradient ``U V^T`` (up to
    rounding); only where the SVD runs changes. The result returns to the device
    of ``matrix``.
    """
    if backend == "train":
        return torch.linalg.svdvals(matrix).sum()
    if backend == "cpu":
        if matrix.device.type == "cpu":
            return torch.linalg.svdvals(matrix).sum()
        return torch.linalg.svdvals(matrix.to("cpu")).sum().to(matrix.device)
    if backend in {"cuda-gesvd", "cuda-gesvdj"}:
        if not matrix.is_cuda:
            return torch.linalg.svdvals(matrix).sum()
        driver = backend.removeprefix("cuda-")
        return torch.linalg.svd(matrix, full_matrices=False, driver=driver)[1].sum()
    raise ValueError(f"unknown NUC SVD backend {backend!r}; expected one of {NUC_SVD_BACKENDS}")


def omega_torch(weights: Sequence[torch.Tensor]) -> torch.Tensor:
    """Differentiable ``Omega`` along the training path."""
    total = torch.zeros((), dtype=weights[0].dtype, device=weights[0].device)
    for weight in weights:
        total = total + nuclear_norm_torch(weight)
    return 2.0 * total
