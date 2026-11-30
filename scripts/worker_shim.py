"""Benchmark worker bootstrap with the CUDA-resume fix.

Amendment 2026-11-01 (docs/ENMIENDA_2026-11-01_reanudacion_cuda.md). On resume,
``train.py`` loads the checkpoint with ``map_location=<device>``; on CUDA that also
moves the saved RNG states (CPU ``torch.ByteTensor``) to the GPU, and
``torch.set_rng_state`` / ``torch.cuda.set_rng_state_all`` reject them with
``TypeError: RNG state must be a torch.ByteTensor``. On CPU this does not happen.

This bootstrap copies those states to CPU before restoring them: the bytes are the
same, so there is no numerical effect. It lives outside ``src/`` so as not to change
the code fingerprint mid-benchmark. Usage (``scripts/run_parallel.py`` does this)::

    python scripts/worker_shim.py run --manifest ... (the same CLI arguments)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

SHIM_NAME = "rng-state-to-cpu"


def install() -> None:
    """Replace the two RNG restore functions with versions that go through CPU."""
    if getattr(torch.set_rng_state, "_ram_shim", False):
        return
    restore_cpu = torch.set_rng_state
    restore_cuda_all = torch.cuda.set_rng_state_all

    def set_rng_state(new_state: torch.Tensor) -> None:
        restore_cpu(new_state.cpu())

    def set_rng_state_all(new_states: Sequence[torch.Tensor]) -> None:
        restore_cuda_all([state.cpu() for state in new_states])

    set_rng_state._ram_shim = True  # type: ignore[attr-defined]
    set_rng_state_all._ram_shim = True  # type: ignore[attr-defined]
    torch.set_rng_state = set_rng_state
    torch.cuda.set_rng_state_all = set_rng_state_all


def main() -> int:
    install()
    from ram_experiments.cli import main as cli_main

    return int(cli_main())


if __name__ == "__main__":
    raise SystemExit(main())
