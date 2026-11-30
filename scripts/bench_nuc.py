"""Measure one NUC step (forward + nuclear penalty + backward + SGD) per SVD backend.

Helps choose ``--nuc-svd`` with data, before freezing the manifest. All variants
compute the same penalty and the same gradient; only where the SVD runs changes.
Usage (on the benchmark machine)::

    uv run --locked python scripts/bench_nuc.py                 # 1 process
    uv run --locked python scripts/bench_nuc.py --processes 4   # 4 at once (like 4 workers)

Prints ms per step (median) and the estimated worker-hours for the 150 NUC runs of the
benchmark (25 epochs x 782 minibatches; 50 runs per architecture).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STEPS_PER_EPOCH = math.ceil(50_000 / 64)
NUC_RUNS_PER_ARCH = 50  # 2 datasets x 5 seeds x 5 coefficients


def _measure(arch: str, backend: str, steps: int, warmup: int, device: str) -> dict:
    import torch

    from ram_experiments.methods import nuclear_penalty
    from ram_experiments.models import make_model
    from ram_experiments.train import set_determinism

    set_determinism(42)
    torch_device = torch.device(device)
    model = make_model(arch, 42).to(torch_device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(64, 784, generator=generator).to(torch_device)
    targets = torch.randint(0, 10, (64,), generator=generator).to(torch_device)

    def sync() -> None:
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)

    def step(with_penalty: bool) -> float:
        sync()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(inputs), targets)
        if with_penalty:
            loss = loss + nuclear_penalty([layer.weight for layer in model.layers], 1e-3, backend)
        loss.backward()
        optimizer.step()
        float(loss.detach().cpu())  # same per-step synchronization as the real loop
        sync()
        return time.perf_counter() - started

    for _ in range(warmup):
        step(True)
    plain = [step(False) for _ in range(max(10, steps // 4))]
    timed = [step(True) for _ in range(steps)]
    return {
        "arch": arch,
        "backend": backend,
        "device": device,
        "threads": torch.get_num_threads(),
        "ms_per_step": 1e3 * statistics.median(timed),
        "ms_plain_step": 1e3 * statistics.median(plain),
    }


def _child(args: argparse.Namespace) -> int:
    results = []
    for arch in args.archs.split(","):
        for backend in args.backends.split(","):
            try:
                results.append(_measure(arch, backend, args.steps, args.warmup, args.device))
            except Exception as error:  # driver unavailable, no CUDA, etc.
                results.append({"arch": arch, "backend": backend, "error": repr(error)[:200]})
    print("RESULTS " + json.dumps(results))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archs", default="3L,6L,9L")
    parser.add_argument("--backends", default="train,cpu,cuda-gesvd,cuda-gesvdj")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--processes", type=int, default=1, help="Simultaneous copies")
    parser.add_argument(
        "--threads", type=int, default=None, help="CPU threads per process (cores/processes)"
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return _child(args)

    threads = args.threads or max(1, (os.cpu_count() or 2) // args.processes)
    environment = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[key] = str(threads)
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    command = [
        sys.executable,
        __file__,
        "--child",
        "--archs",
        args.archs,
        "--backends",
        args.backends,
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
        "--device",
        args.device,
    ]
    print(
        f"{args.processes} simultaneous process(es), {threads} CPU thread(s) each ...", flush=True
    )
    processes = [
        subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, text=True)
        for _ in range(args.processes)
    ]
    collected: dict[tuple[str, str], list[dict]] = {}
    for process in processes:
        output, _ = process.communicate()
        line = next((item for item in output.splitlines() if item.startswith("RESULTS ")), None)
        if line is None:
            print(output)
            return 1
        for result in json.loads(line.removeprefix("RESULTS ")):
            collected.setdefault((result["arch"], result["backend"]), []).append(result)

    print(f"\n{'arch':<4} {'backend':<12} {'ms/step':>9} {'w/o NUC':>9} {'worker-h NUC':>13}")
    totals: dict[str, float] = {}
    for (arch, backend), results in collected.items():
        valid = [item for item in results if "ms_per_step" in item]
        if not valid:
            print(f"{arch:<4} {backend:<12} {'error':>9}   {results[0].get('error', '')[:60]}")
            continue
        ms = statistics.mean(item["ms_per_step"] for item in valid)
        plain = statistics.mean(item["ms_plain_step"] for item in valid)
        hours = NUC_RUNS_PER_ARCH * 25 * STEPS_PER_EPOCH * ms / 1e3 / 3600
        totals[backend] = totals.get(backend, 0.0) + hours
        print(f"{arch:<4} {backend:<12} {ms:9.2f} {plain:9.2f} {hours:13.1f}")
    print("\nNUC total (worker-hours, at this concurrency):")
    for backend, hours in sorted(totals.items(), key=lambda item: item[1]):
        print(f"  {backend:<12} {hours:6.1f} h")
    if totals:
        best = min(totals, key=totals.get)
        print(
            f"\nFastest: {best}. To use it: make manifests NUC_SVD={best}, "
            "and repeat the pilot (make local-pilot) before make local-budget."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
