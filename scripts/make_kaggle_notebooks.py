"""Generate the three Kaggle notebooks (T4 x2) from a single source.

Usage: ``python scripts/make_kaggle_notebooks.py``. The notebooks are thin
orchestrators: they copy the code from the private dataset ``<user>/energia-2-code``
(or clone GitHub), prepare the data and call ``ram_experiments``. The scientific logic
lives in ``src/ram_experiments``.

* ``01_e0_e1``: CPU. E0/E1 gate + audit regressions + 227 checks.
* ``02_pilot``: GPU T4 x2. Pilot of 36 runs and measured budget (hours and sessions).
* ``03_main_session``: GPU T4 x2. One benchmark session (E2 + E4). Restores the state
  of the previous session (attached as input), trains until shortly before the Kaggle
  limit and packages the accumulated state for the next session.

All paths can be overridden with environment variables (``RAM_WORKING``,
``RAM_INPUT``, ``RAM_TMP``...) to simulate Kaggle locally.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"

CONFIG_MARKER = "RAM_CONFIG = {"

CONFIG = r"""# Session configuration. kaggle_ops.py may rewrite these values on upload.
import os

RAM_CONFIG = {
    "RAM_SESSION_LIMIT_HOURS": "9",   # Kaggle per-session limit (raise it if your account allows 12)
    "RAM_RESERVE_MINUTES": "45",      # final margin to package and save the output
    "RAM_WORKERS": "",                # empty = 2 workers per GPU (4 on T4 x2)
    "RAM_MAX_TRAIN_SECONDS": "",      # optional cap on training in this session
}
for key, value in RAM_CONFIG.items():
    if value != "":
        os.environ.setdefault(key, value)
print({key: os.environ.get(key) for key in RAM_CONFIG})
"""

SETUP = r'''import json, pathlib, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = pathlib.Path(os.environ.get("RAM_WORKING", "/kaggle/working"))
INPUT = pathlib.Path(os.environ.get("RAM_INPUT", "/kaggle/input"))
TMP = pathlib.Path(os.environ.get("RAM_TMP", "/tmp/ram"))
CODE = TMP / "energia-2"
SUMMARY = WORK / "summary"
for folder in (WORK, TMP, SUMMARY):
    folder.mkdir(parents=True, exist_ok=True)


def sh(args, check=True):
    """Run a command showing its output in the notebook log."""
    args = [str(item) for item in args]
    print("$", " ".join(args), flush=True)
    return subprocess.run(args, check=check)


def cli_json(*args):
    """Call the CLI and return its JSON output (show stderr on failure)."""
    completed = subprocess.run(
        [sys.executable, "-m", "ram_experiments.cli", *map(str, args)],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        print(completed.stdout[-4000:])
        print(completed.stderr[-4000:])
        raise RuntimeError(f"ram_experiments.cli {args[0]} failed")
    return json.loads(completed.stdout)


def find_code():
    """Private dataset with energia-2-code.zip (or already unzipped)."""
    for archive in sorted(INPUT.rglob("energia-2-code*.zip")):
        target = TMP / "code-unzip"
        shutil.rmtree(target, ignore_errors=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(target)
        for path in sorted(target.rglob("pyproject.toml")):
            if (path.parent / "src" / "ram_experiments").is_dir():
                return path.parent
    for path in sorted(INPUT.rglob("pyproject.toml")):
        if (path.parent / "src" / "ram_experiments").is_dir():
            return path.parent
    return None


source = find_code()
shutil.rmtree(CODE, ignore_errors=True)
if source is not None:
    shutil.copytree(source, CODE, symlinks=True)
    sh(["chmod", "-R", "u+w", CODE])
    print("code from the dataset:", source)
else:
    url = os.environ.get("RAM_REPO_URL", "https://github.com/abelalv/energia-2.git")
    ref = os.environ.get("RAM_REPO_REF", "")
    sh(["git", "clone", "--depth", "1", *(["--branch", ref] if ref else []), url, CODE])
    print("NOTE: code cloned from GitHub; for the benchmark use the energia-2-code dataset")

os.chdir(CODE)
sys.path.insert(0, str(CODE / "src"))
os.environ["PYTHONPATH"] = os.pathsep.join([str(CODE / "src"), os.environ.get("PYTHONPATH", "")])
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("RAM_EXECUTION_HOST", "kaggle")
print("cwd:", pathlib.Path.cwd())
'''

FINGERPRINT = r"""MANIFEST = pathlib.Path(os.environ.get("RAM_MANIFEST", "configs/{manifest}.jsonl")).resolve()
check = cli_json("run", "--manifest", MANIFEST, "--dry-run")
fingerprint = check["fingerprint_check"]
print("runs in the manifest:", check["n_planned"])
print("code fingerprint:", fingerprint["current"][:16], "| matches:", fingerprint["matches"])
if not fingerprint["matches"]:
    raise SystemExit(
        "The manifest does not correspond to this code. Regenerate the manifests on your PC "
        "and re-upload the energia-2-code dataset (kaggle_ops.py upload-code)."
    )
"""

GPU = r"""import torch

N_GPUS = torch.cuda.device_count()
for index in range(N_GPUS):
    properties = torch.cuda.get_device_properties(index)
    print(f"GPU {index}: {properties.name}, {properties.total_memory / 1024**3:.1f} GiB")
print("logical CPUs:", os.cpu_count(), "| torch", torch.__version__, "| CUDA", torch.version.cuda)
if N_GPUS == 0 and os.environ.get("RAM_ALLOW_CPU") != "1":
    raise SystemExit("No GPU. In Settings -> Accelerator choose 'GPU T4 x2' and run again.")
if N_GPUS == 1:
    print("NOTE: only 1 GPU visible (P100?). One will be used; the benchmark is still valid.")
DEVICE = "cuda" if N_GPUS else "cpu"
GPUS = ",".join(str(index) for index in range(max(N_GPUS, 1)))
WORKERS = int(os.environ.get("RAM_WORKERS") or 2 * max(N_GPUS, 1))
print("DEVICE", DEVICE, "| GPUS", GPUS, "| WORKERS", WORKERS)
sh([sys.executable, "-m", "ram_experiments.cli", "env-check", "--device", DEVICE,
    "--out", SUMMARY / "hardware.json"], check=False)
"""

CPU_ENV = r"""sh([sys.executable, "-m", "ram_experiments.cli", "env-check", "--device", "cpu",
    "--out", SUMMARY / "hardware.json"], check=False)
"""

DATA = r"""DATA_DIR = pathlib.Path(os.environ["RAM_DATA_DIR"]) if os.environ.get("RAM_DATA_DIR") else None
if DATA_DIR is None:
    for path in sorted(INPUT.rglob("mnist_{split}.npz")):
        if (path.parent / "fashion_mnist_{split}.npz").exists():
            DATA_DIR = path.parent
            print("data from an attached dataset:", DATA_DIR)
            break
if DATA_DIR is None:
    DATA_DIR = TMP / "data" / "processed"
    if not (DATA_DIR / "fashion_mnist_{split}.npz").exists():
        sh([sys.executable, "-m", "ram_experiments.cli", "prepare-data",
            "--datasets", "mnist,fashion_mnist",
            "--raw-dir", TMP / "data" / "raw", "--processed-dir", DATA_DIR])
for manifest in DATA_DIR.glob("*_manifest.json"):
    shutil.copy2(manifest, SUMMARY / manifest.name)  # split hashes
print("data dir:", DATA_DIR, sorted(path.name for path in DATA_DIR.glob("*.npz")))
"""

E0 = r"""try:
    import cvxpy
    has_clarabel = "CLARABEL" in cvxpy.installed_solvers()
except ImportError:
    has_clarabel = False
if not has_clarabel:
    sh([sys.executable, "-m", "pip", "install", "-q", "cvxpy>=1.5"])

sh([sys.executable, "-m", "ram_experiments.cli", "verify", "--suite", "E0,E1,AUDIT",
    "--out", WORK / "E0"], check=False)
sh([sys.executable, "mathematical_checks/verify_mathematics.py"], check=False)
report = json.loads((WORK / "E0" / "E0_E1_report.json").read_text())
print(report["stdout"][-3000:])
print("E0/E1:", report["status"])
if report["status"] != "passed":
    raise SystemExit("E0/E1 failed: do NOT launch the pilot or the benchmark. Check the report.")
"""

PILOT = r"""LIMIT_H = float(os.environ.get("RAM_SESSION_LIMIT_HOURS", "9"))
RESERVE = float(os.environ.get("RAM_RESERVE_MINUTES", "45")) * 60
RUNS = TMP / "runs"
budget = int(LIMIT_H * 3600 - (time.time() - T0) - RESERVE)
if os.environ.get("RAM_MAX_TRAIN_SECONDS"):
    budget = min(budget, int(os.environ["RAM_MAX_TRAIN_SECONDS"]))
print("training budget (s):", budget)
try:
    sh([sys.executable, "scripts/run_parallel.py", "--manifest", MANIFEST, "--stage", "pilot",
        "--gpus", GPUS, "--workers", WORKERS, "--device", DEVICE, "--run-root", RUNS,
        "--data-dir", DATA_DIR, "--max-seconds", budget, "--log-dir", WORK / "logs" / "pilot",
        "--stagger-seconds", "3"], check=False)
finally:
    # Useful hours per benchmark session = limit - (setup + margin) ~ limit - 1 h.
    sh([sys.executable, "-m", "ram_experiments.cli", "budget", "--pilot-manifest", MANIFEST,
        "--manifest", "configs/main_manifest.jsonl", "--run-root", RUNS,
        "--out", SUMMARY / "budget.json", "--session-hours", f"{LIMIT_H - 1.0:.2f}"], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "analyze", "--manifest", MANIFEST,
        "--run-root", RUNS, "--out", SUMMARY / "analysis"], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "pack-state", "--run-root", RUNS,
        "--out", WORK / "pilot_state", "--session", "0", "--manifest", MANIFEST], check=False)
"""

RESTORE = r"""RUNS = TMP / "runs"
restored = cli_json("restore-state", "--search", INPUT, "--run-root", RUNS,
                    "--out", SUMMARY / "restore.json")
SESSION = int(restored["session"]) + 1
print("previous session:", restored["session"], "| this session:", SESSION)
if restored["restored"]:
    print("state restored from", restored["source"])
else:
    print("no previous state: this is the first session")
sh([sys.executable, "-m", "ram_experiments.cli", "progress", "--manifest", MANIFEST,
    "--run-root", RUNS], check=False)
"""

MAIN = r"""LIMIT_H = float(os.environ.get("RAM_SESSION_LIMIT_HOURS", "9"))
RESERVE = float(os.environ.get("RAM_RESERVE_MINUTES", "45")) * 60
STAGE = os.environ.get("RAM_STAGE", "main")  # main = E2 + E4 in a single queue
budget = int(LIMIT_H * 3600 - (time.time() - T0) - RESERVE)
if os.environ.get("RAM_MAX_TRAIN_SECONDS"):
    budget = min(budget, int(os.environ["RAM_MAX_TRAIN_SECONDS"]))
print(f"session {SESSION}: training budget {budget} s ({budget / 3600:.2f} h)")
runner_code = None
try:
    if budget > 600 or os.environ.get("RAM_MAX_TRAIN_SECONDS"):
        runner_code = sh([sys.executable, "scripts/run_parallel.py", "--manifest", MANIFEST,
                          "--stage", STAGE, "--gpus", GPUS, "--workers", WORKERS,
                          "--device", DEVICE, "--run-root", RUNS, "--data-dir", DATA_DIR,
                          "--max-seconds", budget, "--log-dir", WORK / "logs" / f"s{SESSION:02d}",
                          "--stagger-seconds", "3"], check=False).returncode
    else:
        print("No time left to train in this session.")
finally:
    # Always package, even if the runner fails: it is what resumes the next session.
    sh([sys.executable, "-m", "ram_experiments.cli", "pack-state", "--run-root", RUNS,
        "--out", WORK, "--session", SESSION, "--manifest", MANIFEST], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "progress", "--manifest", MANIFEST,
        "--run-root", RUNS, "--out", SUMMARY / "progress.json"], check=False)
    sh([sys.executable, "-m", "ram_experiments.cli", "analyze", "--manifest", MANIFEST,
        "--run-root", RUNS, "--out", SUMMARY / "analysis"], check=False)
print("runner exit code:", runner_code)
"""

NEXT = r"""progress = json.loads((SUMMARY / "progress.json").read_text())
meta = json.loads((WORK / "ram_state_meta.json").read_text())
print(json.dumps(progress["by_status"], indent=2))
print(f"packaged state: {meta['state_bytes'] / 1e9:.2f} GB, sha256 {meta['state_sha256'][:16]}...")
if progress["all_terminal"]:
    print("BENCHMARK FINISHED. Download the results: python scripts/kaggle_ops.py download main")
else:
    print(f"{progress['remaining_epochs']} epochs remaining. Launch session {SESSION + 1}: "
          "python scripts/kaggle_ops.py push main")
"""


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _notebook(cells: list[dict]) -> dict:
    ordered = [{"id": f"cell-{index:02d}", **cell} for index, cell in enumerate(cells)]
    return {
        "cells": ordered,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebooks() -> dict[str, dict]:
    return {
        "01_e0_e1/01_e0_e1.ipynb": _notebook(
            [
                _markdown(
                    "# RAM Graph Energy — E0/E1 (blocking gate, CPU)\n\n"
                    "Does not train. Checks formulas, projection (float32 profile), CVXPY "
                    "oracle and the audit regressions. **If it fails, do not continue.**"
                ),
                _code(CONFIG),
                _code(SETUP),
                _code(CPU_ENV),
                _code(E0),
            ]
        ),
        "02_pilot/02_pilot.ipynb": _notebook(
            [
                _markdown(
                    "# RAM Graph Energy — pilot (GPU T4 x2)\n\n"
                    "36 runs of 5 epochs (seed 42, both datasets, 3 architectures, 6 methods) "
                    "with 4 workers on 2 GPUs. Measures times and computes the benchmark "
                    "budget: hours and number of sessions. Does not touch the test set."
                ),
                _code(CONFIG),
                _code(SETUP),
                _code(FINGERPRINT.replace("{manifest}", "pilot_manifest")),
                _code(GPU),
                _code(DATA.replace("{split}", "pilot")),
                _code(PILOT),
                _code(
                    "print((SUMMARY / 'budget.json').read_text()[:3000] "
                    "if (SUMMARY / 'budget.json').exists() else 'no budget')"
                ),
            ]
        ),
        "03_main_session/03_main_session.ipynb": _notebook(
            [
                _markdown(
                    "# RAM Graph Energy — benchmark session (GPU T4 x2)\n\n"
                    "E2 + E4 in a single queue, 4 workers (2 per GPU), batch 64, float32 "
                    "profile. Restores the previous session if attached as input, trains "
                    "until shortly before the Kaggle limit and leaves in the output "
                    "`ram_state.tar` (full state) and `results_light.tar` (no checkpoints)."
                ),
                _code(CONFIG),
                _code(SETUP),
                _code(FINGERPRINT.replace("{manifest}", "main_manifest")),
                _code(GPU),
                _code(DATA.replace("{split}", "main")),
                _code(RESTORE),
                _code(MAIN),
                _code(NEXT),
            ]
        ),
    }


def build() -> None:
    for relative, notebook in notebooks().items():
        path = KAGGLE / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print("written:", path.relative_to(ROOT))


if __name__ == "__main__":
    build()
