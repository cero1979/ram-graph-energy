"""Reproduce every figure and table of the article from ``analysis/runs.csv``.

It is the portable equivalent of ``make reproduce`` (useful on Windows or without ``make``)::

    uv run python scripts/reproduce.py

Outputs in ``results/``: figures (PDF + PNG), tables (TeX + CSV), numbers (TeX + JSON)
and the CSV files with the data behind each table.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figures", action="store_true", help="skip the figures")
    args = parser.parse_args()

    _run("tabla_arquitecturas.py")
    _run("resultados_articulo.py", *(["--no-figures"] if args.no_figures else []))
    print("Full reproduction: results in", ROOT / "results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
