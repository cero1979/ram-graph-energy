"""Reproducibility of the article's figures and tables.

Regenerates the outputs in a temporary directory and compares them with the ones
versioned in ``results/``. Tables and CSVs must be byte-for-byte identical; figures
must be generated as PDF and PNG.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCRIPTS = ROOT / "scripts"

TABLE_FILES = (
    "tab_arquitecturas.tex",
    "tab_e2_accuracy.tex",
    "tab_e2_energy.tex",
    "tab_e4.tex",
)
CSV_FILES = (
    "E2_calibration.csv",
    "E2_paired_differences.csv",
    "E4_paired_differences.csv",
)
FIGURES = ("fig_calibration", "fig_tradeoff", "fig_matched")


def _run(script: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generates all outputs once for the module."""
    out = tmp_path_factory.mktemp("reproduced")
    _run(
        "tabla_arquitecturas.py",
        "--tex",
        str(out / "tables" / "tab_arquitecturas.tex"),
        "--csv",
        str(out / "tables" / "tab_arquitecturas.csv"),
    )
    _run(
        "resultados_articulo.py",
        "--tex-dir",
        str(out / "tables"),
        "--fig-dir",
        str(out / "figures"),
        "--csv-dir",
        str(out / "csv"),
        "--numbers-dir",
        str(out / "numbers"),
    )
    return out


@pytest.mark.parametrize("name", TABLE_FILES)
def test_tables_are_reproduced_exactly(regenerated: Path, name: str) -> None:
    # Arrange
    expected = RESULTS / "tables" / name

    # Act
    produced = regenerated / "tables" / name

    # Assert
    assert produced.read_text(encoding="utf-8") == expected.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", CSV_FILES)
def test_table_data_are_reproduced_exactly(regenerated: Path, name: str) -> None:
    # Arrange
    expected = RESULTS / "csv" / name

    # Act
    produced = regenerated / "csv" / name

    # Assert
    assert produced.read_text(encoding="utf-8") == expected.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", FIGURES)
@pytest.mark.parametrize("suffix", (".pdf", ".png"))
def test_figures_are_written(regenerated: Path, name: str, suffix: str) -> None:
    # Arrange
    figure = regenerated / "figures" / f"{name}{suffix}"

    # Act
    size = figure.stat().st_size

    # Assert
    assert figure.exists()
    assert size > 10_000


def test_key_article_numbers(regenerated: Path) -> None:
    # Arrange
    numbers = json.loads((regenerated / "numbers" / "results_numbers.json").read_text())

    # Act
    values = numbers["numbers"]

    # Assert
    assert numbers["n_numbers"] == 297
    assert values["NRuns"] == "610"
    assert values["NEtwo"] == "540"
    assert values["NEfour"] == "70"
    assert values["NConstrained"] == "180"
    assert values["CalMatch"] == "17"
    assert values["CalCells"] == "36"


def test_architecture_parameters_match_the_paper(regenerated: Path) -> None:
    # Arrange
    rows = (regenerated / "tables" / "tab_arquitecturas.csv").read_text().splitlines()[1:]

    # Act
    parameters = {row.split(",")[0]: int(row.split(",")[2]) for row in rows}

    # Assert
    assert parameters == {"3L": 235_146, "6L": 248_682, "9L": 266_618}
