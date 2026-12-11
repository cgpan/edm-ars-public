"""PHASE1I K3: reference-coded, full-column-rank causal designs.

Every production-path test runs the shipped reference-coding pass on a named
round-2 causal cell's own recorded frame (train_X.csv + research_spec.json):

  * x1mtheff_x4college, x1mtheff_itr, ho_cau_apmath_college,
    ho_itr_apmath_college.

Before the pass each recorded frame is rank-deficient (that is the K3 defect);
after it each must have full column rank, with the reference level of every
categorical group recorded in collinearity_report.json.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "output"

CELLS = {
    "x1mtheff_x4college": OUTPUT / "p1h_smoke_r2_x1mtheff_x4college_r1",
    "x1mtheff_itr": OUTPUT / "p1h_smoke_r2_x1mtheff_itr_r1",
    "ho_cau_apmath_college": OUTPUT / "p1h_smoke_r2_ho_cau_apmath_college_r1",
    "ho_itr_apmath_college": OUTPUT / "p1h_smoke_r2_ho_itr_apmath_college_r1",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _design_rank(frame: pd.DataFrame) -> int:
    matrix = np.nan_to_num(frame.to_numpy(dtype=float))
    return int(np.linalg.matrix_rank(matrix))


def _treatment_column(frame: pd.DataFrame, spec: dict) -> str | None:
    treatment = (spec.get("treatment") or {}).get("variable")
    if not treatment:
        return None
    if treatment in frame.columns:
        return str(treatment)
    candidates = [c for c in frame.columns if str(c).startswith(str(treatment) + "_")]
    return str(candidates[0]) if candidates else None


def _scratch_cell(cell: Path, tmp_path: Path) -> Path:
    target = tmp_path / cell.name
    target.mkdir(parents=True, exist_ok=True)
    for name in ("train_X.csv", "test_X.csv"):
        source = cell / name
        if source.exists():
            shutil.copy(source, target / name)
    shutil.copy(cell / "research_spec.json", target / "research_spec.json")
    return target


@pytest.mark.parametrize("cell_name", sorted(CELLS))
def test_reference_coding_makes_the_recorded_causal_frame_full_rank(
    cell_name: str, tmp_path: Path
) -> None:
    from src.collinearity import reference_code_design

    cell = CELLS[cell_name]
    if not (cell / "train_X.csv").exists():
        pytest.skip(f"round-2 cell {cell_name} is not in this checkout")
    scratch = _scratch_cell(cell, tmp_path)
    spec = _read_json(scratch / "research_spec.json")
    before = pd.read_csv(scratch / "train_X.csv")
    raw_rank = _design_rank(before)
    assert raw_rank < before.shape[1], (
        "the recorded frame is rank-deficient; this is the K3 fixture"
    )
    treatment = _treatment_column(before, spec)
    protected = (treatment,) if treatment else ()

    report = reference_code_design(
        str(scratch), spec=spec, protected=protected
    )
    assert report is not None
    assert report.rank_deficient is False
    assert report.rank == report.n_columns_out
    assert report.frame == "train_X.csv"
    assert report.columns_in == list(before.columns)
    assert len(report.reference_levels) >= 1

    after = pd.read_csv(scratch / "train_X.csv")
    assert after.shape[1] == report.n_columns_out
    assert _design_rank(after) == after.shape[1]
    written = _read_json(scratch / "collinearity_report.json")
    # The report describes the frame the estimator receives, not a stale frame.
    assert written["frame"] == "train_X.csv"
    assert written["columns_in"] == list(before.columns)
    assert written["columns_out"] == list(after.columns)
    assert written["rank"] == after.shape[1]
    assert written["rank_deficient"] is False
    for variable, entry in written["reference_levels"].items():
        assert entry["reference_level"]
        assert entry["dropped_column"] not in after.columns, variable
    if (scratch / "test_X.csv").exists():
        test_frame = pd.read_csv(scratch / "test_X.csv")
        assert list(test_frame.columns) == list(after.columns)


def test_x4college_records_the_reference_levels_for_methods(tmp_path: Path) -> None:
    from src.collinearity import reference_code_design

    cell = CELLS["x1mtheff_x4college"]
    if not (cell / "train_X.csv").exists():
        pytest.skip("round-2 x4college cell is not in this checkout")
    scratch = _scratch_cell(cell, tmp_path)
    spec = _read_json(scratch / "research_spec.json")
    before = pd.read_csv(scratch / "train_X.csv")
    report = reference_code_design(
        str(scratch), spec=spec, protected=("X1MTHEFF_binary",)
    )
    assert report is not None
    levels = {key: value["reference_level"] for key, value in report.reference_levels.items()}
    # The most frequent level of each categorical is the reference; recorded so
    # the Methods section can name it.
    assert levels["X1SEX"] == "Female"
    assert levels["X1RACE"] == "White, non-Hispanic"
    assert levels["X1LOCALE"] == "Suburb"
    assert levels["X1CONTROL"] == "Public"
    assert len(before.columns) - report.n_columns_out == len(report.reference_levels)


def test_a_still_deficient_frame_names_the_dependent_columns(tmp_path: Path) -> None:
    from src.collinearity import reference_code_design

    frame = pd.DataFrame(
        {
            "treatment_binary": [0, 1, 0, 1, 0, 1],
            "x_one": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x_one_copy": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "x_two": [0.5, 1.5, 0.5, 1.5, 0.5, 1.5],
        }
    )
    frame.to_csv(tmp_path / "train_X.csv", index=False)
    before = (tmp_path / "train_X.csv").read_text(encoding="utf-8")
    report = reference_code_design(
        str(tmp_path), spec={"task_type": "causal_soo"}, protected=("treatment_binary",)
    )
    assert report is not None
    assert report.rank_deficient is True
    assert report.dependent_columns
    assert any("copy" in column for column in report.dependent_columns)
    # A deficient design is a stage stop, not a silent rewrite.
    assert (tmp_path / "train_X.csv").read_text(encoding="utf-8") == before


def test_a_constant_column_is_dropped_and_recorded(tmp_path: Path) -> None:
    from src.collinearity import reference_code_design

    frame = pd.DataFrame(
        {
            "treatment_binary": [0, 1, 0, 1, 0, 1],
            "x_one": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "dead_column": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    frame.to_csv(tmp_path / "train_X.csv", index=False)
    report = reference_code_design(
        str(tmp_path), spec={"task_type": "causal_soo"}, protected=("treatment_binary",)
    )
    assert report is not None
    assert report.rank_deficient is False
    dropped = {entry["column"]: entry["reason"] for entry in report.dropped}
    assert dropped.get("dead_column") == "constant column"
    assert "dead_column" not in pd.read_csv(tmp_path / "train_X.csv").columns
