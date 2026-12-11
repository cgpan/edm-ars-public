"""Phase 1i round-3 rank fix: the M1 helper reference-codes full dummy groups.

Recorded r3 x1mtheff_itr M1 failed with "regression_adjustment_att: the design
matrix is rank-deficient (rank 22 of 26)" because the generated analysis frame
carried complete one-hot groups (X1SEX, X1RACE, X1LOCALE, X1CONTROL). The K3
rule stays fatal for genuine collinearity, but a full dummy group is repaired
deterministically before the fit (one reference level per group, most frequent
level in train, ties by name) and the dropped levels are recorded.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.analysis_helpers import regression_adjustment_att

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "output" / "p1i_smoke_r3_x1mtheff_itr_r1"


def _recorded_args() -> tuple[pd.DataFrame, str, str, list[str]]:
    meta = json.loads((CELL / "analysis_frame.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(CELL / "analysis_frame.csv")
    treatment, outcome = meta["treatment_col"], meta["outcome_col"]
    covariates = [
        column
        for column in frame.columns
        if column not in (treatment, outcome)
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    return frame, treatment, outcome, covariates


def test_the_recorded_r3_x1mtheff_itr_frame_estimates_m1() -> None:
    if not (CELL / "analysis_frame.csv").is_file():
        pytest.skip("the round-3 x1mtheff_itr recorded cell is absent")
    frame, treatment, outcome, covariates = _recorded_args()
    result = regression_adjustment_att(frame, treatment, outcome, covariates)
    assert result["estimand"].startswith("ATT")
    assert result["att"] == pytest.approx(0.032285, abs=5e-5)
    assert result["se"] > 0
    assert result["ci_lower"] < result["att"] < result["ci_upper"]
    assert result["n_parameters"] == 23
    coded = result["reference_coded_covariates"]
    assert set(coded) == {"X1SEX", "X1RACE", "X1LOCALE", "X1CONTROL"}
    assert all(column in frame.columns for column in coded.values())
    assert result["model_diagnostics"]["reference_coded_covariates"] == coded


def test_genuine_collinearity_is_still_fatal() -> None:
    frame = pd.DataFrame(
        {
            "T": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 4,
            "Y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] * 4,
            "X_a": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 4,
        }
    )
    frame["X_b"] = frame["X_a"]
    with pytest.raises(ValueError, match="rank-deficient"):
        regression_adjustment_att(frame, "T", "Y", ["X_a", "X_b"])


def test_an_already_coded_design_is_unchanged() -> None:
    frame = pd.DataFrame(
        {
            "T": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 4,
            "Y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] * 4,
            "X_cont": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 4,
            "G_a": [1, 1, 0, 0, 1, 0, 1, 0, 1, 1] * 4,
        }
    )
    result = regression_adjustment_att(frame, "T", "Y", ["X_cont", "G_a"])
    assert result["reference_coded_covariates"] == {}
    assert result["model_diagnostics"]["reference_coded_covariates"] == {}