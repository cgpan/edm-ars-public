"""The fix trial (2026-11-10), repair 2: a one-hot group with imputed fractions.

Round 2's x1mtheff_itr lost its primary analysis: "regression_adjustment_att:
the design matrix is rank-deficient (rank 21 of 22 parameters)". Its frame
carried the same six fractions in 2,923 of 15,518 rows of the six X1PAREDU
columns (the generated data code imputed the one-hot columns where the level
was missing). Every row still summed to one, so the group duplicated the
intercept, but the helper reference-coded a group only when every value was 0
or 1 and skipped this one.

The helper now makes its test a second time over a prefix's [0, 1] columns
when the prefix has no complete 0/1 group. The 0/1 test comes first and is
unchanged; the full-rank check stays fatal for any other collinearity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis_helpers import (  # noqa: E402
    _reference_code_dummy_groups,
    regression_adjustment_att,
    regression_adjustment_interacted,
)

RECORDED = ROOT / "output" / "p1j_r2_x1mtheff_itr_r1" / "analysis_frame.csv"


def _frame(n: int = 600, *, missing: str = "fractions", seed: int = 7) -> pd.DataFrame:
    """T, Y, one continuous covariate and a three-level one-hot group EDU.

    About a fifth of the rows have no EDU level. missing="fractions" fills them
    with the level shares of the other rows (what an imputer does to one-hot
    columns); missing="zeros" leaves them at all zeros; missing="none" has no
    such rows.
    """
    rng = np.random.default_rng(seed)
    level = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    frame = pd.DataFrame({
        "T": rng.integers(0, 2, size=n),
        "X_score": rng.normal(size=n),
    })
    for index, name in enumerate(("EDU_low", "EDU_mid", "EDU_high")):
        frame[name] = (level == index).astype(float)
    frame["Y"] = (
        0.3 * frame["T"] + 0.5 * frame["X_score"] + 0.4 * frame["EDU_mid"]
        + 0.8 * frame["EDU_high"] + rng.normal(scale=0.5, size=n)
    )
    if missing != "none":
        gone = rng.random(n) < 0.2
        cols = ["EDU_low", "EDU_mid", "EDU_high"]
        if missing == "fractions":
            shares = frame.loc[~gone, cols].mean()
            for col in cols:
                frame.loc[gone, col] = float(shares[col])
        else:
            frame.loc[gone, cols] = 0.0
    return frame


COVARIATES = ["X_score", "EDU_low", "EDU_mid", "EDU_high"]


def test_the_helper_estimates_on_a_group_with_imputed_fractions() -> None:
    frame = _frame()
    sums = frame[["EDU_low", "EDU_mid", "EDU_high"]].sum(axis=1)
    assert float((sums - 1.0).abs().max()) < 1e-9          # every row sums to one
    assert not frame["EDU_low"].isin([0.0, 1.0]).all()     # and some are fractions
    result = regression_adjustment_att(frame, "T", "Y", COVARIATES)
    assert result["reference_coded_covariates"] == {"EDU": "EDU_low"}
    assert result["n_parameters"] == 5  # constant, T, X_score and two EDU levels
    assert np.isfinite(result["att"]) and result["se"] > 0
    assert result["att"] == pytest.approx(0.3, abs=0.15)


def test_the_estimate_is_the_one_with_the_level_dropped_by_hand() -> None:
    frame = _frame()
    coded = regression_adjustment_att(frame, "T", "Y", COVARIATES)
    by_hand = regression_adjustment_att(
        frame, "T", "Y", ["X_score", "EDU_mid", "EDU_high"]
    )
    assert by_hand["reference_coded_covariates"] == {}
    assert coded["att"] == pytest.approx(by_hand["att"], abs=1e-10)
    assert coded["se"] == pytest.approx(by_hand["se"], abs=1e-10)
    assert coded["n_parameters"] == by_hand["n_parameters"]


def test_the_interacted_helper_takes_the_same_group() -> None:
    frame = _frame()
    result = regression_adjustment_interacted(
        frame, "T", "Y", COVARIATES, estimand="ATT"
    )
    assert result["reference_coded_covariates"] == {"EDU": "EDU_low"}
    assert np.isfinite(result["att"])


def test_a_group_left_at_zero_for_a_missing_level_is_untouched() -> None:
    """Round 1's shape: not collinear with the intercept, so nothing is coded."""
    frame = _frame(missing="zeros")
    _, remaining, reference = _reference_code_dummy_groups(frame, COVARIATES)
    assert reference == {}
    assert remaining == COVARIATES
    result = regression_adjustment_att(frame, "T", "Y", COVARIATES)
    assert result["reference_coded_covariates"] == {}
    assert result["n_parameters"] == 6


def test_a_zero_one_group_is_coded_exactly_as_before() -> None:
    frame = _frame(missing="none")
    _, remaining, reference = _reference_code_dummy_groups(frame, COVARIATES)
    assert reference == {"EDU": "EDU_low"}  # the most frequent level
    assert remaining == ["X_score", "EDU_mid", "EDU_high"]


def test_a_zero_one_group_is_still_coded_beside_a_fraction_of_its_prefix() -> None:
    """The 0/1 test comes first: an extra [0, 1] column that shares the prefix
    does not stop a complete 0/1 group from being coded, as before."""
    frame = _frame(missing="none")
    rng = np.random.default_rng(11)
    frame["EDU_share"] = rng.random(len(frame))
    covariates = COVARIATES + ["EDU_share"]
    _, remaining, reference = _reference_code_dummy_groups(frame, covariates)
    assert reference == {"EDU": "EDU_low"}
    assert remaining == ["X_score", "EDU_mid", "EDU_high", "EDU_share"]
    result = regression_adjustment_att(frame, "T", "Y", covariates)
    assert result["n_parameters"] == 6


def test_other_collinearity_among_fractions_is_still_fatal() -> None:
    frame = _frame(missing="none")
    rng = np.random.default_rng(13)
    frame["P_a"] = rng.random(len(frame))
    frame["P_b"] = frame["P_a"]  # a duplicate, not a group that sums to one
    with pytest.raises(ValueError, match="rank-deficient"):
        regression_adjustment_att(
            frame, "T", "Y", ["X_score", "EDU_mid", "EDU_high", "P_a", "P_b"]
        )


def test_values_outside_zero_to_one_are_never_a_group() -> None:
    frame = _frame(missing="none")
    frame["Z_a"] = 2.0 * frame["EDU_low"]
    frame["Z_b"] = 1.0 - frame["Z_a"]  # sums to one with Z_a, but is not a share
    _, remaining, reference = _reference_code_dummy_groups(
        frame, ["X_score", "Z_a", "Z_b"]
    )
    assert reference == {}
    assert remaining == ["X_score", "Z_a", "Z_b"]


def test_the_recorded_round_2_frame_estimates_its_primary_analysis() -> None:
    """The frame and the call of the recorded run (read only, never written)."""
    if not RECORDED.is_file():
        pytest.skip("the round-2 x1mtheff_itr recorded cell is absent")
    frame = pd.read_csv(RECORDED)
    treatment, outcome = "X1MTHEFF_binary", "X4EVRATNDCLG"
    covariates: list[str] = []
    for variable in ("X1SES", "X1TXMTSCOR", "X1SEX", "X1RACE", "X1PAREDU",
                     "X1LOCALE", "X1CONTROL"):
        direct = [column for column in frame.columns if column == variable]
        covariates.extend(
            direct or [c for c in frame.columns if c.startswith(variable + "_")]
        )
    work = frame.dropna(subset=[treatment, outcome] + covariates)
    paredu = [column for column in covariates if column.startswith("X1PAREDU_")]
    assert len(paredu) == 6
    assert int((~work[paredu].isin([0.0, 1.0])).any(axis=1).sum()) == 2923
    result = regression_adjustment_att(
        work, treatment, outcome, covariates, family="binomial"
    )
    coded = result["reference_coded_covariates"]
    assert set(coded) == {"X1SEX", "X1RACE", "X1PAREDU", "X1LOCALE", "X1CONTROL"}
    assert coded["X1PAREDU"] == "X1PAREDU_High school diploma or GED"
    assert result["n_parameters"] == 21
    assert np.isfinite(result["att"]) and result["se"] > 0


def test_the_recorded_1h_frame_that_was_refused_is_now_full_rank() -> None:
    """The frame tests/test_phase1i_methods_att.py used as its refusal example.

    Its X1PAREDU group holds imputed fractions in 2,546 rows, so the helper
    skipped the group and refused the design (rank 21 of 22). With the group
    coded the design has 21 parameters. That test now pins the refusal on an
    exact copy of a covariate instead. Read only, never written.
    """
    recorded = ROOT / "output" / "p1h_smoke_r2_x1mtheff_x4college_r1" / "analysis_frame.csv"
    if not recorded.is_file():
        pytest.skip("the recorded 1h x1mtheff_x4college cell is absent")
    frame = pd.read_csv(recorded)
    prefixes = ("X1SEX_", "X1RACE_", "X1PAREDU_", "X1LOCALE_", "X1CONTROL_")
    covariates = ["X1SES", "X1TXMTSCOR"] + [
        column for column in frame.columns if column.startswith(prefixes)
    ]
    paredu = [column for column in covariates if column.startswith("X1PAREDU_")]
    assert int((~frame[paredu].isin([0.0, 1.0])).any(axis=1).sum()) == 2546
    result = regression_adjustment_att(
        frame, "X1MTHEFF_binary", "X4EVRATNDCLG", covariates,
        cluster_col="_school_id", family="gaussian",
    )
    assert "X1PAREDU" in result["reference_coded_covariates"]
    assert result["n_parameters"] == 21
    assert np.isfinite(result["att"]) and result["se"] > 0
