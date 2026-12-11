"""Phase 1h H19(a) / J3: the certified regression_adjustment_ate helper.

The 1g ITR cell's generated code called
analysis_helpers.regression_adjustment_ate, which did not exist ("module
'analysis_helpers' has no attribute 'regression_adjustment_ate'"); the
causal-regression-adjustment skill only showed the function as implementation
guidance. These tests certify the real helper against the skill's documented
signature and against the 1g ITR cell's recorded analytic input + recorded
research spec, so the generated call resolves and returns a finite,
g-computation regression-adjusted ATE with an SE and CI.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers as ah

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "methodology" / "causal-regression-adjustment" / "SKILL.md"
ITR_CELL = ROOT / "output" / "p1g_smoke_rev2_x1mtheff_itr_r1"
ITR_SPEC = ROOT / "runs" / "fixtures" / "spec_x1mtheff_itr.json"

MISSING_LABELS = {
    "Unit non-response", "Missing", "Item legitimate skip/NA",
    "Not administered", "Data suppressed", "Component not applicable",
}


def _skill_signature() -> list[str]:
    text = SKILL.read_text(encoding="utf-8")
    match = re.search(r"```python\n(def regression_adjustment_ate\(.*?\) -> dict: \.\.\.)",
                      text, re.DOTALL)
    assert match, "the skill no longer shows the regression_adjustment_ate signature"
    node = ast.parse(match.group(1)).body[0]
    return [arg.arg for arg in node.args.args]


def test_helper_name_and_signature_match_the_skill():
    assert hasattr(ah, "regression_adjustment_ate")
    helper = ah.regression_adjustment_ate
    assert callable(helper)
    skill_params = _skill_signature()
    assert skill_params[:6] == ["df", "treatment_col", "outcome_col",
                                "covariates", "cluster_col", "family"]
    helper_params = list(inspect.signature(helper).parameters)
    assert helper_params[:6] == skill_params[:6]
    defaults = inspect.signature(helper).parameters
    assert defaults["family"].default == "gaussian"
    assert defaults["cluster_col"].default is None
    doc = inspect.getdoc(helper) or ""
    for key in ("ate", "ci_lower", "ci_upper", "cluster_se_method",
                "model_diagnostics", "outcome_model_r2",
                "residual_normality_p"):
        assert key in doc, key


def test_generated_itr_call_signature_resolves():
    response = ITR_CELL / "prompts" / "analyst" / "cycle_2" / "response_raw.txt"
    if not response.exists():
        pytest.skip("recorded 1g ITR analyst response is not present")
    text = response.read_text(encoding="utf-8")
    assert "analysis_helpers.regression_adjustment_ate(" in text
    kwargs = set(re.findall(
        r"\b(treatment_col|outcome_col|covariates|cluster_col|family)\s*=", text))
    assert kwargs == {"treatment_col", "outcome_col", "covariates",
                      "cluster_col", "family"}
    assert hasattr(ah, "regression_adjustment_ate")


def _itr_analytic_frame() -> tuple[pd.DataFrame, list[str], float]:
    """The ITR analytic sample with the recorded spec's operationalization."""
    run = pd.read_csv(ITR_CELL / "analytic_input.csv", low_memory=False)
    spec = json.loads(ITR_SPEC.read_text(encoding="utf-8"))
    assert spec["treatment"]["variable"] == "X1MTHEFF"
    assert spec["treatment"]["operationalization"] == "median_split_binary"
    assert spec["outcome"]["variable"] == "X4EVRATNDCLG"

    observed = pd.to_numeric(run["X1MTHEFF"], errors="coerce").mask(
        lambda values: values.isin([-9.0, -8.0, -7.0]))
    median = float(observed.median())
    treatment = (observed > median).astype(float)
    treatment[observed.isna()] = np.nan

    outcome = run["X4EVRATNDCLG"].astype("string").str.strip().map(
        {"Yes": 1.0, "No": 0.0})

    numeric = pd.DataFrame({
        "X1SES": pd.to_numeric(run["X1SES"], errors="coerce").mask(
            lambda values: values.isin([-9.0, -8.0])),
        "X1TXMTSCOR": pd.to_numeric(run["X1TXMTSCOR"], errors="coerce").mask(
            lambda values: values.isin([-9.0, -8.0])),
    })
    categorical = pd.DataFrame({
        column: run[column].astype("string").str.strip().mask(
            lambda values: values.isin(MISSING_LABELS))
        for column in ("X1SEX", "X1RACE", "X1PAREDU", "X1LOCALE", "X1CONTROL")
    })
    frame = pd.concat([numeric, categorical], axis=1)
    frame = pd.get_dummies(
        frame,
        columns=["X1SEX", "X1RACE", "X1PAREDU", "X1LOCALE", "X1CONTROL"],
        drop_first=True, dtype=float,
    )
    frame["__T__"] = treatment
    frame["__y__"] = outcome
    covariates = [column for column in frame.columns
                  if column not in ("__T__", "__y__")]
    frame = frame.dropna(subset=["__T__", "__y__"] + covariates).reset_index(drop=True)
    return frame, covariates, median


@pytest.mark.skipif(not ITR_CELL.exists(), reason="recorded 1g ITR cell is not present")
def test_itr_recorded_input_gives_a_finite_gcomputation_ate():
    frame, covariates, median = _itr_analytic_frame()
    assert frame["__T__"].nunique() == 2
    assert len(frame) > 1000

    result = ah.regression_adjustment_ate(
        frame,
        treatment_col="__T__",
        outcome_col="__y__",
        covariates=covariates,
        cluster_col=None,
        family="gaussian",
    )
    print("ITR regression-adjusted ATE:", result["ate"],
          "se:", result["se"],
          "ci:", result["ci_lower"], result["ci_upper"],
          "n:", result["n"], "median X1MTHEFF:", median)
    assert np.isfinite(result["ate"]) and np.isfinite(result["se"])
    assert np.isfinite(result["ci_lower"]) and np.isfinite(result["ci_upper"])
    assert result["se"] > 0.0
    assert result["ci_lower"] < result["ate"] < result["ci_upper"]
    assert result["n"] == len(frame)
    assert result["n_treated"] + result["n_control"] == result["n"]
    assert result["n_treated"] > 0 and result["n_control"] > 0
    assert result["cluster_se_method"] == "hc3"
    assert result["estimand"].startswith("ATE")
    assert np.isfinite(result["model_diagnostics"]["outcome_model_r2"])
    assert abs(result["ate"]) < 0.5
    assert 0.0 < result["ate"] < 0.05
    assert result["ci_lower"] > 0.0

    binomial = ah.regression_adjustment_ate(
        frame, treatment_col="__T__", outcome_col="__y__",
        covariates=covariates, cluster_col=None, family="binomial")
    assert np.isfinite(binomial["ate"]) and binomial["se"] > 0.0
    assert binomial["ci_lower"] < binomial["ate"] < binomial["ci_upper"]
    assert binomial["link"] == "logit"
    assert np.isfinite(binomial["link_scale_coefficient"])


@pytest.mark.skipif(not ITR_CELL.exists(), reason="recorded 1g ITR cell is not present")
def test_itr_cluster_robust_path_is_finite():
    frame, covariates, _median = _itr_analytic_frame()
    clusters = (frame.index.to_series() % 37).astype(int).to_numpy()
    frame = frame.copy()
    frame["__cluster__"] = clusters
    result = ah.regression_adjustment_ate(
        frame, treatment_col="__T__", outcome_col="__y__",
        covariates=covariates, cluster_col="__cluster__", family="gaussian")
    assert result["cluster_se_method"] == "cluster_robust"
    assert np.isfinite(result["se"]) and result["se"] > 0.0
    assert np.isfinite(result["ci_lower"]) and np.isfinite(result["ci_upper"])


def _small_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 300
    treatment = rng.integers(0, 2, n)
    x1 = rng.normal(size=n)
    outcome = 0.2 + 0.5 * treatment + 0.3 * x1 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"t": treatment.astype(float), "y": outcome, "x1": x1})


def _small_binary_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 600
    treatment = rng.integers(0, 2, n)
    x1 = rng.normal(size=n)
    probability = 1.0 / (1.0 + np.exp(-(-1.0 + 0.6 * treatment + 0.4 * x1)))
    outcome = (rng.random(n) < probability).astype(float)
    return pd.DataFrame({"t": treatment.astype(float), "y": outcome, "x1": x1})


def test_helper_is_deterministic_and_reports_positive_se():
    frame = _small_frame()
    first = ah.regression_adjustment_ate(frame, "t", "y", ["x1"])
    second = ah.regression_adjustment_ate(frame, "t", "y", ["x1"])
    assert first["ate"] == second["ate"]
    assert first["se"] == second["se"]
    assert (first["ci_lower"], first["ci_upper"]) == (
        second["ci_lower"], second["ci_upper"])
    assert 0.3 < first["ate"] < 0.7
    assert first["se"] > 0.0


def test_binomial_family_returns_risk_difference_with_positive_se():
    frame = _small_binary_frame()
    result = ah.regression_adjustment_ate(frame, "t", "y", ["x1"],
                                          family="binomial")
    assert -1.0 < result["ate"] < 1.0
    assert result["se"] > 0.0
    assert result["ci_lower"] < result["ate"] < result["ci_upper"]
    assert result["link"] == "logit"


def test_missing_column_fails_closed_with_its_name():
    frame = _small_frame()
    with pytest.raises(ValueError, match="column 'absent_covariate' is absent"):
        ah.regression_adjustment_ate(frame, "t", "y", ["absent_covariate"])


def test_requested_missing_cluster_column_is_not_silently_unclustered():
    frame = _small_frame()
    with pytest.raises(ValueError, match="silent substitute"):
        ah.regression_adjustment_ate(frame, "t", "y", ["x1"],
                                     cluster_col="absent_cluster")


def test_non_binary_treatment_fails_closed():
    frame = _small_frame()
    frame["t"] = frame["t"] * 2.0 + 1.0
    with pytest.raises(ValueError, match="must be binary"):
        ah.regression_adjustment_ate(frame, "t", "y", ["x1"])


def test_non_numeric_covariate_fails_closed():
    frame = _small_frame()
    frame["x_text"] = "not-a-number"
    with pytest.raises(ValueError, match="non-numeric"):
        ah.regression_adjustment_ate(frame, "t", "y", ["x_text"])


def test_unknown_family_fails_closed():
    frame = _small_frame()
    with pytest.raises(ValueError, match="family must be"):
        ah.regression_adjustment_ate(frame, "t", "y", ["x1"], family="poisson")
