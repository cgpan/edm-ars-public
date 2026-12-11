"""PHASE1I I13 (K2): the certified regression-adjustment ATT helper.

The production-path test runs the shipped helper on x4college's own recorded
analysis_frame.csv (output/p1h_smoke_r2_x1mtheff_x4college_r1), with the
recorded research spec's primary adjustment set and the production reference
coding. It must reproduce the owner's independent recompute: ATT .0338 with a
cluster-robust SE of about .007 (925 school clusters, 21 of 21 parameters).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
X4COLLEGE = OUTPUT = REPO / "output" / "p1h_smoke_r2_x1mtheff_x4college_r1"

TREATMENT = "X1MTHEFF_binary"
OUTCOME = "X4EVRATNDCLG"
CLUSTER = "_school_id"
#: The recorded spec's primary adjustment set for M1 (the K2 recompute's model:
#: 7 covariates, reference-coded, 21 parameters with intercept and treatment).
ADJUSTMENT = [
    "X1SES",
    "X1TXMTSCOR",
    "X1SEX",
    "X1RACE",
    "X1PAREDU",
    "X1LOCALE",
    "X1CONTROL",
]
DUMMY_PREFIXES = ("X1SEX_", "X1RACE_", "X1PAREDU_", "X1LOCALE_", "X1CONTROL_")
PROTECTED = (TREATMENT, OUTCOME, "_split", CLUSTER)


@pytest.fixture(scope="module")
def x4college_frame() -> pd.DataFrame:
    path = X4COLLEGE / "analysis_frame.csv"
    if not path.exists():
        pytest.skip("round-2 x4college cell is not in this checkout")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def x4college_coded(x4college_frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    from src.collinearity import reference_code_frame

    spec = json.loads((X4COLLEGE / "research_spec.json").read_text(encoding="utf-8"))
    spec = dict(spec)
    spec["adjustment_set"] = list(ADJUSTMENT)
    for key in (
        "sensitivity_adjustment_set",
        "rule_covariates",
        "heterogeneity_subgroups",
        "subgroup_of_interest_for_m5",
        "predictor_set",
    ):
        spec.pop(key, None)
    coded, record = reference_code_frame(
        x4college_frame, spec=spec, protected=PROTECTED
    )
    covariates = ["X1SES", "X1TXMTSCOR"] + [
        column for column in coded.columns if column.startswith(DUMMY_PREFIXES)
    ]
    return coded, covariates, record


class TestTheCertifiedAtt:
    def test_reproduces_the_k2_recompute_on_the_recorded_frame(
        self, x4college_frame: pd.DataFrame, x4college_coded
    ) -> None:
        from src.analysis_helpers import regression_adjustment_att

        coded, covariates, record = x4college_coded
        assert record["rank_deficient"] is False
        # 19 covariates + treatment + intercept = 21 of 21 parameters.
        assert len(covariates) == 19
        result = regression_adjustment_att(
            coded,
            TREATMENT,
            OUTCOME,
            covariates,
            cluster_col=CLUSTER,
            family="gaussian",
        )
        assert result["att"] == pytest.approx(0.033815, abs=5e-4)
        assert result["se"] == pytest.approx(0.006793, abs=5e-4)
        assert result["n_parameters"] == 21
        assert result["n"] == 13925
        assert result["n_treated"] == 8247
        assert result["n_control"] == 5678
        assert result["cluster_se_method"] == "cluster_robust"
        assert result["ci_lower"] == pytest.approx(0.020501, abs=5e-4)
        assert result["ci_upper"] == pytest.approx(0.047129, abs=5e-4)
        assert result["ci_lower"] > 0.0
        assert result["att"] == pytest.approx(result["att_coefficient"], abs=1e-9)
        assert "ATT" in result["estimand"]

    def test_the_att_is_not_the_broken_printed_se(self, x4college_coded) -> None:
        """K2: the printed SE was .119, about 17x the certified .0068."""
        from src.analysis_helpers import regression_adjustment_att

        coded, covariates, _record = x4college_coded
        result = regression_adjustment_att(
            coded,
            TREATMENT,
            OUTCOME,
            covariates,
            cluster_col=CLUSTER,
            family="gaussian",
        )
        assert result["se"] < 0.119 / 5.0

    def test_the_cluster_bootstrap_agrees_with_the_cluster_robust_interval(
        self, x4college_coded
    ) -> None:
        from src.analysis_helpers import regression_adjustment_att

        coded, covariates, _record = x4college_coded
        analytic = regression_adjustment_att(
            coded, TREATMENT, OUTCOME, covariates, cluster_col=CLUSTER, family="gaussian"
        )
        boot = regression_adjustment_att(
            coded,
            TREATMENT,
            OUTCOME,
            covariates,
            cluster_col=CLUSTER,
            family="gaussian",
            cluster_bootstrap=100,
        )
        assert boot["cluster_se_method"] == "cluster_bootstrap"
        assert boot["att"] == pytest.approx(analytic["att"])
        assert boot["se"] == pytest.approx(analytic["se"], rel=0.35)
        assert boot["ci_lower"] <= boot["att"] <= boot["ci_upper"]

    def test_the_logit_path_returns_a_risk_difference(self, x4college_coded) -> None:
        from src.analysis_helpers import regression_adjustment_att

        coded, covariates, _record = x4college_coded
        result = regression_adjustment_att(
            coded, TREATMENT, OUTCOME, covariates, cluster_col=CLUSTER, family="binomial"
        )
        # A risk difference near the linear-probability value, not a .166
        # log-odds coefficient.
        assert 0.02 < result["att"] < 0.05
        assert result["link"] == "logit"
        assert result["se"] > 0.0
        assert result["ci_lower"] < result["att"] < result["ci_upper"]


class TestFailClosed:
    def test_a_rank_deficient_design_is_refused_and_named(
        self, x4college_frame: pd.DataFrame
    ) -> None:
        from src.analysis_helpers import regression_adjustment_att

        # Until the fix trial's repair 2 (2026-11-10, owner-approved) this test
        # passed the recorded frame's raw dummy columns alone. Its X1PAREDU
        # group holds imputed fractions in 2,546 rows; the helper's reference
        # coding took only 0/1 groups, skipped that one, and the design was
        # refused. The helper now codes a group whose rows all sum to one, so
        # that frame is full rank (tests/test_phase1j_trial_rank.py pins it).
        # The refusal is pinned here on a design that is rank-deficient under
        # any coding: a covariate that is an exact copy of another.
        frame = x4college_frame.copy()
        frame["X1SES_copy"] = frame["X1SES"]
        covariates = ["X1SES", "X1TXMTSCOR", "X1SES_copy"] + [
            column
            for column in frame.columns
            if column.startswith(DUMMY_PREFIXES)
        ]
        with pytest.raises(ValueError, match="rank-deficient"):
            regression_adjustment_att(
                frame,
                TREATMENT,
                OUTCOME,
                covariates,
                cluster_col=CLUSTER,
                family="gaussian",
            )
        # The message names a concrete dependent column.
        with pytest.raises(ValueError) as refusal:
            regression_adjustment_att(
                frame, TREATMENT, OUTCOME, covariates, cluster_col=CLUSTER
            )
        assert "add nothing" in str(refusal.value)

    def test_a_missing_cluster_column_is_never_silently_unclustered(
        self, x4college_coded
    ) -> None:
        from src.analysis_helpers import regression_adjustment_att

        coded, covariates, _record = x4college_coded
        with pytest.raises(ValueError, match="cluster_col"):
            regression_adjustment_att(
                coded, TREATMENT, OUTCOME, covariates, cluster_col="no_such_cluster"
            )

    def test_a_non_binary_treatment_is_an_error(self, x4college_coded) -> None:
        from src.analysis_helpers import regression_adjustment_att

        coded, covariates, _record = x4college_coded
        broken = coded.copy()
        broken[TREATMENT] = 2.0
        with pytest.raises(ValueError, match="binary"):
            regression_adjustment_att(broken, TREATMENT, OUTCOME, covariates)

def test_the_skill_points_to_the_helper() -> None:
    """K2 acceptance: the skill generated code reads names the ATT helper."""
    skill = (
        REPO / "skills" / "methodology" / "causal-regression-adjustment" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "regression_adjustment_att(" in skill
    assert "never hand-roll M1" in skill
    assert "marginal standardization over the treated" in skill.lower()
