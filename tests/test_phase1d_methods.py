"""Phase 1d section 4 — methods helpers and deterministic methods checker.

Covers the deliverable contract:
* subgroup metrics with n_positive / bootstrap CI / not-estimable rule (F19);
* certified SHAP helper for (n, p, 2) and list output (F23);
* Brier skill score and train-only recalibration (F21);
* train-only preprocessing helpers (section 4.4);
* imbalance parity parameters (F20);
* BRR replicate-weight inference and weighted sensitivity (F22);
* run_methods_checks finding codes, positive and negative;
* the methods_quality extension that feeds the same facts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers as ah
from src.methods_checks import DEFAULT_CONFIG, SEVERITY, run_methods_checks
from src.methods_quality import (
    assess_run,
    detect_class_weight_usage,
    detect_preprocessing_scope,
    prediction_methods_facts,
    read_generated_code,
    sample_accounting_facts,
)

REPO_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# fixture helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_run(
    tmp_path: Path,
    *,
    results: dict | None = None,
    data_report: dict | None = None,
    spec: dict | None = None,
    paper_tex: str | None = None,
    data_engineer_code: str = "",
    analyst_code: str = "",
    helper_code: str | None = None,
) -> Path:
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    _write_json(run / "results.json", results if results is not None else {})
    _write_json(
        run / "data_report.json",
        data_report
        if data_report is not None
        else {
            "dataset": "hsls09_public",
            "is_imbalanced": True,
            "analytic_n": 1000,
            "n_train": 800,
            "n_test": 200,
            "class_balance": {
                "class_1": 0.1,
                "class_0": 0.9,
                "n_1": 100,
                "n_0": 900,
            },
        },
    )
    _write_json(
        run / "research_spec.json",
        spec if spec is not None else {"task_type": "prediction"},
    )
    if paper_tex is not None:
        (run / "paper.tex").write_text(paper_tex, encoding="utf-8")
    if data_engineer_code:
        (run / "data_engineer_generated.py").write_text(
            data_engineer_code, encoding="utf-8"
        )
    if analyst_code:
        prompt_dir = run / "prompts" / "analyst" / "cycle_0"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / "response_raw.txt").write_text(analyst_code, encoding="utf-8")
    if helper_code is not None:
        (run / "analysis_helpers.py").write_text(helper_code, encoding="utf-8")
    return run


def _codes(report: dict) -> list[str]:
    return [finding["code"] for finding in report["findings"]]


def _two_class(n: int = 400, signal: float = 2.0, seed: int = 0):
    rng = np.random.RandomState(seed)
    latent = rng.randn(n)
    y = (latent + rng.randn(n) * 0.3 > 0).astype(int)
    prob = 1.0 / (1.0 + np.exp(-(signal * latent)))
    return y, prob


# ---------------------------------------------------------------------------
# certified SHAP helper (F23)
# ---------------------------------------------------------------------------


def _deterministic_values(n: int, p: int, classes: int) -> np.ndarray:
    values = np.arange(n * p * classes, dtype=float).reshape(n, p, classes)
    return values / 1000.0


class _Array3DExplainer:
    """Mimics shap >= 0.45 binary-forest output: (n, p, 2); deterministic."""

    def shap_values(self, X) -> np.ndarray:
        n, p = np.asarray(X).shape
        return _deterministic_values(n, p, 2)


class _ListExplainer:
    def shap_values(self, X) -> list[np.ndarray]:
        n, p = np.asarray(X).shape
        values = _deterministic_values(n, p, 2)
        return [values[:, :, 0], values[:, :, 1]]


class _Legacy3DExplainer:
    def shap_values(self, X) -> np.ndarray:
        n, p = np.asarray(X).shape
        values = _deterministic_values(n, p, 2)
        return np.stack([values[:, :, 0], values[:, :, 1]], axis=0)


class _ExplanationLike:
    def __init__(self, values) -> None:
        self.values = values


class _ExplanationExplainer:
    def __init__(self, values) -> None:
        self.values = values

    def shap_values(self, X):
        return _ExplanationLike(self.values)


class TestCertifiedShap:
    def test_n_p_2_array_returns_positive_class_2d(self) -> None:
        X = pd.DataFrame(np.random.RandomState(1).randn(20, 3))
        explainer = _Array3DExplainer()
        raw = explainer.shap_values(X.values)
        out = ah.safe_shap_values(explainer, X)
        assert out.shape == (20, 3)
        np.testing.assert_allclose(out, raw[:, :, 1])

    def test_list_output_uses_positive_class(self) -> None:
        X = pd.DataFrame(np.random.RandomState(2).randn(10, 4))
        explainer = _ListExplainer()
        raw = explainer.shap_values(X.values)
        out = ah.safe_shap_values(explainer, X)
        np.testing.assert_allclose(out, raw[1])

    def test_legacy_2_n_p_orientation(self) -> None:
        X = pd.DataFrame(np.random.RandomState(3).randn(12, 4))
        explainer = _Legacy3DExplainer()
        raw = explainer.shap_values(X.values)
        out = ah.safe_shap_values(explainer, X)
        assert out.shape == (12, 4)
        np.testing.assert_allclose(out, raw[1])

    def test_explanation_object(self) -> None:
        X = pd.DataFrame(np.random.RandomState(4).randn(6, 2))
        values = np.random.RandomState(5).randn(6, 2, 2)
        out = ah.safe_shap_values(_ExplanationExplainer(values), X)
        np.testing.assert_allclose(out, values[:, :, 1])

    def test_one_dimensional_output_becomes_one_row(self) -> None:
        X = pd.DataFrame(np.random.RandomState(6).randn(1, 3))
        out = ah.safe_shap_values(_ExplanationExplainer(np.arange(3.0)), X)
        assert out.shape == (1, 3)

    def test_multiclass_3d_array_raises_clear_error(self) -> None:
        X = pd.DataFrame(np.random.RandomState(7).randn(5, 2))
        values = np.random.RandomState(8).randn(5, 2, 3)
        with pytest.raises(ValueError, match="3-D array"):
            ah.safe_shap_values(_ExplanationExplainer(values), X)


# ---------------------------------------------------------------------------
# subgroup uncertainty (F19)
# ---------------------------------------------------------------------------


class TestSubgroupMetrics:
    def test_reports_n_n_positive_and_interval(self) -> None:
        y, prob = _two_class(400)
        groups = np.array(["A"] * 200 + ["B"] * 200)
        out = ah.subgroup_metrics(y, prob, groups, n_boot=200, random_state=42)
        assert out["metric_name"] == "auc"
        assert set(out["groups"]) == {"A", "B"}
        cell = out["groups"]["A"]
        assert cell["n"] == 200
        assert cell["n_positive"] == int(y[:200].sum())
        assert cell["estimable"] is True
        assert cell["auc_ci_lower"] <= cell["auc"] <= cell["auc_ci_upper"]
        assert cell["ci_method"] == "bootstrap"

    def test_cluster_aware_interval(self) -> None:
        y, prob = _two_class(300)
        groups = np.repeat(["A", "B"], 150)
        clusters = np.repeat(np.arange(15), 20)
        out = ah.subgroup_metrics(
            y, prob, groups, cluster_ids=clusters, n_boot=100, random_state=42
        )
        assert out["ci_method"] == "cluster_bootstrap"
        assert out["groups"]["A"]["ci_method"] == "cluster_bootstrap"

    def test_few_positive_cases_is_not_estimable(self) -> None:
        rng = np.random.RandomState(9)
        y = np.array([0] * 95 + [1] * 5)
        prob = rng.rand(100)
        groups = np.array(["tiny"] * 20 + ["large"] * 80)
        out = ah.subgroup_metrics(y, prob, groups, n_boot=100)
        tiny = out["groups"]["tiny"]
        assert tiny["n_positive"] == 0
        assert tiny["estimable"] is False
        assert tiny["metric"] is None
        assert "not estimable" in tiny["reason"]

    def test_missing_group_labels_are_excluded_and_counted(self) -> None:
        y, prob = _two_class(100)
        groups = np.array(["A"] * 50 + [None] * 50, dtype=object)
        out = ah.subgroup_metrics(y, prob, groups, n_boot=50)
        assert out["n_excluded_missing_group"] == 50
        assert set(out["groups"]) == {"A"}

    def test_regression_mode_reports_rmse(self) -> None:
        rng = np.random.RandomState(10)
        y = rng.randn(200)
        pred = y + rng.randn(200) * 0.1
        groups = np.repeat(["A", "B"], 100)
        out = ah.subgroup_metrics(y, pred, groups, is_classification=False, n_boot=50)
        assert out["metric_name"] == "rmse"
        assert out["groups"]["A"]["rmse"] >= 0.0
        assert out["groups"]["A"]["n_positive"] is None


class TestSubgroupDifferenceCi:
    def test_clear_difference_permits_claim(self) -> None:
        rng = np.random.RandomState(11)
        n = 300
        # Group A: an informative score (AUC about .9); group B: noise (AUC about .5).
        latent_a = rng.randn(n)
        y_a = (latent_a > 0).astype(int)
        prob_a = 1.0 / (1.0 + np.exp(-3.0 * latent_a))
        y_b = rng.randint(0, 2, n)
        prob_b = rng.rand(n)
        y = np.concatenate([y_a, y_b])
        prob = np.concatenate([prob_a, prob_b])
        pre = np.array(["A"] * n + ["B"] * n)
        out = ah.subgroup_difference_ci(y, prob, pre, "A", "B", n_boot=300)
        assert out["estimable"] is True
        assert out["difference"] > 0.1
        assert out["claim_permitted"] is True
        assert out["ci_lower"] > 0

    def test_identical_groups_do_not_permit_claim(self) -> None:
        y, prob = _two_class(400)
        groups = np.repeat(["A", "B"], 200)
        prob = np.concatenate([prob[:200], prob[:200]])
        y = np.concatenate([y[:200], y[:200]])
        out = ah.subgroup_difference_ci(y, prob, groups, "A", "B", n_boot=100)
        assert abs(out["difference"]) < 1e-9
        assert out["claim_permitted"] is False

    def test_not_estimable_cell_blocks_the_comparison(self) -> None:
        rng = np.random.RandomState(12)
        y = np.array([0] * 90 + [1] * 10)
        prob = rng.rand(100)
        groups = np.array(["rare"] * 20 + ["big"] * 80)
        out = ah.subgroup_difference_ci(y, prob, groups, "rare", "big", n_boot=50)
        assert out["estimable"] is False
        assert out["difference"] is None
        assert out["claim_permitted"] is False

    def test_unknown_group_raises(self) -> None:
        y, prob = _two_class(100)
        groups = np.array(["A"] * 100)
        with pytest.raises(ValueError):
            ah.subgroup_difference_ci(y, prob, groups, "A", "B", n_boot=10)


class TestRunSubgroupAnalysisUncertainty:
    def _fixture(self, tmp_path: Path):
        from sklearn.linear_model import LogisticRegression

        rng = np.random.RandomState(13)
        n = 300
        X = pd.DataFrame(rng.randn(n, 2), columns=["f1", "f2"])
        latent = X["f1"].to_numpy()
        y = (latent + rng.randn(n) * 0.2 > 0).astype(int)
        model = LogisticRegression(random_state=42, max_iter=1000).fit(X, y)
        protected = pd.DataFrame(
            {"X1SEX": np.repeat(["Male", "Female"], n // 2)},
            index=range(n),
        )
        path = str(tmp_path / "test_protected.csv")
        protected.to_csv(path, index=False)
        return model, X, y, path

    def test_existing_keys_kept_and_uncertainty_added(self, tmp_path: Path) -> None:
        model, X, y, path = self._fixture(tmp_path)
        cluster_ids = np.repeat(np.arange(30), 10)
        out = ah.run_subgroup_analysis(
            model, X, y, path, ["X1SEX"], is_classification=True,
            cluster_ids=cluster_ids, n_boot=50,
        )
        for cell in out["X1SEX"].values():
            assert "auc" in cell and "n" in cell
            assert "n_positive" in cell
            assert "estimable" in cell
            assert cell["ci_method"] == "cluster_bootstrap"
            assert cell["auc_ci_lower"] <= cell["auc"] <= cell["auc_ci_upper"]

    def test_not_estimable_cell_is_disclosed(self, tmp_path: Path) -> None:
        from sklearn.linear_model import LogisticRegression

        rng = np.random.RandomState(14)
        n = 200
        X = pd.DataFrame(rng.randn(n, 2), columns=["f1", "f2"])
        y = np.zeros(n, dtype=int)
        y[:5] = 1
        model = LogisticRegression(random_state=42, max_iter=1000).fit(X, y)
        protected = pd.DataFrame(
            {"X1SEX": ["rare"] * 20 + ["common"] * 180}, index=range(n)
        )
        path = str(tmp_path / "test_protected.csv")
        protected.to_csv(path, index=False)
        warnings: list[str] = []
        out = ah.run_subgroup_analysis(
            model, X, y, path, ["X1SEX"], True, warnings, n_boot=20
        )
        rare = out["X1SEX"]["rare"]
        assert rare["estimable"] is False
        assert rare["auc_ci_lower"] is None
        assert any("NOT ESTIMABLE" in w for w in warnings)


# ---------------------------------------------------------------------------
# calibration (F21)
# ---------------------------------------------------------------------------


class TestCalibrationHelpers:
    def test_brier_skill_score_perfect_is_one(self) -> None:
        y = np.array([0, 1, 0, 1, 1])
        out = ah.brier_skill_score(y, y.astype(float))
        assert out["brier"] == pytest.approx(0.0, abs=1e-9)
        assert out["brier_skill_score"] == pytest.approx(1.0)
        assert out["beats_base_rate"] is True

    def test_base_rate_predictor_scores_zero_skill(self) -> None:
        y = np.array([0] * 90 + [1] * 10)
        out = ah.brier_skill_score(y, np.full(100, 0.1))
        assert out["brier_skill_score"] == pytest.approx(0.0, abs=1e-9)

    def test_worse_than_base_rate_is_negative(self) -> None:
        y = np.array([0] * 90 + [1] * 10)
        out = ah.brier_skill_score(y, np.concatenate([np.full(90, 0.9), np.full(10, 0.9)]))
        assert out["brier_skill_score"] < 0
        assert out["beats_base_rate"] is False

    def test_compute_calibration_metrics_keeps_old_keys_and_adds_skill(self) -> None:
        rng = np.random.RandomState(15)
        p = rng.uniform(0.05, 0.95, 1000)
        y = (rng.rand(1000) < p).astype(float)
        out = ah.compute_calibration_metrics(y, p)
        for key in ("brier", "ece", "calibration_slope", "calibration_intercept"):
            assert key in out
        assert "brier_skill_score" in out
        assert "brier_base_rate" in out

    def test_calibrate_probabilities_platt_is_train_only(self) -> None:
        rng = np.random.RandomState(16)
        y_train = (rng.rand(1000) < 0.2).astype(int)
        over = np.clip(0.2 + 0.5 * y_train + rng.randn(1000) * 0.05, 0.01, 0.99)
        y_test = (rng.rand(500) < 0.2).astype(int)
        over_test = np.clip(0.2 + 0.5 * y_test + rng.randn(500) * 0.05, 0.01, 0.99)
        fit = ah.calibrate_probabilities(over, y_train, over_test, method="platt")
        assert fit["fit_scope"] == "train_only"
        assert fit["calibrated"].shape == (500,)
        assert 0.0 <= fit["calibrated"].min() <= fit["calibrated"].max() <= 1.0

    def test_isotonic_calibration_supported(self) -> None:
        rng = np.random.RandomState(17)
        y = rng.randint(0, 2, 500)
        p = np.clip(0.5 + 0.1 * rng.randn(500), 0.01, 0.99)
        fit = ah.calibrate_probabilities(p, y, p, method="isotonic")
        assert fit["method"] == "isotonic"
        assert fit["calibrated"].shape == (500,)

    def test_single_class_training_data_raises(self) -> None:
        with pytest.raises(ValueError, match="single class"):
            ah.calibrate_probabilities(
                np.array([0.2, 0.3]), np.array([0, 0]), np.array([0.2])
            )

    def test_calibration_report_returns_raw_and_calibrated(self) -> None:
        rng = np.random.RandomState(18)
        y_train = (rng.rand(800) < 0.15).astype(int)
        p_train = np.clip(0.15 + 0.4 * y_train + rng.randn(800) * 0.05, 0.01, 0.99)
        y_test = (rng.rand(200) < 0.15).astype(int)
        p_test = np.clip(0.15 + 0.4 * y_test + rng.randn(200) * 0.05, 0.01, 0.99)
        out = ah.calibration_report(
            y_test, p_test, y_train=y_train, y_prob_train=p_train,
            class_weights_used=True,
        )
        assert out["calibrated"] is not None
        assert out["fit_scope"] == "train_only"
        assert out["raw"]["brier_skill_score"] is not None
        assert out["calibrated"]["brier_skill_score"] is not None

    def test_report_without_training_probs_recommends_recalibration(self) -> None:
        y, prob = _two_class(300)
        out = ah.calibration_report(y, prob, class_weights_used=True)
        assert out["calibrated"] is None
        assert out["recalibration_recommended"] is True


# ---------------------------------------------------------------------------
# train-only preprocessing
# ---------------------------------------------------------------------------


class TestTrainOnlyPreprocessing:
    def test_imputer_uses_train_median_not_test(self) -> None:
        train = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [0.0, 1.0, 2.0]})
        test = pd.DataFrame({"a": [np.nan, 100.0], "b": [3.0, 4.0]})
        train_out, test_out, report = ah.fit_imputer(train, test)
        assert report["fit_scope"] == "train_only"
        assert test_out["a"].iloc[0] == pytest.approx(1.5)   # train median
        assert test_out["a"].iloc[1] == pytest.approx(100.0)

    def test_scaler_uses_train_parameters(self) -> None:
        train = pd.DataFrame({"a": [0.0, 2.0, 4.0]})
        test = pd.DataFrame({"a": [1000.0]})
        train_out, test_out, report = ah.fit_scaler(train, test, method="standard")
        assert report["fit_scope"] == "train_only"
        assert train_out["a"].mean() == pytest.approx(0.0, abs=1e-9)
        # test 1000 is far above the train mean: positive z-score, not rescaled to 0
        assert test_out["a"].iloc[0] > 10

    def test_iterative_strategy_supported(self) -> None:
        rng = np.random.RandomState(19)
        train = pd.DataFrame(rng.randn(50, 3), columns=list("abc"))
        train.loc[:5, "a"] = np.nan
        test = pd.DataFrame(rng.randn(10, 3), columns=list("abc"))
        _, test_out, report = ah.fit_imputer(train, test, strategy="iterative")
        assert report["fit_scope"] == "train_only"
        assert not test_out.isna().any().any()

    def test_no_shared_columns_raises(self) -> None:
        with pytest.raises(ValueError):
            ah.fit_imputer(pd.DataFrame({"a": [1.0]}), pd.DataFrame({"b": [1.0]}))


# ---------------------------------------------------------------------------
# imbalance parity (F20)
# ---------------------------------------------------------------------------


class TestImbalanceParity:
    def test_scale_pos_weight_is_negatives_over_positives(self) -> None:
        y = np.array([0] * 95 + [1] * 5)
        assert ah.scale_pos_weight(y) == pytest.approx(19.0)

    def test_family_mapping(self) -> None:
        y = np.array([0] * 90 + [1] * 10)
        xgb = ah.imbalance_handling_for_model("XGBoost", y)
        assert xgb["strategy"] == "scale_pos_weight"
        assert xgb["params"]["scale_pos_weight"] == pytest.approx(9.0)
        rf = ah.imbalance_handling_for_model("RandomForest", y)
        assert rf["params"]["class_weight"] == "balanced"
        mlp = ah.imbalance_handling_for_model("MLP", y)
        assert mlp["strategy"] == "sample_weight_or_threshold"

    def test_plan_flags_families_without_mechanism(self) -> None:
        y = np.array([0] * 90 + [1] * 10)
        plan = ah.imbalance_parity_plan(["LogisticRegression", "MLP"], y)
        assert plan["parity"] is False
        assert plan["needs_attention"] == ["MLP"]

    def test_uniform_plan_passes(self) -> None:
        y = np.array([0] * 90 + [1] * 10)
        plan = ah.imbalance_parity_plan(["LogisticRegression", "XGBoost"], y)
        assert plan["parity"] is True


# ---------------------------------------------------------------------------
# BRR replicate weights (F22)
# ---------------------------------------------------------------------------


class TestReplicateWeights:
    def test_replicate_weight_columns_and_missing(self) -> None:
        out = ah.replicate_weight_columns(
            "W1STUDENT", 3, ["W1STUDENT", "W1STUDENT001", "W1STUDENT002"]
        )
        assert out["columns"] == ["W1STUDENT001", "W1STUDENT002", "W1STUDENT003"]
        assert out["missing"] == ["W1STUDENT003"]
        assert out["complete"] is False

    def test_weighted_mean_brr_matches_manual_formula(self) -> None:
        rng = np.random.RandomState(20)
        n = 200
        values = (rng.rand(n) < 0.2).astype(float)
        weights = rng.uniform(1.0, 5.0, n)
        reps = np.stack(
            [weights * (1.0 + 0.1 * rng.randn(n)) for _ in range(20)], axis=1
        )
        out = ah.weighted_mean_brr(values, weights, reps, weight_variable="W1STUDENT")
        manual = float(np.sum(weights * values) / np.sum(weights))
        assert out["estimate"] == pytest.approx(manual)
        theta = [
            float(np.sum(reps[:, r] * values) / np.sum(reps[:, r]))
            for r in range(reps.shape[1])
        ]
        manual_var = float(np.mean((np.array(theta) - manual) ** 2))
        assert out["se"] == pytest.approx(np.sqrt(manual_var))
        assert out["ci_lower"] < out["estimate"] < out["ci_upper"]
        assert out["n_replicates"] == 20
        assert out["method"] == "BRR"

    def test_replicate_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            ah.weighted_mean_brr(
                np.array([1.0, 0.0]), np.array([1.0, 1.0]), np.ones((3, 5))
            )

    def test_weighted_prediction_metrics_reports_both(self) -> None:
        rng = np.random.RandomState(21)
        n = 300
        y = rng.randint(0, 2, n)
        prob = np.clip(0.5 + 0.2 * y + rng.randn(n) * 0.1, 0.01, 0.99)
        weights = rng.uniform(1.0, 5.0, n)
        out = ah.weighted_prediction_metrics(y, prob, weights)
        assert "auc" in out["weighted"] and "auc" in out["unweighted"]
        assert "brier" in out["weighted"]
        assert out["weighted"]["prevalence"] == pytest.approx(
            float(np.sum(weights * y) / np.sum(weights))
        )
        assert out["unweighted"]["prevalence"] == pytest.approx(float(y.mean()))


# ---------------------------------------------------------------------------
# ITR helper argument contract (ITR triage T1)
# ---------------------------------------------------------------------------


class TestItrHelperContracts:
    def _frame(self):
        rng = np.random.RandomState(22)
        n = 300
        return pd.DataFrame(
            {
                "X1": rng.randn(n),
                "X2": rng.randn(n),
                "T": rng.randint(0, 2, n),
                "Y": rng.randint(0, 2, n),
                "S": rng.randint(0, 10, n),
            }
        )

    def test_arrays_and_column_names_agree(self) -> None:
        df = self._frame()
        by_name = ah.itr_dr_pseudo_outcomes(
            df, "T", "Y", ["X1", "X2"], groups=df["S"].values, n_folds=3
        )
        by_array = ah.itr_dr_pseudo_outcomes(
            df, df["T"].values, df["Y"].values, ["X1", "X2"],
            groups=df["S"].values, n_folds=3,
        )
        np.testing.assert_allclose(by_name, by_array)

    def test_policy_value_accepts_arrays(self) -> None:
        df = self._frame()
        out = ah.itr_crossfit_policy_value(
            df, df["T"].values, df["Y"].values, ["X1", "X2"],
            ["X1", "X2"], groups=df["S"].values, n_folds=3, n_boot=50,
        )
        assert isinstance(out["policy_value"], float)

    def test_unknown_column_name_raises_clear_error(self) -> None:
        df = self._frame()
        with pytest.raises(KeyError, match="not a column"):
            ah.itr_dr_pseudo_outcomes(df, "NOPE", "Y", ["X1"])


# ---------------------------------------------------------------------------
# methods checker — positive and negative cases per code
# ---------------------------------------------------------------------------


class TestMissingSubgroupCi:
    def _base_results(self, cell_extra: dict) -> dict:
        return {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "subgroup_performance": {
                "X1SEX": {"Male": {"auc": 0.71, "n": 500, **cell_extra}}
            },
        }

    def test_missing_interval_and_positive_count_flagged(self, tmp_path: Path) -> None:
        run = _make_run(tmp_path, results=self._base_results({}))
        report = run_methods_checks(str(run))
        codes = _codes(report)
        assert "MISSING_SUBGROUP_CI" in codes
        assert "MISSING_SUBGROUP_N_POSITIVE" in codes

    def test_complete_cell_is_clean(self, tmp_path: Path) -> None:
        results = self._base_results(
            {
                "n_positive": 50,
                "auc_ci_lower": 0.68,
                "auc_ci_upper": 0.74,
            }
        )
        run = _make_run(tmp_path, results=results)
        report = run_methods_checks(str(run))
        assert "MISSING_SUBGROUP_CI" not in _codes(report)
        assert "MISSING_SUBGROUP_N_POSITIVE" not in _codes(report)


class TestNotEstimableClaimed:
    def _run(self, tmp_path: Path, *, paper: str | None) -> dict:
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "subgroup_performance": {
                "X1RACE": {
                    "Amer. Indian/Alaska Native, non-Hispanic": {
                        "auc": 0.92,
                        "n": 22,
                    }
                }
            },
        }
        run = _make_run(
            tmp_path,
            results=results,
            paper_tex=paper,
        )
        return run_methods_checks(str(run))

    def test_claim_from_one_positive_cell_flagged(self, tmp_path: Path) -> None:
        report = self._run(
            tmp_path,
            paper=(
                "Discrimination was lower for Black and Hispanic students than "
                "for White and Asian students."
            ),
        )
        assert "NOT_ESTIMABLE_CLAIMED" in _codes(report)

    def test_no_claim_is_clean(self, tmp_path: Path) -> None:
        report = self._run(tmp_path, paper="The model achieved an AUC of 0.70.")
        assert "NOT_ESTIMABLE_CLAIMED" not in _codes(report)


class TestAbsentClassWeight:
    def _run(self, tmp_path: Path, code: str, results: dict | None = None) -> dict:
        run = _make_run(
            tmp_path,
            results=results
            if results is not None
            else {"all_models": {"XGBoost": {"auc": 0.7}}},
            analyst_code=code,
        )
        return run_methods_checks(str(run))

    def test_xgboost_without_scale_pos_weight_flagged(self, tmp_path: Path) -> None:
        code = (
            "import os\n"
            "from xgboost import XGBClassifier\n"
            "model = XGBClassifier(random_state=42, eval_metric='logloss')\n"
        )
        report = self._run(tmp_path, code)
        assert "ABSENT_CLASS_WEIGHT" in _codes(report)
        finding = [f for f in report["findings"] if f["code"] == "ABSENT_CLASS_WEIGHT"][0]
        assert "XGBoost" in finding["message"]

    def test_xgboost_with_scale_pos_weight_clean(self, tmp_path: Path) -> None:
        code = (
            "from xgboost import XGBClassifier\n"
            "model = XGBClassifier(random_state=42, scale_pos_weight=9.0)\n"
        )
        report = self._run(tmp_path, code)
        assert "ABSENT_CLASS_WEIGHT" not in _codes(report)

    def test_effective_smote_is_an_alternative(self, tmp_path: Path) -> None:
        code = (
            "from xgboost import XGBClassifier\n"
            "model = XGBClassifier(random_state=42)\n"
        )
        results = {
            "all_models": {"XGBoost": {"auc": 0.7}},
            "warnings": ["SMOTE applied: smote_applied: true"],
        }
        run = _make_run(tmp_path, results=results, analyst_code=code)
        report = run_methods_checks(str(run))
        assert "ABSENT_CLASS_WEIGHT" not in _codes(report)


class TestCalibrationChecks:
    def test_brier_without_skill_score_flagged(self, tmp_path: Path) -> None:
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "calibration": {"brier": 0.17, "ece": 0.1},
        }
        run = _make_run(tmp_path, results=results)
        report = run_methods_checks(str(run))
        assert "CALIBRATION_NO_SKILL_SCORE" in _codes(report)
        message = [
            f for f in report["findings"] if f["code"] == "CALIBRATION_NO_SKILL_SCORE"
        ][0]["message"]
        assert "base-rate" in message

    def test_skill_score_present_is_clean(self, tmp_path: Path) -> None:
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "calibration": {
                "brier": 0.17,
                "brier_skill_score": -3.1,
                "brier_base_rate": 0.041,
            },
        }
        run = _make_run(tmp_path, results=results)
        assert "CALIBRATION_NO_SKILL_SCORE" not in _codes(
            run_methods_checks(str(run))
        )

    def test_weighted_model_without_recalibration_flagged(self, tmp_path: Path) -> None:
        code = (
            "from sklearn.linear_model import LogisticRegression\n"
            "model = LogisticRegression(class_weight='balanced')\n"
        )
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "calibration": {
                "brier": 0.17,
                "brier_skill_score": -3.1,
                "brier_base_rate": 0.041,
            },
        }
        run = _make_run(tmp_path, results=results, analyst_code=code)
        report = run_methods_checks(str(run))
        assert "CALIBRATION_NOT_RECALIBRATED_WITH_WEIGHTS" in _codes(report)

    def test_recalibrated_block_clears_the_finding(self, tmp_path: Path) -> None:
        code = (
            "from sklearn.linear_model import LogisticRegression\n"
            "model = LogisticRegression(class_weight='balanced')\n"
        )
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "calibration": {
                "brier": 0.17,
                "brier_skill_score": -3.1,
                "brier_base_rate": 0.041,
                "calibrated_brier": 0.04,
                "calibration_method": "platt",
            },
        }
        run = _make_run(tmp_path, results=results, analyst_code=code)
        assert "CALIBRATION_NOT_RECALIBRATED_WITH_WEIGHTS" not in _codes(
            run_methods_checks(str(run))
        )


class TestPreprocessingScope:
    def test_fit_before_split_flagged(self, tmp_path: Path) -> None:
        code = (
            "import pandas as pd\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "df = pd.read_csv('analytic_input.csv')\n"
            "scaler = StandardScaler()\n"
            "X = scaler.fit_transform(df[['X1SES']])\n"
            "from sklearn.model_selection import train_test_split\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, df['Y'])\n"
        )
        run = _make_run(tmp_path, data_engineer_code=code)
        report = run_methods_checks(str(run))
        assert "PREPROCESSING_FIT_ON_FULL_DATA" in _codes(report)
        assert report["counts"]["critical"] >= 1

    def test_fit_after_split_on_train_is_clean(self, tmp_path: Path) -> None:
        code = (
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "df = pd.read_csv('analytic_input.csv')\n"
            "train, test = train_test_split(df)\n"
            "scaler = StandardScaler()\n"
            "train[['X1SES']] = scaler.fit_transform(train[['X1SES']])\n"
            "test[['X1SES']] = scaler.transform(test[['X1SES']])\n"
        )
        run = _make_run(tmp_path, data_engineer_code=code)
        assert "PREPROCESSING_FIT_ON_FULL_DATA" not in _codes(
            run_methods_checks(str(run))
        )


class TestShapArrayShape:
    def test_raw_shap_call_flagged(self, tmp_path: Path) -> None:
        code = (
            "import shap\n"
            "explainer = shap.TreeExplainer(model)\n"
            "values = explainer.shap_values(X)\n"
        )
        run = _make_run(
            tmp_path,
            results={"all_models": {"RandomForest": {"auc": 0.7}}},
            analyst_code=code,
        )
        report = run_methods_checks(str(run))
        assert "SHAP_ARRAY_SHAPE_UNHANDLED" in _codes(report)

    def test_certified_helper_in_new_copy_is_clean(self, tmp_path: Path) -> None:
        code = (
            "import shap\n"
            "import analysis_helpers\n"
            "explainer = shap.TreeExplainer(model)\n"
            "values = analysis_helpers.safe_shap_values(explainer, X)\n"
        )
        helper = (
            "# copy of analysis_helpers with the 3-D branch\n"
            "def safe_shap_values(explainer, X):\n"
            "    arr = explainer.shap_values(X)\n"
            "    if arr.ndim == 3:\n"
            "        arr = arr[:, :, 1]\n"
            "    return arr\n"
        )
        run = _make_run(
            tmp_path,
            results={"all_models": {"RandomForest": {"auc": 0.7}}},
            analyst_code=code,
            helper_code=helper,
        )
        report = run_methods_checks(str(run))
        assert "SHAP_ARRAY_SHAPE_UNHANDLED" not in _codes(report)

    def test_old_helper_copy_with_recorded_failure_flagged(self, tmp_path: Path) -> None:
        code = (
            "import shap\n"
            "import analysis_helpers\n"
            "from sklearn.ensemble import RandomForestClassifier\n"
            "model = RandomForestClassifier(class_weight='balanced')\n"
            "explainer = shap.TreeExplainer(model)\n"
            "values = analysis_helpers.safe_shap_values(explainer, X)\n"
        )
        helper = (
            "def safe_shap_values(explainer, X):\n"
            "    return explainer.shap_values(X)\n"
        )
        results = {
            "all_models": {"RandomForest": {"auc": 0.7}},
            "errors": [
                "SHAP analysis failed: only integer scalar arrays can be "
                "converted to a scalar index"
            ],
        }
        run = _make_run(
            tmp_path, results=results, analyst_code=code, helper_code=helper
        )
        report = run_methods_checks(str(run))
        assert "SHAP_ARRAY_SHAPE_UNHANDLED" in _codes(report)


class TestSampleAccounting:
    def test_analytic_n_mismatch_flagged(self, tmp_path: Path) -> None:
        run = _make_run(
            tmp_path,
            data_report={
                "analytic_n": 17335,
                "n_train": 11103,
                "n_test": 2822,
                "class_balance": {"class_1": 0.78, "class_0": 0.22},
            },
        )
        report = run_methods_checks(str(run))
        assert "SAMPLE_ACCOUNTING_MISMATCH" in _codes(report)
        finding = [
            f for f in report["findings"] if f["code"] == "SAMPLE_ACCOUNTING_MISMATCH"
        ][0]
        assert finding["severity"] == "major"

    def test_reconciled_counts_clean(self, tmp_path: Path) -> None:
        run = _make_run(tmp_path)
        assert "SAMPLE_ACCOUNTING_MISMATCH" not in _codes(
            run_methods_checks(str(run))
        )

    def test_class_balance_from_test_set_is_minor(self, tmp_path: Path) -> None:
        run = _make_run(
            tmp_path,
            data_report={
                "analytic_n": 1000,
                "n_train": 800,
                "n_test": 200,
                "class_balance": {
                    "class_1": 0.5,
                    "class_0": 0.5,
                    "n_1": 100,
                    "n_0": 100,
                },
            },
        )
        report = run_methods_checks(str(run))
        findings = [
            f for f in report["findings"] if f["code"] == "SAMPLE_ACCOUNTING_MISMATCH"
        ]
        assert findings
        assert findings[0]["severity"] == "minor"


class TestSpecSoundness:
    def _spec(self) -> dict:
        return {
            "task_type": "causal_itr",
            "treatment": {
                "variable": "X1MTHEFF",
                "operationalization": "median_split_binary",
            },
            "outcome": {"variable": "X4EVRATNDCLG"},
        }

    def test_non_manipulable_exposure_flagged(self, tmp_path: Path) -> None:
        run = _make_run(tmp_path, spec=self._spec())
        report = run_methods_checks(str(run))
        assert "NON_MANIPULABLE_EXPOSURE" in _codes(report)

    def test_hypothetical_intervention_clears_it(self, tmp_path: Path) -> None:
        spec = self._spec()
        spec["hypothetical_intervention"] = {
            "intervention": "assignment to a support program",
            "target_population": "Wave-4 respondents",
            "assumptions": ["no unmeasured confounding"],
            "estimand": "policy value",
        }
        run = _make_run(tmp_path, spec=spec)
        assert "NON_MANIPULABLE_EXPOSURE" not in _codes(
            run_methods_checks(str(run))
        )

    def test_prediction_spec_is_not_flagged(self, tmp_path: Path) -> None:
        run = _make_run(tmp_path, spec={"task_type": "prediction"})
        assert "NON_MANIPULABLE_EXPOSURE" not in _codes(
            run_methods_checks(str(run))
        )


class TestRunMethodsChecksApi:
    def test_stable_contract(self, tmp_path: Path) -> None:
        run = _make_run(
            tmp_path,
            results={
                "all_models": {"XGBoost": {"auc": 0.7}},
                "calibration": {"brier": 0.17},
                "subgroup_performance": {
                    "X1SEX": {"Male": {"auc": 0.7, "n": 100}}
                },
            },
            analyst_code=(
                "from xgboost import XGBClassifier\n"
                "model = XGBClassifier(random_state=42)\n"
            ),
        )
        report = run_methods_checks(str(run))
        assert set(report) >= {"findings", "counts", "ok", "codes"}
        assert isinstance(report["findings"], list)
        for finding in report["findings"]:
            assert set(finding) == {"code", "severity", "message", "where"}
            assert finding["severity"] in {"critical", "major", "minor"}
            assert finding["code"] in SEVERITY
        assert report["counts"]["total"] == len(report["findings"])
        assert report["counts"]["critical"] + report["counts"]["major"] + report[
            "counts"
        ]["minor"] == report["counts"]["total"]
        assert report["ok"] is False
        assert (run / "methods_checks.json").exists()

    def test_clean_run_is_ok(self, tmp_path: Path) -> None:
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7, "pr_auc": 0.2}},
            "calibration": {
                "brier": 0.04,
                "brier_skill_score": 0.05,
                "brier_base_rate": 0.042,
                "calibrated_brier": 0.04,
            },
            "subgroup_performance": {
                "X1SEX": {
                    "Male": {
                        "auc": 0.7,
                        "n": 500,
                        "n_positive": 50,
                        "auc_ci_lower": 0.65,
                        "auc_ci_upper": 0.75,
                    }
                }
            },
        }
        run = _make_run(tmp_path, results=results)
        report = run_methods_checks(str(run))
        assert report["ok"] is True, report["findings"]
        assert report["counts"]["total"] == 0

    def test_deterministic(self, tmp_path: Path) -> None:
        run = _make_run(
            tmp_path,
            results={
                "all_models": {"XGBoost": {"auc": 0.7}},
                "calibration": {"brier": 0.17},
            },
            analyst_code=(
                "from xgboost import XGBClassifier\n"
                "model = XGBClassifier(random_state=42)\n"
            ),
        )
        first = run_methods_checks(str(run))
        second = run_methods_checks(str(run))
        assert first["codes"] == second["codes"]
        assert first["counts"] == second["counts"]

    def test_config_override(self, tmp_path: Path) -> None:
        results = {
            "all_models": {"LogisticRegression": {"auc": 0.7}},
            "subgroup_performance": {
                "X1SEX": {
                    "Male": {
                        "auc": 0.7,
                        "n": 100,
                        "n_positive": 15,
                        "auc_ci_lower": 0.6,
                        "auc_ci_upper": 0.8,
                    }
                }
            },
        }
        run = _make_run(tmp_path, results=results)
        strict = run_methods_checks(
            str(run), config={"subgroup": {"min_positive": 20}}
        )
        assert "MISSING_SUBGROUP_CI" not in _codes(strict)

    def test_checker_reads_code_without_executing_it(self, tmp_path: Path) -> None:
        marker = tmp_path / "executed.txt"
        code = (
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('executed')\n"
        )
        run = _make_run(tmp_path, data_engineer_code=code)
        run_methods_checks(str(run))
        assert not marker.exists()


# ---------------------------------------------------------------------------
# methods_quality extension: the same facts, as done/not-done rows
# ---------------------------------------------------------------------------


class TestMethodsQualityExtension:
    def test_prediction_facts_and_checks(self, tmp_path: Path) -> None:
        results = {
            "all_models": {"XGBoost": {"auc": 0.7}},
            "calibration": {"brier": 0.17},
            "subgroup_performance": {"X1SEX": {"Male": {"auc": 0.7, "n": 100}}},
        }
        code = (
            "from xgboost import XGBClassifier\n"
            "model = XGBClassifier(random_state=42)\n"
        )
        run = _make_run(tmp_path, results=results, analyst_code=code)
        findings = assess_run(
            output_dir=str(run),
            spec={"task_type": "prediction"},
            results=results,
            data_report=json.loads((run / "data_report.json").read_text()),
        )
        by_name = {item["check"]: item for item in findings}
        assert by_name["Subgroup cells report n_positive and a 95% CI"]["done"] is False
        assert by_name["Class imbalance handled the same way for every model"]["done"] is False
        assert by_name["Calibration reports a Brier skill score against the base rate"]["done"] is False
        assert by_name["SHAP uses the certified helper that handles (n, p, 2)"]["done"] is True
        assert (run / "methods_quality.json").exists()

    def test_psychometrics_run_does_not_get_prediction_rows(self, tmp_path: Path) -> None:
        findings = assess_run(
            output_dir=str(tmp_path),
            spec={"task_type": "psychometrics"},
            results={"measurement_invariance": {"estimator": "WLSMV"}},
            data_report={},
        )
        names = {item["check"] for item in findings}
        assert "Class imbalance handled the same way for every model" not in names

    def test_read_generated_code_finds_prompt_blocks(self, tmp_path: Path) -> None:
        fence = chr(96) * 3
        response = (
            fence + "python" + chr(10)
            + "import pandas as pd" + chr(10)
            + fence + chr(10)
        )
        run = _make_run(tmp_path)
        prompt_dir = run / "prompts" / "analyst" / "cycle_0"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / "response_raw.txt").write_text(response, encoding="utf-8")
        code = read_generated_code(str(run))
        assert any("import pandas" in text for text in code.values())

    def test_preprocessing_detector_unit(self) -> None:
        bad = {
            "data_engineer_generated.py": (
                "scaler = StandardScaler()" + chr(10)
                + "X = scaler.fit_transform(df)" + chr(10)
                + "train, test = train_test_split(df)" + chr(10)
            )
        }
        assert detect_preprocessing_scope(bad)
        good = {
            "data_engineer_generated.py": (
                "train, test = train_test_split(df)" + chr(10)
                + "scaler = StandardScaler()" + chr(10)
                + "train = scaler.fit_transform(train)" + chr(10)
            )
        }
        assert detect_preprocessing_scope(good) == []

    def test_class_weight_detector_ignores_unfitted_fallback(self) -> None:
        code = {
            "analyst.py": (
                "from sklearn.linear_model import LogisticRegression" + chr(10)
                + "from lightgbm import LGBMClassifier" + chr(10)
                + "lr = LogisticRegression(class_weight='balanced')" + chr(10)
            )
        }
        facts = detect_class_weight_usage(
            code, {"all_models": {"LogisticRegression": {"auc": 0.7}}}
        )
        assert "LogisticRegression" in facts["weighted_families"]
        assert "LightGBM" not in facts["weighted_families"]

    def test_sample_accounting_detects_test_set_balance(self) -> None:
        facts = sample_accounting_facts(
            {
                "analytic_n": 1000,
                "n_train": 800,
                "n_test": 200,
                "class_balance": {"class_1": 0.5, "class_0": 0.5, "n_1": 100, "n_0": 100},
            }
        )
        assert facts["class_balance_wrong_sample"] is True


# ---------------------------------------------------------------------------
# live-artifact regression (optional; output/ is gitignored)
# ---------------------------------------------------------------------------


DROPOUT_RUN = REPO_ROOT / "output" / "p1j_treatment_paired_prediction_dropout_r1"


@pytest.mark.skipif(not DROPOUT_RUN.exists(), reason="live run output not present")
class TestLiveDropoutRunRegression:
    def test_f19_f23_codes_fire_on_the_release_evidence(self) -> None:
        # Phase 1j batch 42: a test never writes into a recorded run folder
        # (this call rewrote its methods_checks.json on every suite).
        report = run_methods_checks(str(DROPOUT_RUN), write=False)
        codes = set(_codes(report))
        for expected in (
            "MISSING_SUBGROUP_CI",
            "NOT_ESTIMABLE_CLAIMED",
            "ABSENT_CLASS_WEIGHT",
            "CALIBRATION_NO_SKILL_SCORE",
            "SHAP_ARRAY_SHAPE_UNHANDLED",
        ):
            assert expected in codes, (expected, sorted(codes))
