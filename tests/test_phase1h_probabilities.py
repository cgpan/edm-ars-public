"""Phase 1h section 4.4: calibrated probabilities from prediction models.

J14: DRP's interpreted model (StackingEnsemble) had calibration intercept
-3.02, slope 1.31 and Brier .178 against .041 for the base-rate constant,
because class_weight='balanced' inflates the probability scale. Section 4.4
fixes the cause: the probabilities the paper interprets are calibrated on
out-of-fold folds of the TRAINING split, the classification threshold is
chosen separately on those held-out predictions, and discrimination is
reported apart from calibration.

The integration test rebuilds the interpreted model family from the DRP
cell's RECORDED train_X/train_y/test_X/test_y CSVs (output/
p1g_smoke_rev2_paired_prediction_dropout_r1) with the recorded class-imbalance
parity parameters, then runs the production pipeline helper and asserts the
calibration intercept moves toward 0 while the Brier score is no worse than
the base-rate constant and AUC is reported separately.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import analysis_helpers as ah

ROOT = Path(__file__).resolve().parents[1]
DRP = ROOT / "output" / "p1g_smoke_rev2_paired_prediction_dropout_r1"


def _load_drp():
    import pandas as pd

    train_X = pd.read_csv(DRP / "train_X.csv")
    train_y = pd.read_csv(DRP / "train_y.csv").iloc[:, 0].to_numpy()
    test_X = pd.read_csv(DRP / "test_X.csv")
    test_y = pd.read_csv(DRP / "test_y.csv").iloc[:, 0].to_numpy()
    recorded = json.loads((DRP / "results.json").read_text(encoding="utf-8"))
    return train_X, train_y, test_X, test_y, recorded


def _interpreted_factory(y_train):
    """The interpreted DRP model family, re-built with the parity parameters.

    The recorded run tuned hyperparameters with GridSearchCV; the test keeps
    the same four families and the recorded parity mechanism (the source of
    the probability distortion) with modest fixed hyperparameters so the
    test runs in one sitting. The class-balance ratio is taken from the
    recorded training labels, exactly as the parity helper does.
    """
    from sklearn.ensemble import RandomForestClassifier, StackingClassifier
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from xgboost import XGBClassifier

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train != 1))
    ratio = float(n_neg) / float(n_pos)

    def make():
        base = [
            ("LogisticRegression",
             LogisticRegression(C=1.0, max_iter=2000, random_state=42,
                                class_weight="balanced")),
            ("RandomForest",
             RandomForestClassifier(n_estimators=80, random_state=42,
                                    n_jobs=-1, class_weight="balanced")),
            ("XGBoost",
             XGBClassifier(random_state=42, eval_metric="logloss",
                           n_jobs=-1, n_estimators=80,
                           scale_pos_weight=ratio)),
            ("ElasticNet",
             SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=0.01,
                           l1_ratio=0.5, max_iter=2000, random_state=42,
                           class_weight="balanced")),
        ]
        return StackingClassifier(
            estimators=base,
            final_estimator=LogisticRegression(
                C=1.0, max_iter=2000, random_state=42, class_weight="balanced"),
            cv=2,
            passthrough=False,
            n_jobs=-1,
        )

    return make


# ---------------------------------------------------------------------------
# Threshold selection is separate from calibration and never sees test labels
# ---------------------------------------------------------------------------
def test_threshold_choice_uses_only_the_supplied_validation_predictions():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.10, 0.20, 0.30, 0.60, 0.90])
    chosen = ah.select_classification_threshold(y, p, criterion="youden")
    assert chosen["fit_scope"] == "validation_only"
    assert chosen["criterion"] == "youden"
    assert 0.0 < chosen["threshold"] <= 1.0
    assert chosen["n"] == len(y)
    assert chosen["sensitivity"] >= 0.0 and chosen["specificity"] >= 0.0
    # The API takes no test labels: a threshold cannot be chosen on them.
    import inspect

    signature = inspect.signature(ah.select_classification_threshold)
    assert "y_test" not in signature.parameters
    assert "test" not in " ".join(signature.parameters)


def test_threshold_f1_criterion_and_single_class_refusal():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    f1 = ah.select_classification_threshold(y, p, criterion="f1")
    assert f1["criterion"] == "f1"
    with pytest.raises(ValueError, match="single class"):
        ah.select_classification_threshold(np.zeros(4), p)
    with pytest.raises(ValueError, match="unknown criterion"):
        ah.select_classification_threshold(y, p, criterion="nonsense")


# ---------------------------------------------------------------------------
# Out-of-fold probabilities and the calibrator's apply path
# ---------------------------------------------------------------------------
def test_out_of_fold_probabilities_cover_every_training_row():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 3))
    y = (rng.random(120) < 0.3).astype(int)
    result = ah.out_of_fold_probabilities(
        lambda: LogisticRegression(max_iter=500, class_weight="balanced"),
        X, y, n_splits=3,
    )
    assert result["n_train"] == 120
    assert result["n_splits"] == 3
    assert result["oof_prob"].shape == (120,)
    assert np.isfinite(result["oof_prob"]).all()
    assert (result["oof_prob"] > 0).all() and (result["oof_prob"] < 1).all()
    assert len(result["fold_positive_rates"]) == 3
    assert result["fit_scope"] == "out_of_fold_train_only"


def test_out_of_fold_rejects_single_class():
    from sklearn.linear_model import LogisticRegression

    X = np.zeros((10, 2))
    with pytest.raises(ValueError, match="single class"):
        ah.out_of_fold_probabilities(
            lambda: LogisticRegression(max_iter=200), X, np.zeros(10), n_splits=2)


def test_calibrate_probabilities_apply_returns_same_calibrator_output():
    rng = np.random.default_rng(7)
    y = (rng.random(300) < 0.25).astype(int)
    raw = np.clip(rng.random(300) * 0.6, 0.01, 0.99)
    fit = ah.calibrate_probabilities(raw, y, raw, method="platt",
                                     y_prob_apply=raw)
    assert "calibrated_apply" in fit
    assert fit["calibrated_apply"].shape == raw.shape
    assert np.isfinite(fit["calibrated_apply"]).all()


def test_pipeline_requires_a_probability_model():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    y = (rng.random(60) < 0.3).astype(int)
    with pytest.raises(ValueError, match="predict_proba"):
        ah.calibrated_probability_pipeline(
            lambda: LinearRegression(), X, y, X, y, n_splits=2)


# ---------------------------------------------------------------------------
# The DRP recorded-input measurement (J14 / section 4.4)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not DRP.exists(), reason="DRP recorded cell is not present")
def test_drp_interpreted_model_calibration_moves_toward_zero():
    train_X, train_y, test_X, test_y, recorded = _load_drp()
    recorded_cal = recorded.get("calibration") or {}
    assert abs(float(recorded_cal["calibration_intercept"]) - (-3.02)) < 0.1, recorded_cal

    block = ah.calibrated_probability_pipeline(
        _interpreted_factory(train_y),
        train_X, train_y, test_X, test_y,
        n_splits=2,
        method="platt",
        threshold_criterion="youden",
    )
    raw = block["calibration"]["raw"]
    calibrated = block["calibration"]["calibrated"]
    discrimination = block["discrimination"]
    threshold = block["threshold"]

    print("DRP probability before/after:")
    print("  recorded intercept:", recorded_cal["calibration_intercept"],
          "brier:", recorded_cal["brier"])
    print("  reconstructed raw intercept:", raw["calibration_intercept"],
          "brier:", raw["brier"], "brier_base_rate:", raw["brier_base_rate"])
    print("  calibrated intercept:", calibrated["calibration_intercept"],
          "brier:", calibrated["brier"], "bss:", calibrated["brier_skill_score"])
    print("  AUC raw/calibrated:", discrimination["auc_raw"],
          discrimination["auc_calibrated"])
    print("  threshold:", threshold["threshold"], threshold["criterion"])

    # The weighted interpreted model's raw probabilities are miscalibrated in
    # the recorded direction (intercept far below zero).
    assert raw["calibration_intercept"] < -2.0, raw
    # The fix moves the calibration intercept toward 0.
    assert abs(calibrated["calibration_intercept"]) < abs(raw["calibration_intercept"]) / 2.0, (
        raw["calibration_intercept"], calibrated["calibration_intercept"])
    assert abs(calibrated["calibration_intercept"]) < 0.5, calibrated
    # The Brier score is no worse than the base-rate constant.
    assert calibrated["brier"] <= calibrated["brier_base_rate"], calibrated
    assert calibrated["brier_skill_score"] >= 0.0, calibrated
    # Discrimination is reported separately and is not changed by calibration.
    assert abs(discrimination["auc_delta"]) < 0.02, discrimination
    assert 0.5 < discrimination["auc_raw"] <= 1.0, discrimination
    # The threshold is chosen separately, not at a fixed .50.
    assert threshold["fit_scope"] == "validation_only"
    assert threshold["threshold"] != 0.5
    # The pipeline records the leakage policy and the out-of-fold scope.
    assert block["policy"]["fit_scope"] == "out_of_fold_train_only"
    assert block["policy"]["threshold_policy"] == "separate_validation_threshold"
    assert block["policy"]["test_labels_used_for"] == "post_hoc_metrics_only"
    assert block["out_of_fold"]["n_splits"] == 2
    assert block["calibration"]["fit_scope"] == "out_of_fold_train_only"
    # The legacy-shaped record keeps the keys the existing calibration
    # figure/table producers read; the calibrated values are its numbers.
    record = block["calibration_record"]
    for key in ("brier", "ece", "calibration_slope", "calibration_intercept",
                "n", "base_rate", "brier_base_rate", "brier_skill_score",
                "beats_base_rate"):
        assert key in record, key
    assert record["brier"] == calibrated["brier"]
    assert record["calibration_intercept"] == calibrated["calibration_intercept"]
