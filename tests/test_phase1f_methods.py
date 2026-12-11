"""Phase 1f section 6: M5 causal-forest construction and the H20 threshold rule."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd

from src.analysis_helpers import decision_threshold_from_training, fit_causal_forest


class _FakeForest:
    instances: list["_FakeForest"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fitted = False
        self.fit_treatment = None
        _FakeForest.instances.append(self)

    def fit(self, y, treatment, X=None, groups=None):
        self.fitted = True
        self.groups = groups
        return self


def _install_fake_econml(monkeypatch) -> None:
    econml_module = types.ModuleType("econml")
    dml_module = types.ModuleType("econml.dml")
    dml_module.CausalForestDML = _FakeForest
    econml_module.dml = dml_module
    monkeypatch.setitem(sys.modules, "econml", econml_module)
    monkeypatch.setitem(sys.modules, "econml.dml", dml_module)


def _frame(binary: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "treat": rng.integers(0, 2, n) if binary else rng.normal(0, 1, n),
            "y": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "school": rng.integers(0, 10, n),
        }
    )


def test_binary_treatment_forces_discrete_treatment(monkeypatch) -> None:
    _install_fake_econml(monkeypatch)
    _FakeForest.instances.clear()
    frame = _frame(binary=True)
    forest = fit_causal_forest(
        frame, "treat", "y", ["x1"], group_col="school", n_estimators=50
    )
    assert forest.kwargs["discrete_treatment"] is True
    assert forest.kwargs["honest"] is True
    assert forest.kwargs["n_estimators"] == 50
    assert type(forest.kwargs["model_t"]).__name__ == "GradientBoostingClassifier"
    assert forest.fitted is True
    assert forest.groups is not None


def test_continuous_treatment_uses_a_regressor(monkeypatch) -> None:
    _install_fake_econml(monkeypatch)
    frame = _frame(binary=False)
    forest = fit_causal_forest(frame, "treat", "y", ["x1"])
    assert forest.kwargs["discrete_treatment"] is False
    assert type(forest.kwargs["model_t"]).__name__ == "GradientBoostingRegressor"


def test_threshold_defaults_to_the_training_base_rate_quantile() -> None:
    rng = np.random.default_rng(1)
    y = rng.choice([0, 1], size=4000, p=[0.95, 0.05])
    prob = rng.beta(1.5, 8.0, 4000)
    record = decision_threshold_from_training(y, prob)
    assert record["rule"] == "training_quantile_at_training_base_rate"
    assert abs(record["flag_rate_train"] - record["train_base_rate"]) < 0.02
    assert record["threshold"] != 0.5


def test_threshold_capacity_is_honoured() -> None:
    rng = np.random.default_rng(2)
    y = rng.choice([0, 1], size=2000, p=[0.9, 0.1])
    prob = rng.beta(1.5, 8.0, 2000)
    record = decision_threshold_from_training(y, prob, capacity=0.10)
    assert record["rule"] == "training_capacity_top_quantile"
    assert abs(record["flag_rate_train"] - 0.10) < 0.02


def test_threshold_rejects_non_probabilities() -> None:
    rng = np.random.default_rng(4)
    y = rng.choice([0, 1], size=100)
    try:
        decision_threshold_from_training(y, rng.normal(0, 1, 100))
    except ValueError as error:
        assert "probabilities" in str(error)
    else:  # pragma: no cover
        raise AssertionError("the helper accepted non-probabilities")


def test_point_five_requires_a_spec_reason() -> None:
    rng = np.random.default_rng(3)
    y = rng.choice([0, 1], size=500, p=[0.9, 0.1])
    prob = rng.beta(1.5, 8.0, 500)
    record = decision_threshold_from_training(
        y, prob, spec_reason="the locked spec defines a 0.50 cut"
    )
    assert record["threshold"] == 0.5
    assert record["rule"] == "spec_declared_0.50"
