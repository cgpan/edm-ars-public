"""Design-based inference helpers (audit issue 3, estimator side).

The registry declares what the design supports and src/design_conformance.py
checks claims against it. These are the estimators a permitted claim would
use: a design effect, a weighted mean with a design-based SE, and CR1
cluster-robust OLS standard errors.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis_helpers import (
    cluster_robust_ols_se,
    design_effect_ci,
    design_effect_factor,
    weighted_mean_ci,
)


class TestDesignEffect:
    def test_no_clustering_is_one(self) -> None:
        assert design_effect_factor(0.0, 30) == 1.0

    def test_the_kish_formula(self) -> None:
        # 1 + (20 - 1) * 0.1 = 2.9
        assert design_effect_factor(0.1, 20) == pytest.approx(2.9)

    def test_a_singleton_cluster_cannot_deflate(self) -> None:
        assert design_effect_factor(0.5, 1) == 1.0

    def test_bad_inputs(self) -> None:
        with pytest.raises(ValueError):
            design_effect_factor(-0.1, 10)
        with pytest.raises(ValueError):
            design_effect_factor(0.1, 0.5)


class TestDesignEffectCI:
    def test_the_interval_widens_by_root_deff(self) -> None:
        result = design_effect_ci(0.5, 0.02, 0.1, 20)
        assert result["se_design"] == pytest.approx(0.02 * np.sqrt(2.9))
        width = result["ci_upper"] - result["ci_lower"]
        assert width > 4 * 0.02

    def test_every_input_is_recorded(self) -> None:
        result = design_effect_ci(0.5, 0.02, 0.1, 20)
        for key in ("estimate", "se_naive", "se_design", "design_effect",
                    "ci_lower", "ci_upper", "icc", "mean_cluster_size"):
            assert key in result

    def test_no_clustering_matches_the_naive_interval(self) -> None:
        result = design_effect_ci(0.5, 0.02, 0.0, 20)
        assert result["se_design"] == pytest.approx(0.02)


class TestWeightedMean:
    def test_unweighted_says_so(self) -> None:
        result = weighted_mean_ci([1.0, 2.0, 3.0], None)
        assert result["weighted"] is False
        assert result["mean"] == pytest.approx(2.0)

    def test_weights_change_the_estimate(self) -> None:
        result = weighted_mean_ci([1.0, 2.0, 3.0], [1.0, 1.0, 8.0])
        assert result["weighted"] is True
        assert result["mean"] > 2.5

    def test_equal_weights_match_the_unweighted_mean(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        assert weighted_mean_ci(values, [1, 1, 1, 1])["mean"] == pytest.approx(
            weighted_mean_ci(values, None)["mean"]
        )

    def test_nan_rows_are_dropped_with_their_weights(self) -> None:
        result = weighted_mean_ci([1.0, np.nan, 3.0], [1.0, 5.0, 1.0])
        assert result["n"] == 2
        assert result["mean"] == pytest.approx(2.0)

    def test_clusters_inflate_the_standard_error(self) -> None:
        rng = np.random.default_rng(0)
        ids = np.repeat(np.arange(10), 10)
        values = np.repeat(rng.normal(0, 1, 10), 10) + rng.normal(0, 0.1, 100)
        plain = weighted_mean_ci(values, np.ones(100))
        clustered = weighted_mean_ci(values, np.ones(100), cluster_ids=ids)
        assert clustered["n_clusters"] == 10
        assert clustered["se"] >= plain["se"]

    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            weighted_mean_ci([1.0, 2.0], [1.0])
        with pytest.raises(ValueError):
            weighted_mean_ci([1.0, 2.0], [1.0, -1.0])
        with pytest.raises(ValueError):
            weighted_mean_ci([1.0, 2.0], [0.0, 0.0])
        with pytest.raises(ValueError):
            weighted_mean_ci([np.nan], None)


class TestClusterRobustOLS:
    def _data(self, n: int = 200, n_clusters: int = 20):
        rng = np.random.default_rng(7)
        per = n // n_clusters
        ids = np.repeat(np.arange(n_clusters), per)
        x = rng.normal(0, 1, ids.size)
        cluster_effect = np.repeat(rng.normal(0, 1.0, n_clusters), per)
        y = 1.0 + 0.5 * x + cluster_effect + rng.normal(0, 0.2, ids.size)
        return x.reshape(-1, 1), y, ids

    def test_coefficients_are_ols(self) -> None:
        x, y, ids = self._data()
        result = cluster_robust_ols_se(x, y, ids)
        X = np.column_stack([np.ones(len(x)), x])
        expected = np.linalg.lstsq(X, y, rcond=None)[0]
        assert result["coefficients"] == pytest.approx(expected.tolist())

    def test_clustering_inflates_the_standard_errors(self) -> None:
        x, y, ids = self._data()
        result = cluster_robust_ols_se(x, y, ids)
        assert result["n_clusters"] == 20
        assert all(r > 1.0 for r in result["se_ratio"])

    def test_one_cluster_is_refused(self) -> None:
        x, y, _ = self._data()
        with pytest.raises(ValueError, match="two clusters"):
            cluster_robust_ols_se(x, y, np.zeros(len(y)))

    def test_mismatched_lengths_are_refused(self) -> None:
        x, y, ids = self._data()
        with pytest.raises(ValueError):
            cluster_robust_ols_se(x, y[:-1], ids)

    def test_non_finite_rows_are_dropped(self) -> None:
        x, y, ids = self._data()
        y = y.copy()
        y[3] = np.nan
        result = cluster_robust_ols_se(x, y, ids)
        assert result["n"] == len(y) - 1

    def test_intercept_can_be_suppressed(self) -> None:
        x, y, ids = self._data()
        result = cluster_robust_ols_se(x, y, ids, add_intercept=False)
        assert result["n_parameters"] == 1
