"""Phase 1j round two Part 2: M5's ATT is a proper ATT AIPW score (owner-approved).

Owner proposal 1, 2026-11-07 review round two: for an ATT plan, M5's recorded
ATT is the ATT doubly robust score built from M5's own cross-fitted first stages
and forest -- the control mean is E[Y|X] - e(X) tau(X), from econml's model_y /
model_t predictions and the forest CATE -- in the shape of the engine's ATT AIPW
score, with its influence-function SE and interval. econml's
att__inference(T=1) number is kept only as a non-citable diagnostic in
engine_results.json. ATE plans and the CATE outputs are unchanged.

No network. The host runs the score math, the cached-first-stage validation and
the full plumbing against a fake econml module; the simulation with a real
econml runs only where econml is installed (the sandbox image) and is skipped
here, as the other M5 tests do.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import analysis_engine as engine  # noqa: E402


# ---------------------------------------------------------------------------
# The score itself
# ---------------------------------------------------------------------------


def _score_arrays(seed: int = 7, n: int = 800):
    rng = np.random.RandomState(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logit = -0.8 + 0.9 * x1 - 0.3 * x2
    e = 1.0 / (1.0 + np.exp(-logit))
    t = (rng.random(n) < e).astype(int)
    mu = 1.0 + 0.6 * x1 - 0.2 * x2
    tau = 0.5 + 0.25 * x2
    y = mu + t * tau + rng.normal(scale=0.4, size=n)
    groups = np.repeat(np.arange(40), n // 40)
    return mu, e, tau, y, t, groups


def test_the_att_score_matches_the_engine_att_aipw_formula() -> None:
    mu, e, tau, y, t, groups = _score_arrays()
    out = engine.m5_att_aipw_score(mu, e, tau, y, t, groups)

    clipped = np.clip(e, *engine.E_CLIP)
    m0 = mu - clipped * tau
    p = float(t.mean())
    score = (t * (y - m0) - (1 - t) * clipped / (1 - clipped) * (y - m0)) / p
    estimate = float(score.mean())
    phi = score - t * estimate / p
    sums = pd.Series(phi).groupby(groups).sum().to_numpy()
    se = float(math.sqrt(float(np.sum(sums ** 2))) / len(phi))
    ci = engine._ci(estimate, se, len(sums))

    assert out["estimate"] == pytest.approx(estimate)
    assert out["se"] == pytest.approx(se)
    assert out["ci"] == pytest.approx(ci)
    assert out["n_clusters"] == len(sums)
    assert out["detail"]["propensity_clip"] == list(engine.E_CLIP)


def test_the_control_mean_is_the_marginal_mean_minus_e_times_tau() -> None:
    """tau moves the control mean: with the same mu and e, a larger tau lowers m0."""
    n = 400
    mu = np.full(n, 2.0)
    e = np.full(n, 0.4)
    t = np.array([1, 0] * (n // 2))
    y = np.where(t == 1, 2.0 + 1.0, 2.0)  # tau = 1 for the treated
    groups = np.arange(n)
    small = engine.m5_att_aipw_score(mu, e, np.full(n, 0.2), y, t, groups)
    large = engine.m5_att_aipw_score(mu, e, np.full(n, 1.2), y, t, groups)
    assert small["detail"]["control_mean"] == large["detail"]["control_mean"]  # the recipe is fixed
    assert small["estimate"] != pytest.approx(large["estimate"])


# ---------------------------------------------------------------------------
# M5's cached cross-fitted first stages
# ---------------------------------------------------------------------------


class _Cached:
    def __init__(self, y, t, y_res, t_res, *, shuffle_inputs: bool = False):
        self.Y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.T = np.asarray(t, dtype=float).reshape(-1, 1)
        if shuffle_inputs:
            self.Y = self.Y[::-1]
        self.nuisances = (np.asarray(y_res, dtype=float), np.asarray(t_res, dtype=float))


def _fake_cached(y, t, mu, e, *, shuffle_inputs: bool = False, drop: bool = False):
    if drop:
        return None
    return _Cached(y, t, y - mu, t - e, shuffle_inputs=shuffle_inputs)


TEST_MU = 1.0
TEST_E = 0.4


def test_cached_first_stages_are_returned_in_row_order() -> None:
    rng = np.random.RandomState(3)
    y = rng.normal(size=50)
    t = rng.randint(0, 2, size=50)
    mu = np.full(50, TEST_MU)
    e = np.full(50, TEST_E)
    forest = types.SimpleNamespace(_cached_values=_fake_cached(y, t, mu, e))
    got_mu, got_e = engine._m5_crossfit_first_stages(forest, y, t)
    assert got_mu == pytest.approx(mu)
    assert got_e == pytest.approx(e)


def test_cached_first_stages_in_another_row_order_are_refused() -> None:
    rng = np.random.RandomState(4)
    y = rng.normal(size=50)
    t = rng.randint(0, 2, size=50)
    forest = types.SimpleNamespace(
        _cached_values=_fake_cached(y, t, np.full(50, TEST_MU), np.full(50, TEST_E), shuffle_inputs=True)
    )
    with pytest.raises(engine.EngineError, match="row order"):
        engine._m5_crossfit_first_stages(forest, y, t)


def test_missing_cached_first_stages_are_an_engine_error() -> None:
    rng = np.random.RandomState(5)
    y = rng.normal(size=50)
    t = rng.randint(0, 2, size=50)
    forest = types.SimpleNamespace(_cached_values=None)
    with pytest.raises(engine.EngineError, match="cross-fitted first stages"):
        engine._m5_crossfit_first_stages(forest, y, t)


# ---------------------------------------------------------------------------
# Fake econml: the wiring through run_causal_plan
# ---------------------------------------------------------------------------


class _FakeInference:
    def __init__(self, point: float, se: float):
        self.point_estimate = np.array([[point]])
        self.stderr = np.array([[se]])
        self._ci = (np.array([[point - 1.96 * se]]), np.array([[point + 1.96 * se]]))

    def conf_int(self):
        return self._ci


class _FakeForest:
    """A deterministic stand-in for econml's CausalForestDML on the fit paths."""

    old_att = (0.9, 0.4)
    old_ate = (0.7, 0.2)
    mu_true = staticmethod(lambda x: 1.0 + 0.5 * x[:, 0] - 0.3 * x[:, 1])
    e_true = staticmethod(lambda x: 1.0 / (1.0 + np.exp(-(-0.6 + 0.8 * x[:, 0]))))
    tau_true = staticmethod(lambda x: 0.5 + 0.2 * x[:, 1])
    drop_cached = False

    def __init__(self, **kwargs):
        self.constructor = kwargs
        self.fit_args = {}

    def fit(self, y, t, X=None, groups=None, cache_values=False):
        self.y = np.asarray(y, dtype=float)
        self.t = np.asarray(t).astype(int)
        self.X = np.asarray(X, dtype=float)
        self.fit_args = {"groups": groups, "cache_values": cache_values}
        if cache_values and not self.drop_cached:
            self._cached_values = _Cached(
                self.y, self.t,
                self.y - self.mu_true(self.X),
                self.t - self.e_true(self.X),
            )
        else:
            self._cached_values = None
        return self

    def effect(self, X):
        return self.tau_true(np.asarray(X, dtype=float)).reshape(-1, 1)

    def att__inference(self, *, T):
        assert T == 1
        return _FakeInference(*self.old_att)

    def ate__inference(self):
        return _FakeInference(*self.old_ate)


def _install_fake_econml(monkeypatch: pytest.MonkeyPatch) -> None:
    econml = types.ModuleType("econml")
    dml = types.ModuleType("econml.dml")
    dml.CausalForestDML = _FakeForest
    econml.dml = dml
    monkeypatch.setitem(sys.modules, "econml", econml)
    monkeypatch.setitem(sys.modules, "econml.dml", dml)


def _sim_frame(n: int = 600, seed: int = 11):
    rng = np.random.RandomState(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([x1, x2])
    e = _FakeForest.e_true(X)
    t = (rng.random(n) < e).astype(int)
    mu = _FakeForest.mu_true(X)
    tau = _FakeForest.tau_true(X)
    y = mu + t * tau + rng.normal(scale=0.4, size=n)
    school = np.repeat(np.arange(n // 20), 20)
    return pd.DataFrame({"T": t, "Y": y, "x1": x1, "x2": x2, "school": school})


def _sim_plan(estimand: str = "ATT"):
    return engine.CausalPlan(
        estimand=estimand, treatment="T", outcome="Y",
        covariates=("x1", "x2"), cluster="school", methods=("M5",),
    )


def _expected_att_score(frame: pd.DataFrame) -> dict:
    X = frame[["x1", "x2"]].to_numpy(dtype=float)
    t = frame["T"].to_numpy().astype(int)
    y = frame["Y"].to_numpy(dtype=float)
    mu = _FakeForest.mu_true(X)
    tau = _FakeForest.tau_true(X)
    e = _FakeForest.e_true(X)
    # The engine's analytic ATT population keeps every row here.
    return engine.m5_att_aipw_score(mu, e, tau, y, t, frame["school"].to_numpy())


def test_an_att_plan_records_the_att_aipw_score_and_the_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_econml(monkeypatch)
    frame = _sim_frame()
    expected = _expected_att_score(frame)
    out = engine.run_causal_plan(frame, _sim_plan("ATT"))
    m5 = out["estimates"]["M5"]
    assert m5["point_estimate"] == pytest.approx(expected["estimate"])
    assert m5["se"] == pytest.approx(expected["se"])
    assert m5["se_method"] == "crossfit_att_aipw_cluster_sums"
    assert "(ATT, cross-fitted ATT AIPW score)" in m5["method_name"]
    # The econml number is a diagnostic only: not in the estimate record, and
    # recorded outside the estimates block so no fact/table/figure can read it.
    assert "_econml_att_diagnostic" not in m5
    diagnostic = out["econml_att_diagnostic"]["M5"]
    assert diagnostic["point"] == pytest.approx(_FakeForest.old_att[0])
    assert diagnostic["citable"] is False
    assert "not an ATT-weighted average" in diagnostic["detail"]
    # The CATE outputs stay what the forest reported.
    assert set(m5["cate_percentiles"]) == {"10", "25", "50", "75", "90"}


def test_an_ate_plan_keeps_the_econml_ate_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_econml(monkeypatch)
    frame = _sim_frame()
    out = engine.run_causal_plan(frame, _sim_plan("ATE"))
    m5 = out["estimates"]["M5"]
    assert m5["point_estimate"] == pytest.approx(_FakeForest.old_ate[0])
    assert m5["se"] == pytest.approx(_FakeForest.old_ate[1])
    assert m5["se_method"] == "econml_dr_ate_inference"
    assert "econml_att_diagnostic" not in out


def test_an_att_plan_without_cached_first_stages_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_econml(monkeypatch)
    monkeypatch.setattr(_FakeForest, "drop_cached", True)
    with pytest.raises(engine.EngineError, match="cross-fitted first stages"):
        engine.run_causal_plan(_sim_frame(), _sim_plan("ATT"))


# ---------------------------------------------------------------------------
# The real econml: a simulated frame with a treated overlap tail and a known ATT
# ---------------------------------------------------------------------------


def test_the_new_m5_recovers_a_known_att_on_a_treated_overlap_tail() -> None:
    econml = pytest.importorskip("econml")
    rng = np.random.RandomState(20261107)
    n_schools, per_school = 100, 40
    n = n_schools * per_school
    school = np.repeat(np.arange(n_schools), per_school)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    logit = -1.5 + 1.2 * x1 - 0.4 * x2  # treated-side overlap tail
    e_true = np.clip(1.0 / (1.0 + np.exp(-logit)), 0.01, 0.90)
    t = (rng.random(n) < e_true).astype(int)
    tau = 0.6 + 0.1 * x1 + 0.05 * x2
    y = 1.0 + x1 + 0.5 * x2 + 0.3 * x3 + rng.normal(scale=0.5, size=n) + t * tau
    frame = pd.DataFrame({"T": t, "Y": y, "x1": x1, "x2": x2, "x3": x3, "school": school})
    plan = engine.CausalPlan(
        estimand="ATT", treatment="T", outcome="Y",
        covariates=("x1", "x2", "x3"), cluster="school", methods=("M4", "M5"),
    )
    # The known ATT is the true effect on the engine's estimation population
    # (the analytic-ATT rule trims treated above the control support).
    df = frame.dropna(subset=["T", "Y", "x1", "x2", "x3"]).reset_index(drop=True)
    df["T"] = df["T"].astype(int)
    kept, _ = engine.full_rank_covariates(df, ["x1", "x2", "x3"])
    X_all = df[kept].to_numpy(dtype=float)
    T_all = df["T"].to_numpy().astype(int)
    pop = engine.population(df, plan, X_all, T_all)
    known_att = float(tau[pop.keep & (T_all == 1)].mean())
    assert float(np.mean(e_true[t == 1] < 0.05)) > 0.0
    out = engine.run_causal_plan(frame, plan)
    m5 = out["estimates"]["M5"]
    assert m5.get("status", "ran") == "ran"
    assert abs(m5["point_estimate"] - known_att) < 3.5 * m5["se"], (m5, known_att)
    assert m5["ci_lower"] < m5["point_estimate"] < m5["ci_upper"]
    diagnostic = out["econml_att_diagnostic"]["M5"]
    assert diagnostic["citable"] is False
    assert diagnostic["point"] != pytest.approx(m5["point_estimate"])
    assert getattr(econml, "__version__", "")
