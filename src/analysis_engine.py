"""Phase 1j WP4: one deterministic engine for the dev specs' causal methods.

Before 1j the Analyst hand-wrote matching, IPW and AIPW in an 800-1,100-line
script per run, and the 1i batch shows what that costs (runs/
phase1j_se_investigation.md):

- ho_cau r2's "ATT-AIPW" divided the treated residuals by the propensity
  (the ATE form; 1/e up to 100 at the .01 clip): SE .0775 against ~.0075 for
  M1-M3; the textbook ATT-AIPW on the same nuisance predictions gives .0089;
- x4college r1's causal forest reported the spread of the per-student CATEs
  as the SE of the average effect (.0747 against ~.0071; the forest's own
  doubly robust ATT inference gives .0077);
- ho_cau r1 reported M1/M2 as the ATT and M3/M4 as the ATE, on two
  populations, so its "estimator comparison" compared different questions.

The engine takes a typed plan (CausalPlan: estimand, treatment, outcome,
covariates, cluster, population, methods) and runs every requested method for
THE declared estimand on ONE population with ONE full-rank design:

  M1  regression adjustment with arm-specific outcome models (decision M):
      Y ~ 1 + T + Xc + T:Xc, averaged over the estimand population (the treated
      for the ATT, everyone for the ATE). SE: delta method on the interacted
      model's HC3 / CR1 cluster-robust sandwich
      (src.analysis_helpers.regression_adjustment_interacted). The additive M1
      of 1i is recorded beside it as M1_additive, a labelled sensitivity that is
      never the headline.
  M2  greedy 1:1 nearest-neighbour propensity matching, ATT only, with the
      locks of skills/methodology/causal-propensity-score-matching (ascending
      propensity order, index tie-break, caliper 0.2 SD of the propensity as a
      post-hoc filter, replacement only when n_control / n_treated < 5) and a
      cluster bootstrap over matched pairs
  M3  inverse-probability weighting: ATT weights (treated 1, controls
      e/(1-e)) or stabilized ATE weights; weighted regression of Y on T with a
      cluster-robust sandwich SE; effective sample size per arm
  M4  AIPW with K=5 cross-fitting on the clusters (GroupKFold); the ATT or ATE
      influence function; cluster-robust variance from cluster SUMS
  M5  econml CausalForestDML (where econml is installed: the sandbox image);
      the forest's doubly robust att__inference(T=1) or ate__inference()

Every estimate records the estimand, the population, n by arm, the SE method
and the design; consistency() flags an estimand or population that differs
between methods and an SE at least 5x the median of the others. M1_additive is
a labelled sensitivity record (role "sensitivity", headline_eligible false), not
a sixth method. The engine also records method_disagreements(estimates,
plan.primary): every non-sensitivity method whose point estimate differs from
the plan's primary method's by more than two of the primary method's standard
errors. That list is separate from consistency(): consistency()["ok"] stays the
false-positive evidence for the proposal-3 promotion, and a disagreement is not
a consistency failure.

In a run (causal_soo), Orchestrator._run_analysis_engine builds the plan on
the host from the locked spec fields (plan_spec, plan_from_spec; the estimand
and overlap population are read by the Q46 guard's own reader), writes it to
engine_plan.json with the frame's sha256, and runs run_engine_files in the
sandbox. engine_results.json is the run's engine record: its estimates are the
headline, and a record whose fingerprint matches is reused, not recomputed.

No LLM. Built from the dev specs and the method documentation only; the HO-3
specs are not read.
"""
from __future__ import annotations

import bisect
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

ESTIMANDS = ("ATT", "ATE")
POPULATIONS = ("analytic", "overlap_05_95")
CALIPER_SD = 0.2
REPLACEMENT_RATIO = 5.0
TRIM_LOW, TRIM_HIGH = 0.05, 0.95
E_CLIP = (0.01, 0.99)
N_FOLDS = 5
N_BOOT = 500
SE_OUTLIER_RATIO = 5.0


class EngineError(ValueError):
    """A plan or frame the engine refuses (named, never a silent fallback)."""


@dataclass(frozen=True)
class CausalPlan:
    """What the Analyst decides; the engine decides nothing else."""

    estimand: str
    treatment: str
    outcome: str
    covariates: tuple[str, ...]
    cluster: Optional[str] = None
    population: str = "analytic"
    methods: tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5")
    primary: str = "M2"
    outcome_family: str = "gaussian"
    random_state: int = 42

    def validate(self, frame: pd.DataFrame) -> None:
        if self.estimand not in ESTIMANDS:
            raise EngineError("estimand must be one of " + str(ESTIMANDS) + ", got " + repr(self.estimand))
        if self.population not in POPULATIONS:
            raise EngineError("population must be one of " + str(POPULATIONS) + ", got " + repr(self.population))
        missing = [c for c in (self.treatment, self.outcome, *self.covariates) if c not in frame.columns]
        if self.cluster and self.cluster not in frame.columns:
            missing.append(self.cluster)
        if missing:
            raise EngineError("columns missing from the analysis frame: " + ", ".join(missing))
        if "M2" in self.methods and self.estimand != "ATT":
            raise EngineError("M2 matching estimates the ATT only; the plan declares " + self.estimand)
        values = set(pd.unique(frame[self.treatment].dropna()))
        if not values <= {0, 1} or len(values) < 2:
            raise EngineError("the treatment must be binary 0/1 with both classes present")


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------


def resolve_encoded_columns(varname: str, columns: list[str] | tuple[str, ...]) -> list[str]:
    """D1 (skills/dataset/hsls09-causal-conventions): an adjustment-set variable's
    columns -- itself when not encoded, else every '<varname>_<level>' column.
    A variable the frame does not carry is an error, never a silent omission
    (F-COVARIATE-SET-MISMATCH)."""
    direct = [c for c in columns if c == varname]
    if direct:
        return direct
    encoded = [c for c in columns if str(c).startswith(varname + "_")]
    if not encoded:
        raise EngineError("adjustment-set variable " + repr(varname) + " is not in the analysis frame")
    return encoded


def plan_covariates(frame: pd.DataFrame, adjustment_set: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """The plan's covariates: the union, in spec order, of every adjustment-set
    variable's encoded columns. Extra frame columns are never adjustment."""
    out: list[str] = []
    for variable in adjustment_set:
        for column in resolve_encoded_columns(str(variable), list(frame.columns)):
            if column not in out:
                out.append(column)
    return tuple(out)


def full_rank_covariates(frame: pd.DataFrame, covariates: list[str] | tuple[str, ...]) -> tuple[list[str], list[dict[str, str]]]:
    """Covariates in plan order, keeping a column only if it raises the rank.

    With an intercept, the last level of every complete one-hot group is a
    linear combination of the others and is dropped (it becomes the
    reference level); a constant column and any other exact collinearity are
    dropped too. Deterministic: the plan's order decides which column stays.
    """
    kept: list[str] = []
    dropped: list[dict[str, str]] = []
    n = len(frame)
    basis = np.ones((n, 1))
    rank = 1
    for column in covariates:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any():
            raise EngineError("covariate " + repr(column) + " has missing or non-numeric values")
        if np.nanstd(values) == 0:
            dropped.append({"column": column, "reason": "constant"})
            continue
        candidate = np.column_stack([basis, values])
        new_rank = int(np.linalg.matrix_rank(candidate))
        if new_rank > rank:
            basis, rank = candidate, new_rank
            kept.append(column)
        else:
            dropped.append({"column": column, "reason": "collinear with the intercept and kept columns (reference level)"})
    return kept, dropped


def _propensity(X: np.ndarray, T: np.ndarray, random_state: int) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=5000, random_state=random_state)
    model.fit(X, T)
    return model.predict_proba(X)[:, 1]


def _signed_smd(x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    """(treated mean - control mean) / pooled SD of the compared sample (weighted when w is given)."""
    w = np.ones(len(x)) if w is None else w
    a, b = t == 1, t == 0
    m1 = np.average(x[a], weights=w[a])
    m0 = np.average(x[b], weights=w[b])
    v1 = np.average((x[a] - m1) ** 2, weights=w[a])
    v0 = np.average((x[b] - m0) ** 2, weights=w[b])
    pooled = math.sqrt((v1 + v0) / 2.0)
    return float((m1 - m0) / pooled) if pooled > 0 else 0.0


def _balance_maps(X: np.ndarray, covariates: list[str], t: np.ndarray, X_post: np.ndarray,
                  t_post: np.ndarray, w_post: np.ndarray | None, adjustment: str) -> dict:
    """Signed SMD per design column, before and after the method's adjustment (the love plot reads it)."""
    return {
        "pre_adjustment_smd": {c: round(_signed_smd(X[:, k], t), 6) for k, c in enumerate(covariates)},
        "post_adjustment_smd": {c: round(_signed_smd(X_post[:, k], t_post, w_post), 6) for k, c in enumerate(covariates)},
        "adjustment": adjustment,
        "smd_definition": "signed: (treated mean - control mean) / pooled SD of the compared sample",
        "source": "src.analysis_engine",
    }


def _smd(x: np.ndarray, t: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    w = np.ones(len(x)) if w is None else w
    a, b = t == 1, t == 0
    m1 = np.average(x[a], weights=w[a])
    m0 = np.average(x[b], weights=w[b])
    v1 = np.average((x[a] - m1) ** 2, weights=w[a])
    v0 = np.average((x[b] - m0) ** 2, weights=w[b])
    pooled = math.sqrt((v1 + v0) / 2.0)
    return float(abs(m1 - m0) / pooled) if pooled > 0 else 0.0


def _cluster_ids(frame: pd.DataFrame, plan: CausalPlan) -> np.ndarray:
    if plan.cluster:
        return frame[plan.cluster].to_numpy()
    return np.arange(len(frame))


def _ci(estimate: float, se: float, n_clusters: int) -> tuple[float, float]:
    from scipy import stats

    df = max(n_clusters - 1, 1)
    crit = float(stats.t.ppf(0.975, df))
    return estimate - crit * se, estimate + crit * se


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------


@dataclass
class Population:
    keep: np.ndarray
    rule: str
    n_dropped: int
    propensity: np.ndarray
    detail: dict = field(default_factory=dict)


def population(frame: pd.DataFrame, plan: CausalPlan, X: np.ndarray, T: np.ndarray) -> Population:
    """The ONE population every method of the plan is estimated on.

    The Q46 guard's order (src/causal_data_contract.assess_positivity): the
    declared overlap population first -- overlap_05_95 keeps students with a
    pooled propensity in [.05, .95]; analytic keeps everyone -- then, for an
    ATT, the treated-only common support: treated students with propensity
    > .95 or above the largest retained control propensity have no comparable
    control and are discarded, whether or not the spec declares it.
    """
    ps = _propensity(X, T, plan.random_state)
    keep = np.ones(len(T), dtype=bool)
    detail = {
        "ps_min": float(ps.min()),
        "ps_max": float(ps.max()),
        "extreme_tail_fraction": float(((ps < TRIM_LOW) | (ps > TRIM_HIGH)).mean()),
    }
    if plan.population == "overlap_05_95":
        keep = (ps >= TRIM_LOW) & (ps <= TRIM_HIGH)
        rule = "pooled propensity in [.05, .95]"
        # Phase 1j batch 40: the bounds as numbers, not only in the rule's
        # words, so a sentence that states them can be checked against them
        # (the number rule reads "propensity" and "floor"/"bound").
        detail["propensity_floor"] = TRIM_LOW
        detail["propensity_bound"] = TRIM_HIGH
    else:
        rule = "analytic sample"
    if plan.estimand == "ATT":
        controls = keep & (T == 0)
        if not controls.any():
            raise EngineError("the population retains no control student; an ATT is not estimable")
        max_control = float(ps[controls].max())
        outside = (T == 1) & ((ps > TRIM_HIGH) | (ps > max_control))
        keep = keep & ~outside
        rule += (
            " less treated students with propensity > .95 or above the largest "
            "control propensity (treated-only common support, Q46)"
        )
        detail["max_control_ps"] = max_control
        detail["propensity_bound"] = TRIM_HIGH
    return Population(keep=keep, rule=rule, n_dropped=int((~keep).sum()), propensity=ps, detail=detail)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


def _record(method: str, name: str, plan: CausalPlan, estimate: float, se: Optional[float], ci: tuple, se_method: str,
            n_treated: int, n_control: int, population_rule: str, **extra: Any) -> dict:
    record = {
        "method_name": name,
        "estimand": plan.estimand,
        "population": population_rule,
        "point_estimate": float(estimate),
        "se": None if se is None else float(se),
        "ci_lower": None if ci[0] is None else float(ci[0]),
        "ci_upper": None if ci[1] is None else float(ci[1]),
        "se_method": se_method,
        "n_treated": int(n_treated),
        "n_control": int(n_control),
        "engine": "src.analysis_engine",
    }
    record.update(extra)
    return record


def _helpers() -> Any:
    """src.analysis_helpers on the host; the copied analysis_helpers.py in a run dir."""
    try:
        from src import analysis_helpers as helpers
    except ImportError:  # inside the sandbox: /workspace holds both files
        import analysis_helpers as helpers  # type: ignore[no-redef]
    return helpers


def m1_regression_adjustment(df: pd.DataFrame, plan: CausalPlan, covariates: list[str], pop_rule: str) -> dict:
    """The headline M1: regression adjustment with arm-specific outcome models.

    Decision M (PHASE1J_PLAN.md section 8.3). The estimator is the interacted
    model Y ~ 1 + T + Xc + T:Xc (covariates centred; arm-specific intercepts and
    slopes), averaged over the plan's estimand population: the treated rows for
    the ATT, every estimation row for the ATE. The SE method is the delta method
    on the interacted model's HC3 sandwich (or CR1 cluster-robust sandwich when
    the plan names a cluster), normal interval -- see
    analysis_helpers.regression_adjustment_interacted and
    runs/phase1j_m1_interacted.md for its 95% coverage and recovery evidence.

    The additive M1 that 1i used (one model, Y ~ T + X) is recorded beside it as
    M1_additive: a labelled sensitivity whose treatment coefficient is a
    variance-weighted average under heterogeneous effects. It is never the
    headline; the runner returns it under the underscore-prefixed
    _sensitivity_records key and run_causal_plan moves it into results.estimates
    as its own record.
    """
    helpers = _helpers()
    out = helpers.regression_adjustment_interacted(
        df, plan.treatment, plan.outcome, covariates, estimand=plan.estimand,
        cluster_col=plan.cluster, family=plan.outcome_family,
    )
    estimate = out.get("att") if plan.estimand == "ATT" else out.get("ate")
    if estimate is None:
        estimate = out.get("estimate")
    record = _record(
        "M1", "M1 regression adjustment (" + plan.estimand + ", interacted arm-specific outcome models, marginal standardization)",
        plan, estimate, out.get("se"), (out.get("ci_lower"), out.get("ci_upper")),
        str(out.get("se_method") or "delta_method_interacted"),
        int((df[plan.treatment] == 1).sum()), int((df[plan.treatment] == 0).sum()), pop_rule,
        estimator=out.get("estimator"),
        model_form=out.get("model_form"),
        centering=out.get("centering"),
        interaction_terms=out.get("interaction_terms"),
        aliased_interaction_terms=out.get("aliased_interaction_terms"),
        aliased_main_effects=out.get("aliased_main_effects"),
        population_averaged_over=out.get("population"),
        n_population=out.get("n_population"),
        n_parameters=out.get("n_parameters"),
        interacted_treatment_coefficient=out.get("interacted_treatment_coefficient"),
        role="estimator",
        headline_eligible=True,
    )
    # The old additive M1, kept as a labelled sensitivity. Never the headline:
    # it is not a declared estimand under heterogeneous effects.
    if plan.estimand == "ATT":
        additive = helpers.regression_adjustment_att(
            df, plan.treatment, plan.outcome, covariates, cluster_col=plan.cluster,
            family=plan.outcome_family, random_state=plan.random_state,
        )
        additive_estimator = "regression_adjustment_att"
    else:
        additive = helpers.regression_adjustment_ate(
            df, plan.treatment, plan.outcome, covariates, cluster_col=plan.cluster,
            family=plan.outcome_family,
        )
        additive_estimator = "regression_adjustment_ate"
    additive_estimate = additive.get("att") if plan.estimand == "ATT" else additive.get("ate")
    if additive_estimate is None:
        additive_estimate = additive.get("estimate")
    sensitivity = _record(
        "M1_additive",
        "M1_additive additive regression adjustment (single outcome model; variance-weighted average effect; sensitivity, never the headline)",
        plan, additive_estimate, additive.get("se"),
        (additive.get("ci_lower"), additive.get("ci_upper")),
        str(additive.get("cluster_se_method") or "hc3"),
        int((df[plan.treatment] == 1).sum()), int((df[plan.treatment] == 0).sum()), pop_rule,
        estimator=additive_estimator,
        model_form="Y ~ 1 + T + X",
        role="sensitivity",
        headline_eligible=False,
        sensitivity_of="M1",
        note=(
            "The additive M1 of 1i: one outcome model, Y ~ T + X. Under "
            "heterogeneous effects its treatment coefficient is a variance-weighted "
            "average of the arm-specific effects (weights e(X)(1-e(X))), not the "
            "declared estimand. It is kept as a labelled sensitivity and is never "
            "the headline; M1 is the interacted estimator."
        ),
    )
    record["_sensitivity_records"] = {"M1_additive": sensitivity}
    return record


def match_nearest_neighbor(ps: np.ndarray, t: np.ndarray, caliper_sd: float = CALIPER_SD) -> dict:
    """Greedy 1:1 nearest-neighbour matching with the documented locks."""
    treated = np.flatnonzero(t == 1)
    control = np.flatnonzero(t == 0)
    with_replacement = len(control) / max(len(treated), 1) < REPLACEMENT_RATIO
    caliper = float(caliper_sd * np.std(ps))
    order = sorted(treated, key=lambda i: (ps[i], i))
    pool = sorted(control, key=lambda i: (ps[i], i))
    pool_ps = [float(ps[i]) for i in pool]
    pairs: list[tuple[int, int]] = []
    unmatched: list[int] = []
    for i in order:
        target = float(ps[i])
        k = bisect.bisect_left(pool_ps, target)
        best = None
        for j in (k - 1, k):
            if 0 <= j < len(pool):
                distance = abs(pool_ps[j] - target)
                key = (distance, pool[j])
                if best is None or key < best[0]:
                    best = (key, j)
        if best is None or best[0][0] > caliper:
            unmatched.append(int(i))
            continue
        j = best[1]
        pairs.append((int(i), int(pool[j])))
        if not with_replacement:
            del pool[j]
            del pool_ps[j]
    return {"pairs": pairs, "unmatched_treated": unmatched, "with_replacement": with_replacement, "caliper": caliper}


def m2_matching(df: pd.DataFrame, plan: CausalPlan, X: np.ndarray, ps: np.ndarray, groups: np.ndarray,
                covariates: list[str], pop_rule: str) -> dict:
    t = df[plan.treatment].to_numpy().astype(int)
    y = df[plan.outcome].to_numpy().astype(float)
    match = match_nearest_neighbor(ps, t)
    pairs = np.array(match["pairs"], dtype=int)
    if len(pairs) == 0:
        raise EngineError("M2: no treated student has a control within the caliper")
    diff = y[pairs[:, 0]] - y[pairs[:, 1]]
    att = float(diff.mean())
    pair_groups = groups[pairs[:, 0]]
    rng = np.random.default_rng(plan.random_state)
    unique = np.unique(pair_groups)
    by_group = {g: diff[pair_groups == g] for g in unique}
    boot = []
    for _ in range(N_BOOT):
        draw = rng.choice(unique, size=len(unique), replace=True)
        values = np.concatenate([by_group[g] for g in draw])
        boot.append(values.mean())
    boot = np.array(boot)
    se = float(boot.std(ddof=1))
    matched = np.concatenate([pairs[:, 0], pairs[:, 1]])
    t_matched = np.concatenate([np.ones(len(pairs)), np.zeros(len(pairs))]).astype(int)
    smd_pre = {c: _smd(X[:, k], t) for k, c in enumerate(covariates)}
    smd_post = {c: _smd(X[matched, k], t_matched) for k, c in enumerate(covariates)}
    return _record(
        "M2", "M2 propensity-score matching (ATT)", plan, att, se,
        (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
        "cluster_bootstrap_matched_pairs" if plan.cluster else "bootstrap_matched_pairs",
        int(len(pairs)), int(len(np.unique(pairs[:, 1]))), pop_rule,
        n_matched=int(len(pairs)), n_unmatched_treated=len(match["unmatched_treated"]),
        caliper_used=match["caliper"], with_replacement=match["with_replacement"], n_bootstrap=N_BOOT,
        balance={"smd_max_pre": max(smd_pre.values()), "smd_max_post": max(smd_post.values()),
                 "smd_post": smd_post},
        _balance=_balance_maps(X, covariates, t, X[matched], t_matched, None,
                               "1:1 nearest-neighbour propensity matching (matched pairs)"),
    )


def _wls_cluster_se(y: np.ndarray, t: np.ndarray, w: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """Coefficient on T and its cluster-robust sandwich SE (statsmodels' CR1)."""
    X = np.column_stack([np.ones(len(t)), t])
    WX = X * w[:, None]
    bread = np.linalg.inv(X.T @ WX)
    beta = bread @ (WX.T @ y)
    resid = y - X @ beta
    scores = WX * resid[:, None]
    meat = np.zeros((2, 2))
    unique, index = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(unique), 2))
    np.add.at(sums, index, scores)
    meat = sums.T @ sums
    n, k, g = len(y), 2, len(unique)
    correction = (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = correction * bread @ meat @ bread
    return float(beta[1]), float(math.sqrt(cov[1, 1]))


def m3_ipw(df: pd.DataFrame, plan: CausalPlan, ps: np.ndarray, groups: np.ndarray, pop_rule: str,
           X: np.ndarray | None = None, covariates: list[str] | None = None) -> dict:
    t = df[plan.treatment].to_numpy().astype(int)
    y = df[plan.outcome].to_numpy().astype(float)
    e = np.clip(ps, *E_CLIP)
    if plan.estimand == "ATT":
        w = np.where(t == 1, 1.0, e / (1.0 - e))
        weights = "ATT: treated 1, controls e/(1-e)"
    else:
        p = t.mean()
        w = np.where(t == 1, p / e, (1.0 - p) / (1.0 - e))
        weights = "ATE: stabilized, treated P(T=1)/e, controls P(T=0)/(1-e)"
    estimate, se = _wls_cluster_se(y, t, w, groups)
    ess = {arm: float(w[t == k].sum() ** 2 / (w[t == k] ** 2).sum()) for arm, k in (("treated", 1), ("control", 0))}
    n_clusters = len(np.unique(groups))
    return _record(
        "M3", "M3 inverse-probability weighting (" + plan.estimand + ")", plan, estimate, se,
        _ci(estimate, se, n_clusters), "cluster_robust_wls" if plan.cluster else "robust_wls",
        int((t == 1).sum()), int((t == 0).sum()), pop_rule,
        weights=weights, ess=ess, max_weight=float(w.max()),
        ess_flag=bool(ess["control"] < 0.5 * (t == 0).sum()),
        **({"_balance": _balance_maps(X, list(covariates), t, X, t, w, "inverse-probability weights (" + weights + ")")}
           if X is not None and covariates else {}),
    )


def m4_aipw(df: pd.DataFrame, plan: CausalPlan, X: np.ndarray, groups: np.ndarray, pop_rule: str) -> dict:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    t = df[plan.treatment].to_numpy().astype(int)
    y = df[plan.outcome].to_numpy().astype(float)
    mu0 = np.zeros(len(t))
    mu1 = np.zeros(len(t))
    e = np.zeros(len(t))
    n_splits = min(N_FOLDS, len(np.unique(groups)))
    for train, test in GroupKFold(n_splits=n_splits).split(X, t, groups):
        for arm, target in ((1, mu1), (0, mu0)):
            rows = train[t[train] == arm]
            model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=plan.random_state)
            model.fit(X[rows], y[rows])
            target[test] = model.predict(X[test])
        e[test] = LogisticRegression(max_iter=5000, random_state=plan.random_state).fit(X[train], t[train]).predict_proba(X[test])[:, 1]
    e = np.clip(e, *E_CLIP)
    if plan.estimand == "ATT":
        p = t.mean()
        resid0 = y - mu0
        score = (t * resid0 - (1 - t) * e / (1 - e) * resid0) / p
        estimate = float(score.mean())
        phi = score - t * estimate / p
    else:
        score = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
        estimate = float(score.mean())
        phi = score - estimate
    sums = pd.Series(phi).groupby(groups).sum().to_numpy()
    se = float(math.sqrt(np.sum(sums ** 2)) / len(phi))
    return _record(
        "M4", "M4 augmented inverse-probability weighting (" + plan.estimand + ", cross-fitted)", plan,
        estimate, se, _ci(estimate, se, len(sums)),
        "influence_function_cluster_sums" if plan.cluster else "influence_function",
        int((t == 1).sum()), int((t == 0).sum()), pop_rule, cross_fitting_folds=n_splits,
    )


def _m5_crossfit_first_stages(
    forest: Any, y: np.ndarray, t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """M5's own cross-fitted E[Y|X] and P(T=1|X), in the estimation sample's row order.

    econml 0.16.0 keeps the cross-fitted first-stage residuals when the fit is
    given cache_values=True: nuisances is (Y_res, T_res) with
    Y_res = Y - E[Y|X] and T_res = T - P(T=1|X), and the cached Y/T are the
    inputs in row order (checked here; a record in another order is refused
    rather than combined with the wrong rows). A version that keeps no cached
    values is refused rather than silently replaced by a different first stage:
    the approved ATT score is built from M5's own.
    """
    cached = getattr(forest, "_cached_values", None)
    nuisances = getattr(cached, "nuisances", None) if cached is not None else None
    if not nuisances or len(nuisances) != 2:
        raise EngineError(
            "M5's ATT score needs M5's cross-fitted first stages, but econml kept no cached "
            "values (cache_values=True; econml 0.16.0 in the sandbox image)"
        )
    y_res = np.asarray(nuisances[0], dtype=float).ravel()
    t_res = np.asarray(nuisances[1], dtype=float).ravel()
    if y_res.size != y.size or t_res.size != t.size:
        raise EngineError("M5's cached first-stage residuals do not cover the estimation sample")
    cached_y = getattr(cached, "Y", None)
    cached_t = getattr(cached, "T", None)
    if cached_y is not None and not np.allclose(np.asarray(cached_y, dtype=float).ravel(), y):
        raise EngineError("M5's cached first stages are not in the estimation sample's row order")
    if cached_t is not None and not np.allclose(np.asarray(cached_t, dtype=float).ravel(), t):
        raise EngineError("M5's cached first stages are not in the estimation sample's row order")
    return y - y_res, t - t_res


def m5_att_aipw_score(
    mu: np.ndarray, e: np.ndarray, tau: np.ndarray,
    y: np.ndarray, t: np.ndarray, groups: np.ndarray,
) -> dict:
    """The engine's ATT AIPW score with M5's cross-fitted control mean and forest CATE.

    The control mean is E[Y|X] - e(X) tau(X): Y is the control outcome plus the
    treated effect, so the control mean is the marginal mean minus the
    propensity-weighted effect. The score, influence function, cluster-sum SE
    and interval are the engine's ATT AIPW shape (m4_aipw's ATT branch), with
    the propensity clipped exactly as M4 clips it.
    """
    e = np.clip(e, *E_CLIP)
    m0 = mu - e * tau
    p = float(t.mean())
    resid0 = y - m0
    score = (t * resid0 - (1 - t) * e / (1 - e) * resid0) / p
    estimate = float(score.mean())
    phi = score - t * estimate / p
    sums = pd.Series(phi).groupby(groups).sum().to_numpy()
    se = float(math.sqrt(float(np.sum(sums ** 2))) / len(phi))
    return {
        "estimate": estimate,
        "se": se,
        "ci": _ci(estimate, se, len(sums)),
        "n_clusters": int(len(sums)),
        "detail": {
            "control_mean": "E[Y|X] - e(X) * tau(X) from M5's cross-fitted first stages and forest",
            "cate": "forest.effect(X), the same CATE the record already reports",
            "propensity_clip": list(E_CLIP),
            "score_p01": round(float(np.percentile(score, 1)), 4),
            "score_p99": round(float(np.percentile(score, 99)), 4),
            "n_treated": int((t == 1).sum()),
            "n_control": int((t == 0).sum()),
            "n_clusters": int(len(sums)),
        },
    }


def m5_causal_forest(df: pd.DataFrame, plan: CausalPlan, X: np.ndarray, groups: np.ndarray, pop_rule: str) -> dict:
    t = df[plan.treatment].to_numpy().astype(int)
    try:
        from econml.dml import CausalForestDML
    except ImportError:
        return {
            "method_name": "M5 causal forest (" + plan.estimand + ")",
            "estimand": plan.estimand,
            "status": "not_run",
            "reason": "econml is not installed here (it is in the sandbox image)",
            "engine": "src.analysis_engine",
        }
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    y = df[plan.outcome].to_numpy().astype(float)
    # Round two (owner-approved 2026-11-07): an ATT plan's record is a proper
    # ATT AIPW score, so the fit keeps its cross-fitted first stages, which
    # econml exposes only with cache_values=True. ATE plans are unchanged.
    att = plan.estimand == "ATT"
    forest = CausalForestDML(
        model_y=GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=plan.random_state),
        model_t=GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=plan.random_state),
        discrete_treatment=True, n_estimators=500, honest=True, cv=N_FOLDS,
        random_state=plan.random_state, inference="auto",
    )
    forest.fit(y, t, X=X, groups=groups if plan.cluster else None, cache_values=att)
    cate = np.asarray(forest.effect(X), dtype=float).ravel()
    cate_percentiles = {str(q): float(np.percentile(cate, q)) for q in (10, 25, 50, 75, 90)}
    if att:
        mu, e = _m5_crossfit_first_stages(forest, y, t)
        score = m5_att_aipw_score(mu, e, cate, y, t, groups)
        # econml's att__inference(T=1) is the ATE-style pseudo-outcome averaged
        # over the T=1 rows, not an ATT-weighted average (Part 4, 2026-11-07).
        # It stays only as a diagnostic: recorded in engine_results.json under
        # econml_att_diagnostic, which the orchestrator never copies into
        # results.json, so no table, figure, fact or sentence can cite it.
        inference = forest.att__inference(T=1)
        diagnostic_point = float(np.ravel(getattr(inference, "point_estimate", np.nan))[0])
        diagnostic_se = float(np.ravel(getattr(inference, "stderr", np.nan))[0])
        try:
            low, high = inference.conf_int()
            diagnostic_ci = [float(np.ravel(low)[0]), float(np.ravel(high)[0])]
        except Exception:  # noqa: BLE001 - a diagnostic is optional
            diagnostic_ci = None
        record = _record(
            "M5", "M5 causal forest (ATT, cross-fitted ATT AIPW score)", plan,
            score["estimate"], score["se"], score["ci"],
            "crossfit_att_aipw_cluster_sums" if plan.cluster else "crossfit_att_aipw_influence_function",
            int((t == 1).sum()), int((t == 0).sum()), pop_rule,
            cate_percentiles=cate_percentiles,
            att_score=score["detail"],
        )
        record["_econml_att_diagnostic"] = {
            "source": "econml.CausalForestDML.att__inference(T=1)",
            "detail": (
                "the ATE-style doubly robust pseudo-outcome averaged over the T=1 rows; "
                "not an ATT-weighted average"
            ),
            "citable": False,
            "point": diagnostic_point,
            "se": diagnostic_se,
            "ci": diagnostic_ci,
        }
        return record
    inference = forest.ate__inference()
    # econml returns NormalInferenceResults (point_estimate / stderr /
    # conf_int) here; a population summary would carry *_mean names.
    point = float(np.ravel(getattr(inference, "point_estimate", getattr(inference, "mean_point", np.nan)))[0])
    se = float(np.ravel(getattr(inference, "stderr", getattr(inference, "stderr_mean", np.nan)))[0])
    low, high = inference.conf_int() if hasattr(inference, "conf_int") else inference.conf_int_mean()
    return _record(
        "M5", "M5 causal forest (" + plan.estimand + ", doubly robust average)", plan, point, se,
        (float(np.ravel(low)[0]), float(np.ravel(high)[0])),
        "econml_dr_" + plan.estimand.lower() + "_inference", int((t == 1).sum()), int((t == 0).sum()), pop_rule,
        cate_percentiles=cate_percentiles,
    )


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


def consistency(estimates: dict[str, dict]) -> dict:
    """Flags the 1i failure modes: mixed estimands or populations, SE outliers."""
    ran = {m: e for m, e in estimates.items() if isinstance(e, dict) and e.get("point_estimate") is not None}
    estimands = sorted({e.get("estimand") for e in ran.values()})
    populations = sorted({e.get("population") for e in ran.values()})
    ses = {m: e["se"] for m, e in ran.items() if isinstance(e.get("se"), (int, float)) and e["se"] > 0}
    outliers = []
    for method, se in ses.items():
        others = [v for k, v in ses.items() if k != method]
        if len(others) >= 2:
            median = float(np.median(others))
            if se >= SE_OUTLIER_RATIO * median:
                outliers.append({"method": method, "se": se, "median_other_se": median, "ratio": se / median})
    return {
        "one_estimand": len(estimands) <= 1,
        "estimands": estimands,
        "one_population": len(populations) <= 1,
        "se_outliers": outliers,
        "ok": len(estimands) <= 1 and len(populations) <= 1 and not outliers,
    }


def method_disagreements(
    estimates: dict[str, dict], primary: str, *, threshold_se: float = 2.0
) -> list[dict]:
    """Methods whose point estimate differs from the primary's by more than two primary SEs.

    Round five (2026-11-08): the old Analyst prompt asked the Analyst to flag a
    method more than two standard errors from the primary, but the Analyst never
    sees the engine's estimates and consistency() does not record it. The engine
    records the check itself here; the orchestrator turns each finding into one
    plain-language warning at adoption and copies the list into results["engine"].

    The reading is the old prompt's: |other.point_estimate -
    primary.point_estimate| > threshold_se * primary.se, strictly greater.
    Sensitivity records (M1_additive) are skipped: they are intentionally
    different estimators, not method claims. The list is NOT part of
    consistency(): consistency()["ok"] stays the proposal-3 evidence.

    Numbers only; never raises; [] when the primary has no usable point
    estimate or a non-positive SE, or the estimates block is malformed.
    """
    if not isinstance(estimates, dict):
        return []
    record = estimates.get(primary) if isinstance(primary, str) else None
    if not isinstance(record, dict):
        return []
    point = record.get("point_estimate")
    se = record.get("se")
    if isinstance(point, bool) or not isinstance(point, (int, float)):
        return []
    if isinstance(se, bool) or not isinstance(se, (int, float)) or se <= 0:
        return []
    findings: list[dict] = []
    for method, entry in estimates.items():
        if method == primary or not isinstance(entry, dict):
            continue
        if str(entry.get("role") or "") == "sensitivity":
            continue
        other_point = entry.get("point_estimate")
        if isinstance(other_point, bool) or not isinstance(other_point, (int, float)):
            continue
        difference = float(other_point) - float(point)
        standard_errors = abs(difference) / float(se)
        if standard_errors > float(threshold_se):
            findings.append(
                {
                    "method": str(method),
                    "primary": str(primary),
                    "point_estimate": float(other_point),
                    "se": entry.get("se"),
                    "primary_point_estimate": float(point),
                    "primary_se": float(se),
                    "difference": difference,
                    "standard_errors": standard_errors,
                    "threshold_se": float(threshold_se),
                }
            )
    return findings


def run_causal_plan(frame: pd.DataFrame, plan: CausalPlan) -> dict:
    """Run the plan; returns the results-contract fragment the paper reads."""
    plan.validate(frame)
    df = frame.dropna(subset=[plan.treatment, plan.outcome, *plan.covariates]).reset_index(drop=True)
    df[plan.treatment] = df[plan.treatment].astype(int)
    covariates, dropped = full_rank_covariates(df, plan.covariates)
    X_all = df[covariates].to_numpy(dtype=float)
    T_all = df[plan.treatment].to_numpy().astype(int)
    pop = population(df, plan, X_all, T_all)
    sample = df.loc[pop.keep].reset_index(drop=True)
    X = X_all[pop.keep]
    ps = pop.propensity[pop.keep] if plan.population == "analytic" else _propensity(X, sample[plan.treatment].to_numpy(), plan.random_state)
    groups = _cluster_ids(sample, plan)
    estimates: dict[str, dict] = {}
    econml_att_diagnostics: dict[str, dict] = {}
    runners = {
        "M1": lambda: m1_regression_adjustment(sample, plan, covariates, pop.rule),
        "M2": lambda: m2_matching(sample, plan, X, ps, groups, covariates, pop.rule),
        "M3": lambda: m3_ipw(sample, plan, ps, groups, pop.rule, X, covariates),
        "M4": lambda: m4_aipw(sample, plan, X, groups, pop.rule),
        "M5": lambda: m5_causal_forest(sample, plan, X, groups, pop.rule),
    }
    for method in plan.methods:
        if method not in runners:
            raise EngineError("the engine has no implementation of " + repr(method))
        record = runners[method]()
        # Round two: M5's non-citable econml att__inference diagnostic is kept
        # out of the estimates block (and so out of results.json).
        econml_att_diagnostic = record.pop("_econml_att_diagnostic", None)
        if econml_att_diagnostic is not None:
            econml_att_diagnostics[method] = econml_att_diagnostic
        # A runner may return labelled sensitivity records beside its method
        # record (M1 does: the old additive estimator as M1_additive). They join
        # results.estimates with their own names and are never a method claim.
        sensitivity_records = record.pop("_sensitivity_records", None) or {}
        estimates[method] = record
        for name, sensitivity in sensitivity_records.items():
            if name in estimates or name in plan.methods:
                raise EngineError("a sensitivity record would shadow " + repr(name))
            estimates[name] = sensitivity
    y_sample = sample[plan.outcome].astype(float)
    treated = sample[plan.treatment] == 1
    # Figure data, recorded once by the engine: covariate balance per method
    # (love plot, balance table) and the propensity scores the estimators used
    # (overlap plot). Kept out of the estimate records.
    balance = {
        method: record.pop("_balance") for method, record in estimates.items() if isinstance(record.get("_balance"), dict)
    }
    t_sample = sample[plan.treatment].to_numpy().astype(int)
    propensity_scores = {
        "treated": [round(float(v), 6) for v in ps[t_sample == 1]],
        "comparison": [round(float(v), 6) for v in ps[t_sample == 0]],
        "trim_thresholds": [TRIM_LOW, TRIM_HIGH] if plan.population == "overlap_05_95" else [],
        "population": pop.rule,
        "source": "src.analysis_engine",
    }
    return {
        "engine": "src.analysis_engine",
        "plan": asdict(plan),
        "design": {"covariates_used": covariates, "covariates_dropped": dropped, "rank": len(covariates) + 1},
        "population": {
            "rule": pop.rule, "n_input": int(len(df)), "n": int(len(sample)), "n_dropped": pop.n_dropped,
            "n_treated": int((sample[plan.treatment] == 1).sum()), "n_control": int((sample[plan.treatment] == 0).sum()),
            **pop.detail,
        },
        "estimand": plan.estimand,
        "estimates": estimates,
        **({"econml_att_diagnostic": econml_att_diagnostics} if econml_att_diagnostics else {}),
        "consistency": consistency(estimates),
        "method_disagreements": method_disagreements(estimates, plan.primary),
        "balance_diagnostics": balance,
        "propensity_scores": propensity_scores,
        # The outcome on the estimation sample (after missing-data drops and
        # the population rule): the E-value baseline is read from here.
        "outcome": {
            "binary": bool(set(pd.unique(y_sample)) <= {0.0, 1.0}),
            "mean_treated": float(y_sample[treated].mean()),
            "mean_control": float(y_sample[~treated].mean()),
            "sd": float(y_sample.std()),
        },
    }


# ---------------------------------------------------------------------------
# Psychometrics: one checked reverse-coding step
# ---------------------------------------------------------------------------
#
# Before 1j the DataEngineer's LLM reverse-coded items from a prompt
# instruction and the Analyst's script could do it again. ho_psy_interest r2
# and r3 shipped the two reverse-keyed items with standardized loadings of
# -.735 and -.786 and alpha .053: the item file was reversed correctly (both
# items correlate +.48/+.57 with "enjoying math"), and the estimation path
# reversed them a second time. r1, same file, loaded them at +.735/+.786
# (alpha .795).

DIRECTION_MIN_ABS_R = 0.05


def check_item_direction(items: pd.DataFrame, item_columns: list[str], reverse_items: list[str]) -> dict:
    """Is every declared reverse item already scored in the scale's direction?

    The anchor is the mean of the items that are NOT reverse-keyed. A reverse
    item that correlates positively with it is reversed; negatively, it is
    not; |r| < .05 is undetermined. Pairwise-complete rows only.
    """
    reverse = [c for c in reverse_items if c in items.columns]
    anchors = [c for c in item_columns if c in items.columns and c not in reverse]
    record: dict = {"anchors": anchors, "items": {}, "state": "no_reverse_items" if not reverse else "unknown"}
    if not reverse:
        return record
    if not anchors:
        record["state"] = "undetermined"
        record["reason"] = "every item is reverse-keyed; no anchor"
        return record
    anchor = items[anchors].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    states = []
    for column in reverse:
        values = pd.to_numeric(items[column], errors="coerce")
        both = values.notna() & anchor.notna()
        r = float(np.corrcoef(values[both], anchor[both])[0, 1]) if both.sum() > 2 else float("nan")
        state = "undetermined" if not (abs(r) >= DIRECTION_MIN_ABS_R) else ("reversed" if r > 0 else "not_reversed")
        record["items"][column] = {"r_with_anchor": r, "state": state}
        states.append(state)
    record["state"] = states[0] if len(set(states)) == 1 else "mixed"
    return record


def reverse_items_in_code(items: pd.DataFrame, columns: list[str], codes: Optional[list[float]] = None) -> pd.DataFrame:
    """x -> (min + max) - x on the declared response codes (or the observed range)."""
    out = items.copy()
    for column in columns:
        values = pd.to_numeric(out[column], errors="coerce")
        low, high = (min(codes), max(codes)) if codes else (values.min(), values.max())
        out[column] = (low + high) - values
    return out


def reverse_coding_findings(results: dict, reverse_items: list[str]) -> list[dict]:
    """A reverse-keyed item that loads negatively on the estimation path.

    The item file is reversed and checked before the Analyst runs (DataEngineer
    validation), so a negative standardized loading means the estimation path
    reversed the item again.
    """
    findings: list[dict] = []
    measurement = (results or {}).get("measurement_results") or {}
    if not isinstance(measurement, dict) or not reverse_items:
        return findings
    for block_name, block in measurement.items():
        loadings = block.get("loadings") if isinstance(block, dict) else None
        if not isinstance(loadings, list):
            continue
        for row in loadings:
            if not isinstance(row, dict) or row.get("item") not in reverse_items:
                continue
            value = row.get("est_std")
            if isinstance(value, (int, float)) and value < 0:
                findings.append({
                    "code": "reverse_coding_contradiction",
                    "block": block_name,
                    "item": row.get("item"),
                    "est_std": float(value),
                    "message": (
                        "reverse-keyed item " + str(row.get("item")) + " loads " + f"{value:.3f}" + " in " + block_name
                        + ": the item file is already reversed, so the estimation path reversed it again"
                    ),
                })
    return findings



# ---------------------------------------------------------------------------
# Sensitivity: the E-value of the engine's primary estimate
# ---------------------------------------------------------------------------


def _evalue_rr(rr: float) -> float:
    rr = rr if rr >= 1 else 1.0 / rr
    return float(rr + math.sqrt(rr * (rr - 1.0)))


def e_values(estimate: float, ci_lower: float, ci_upper: float, *, outcome_binary: bool,
             baseline: float) -> dict:
    """VanderWeele & Ding (2017) E-values for the point estimate and the CI bound nearer the null.

    Binary outcome: the risk difference becomes a risk ratio against
    ``baseline``, the counterfactual risk of the estimand's population
    (treated risk minus the ATT, or the control risk for the ATE).
    Continuous outcome: ``baseline`` is the outcome SD and the standardized
    difference d maps to RR ~ exp(0.91 d) (VanderWeele & Ding appendix).
    A CI that includes no effect has E-value 1 for the bound.
    """
    def rr_of(value: float) -> float:
        if outcome_binary:
            return max((baseline + value) / baseline, 1e-12) if baseline > 0 else float("nan")
        return math.exp(0.91 * value / baseline) if baseline > 0 else float("nan")

    point = _evalue_rr(rr_of(estimate))
    crosses = ci_lower <= 0 <= ci_upper
    near = ci_lower if estimate > 0 else ci_upper
    bound = 1.0 if crosses else _evalue_rr(rr_of(near))
    return {
        "e_value_point": point,
        "e_value_ci": bound,
        "scale": "risk difference to risk ratio" if outcome_binary else "standardized difference, RR ~ exp(0.91 d)",
        "baseline": float(baseline),
    }


# ---------------------------------------------------------------------------
# From the locked spec to the engine's records (runs on the host or in the sandbox)
# ---------------------------------------------------------------------------

ENGINE_METHODS = ("M1", "M2", "M3", "M4", "M5")
CLUSTER_COLUMN = "_school_id"
RESULTS_FILE = "engine_results.json"
PLAN_FILE = "engine_plan.json"

#: The spec fields a plan is built from. The locked spec's value wins: the
#: ProblemFormulator's refinement carries the locked estimand and adjustment
#: set (orchestrator contract keys) but not the method lists.
PLAN_SPEC_KEYS = (
    "task_type", "estimand", "adjustment_set", "overlap_population",
    "primary_method", "secondary_methods", "comparator_method", "exclude_methods",
)

#: The sandbox runs `python -c <code>` with the run directory as /workspace and
#: as the working directory; the orchestrator writes engine_plan.json there and
#: copies analysis_engine.py and analysis_helpers.py beside it.
ENGINE_DRIVER = (
    "import sys, json\n"
    "sys.path.insert(0, '.')\n"
    "import analysis_engine\n"
    "out = analysis_engine.run_engine_files('.')\n"
    "print('ENGINE_STATUS ' + json.dumps({'status': out.get('status'), 'error': out.get('error')}))\n"
)


#: The fields a psychometric plan is built from; the locked spec's value wins.
PSY_PLAN_SPEC_KEYS = (
    "task_type", "item_columns", "factor_model", "method_battery", "estimator_plan",
    "primary_analysis", "grouping_vars", "grouping_levels", "reverse_items",
)


def plan_spec(
    research_spec: dict | None, locked_spec: dict | None, keys: tuple[str, ...] = PLAN_SPEC_KEYS,
) -> dict:
    """The spec a plan is built from: the run's spec with the locked plan fields."""
    spec = dict(research_spec) if isinstance(research_spec, dict) else {}
    if isinstance(locked_spec, dict):
        for key in keys:
            if key in locked_spec:
                spec[key] = locked_spec[key]
    return spec


def file_sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan_from_record(record: dict) -> CausalPlan:
    """The CausalPlan written to engine_plan.json (lists back to tuples)."""
    fields = dict(record)
    fields["covariates"] = tuple(fields.get("covariates") or ())
    fields["methods"] = tuple(fields.get("methods") or ())
    return CausalPlan(**fields)


def plan_declaration(spec: dict) -> dict:
    """The spec's estimand and overlap population, read by the Q46 guard's reader.

    Host only (the sandbox runs a finished plan): one reading of the spec for
    the guard and the engine, with its provenance (estimand_source says when
    the estimand is the guard's ATE default rather than a declaration).
    """
    from src.causal_data_contract import resolve_positivity_spec

    declared = resolve_positivity_spec(spec)
    return {
        key: declared[key]
        for key in ("estimand", "estimand_source", "overlap_population", "overlap_population_source")
    }


def plan_from_spec(spec: dict, frame_meta: dict, frame_columns: list[str]) -> CausalPlan:
    """The engine plan, by code, from the locked spec and the recorded analysis frame."""
    declaration = plan_declaration(spec)
    estimand = str(declaration["estimand"])
    overlap = declaration["overlap_population"]
    if overlap:
        bounds = (float(overlap["propensity_min"]), float(overlap["propensity_max"]))
        if bounds != (TRIM_LOW, TRIM_HIGH):
            raise EngineError(
                "the engine implements the [.05, .95] overlap population; the spec declares ["
                + format(bounds[0], "g") + ", " + format(bounds[1], "g") + "]"
            )
    treatment = frame_meta.get("treatment_col")
    outcome = frame_meta.get("outcome_col")
    if not treatment or not outcome:
        raise EngineError("analysis_frame.json names no treatment_col/outcome_col")
    frame = pd.DataFrame(columns=list(frame_columns))
    covariates = plan_covariates(frame, list(spec.get("adjustment_set") or []))
    population_name = "overlap_05_95" if overlap else "analytic"
    def _extract_engine_method(raw_m: object) -> str:
        import re as _re

        s = str(raw_m or "").strip()
        if s in ENGINE_METHODS:
            return s
        m_hit = _re.match(r"^(M\d+)\b", s)
        return m_hit.group(1) if (m_hit and m_hit.group(1) in ENGINE_METHODS) else s

    primary = _extract_engine_method(spec.get("primary_method") or "")
    excluded = {_extract_engine_method(m) for m in (spec.get("exclude_methods") or [])}
    declared = [
        primary,
        *[_extract_engine_method(m) for m in list(spec.get("secondary_methods") or [])],
        _extract_engine_method(spec.get("comparator_method") or ""),
    ]
    methods = [m for m in declared if m in ENGINE_METHODS and m not in excluded]
    if primary not in methods:
        raise EngineError(
            "the spec's primary method " + repr(primary) + " is not one the engine runs ("
            + ", ".join(ENGINE_METHODS) + ", less exclude_methods)"
        )
    return CausalPlan(
        estimand=estimand, treatment=str(treatment), outcome=str(outcome), covariates=covariates,
        cluster=CLUSTER_COLUMN if CLUSTER_COLUMN in frame_columns else None,
        population=population_name, methods=tuple(dict.fromkeys(methods)), primary=primary,
    )


def plan_fingerprint(plan: CausalPlan, frame_sha256: str) -> str:
    import hashlib
    import json as _json

    payload = _json.dumps({"plan": asdict(plan), "frame_sha256": frame_sha256}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_engine_files(run_dir: str) -> dict:
    """Run the plan in engine_plan.json on analysis_frame.csv; write engine_results.json.

    The plan is built on the host (plan_from_spec over plan_spec) and run here
    as written; the frame must be the one the plan was fingerprinted on.
    """
    import json as _json
    import os

    out: dict = {"engine": "src.analysis_engine", "status": "error"}
    try:
        with open(os.path.join(run_dir, PLAN_FILE), encoding="utf-8") as fh:
            record = _json.load(fh)
        if record.get("kind") == PSY_KIND:
            out = run_psychometric_files(run_dir, record)
            with open(os.path.join(run_dir, RESULTS_FILE), "w", encoding="utf-8") as fh:
                _json.dump(out, fh, indent=1, default=str)
            return out
        plan = plan_from_record(record["plan"])
        frame_path = os.path.join(run_dir, "analysis_frame.csv")
        sha = file_sha256(frame_path)
        if sha != record.get("frame_sha256"):
            raise EngineError("analysis_frame.csv is not the frame the plan was built on (sha256 differs)")
        frame = pd.read_csv(frame_path)
        result = run_causal_plan(frame, plan)
        primary = result["estimates"].get(plan.primary) or {}
        if primary.get("point_estimate") is not None and primary.get("ci_lower") is not None:
            outcome = result["outcome"]
            if outcome["binary"]:
                # The treated students' risk without treatment (ATT) or the
                # untreated risk (ATE), on the estimation sample.
                baseline = (
                    outcome["mean_treated"] - primary["point_estimate"] if plan.estimand == "ATT"
                    else outcome["mean_control"]
                )
            else:
                baseline = outcome["sd"]
            result["sensitivity"] = e_values(
                primary["point_estimate"], primary["ci_lower"], primary["ci_upper"],
                outcome_binary=outcome["binary"], baseline=baseline,
            )
        result["fingerprint"] = plan_fingerprint(plan, sha)
        result["engine_source_sha256"] = file_sha256(os.path.abspath(__file__))
        result["status"] = "ok"
        out = result
    except Exception as exc:  # noqa: BLE001 - recorded; the orchestrator decides
        out["error"] = type(exc).__name__ + ": " + str(exc)
    with open(os.path.join(run_dir, RESULTS_FILE), "w", encoding="utf-8") as fh:
        _json.dump(out, fh, indent=1, default=str)
    return out


# ---------------------------------------------------------------------------
# Psychometrics: the battery by code (Phase 1j WP4 part 4c)
# ---------------------------------------------------------------------------
#
# Before 1j the Analyst wrote the script that called the certified psy_*
# wrappers. The 1i records show what that costs: a second reverse-coding
# (interest r2/r3), a primary P6 that failed on a keyword the wrapper does not
# take (hsls r1/r2), DIF that failed because 1.0 never equals "1" (els r2), a
# P6 sensitivity fitted with ML and labelled MLR, helper outputs re-wrapped or
# renamed. The engine calls the same wrappers, by code, from the locked spec,
# and keeps their outputs verbatim.

PSY_KIND = "psychometrics"
PSY_BATTERY = ("P1", "P2", "P3", "P4", "P5", "P6")
PSY_ITEMS_FILE = "items_analytic.csv"

#: Missing-value labels of the NCES registries (hsls09_public.yaml
#: missingness.sentinel_codes_or_labels); a negative numeric code is a
#: sentinel too.
MISSING_GROUP_LABELS = frozenset({
    "Missing", "Unit non-response", "Don't know", "Data suppressed",
    "Component not applicable", "Item legitimate skip/NA", "Nonrespondent",
})


@dataclass(frozen=True)
class PsychometricPlan:
    """What the locked spec declares; the engine decides nothing else."""

    items: tuple[str, ...]
    model: str
    battery: tuple[str, ...]
    primary: str
    ordinal: bool
    numeric_sensitivity: bool
    groups: tuple[str, ...] = ()
    #: Typed levels per grouping variable, from the locked spec's
    #: grouping_levels; a binary grouping needs none.
    levels: tuple[tuple[str, tuple[str, ...]], ...] = ()
    kind: str = PSY_KIND


def _model_indicators(model: str) -> list[str]:
    """The indicators of a lavaan measurement model ("F =~ a + b")."""
    found: list[str] = []
    for line in str(model or "").replace(";", "\n").splitlines():
        if "=~" not in line:
            continue
        for term in line.split("=~", 1)[1].split("+"):
            name = term.strip().split("*")[-1].strip()
            if name and name not in found:
                found.append(name)
    return found


def psychometric_plan_from_spec(spec: dict, file_columns: list[str]) -> PsychometricPlan:
    """The psychometric plan, by code, from the locked spec and the item file's columns."""
    items = [str(item) for item in (spec.get("item_columns") or [])]
    if not items:
        raise EngineError("the spec declares no item_columns")
    model = str(spec.get("factor_model") or "").strip()
    if not model:
        raise EngineError("the spec declares no factor_model")
    stray = [name for name in _model_indicators(model) if name not in items]
    if stray:
        raise EngineError("the factor_model names indicators that are not item_columns: " + ", ".join(stray))
    battery_declared = [str(m) for m in (spec.get("method_battery") or [])]
    # Methods outside P1-P6 (P7 CDM) stay with the Analyst's certified-helper
    # call; the orchestrator records them as not_by_engine.
    battery = tuple(m for m in PSY_BATTERY if m in battery_declared)
    if "P2" in battery and "P3" not in battery:
        raise EngineError("P2 (omega) is computed from the P3 CFA, which the battery does not declare")
    raw_primary = spec.get("primary_analysis")
    if isinstance(raw_primary, Mapping):
        primary = str(raw_primary.get("method") or "").strip()
    elif isinstance(raw_primary, str):
        primary = raw_primary.strip()
    else:
        primary = ""
    if primary not in battery:
        raise EngineError("the spec's primary analysis " + repr(primary) + " is not in its battery " + str(list(battery)))
    groups = tuple(str(g) for g in (spec.get("grouping_vars") or []))
    absent = [c for c in (*items, *(groups if {"P5", "P6"} & set(battery) else ())) if c not in file_columns]
    if absent:
        raise EngineError("columns missing from " + PSY_ITEMS_FILE + ": " + ", ".join(absent))
    declared_plan = spec.get("estimator_plan")
    estimator_plan: dict = declared_plan if isinstance(declared_plan, dict) else {}
    ordinal = bool(estimator_plan.get("ordinal_items"))
    declared_levels = spec.get("grouping_levels")
    typed: dict = declared_levels if isinstance(declared_levels, dict) else {}
    levels = tuple(
        (str(var), tuple(str(level) for level in (typed.get(var) or ())))
        for var in groups if typed.get(var)
    )
    return PsychometricPlan(
        items=tuple(items), model=model, battery=battery, primary=primary, ordinal=ordinal,
        numeric_sensitivity=ordinal and str(estimator_plan.get("numeric_sensitivity") or "").upper() == "MLR",
        groups=groups if {"P5", "P6"} & set(battery) else (), levels=levels,
    )


def psychometric_plan_from_record(record: dict) -> PsychometricPlan:
    fields = dict(record)
    for key in ("items", "battery", "groups"):
        fields[key] = tuple(fields.get(key) or ())
    fields["levels"] = tuple((str(var), tuple(lv)) for var, lv in (fields.get("levels") or ()))
    return PsychometricPlan(**fields)


def psychometric_fingerprint(plan: PsychometricPlan, items_sha256: str) -> str:
    import hashlib
    import json as _json

    payload = _json.dumps({"plan": asdict(plan), "items_sha256": items_sha256}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def group_labels(values: pd.Series) -> pd.Series:
    """Group codes as text: 1.0 and 1 are "1"; negative codes and missing labels are NA."""
    def label(value: Any) -> Any:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            number = float(value)
            if number < 0:
                return None
            return str(int(number)) if number.is_integer() else str(number)
        text = str(value).strip()
        if not text or text in MISSING_GROUP_LABELS:
            return None
        try:
            number = float(text)
        except ValueError:
            return text
        if number < 0:
            return None
        return str(int(number)) if number.is_integer() else text
    return values.map(label)


def comparison_levels(labels: pd.Series, var: str, plan: PsychometricPlan) -> list[str]:
    """The levels a grouping compares: the spec's typed levels, or both levels of a binary grouping."""
    present = labels.dropna().value_counts()
    typed = dict(plan.levels).get(var)
    if typed:
        absent = [level for level in typed if level not in present.index]
        if absent:
            raise EngineError(var + ": the typed levels " + ", ".join(absent) + " are not in the data")
        return list(typed)
    if len(present) == 2:
        return sorted(str(level) for level in present.index)
    raise EngineError(
        var + " has " + str(len(present)) + " populated levels; the locked spec must type the levels to "
        "compare (grouping_levels). The engine does not read them from grouping_notes."
    )


def response_distribution(values: pd.Series) -> dict[str, float]:
    """Percent of the non-missing responses in each category (the item table reads it)."""
    observed = pd.to_numeric(values, errors="coerce").dropna()
    if observed.empty:
        return {}
    shares = observed.value_counts(normalize=True).sort_index()
    return {
        (str(int(code)) if float(code).is_integer() else str(code)): round(float(share) * 100, 2)
        for code, share in shares.items()
    }


def _enrich_ctt_modals(ctt: dict) -> None:
    """Attach modal_category per item and modal_category_counts (sandbox-safe, no src.* import)."""
    if not isinstance(ctt, dict) or "error" in ctt:
        return
    items_list = ctt.get("items")
    if not isinstance(items_list, list):
        return
    counts: dict[str, int] = {}
    for entry in items_list:
        if not isinstance(entry, dict):
            continue
        dist = entry.get("response_distribution")
        if not isinstance(dist, dict) or not dist:
            continue
        scored = [
            (float(val), -idx, str(cat))
            for idx, (cat, val) in enumerate(dist.items())
            if isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ]
        if not scored:
            continue
        best_cat = max(scored)[2]
        modal_val: int | str = int(best_cat) if best_cat.lstrip("-").isdigit() else best_cat
        entry["modal_category"] = modal_val
        k_str = str(modal_val)
        counts[k_str] = counts.get(k_str, 0) + 1
    if counts:
        ctt["modal_category_counts"] = dict(
            sorted(
                counts.items(),
                key=lambda kv: (0, int(kv[0])) if kv[0].lstrip("-").isdigit() else (1, kv[0]),
            )
        )


def _enrich_grm_summary(grm: dict) -> None:
    """Attach n_grid_points and central-band test-information floors onto P4_grm."""
    if not isinstance(grm, dict) or "error" in grm:
        return
    grid = grm.get("theta_grid")
    ti = grm.get("test_information")
    if not isinstance(grid, list) or not grid:
        return
    if not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
        for x in grid
    ):
        return
    grm["n_grid_points"] = int(len(grid))
    if not isinstance(ti, list) or len(ti) != len(grid):
        return
    if not all(
        isinstance(y, (int, float)) and not isinstance(y, bool) and math.isfinite(float(y))
        for y in ti
    ):
        return
    band_1 = [float(y) for x, y in zip(grid, ti) if -1.0 - 1e-9 <= float(x) <= 1.0 + 1e-9]
    if band_1:
        grm["central_band_1sd_min_info"] = float(min(band_1))
    band_125 = [float(y) for x, y in zip(grid, ti) if -1.25 - 1e-9 <= float(x) <= 1.25 + 1e-9]
    if band_125:
        grm["central_band_1p25sd_min_info"] = float(min(band_125))


def _block(call: Any) -> dict:
    """A wrapper's output verbatim, or the error it raised (recorded, never hidden)."""
    try:
        out = call()
    except Exception as exc:  # noqa: BLE001 - the block records the failure
        return {"error": type(exc).__name__ + ": " + str(exc)}
    return out if isinstance(out, dict) else {"value": out}


def _sensitivity_label(block: dict) -> dict:
    if "error" not in block:
        block["label"] = str(block.get("estimator") or "numeric") + " numeric-scored sensitivity (not primary)"
    return block


def run_psychometric_battery(items_df: pd.DataFrame, plan: PsychometricPlan) -> dict:
    """The declared battery through the certified psy_* wrappers; outputs verbatim."""
    helpers = _helpers()
    items = items_df[list(plan.items)].apply(pd.to_numeric, errors="coerce")
    ordered = list(plan.items) if plan.ordinal else None
    measurement: dict[str, Any] = {}
    if "P1" in plan.battery:
        ctt = _block(lambda: helpers.psy_ctt(items))
        for entry in ctt.get("items") or []:
            if isinstance(entry, dict) and entry.get("item") in items.columns:
                col_ser = items[entry["item"]]
                if plan.ordinal or int(col_ser.dropna().nunique()) <= 20:
                    entry["response_distribution"] = response_distribution(col_ser)
        _enrich_ctt_modals(ctt)
        measurement["P1_ctt"] = ctt
    if "P3" in plan.battery:
        measurement["P3_cfa"] = _block(lambda: helpers.psy_cfa(items, model=plan.model, ordered=ordered))
        if plan.numeric_sensitivity:
            measurement["P3_cfa_numeric_sensitivity"] = _sensitivity_label(
                _block(lambda: helpers.psy_cfa(items, model=plan.model))
            )
    if "P2" in plan.battery:
        cfa = measurement.get("P3_cfa") or {}
        measurement["P2_omega"] = (
            {"error": "P3 CFA failed: " + str(cfa.get("error"))} if cfa.get("error")
            else _block(lambda: helpers.psy_omega(cfa))
        )
    if "P4" in plan.battery:
        grm_block = _block(lambda: helpers.psy_grm(items))
        _enrich_grm_summary(grm_block)
        measurement["P4_grm"] = grm_block
    groups_record: dict[str, Any] = {}
    for var in plan.groups:
        labels = group_labels(items_df[var])
        try:
            levels = comparison_levels(labels, var, plan)
        except EngineError as exc:
            failure = {"error": "EngineError: " + str(exc)}
            if "P5" in plan.battery:
                measurement.setdefault("P5_dif", {})[var] = dict(failure)
            if "P6" in plan.battery:
                measurement.setdefault("P6_invariance", {})[var] = dict(failure)
            groups_record[var] = failure
            continue
        keep = labels.isin(levels)
        groups_record[var] = {
            "levels": levels,
            "counts": {level: int((labels == level).sum()) for level in levels},
            "n_other_levels_or_missing": int((~keep).sum()),
        }
        if "P5" in plan.battery:
            measurement.setdefault("P5_dif", {})[var] = _block(
                lambda labels=labels, levels=levels: helpers.psy_dif(items, group=labels, levels=levels)
            )
        if "P6" in plan.battery:
            n_missing_group = int(labels.isna().sum())
            sub, sub_labels = items[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)
            inv_block = _block(
                lambda sub=sub, sub_labels=sub_labels: helpers.psy_invariance(
                    sub, group=sub_labels, model=plan.model, ordered=ordered)
            )
            if isinstance(inv_block, dict) and "n_dropped_missing_group" in inv_block:
                inv_block["n_dropped_missing_group"] = n_missing_group
            measurement.setdefault("P6_invariance", {})[var] = inv_block
            if plan.numeric_sensitivity:
                inv_num = _sensitivity_label(
                    _block(lambda sub=sub, sub_labels=sub_labels: helpers.psy_invariance(
                        sub, group=sub_labels, model=plan.model))
                )
                if isinstance(inv_num, dict) and "n_dropped_missing_group" in inv_num:
                    inv_num["n_dropped_missing_group"] = n_missing_group
                measurement.setdefault("P6_invariance_numeric_sensitivity", {})[var] = inv_num
    return {
        "measurement_results": measurement,
        "items_missingness": {item: round(float(items[item].isna().mean()) * 100, 2) for item in plan.items},
        "groups": groups_record,
        "n_rows": len(items_df),
    }


def run_psychometric_files(run_dir: str, record: dict) -> dict:
    """Run a psychometric plan from engine_plan.json on items_analytic.csv."""
    import os

    out: dict = {"engine": "src.analysis_engine", "kind": PSY_KIND, "status": "error"}
    try:
        plan = psychometric_plan_from_record(record["plan"])
        items_path = os.path.join(run_dir, PSY_ITEMS_FILE)
        sha = file_sha256(items_path)
        if sha != record.get("items_sha256"):
            raise EngineError(PSY_ITEMS_FILE + " is not the item file the plan was built on (sha256 differs)")
        result = run_psychometric_battery(pd.read_csv(items_path), plan)
        result.update(
            engine="src.analysis_engine", kind=PSY_KIND, plan=asdict(plan),
            fingerprint=psychometric_fingerprint(plan, sha),
            engine_source_sha256=file_sha256(os.path.abspath(__file__)), status="ok",
        )
        out = result
    except Exception as exc:  # noqa: BLE001 - recorded; the orchestrator decides
        out["error"] = type(exc).__name__ + ": " + str(exc)
    return out
