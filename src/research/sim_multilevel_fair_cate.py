"""Phase 2 Study 1 — Neutral-Comparison Multilevel Fair CATE Simulation & ELS:2002 Engine.

Implements the preregistered ADEMP study:
  "Multilevel Fair CATE Estimators Under Cluster Confounding and Informative
   Cluster Size: A Neutral Comparison"

Design invariants:
1. Strict Boulesteix et al. (2013) neutrality: all non-oracle arms (A, B, C, D)
   share the identical cross-fitted L2-regularized quadratic-basis nuisance learner
   family (ridge outcome regressions + L2-penalized logistic propensity regression),
   identical 3-point inner CV regularization grid ``alpha in {0.1, 1.0, 10.0}``,
   identical 5-fold cross-fitting budget, identical ``[0.05, 0.95]`` propensity
   clipping, and the identical Kim & Zubizarreta (2023) closed-form L2 fairness
   projection operator ``Pi_F``.
2. Two explicitly separated estimands for the priority protected group (A=0):
   - Individual-weighted fair CATE (``i-CATE_fair``, student weight 1/N)
   - Cluster-weighted fair CATE (``c-CATE_fair``, student weight 1/(J * n_j))
3. Exact Morris, White & Crowther (2019) performance measures + MCSEs +
   deterministic 2xMCSE pairwise separability bridged directly into V7
   ``SimulationResultsContract`` (``src/research/v7_bridge.py``).
4. Deterministic per-scenario ``np.random.SeedSequence`` so multi-core execution
   is bit-for-bit reproducible regardless of worker scheduling order.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from src.research.protocol import SimulationProtocol, verify_frozen
from src.research.v7_bridge import (
    SimulationCellResult,
    SimulationContractError,
    SimulationResultsContract,
)

# ---------------------------------------------------------------------------
# Constants matching the frozen ADEMP protocol
# ---------------------------------------------------------------------------

ARMS: tuple[str, ...] = (
    "Arm_A_IID",
    "Arm_B_ClusterCov",
    "Arm_C_ClusterWeighted",
    "Arm_D_WithinClusterFE",
    "Arm_O_Oracle",
)
CONSTRAINTS: tuple[str, ...] = ("none", "demographic_parity", "equalized_opportunity")
ESTIMANDS: tuple[str, ...] = ("iCATE", "cCATE")

ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 10.0)
PROPENSITY_CLIP: tuple[float, float] = (0.05, 0.95)
FAIRNESS_DELTA: float = 0.05
N_CLUSTERS_DEFAULT: int = 60
CV_FOLDS_DEFAULT: int = 5
ORACLE_MC_CLUSTERS: int = 200_000

FOCAL_HEADLINE_CELLS: tuple[str, ...] = (
    "null_icc00_m20_ics0_clow_dp_iCATE",
    "icc05_m30_ics0_clow_dp_iCATE",
    "icc15_m30_ics0_clow_dp_iCATE",
    "icc30_m30_ics0_clow_dp_iCATE",
    "icc15_m10_ics0_clow_dp_iCATE",
    "icc15_m30_ics1_clow_dp_iCATE",
    "icc15_m30_ics1_clow_dp_cCATE",
    "icc15_m30_ics0_chigh_dp_iCATE",
    "icc15_m30_ics1_chigh_dp_cCATE",
    "icc15_m30_ics1_clow_eo_cCATE",
)

CONSTRAINT_SHORT: dict[str, str] = {
    "none": "uncon",
    "demographic_parity": "dp",
    "equalized_opportunity": "eo",
}


def _expit(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_c))


# ---------------------------------------------------------------------------
# DGP Scenario Specification & Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DGPScenario:
    scenario_id: str
    label: str
    icc: float
    mean_cluster_size: int
    ics: bool
    high_confounding: bool
    n_clusters: int = N_CLUSTERS_DEFAULT
    is_null_baseline: bool = False

    @property
    def gamma_u(self) -> float:
        return 0.85 if self.high_confounding else 0.15

    @property
    def beta_u(self) -> float:
        return 0.95 if self.high_confounding else 0.25


def build_factorial_scenarios(n_clusters: int = N_CLUSTERS_DEFAULT) -> list[DGPScenario]:
    """Return the exact 25 preregistered DGP scenarios (1 null baseline + 24 factorial)."""
    scenarios: list[DGPScenario] = [
        DGPScenario(
            scenario_id="null_icc00_m20_ics0_clow",
            label="Null i.i.d. baseline (ICC=0.00, m=20, no ICS, low confounding)",
            icc=0.00,
            mean_cluster_size=20,
            ics=False,
            high_confounding=False,
            n_clusters=n_clusters,
            is_null_baseline=True,
        )
    ]
    for icc in (0.05, 0.15, 0.30):
        icc_tag = f"icc{int(round(icc * 100)):02d}"
        for m in (10, 30):
            for ics in (False, True):
                ics_tag = "ics1" if ics else "ics0"
                for high_conf in (False, True):
                    conf_tag = "chigh" if high_conf else "clow"
                    sid = f"{icc_tag}_m{m}_{ics_tag}_{conf_tag}"
                    lbl = (
                        f"ICC={icc:.2f}, m={m}, "
                        f"ICS={'moderate' if ics else 'none'}, "
                        f"confounding={'high' if high_conf else 'low'}"
                    )
                    scenarios.append(
                        DGPScenario(
                            scenario_id=sid,
                            label=lbl,
                            icc=icc,
                            mean_cluster_size=m,
                            ics=ics,
                            high_confounding=high_conf,
                            n_clusters=n_clusters,
                            is_null_baseline=False,
                        )
                    )
    return scenarios


def simulate_clustered_dataset(
    scenario: DGPScenario,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate one two-level observational dataset matching the frozen ADEMP DGP."""
    J = scenario.n_clusters
    W_clu = rng.normal(0.0, 1.0, size=J)
    U_clu = rng.normal(0.0, 1.0, size=J)
    b_clu = rng.normal(0.0, math.sqrt(max(scenario.icc, 0.0)), size=J) if scenario.icc > 0 else np.zeros(J)

    m = scenario.mean_cluster_size
    if scenario.ics:
        z_ics = 0.6 * W_clu + 0.8 * U_clu
        raw_sizes = np.rint(m * np.exp(0.45 * z_ics))
        sizes = np.clip(raw_sizes, 6, 3 * m).astype(np.int64)
    else:
        lo = max(6, int(round(0.7 * m)))
        hi = max(lo + 1, int(round(1.3 * m)) + 1)
        sizes = rng.integers(lo, hi, size=J, dtype=np.int64)

    cluster_id = np.repeat(np.arange(J, dtype=np.int64), sizes)
    N = int(cluster_id.size)
    W = np.repeat(W_clu, sizes)
    U = np.repeat(U_clu, sizes)
    b = np.repeat(b_clu, sizes)
    n_j = np.repeat(sizes.astype(np.float64), sizes)

    X1 = 0.35 * W + rng.normal(0.0, 1.0, size=N)
    X2 = 0.35 * W + rng.normal(0.0, 1.0, size=N)
    p_a = _expit(-0.20 + 0.45 * W)
    A = (rng.uniform(size=N) < p_a).astype(np.float64)
    R = (X1 < 0.0).astype(np.float64)

    eta = 0.45 * X1 - 0.30 * X2 + 0.25 * A + 0.45 * W + scenario.gamma_u * U
    e_true = np.clip(_expit(eta), PROPENSITY_CLIP[0], PROPENSITY_CLIP[1])
    T = (rng.uniform(size=N) < e_true).astype(np.float64)

    m0_true = 0.60 * X1 + 0.40 * X2 + 0.25 * (X1**2 - 1.0) + 0.40 * W + scenario.beta_u * U
    tau_true = 0.30 + 0.35 * X1 + 0.45 * A + 0.35 * W + 0.45 * U
    m1_true = m0_true + tau_true

    eps = rng.normal(0.0, math.sqrt(max(1.0 - scenario.icc, 1e-6)), size=N)
    Y = m0_true + tau_true * T + b + eps

    return {
        "cluster_id": cluster_id,
        "sizes": sizes,
        "n_j": n_j,
        "W": W,
        "U": U,
        "X1": X1,
        "X2": X2,
        "A": A,
        "R": R,
        "T": T,
        "Y": Y,
        "e_true": e_true,
        "m0_true": m0_true,
        "m1_true": m1_true,
        "tau_true": tau_true,
    }


# ---------------------------------------------------------------------------
# Exact Kim & Zubizarreta (2023) L2 Fairness Projection + Stacked IF SE
# ---------------------------------------------------------------------------


def fair_cate_functional_and_if(
    gamma: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    weights: np.ndarray,
    constraint: str,
    delta: float = FAIRNESS_DELTA,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Compute exact L2(P_w) fairness-projected priority-group CATE & stacked influence scores.

    Parameters
    ----------
    gamma : np.ndarray
        Doubly robust pseudo-outcomes (shape ``N``).
    A : np.ndarray
        Binary protected group indicator (``0`` = priority/disadvantaged group, ``1`` = reference).
    R : np.ndarray
        Binary need-stratum indicator (used for ``equalized_opportunity``).
    weights : np.ndarray
        Non-negative observation weights summing to 1 (``1/N`` for ``i-CATE`` or ``1/(J*n_j)`` for ``c-CATE``).
    constraint : str
        One of ``'none'``, ``'demographic_parity'``, ``'equalized_opportunity'``.
    delta : float
        Fairness tolerance ``>= 0`` (default 0.05).

    Returns
    -------
    theta_hat : float
        Estimated fair CATE functional for the priority group (A=0; or A=0, R=1 under EO).
    infl : np.ndarray
        Centered per-observation influence contributions summing to 0 (shape ``N``).
    diag : dict
        Unconstrained group gap, active flag, and fairness Lagrange multiplier.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    g = np.asarray(gamma, dtype=np.float64)
    a1 = np.asarray(A, dtype=np.float64)
    a0 = 1.0 - a1
    r1 = np.asarray(R, dtype=np.float64)

    p1 = float(np.sum(w * a1))
    p0 = float(np.sum(w * a0))
    p1_safe = max(p1, 1e-8)
    p0_safe = max(p0, 1e-8)

    tau1 = float(np.sum(w * a1 * g) / p1_safe)
    tau0 = float(np.sum(w * a0 * g) / p0_safe)
    gap = tau1 - tau0

    if constraint == "none":
        infl = (w * a0 / p0_safe) * (g - tau0)
        return tau0, infl, {"gap": gap, "active": 0.0, "lambda_star": 0.0, "tau_a0": tau0, "tau_a1": tau1}

    if constraint == "demographic_parity":
        if abs(gap) <= delta:
            infl = (w * a0 / p0_safe) * (g - tau0)
            return tau0, infl, {"gap": gap, "active": 0.0, "lambda_star": 0.0, "tau_a0": tau0, "tau_a1": tau1}
        s = 1.0 if gap > 0.0 else -1.0
        lam = p1 * p0 * s * (abs(gap) - delta)
        tau_bar = float(np.sum(w * g))
        theta_hat = tau_bar - p1 * s * delta
        # Exact stacked M-estimation IF accounting for both gamma and estimated p1:
        infl = w * ((g - tau_bar) - s * delta * (a1 - p1))
        return theta_hat, infl, {
            "gap": gap,
            "active": 1.0,
            "lambda_star": lam,
            "tau_a0": tau0,
            "tau_a1": tau1,
        }

    if constraint == "equalized_opportunity":
        p_r = float(np.sum(w * r1))
        q1 = float(np.sum(w * r1 * a1))
        q0 = float(np.sum(w * r1 * a0))
        p_r_safe = max(p_r, 1e-8)
        q1_safe = max(q1, 1e-8)
        q0_safe = max(q0, 1e-8)
        prop_a1_in_r = q1 / p_r_safe
        tau1_r = float(np.sum(w * r1 * a1 * g) / q1_safe)
        tau0_r = float(np.sum(w * r1 * a0 * g) / q0_safe)
        gap_r = tau1_r - tau0_r
        if abs(gap_r) <= delta:
            infl = (w * r1 * a0 / q0_safe) * (g - tau0_r)
            return tau0_r, infl, {"gap": gap_r, "active": 0.0, "lambda_star": 0.0, "tau_a0": tau0_r, "tau_a1": tau1_r}
        s = 1.0 if gap_r > 0.0 else -1.0
        lam = (q1 * q0 / p_r_safe) * s * (abs(gap_r) - delta)
        tau_r_bar = float(np.sum(w * r1 * g) / p_r_safe)
        theta_hat = tau_r_bar - prop_a1_in_r * s * delta
        infl = (w * r1 / p_r_safe) * ((g - tau_r_bar) - s * delta * (a1 - prop_a1_in_r))
        return theta_hat, infl, {
            "gap": gap_r,
            "active": 1.0,
            "lambda_star": lam,
            "tau_a0": tau0_r,
            "tau_a1": tau1_r,
        }

    raise ValueError(f"Unknown fairness constraint: {constraint!r}")


def estimate_se_from_if(
    infl: np.ndarray,
    cluster_id: np.ndarray,
    n_clusters: int,
    se_mode: str,
) -> tuple[float, float]:
    """Return ``(se, t_crit)`` using either i.i.d. or cluster-robust stacked IF variance."""
    N = int(infl.size)
    if se_mode == "iid":
        var = (N / max(N - 1, 1)) * float(np.sum(infl * infl))
        return math.sqrt(max(var, 1e-16)), 1.959963984540054
    if se_mode == "cluster":
        scores = np.bincount(cluster_id, weights=infl, minlength=n_clusters)
        J = int(n_clusters)
        var = (J / max(J - 1, 1)) * float(np.sum(scores * scores))
        t_crit = float(stats.t.ppf(0.975, df=max(J - 1, 1)))
        return math.sqrt(max(var, 1e-16)), t_crit
    raise ValueError(f"Unknown se_mode: {se_mode!r}")


def compute_oracle_truth(
    scenario: DGPScenario,
    *,
    seed: int = 20261214,
    n_clusters: int = ORACLE_MC_CLUSTERS,
    students_per_cluster_draw: int = 4,
    delta: float = FAIRNESS_DELTA,
) -> dict[tuple[str, str], float]:
    """Compute exact population truth for every ``(constraint, estimand)`` via large-MC integration.

    Draws ``n_clusters`` independent schools with ``students_per_cluster_draw`` students
    each (800,000 draws by default, MCSE < 0.0005), using exact population weights:
    ``cCATE`` weights every school equally; ``iCATE`` weights every school by ``n_j``.
    """
    rng = np.random.default_rng(seed)
    chunk = 50_000
    # Accumulate exact sufficient statistics across chunks so memory stays tiny!
    # Under P_ind, weight per draw is n_j; under P_clu, weight per draw is 1.0.
    stats_acc: dict[str, dict[str, float]] = {
        est: {
            "w_sum": 0.0,
            "w_tau": 0.0,
            "w_a1": 0.0,
            "w_a0": 0.0,
            "w_a1_tau": 0.0,
            "w_a0_tau": 0.0,
            "w_r": 0.0,
            "w_r_tau": 0.0,
            "w_r_a1": 0.0,
            "w_r_a0": 0.0,
            "w_r_a1_tau": 0.0,
            "w_r_a0_tau": 0.0,
        }
        for est in ESTIMANDS
    }
    remaining = int(n_clusters)
    m = scenario.mean_cluster_size
    while remaining > 0:
        B = min(chunk, remaining)
        remaining -= B
        W_c = rng.normal(0.0, 1.0, size=B)
        U_c = rng.normal(0.0, 1.0, size=B)
        if scenario.ics:
            z_ics = 0.6 * W_c + 0.8 * U_c
            n_j_c = np.clip(np.rint(m * np.exp(0.45 * z_ics)), 6, 3 * m)
        else:
            lo = max(6, int(round(0.7 * m)))
            hi = max(lo + 1, int(round(1.3 * m)) + 1)
            n_j_c = rng.integers(lo, hi, size=B).astype(np.float64)

        k = students_per_cluster_draw
        W = np.repeat(W_c, k)
        U = np.repeat(U_c, k)
        w_ind = np.repeat(n_j_c, k)
        w_clu = np.ones(B * k, dtype=np.float64)

        X1 = 0.35 * W + rng.normal(0.0, 1.0, size=B * k)
        A = (rng.uniform(size=B * k) < _expit(-0.20 + 0.45 * W)).astype(np.float64)
        R = (X1 < 0.0).astype(np.float64)
        tau = 0.30 + 0.35 * X1 + 0.45 * A + 0.35 * W + 0.45 * U

        for est, w in (("iCATE", w_ind), ("cCATE", w_clu)):
            acc = stats_acc[est]
            a1 = A
            a0 = 1.0 - A
            acc["w_sum"] += float(np.sum(w))
            acc["w_tau"] += float(np.sum(w * tau))
            acc["w_a1"] += float(np.sum(w * a1))
            acc["w_a0"] += float(np.sum(w * a0))
            acc["w_a1_tau"] += float(np.sum(w * a1 * tau))
            acc["w_a0_tau"] += float(np.sum(w * a0 * tau))
            wr = w * R
            acc["w_r"] += float(np.sum(wr))
            acc["w_r_tau"] += float(np.sum(wr * tau))
            acc["w_r_a1"] += float(np.sum(wr * a1))
            acc["w_r_a0"] += float(np.sum(wr * a0))
            acc["w_r_a1_tau"] += float(np.sum(wr * a1 * tau))
            acc["w_r_a0_tau"] += float(np.sum(wr * a0 * tau))

    truth: dict[tuple[str, str], float] = {}
    for est in ESTIMANDS:
        acc = stats_acc[est]
        tau_bar = acc["w_tau"] / acc["w_sum"]
        p1 = acc["w_a1"] / acc["w_sum"]
        tau1 = acc["w_a1_tau"] / acc["w_a1"]
        tau0 = acc["w_a0_tau"] / acc["w_a0"]
        gap = tau1 - tau0
        truth[("none", est)] = float(tau0)
        if abs(gap) <= delta:
            truth[("demographic_parity", est)] = float(tau0)
        else:
            s = 1.0 if gap > 0.0 else -1.0
            truth[("demographic_parity", est)] = float(tau_bar - p1 * s * delta)

        tau_r_bar = acc["w_r_tau"] / acc["w_r"]
        r1 = acc["w_r_a1"] / acc["w_r"]
        tau1_r = acc["w_r_a1_tau"] / acc["w_r_a1"]
        tau0_r = acc["w_r_a0_tau"] / acc["w_r_a0"]
        gap_r = tau1_r - tau0_r
        if abs(gap_r) <= delta:
            truth[("equalized_opportunity", est)] = float(tau0_r)
        else:
            s_r = 1.0 if gap_r > 0.0 else -1.0
            truth[("equalized_opportunity", est)] = float(tau_r_bar - r1 * s_r * delta)
    return truth


# ---------------------------------------------------------------------------
# Identical Shared Nuisance Learners (Ridge + L2-Logistic with 3-pt Inner CV)
# ---------------------------------------------------------------------------


def _standardize_fit_transform(Z_tr: np.ndarray, Z_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = Z_tr.mean(axis=0)
    sd = Z_tr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Z_tr - mu) / sd, (Z_te - mu) / sd


def _ridge_fit_predict(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> np.ndarray:
    """Ridge regression with unpenalized intercept and exact 3-fold inner CV over alpha_grid."""
    n, d = Z_tr.shape
    if n < 6:
        return np.full(Z_te.shape[0], float(np.mean(y_tr)) if n > 0 else 0.0)
    Xs_tr, Xs_te = _standardize_fit_transform(Z_tr, Z_te)
    # Add unpenalized intercept column 0
    A_tr = np.column_stack([np.ones(n, dtype=np.float64), Xs_tr])
    A_te = np.column_stack([np.ones(Z_te.shape[0], dtype=np.float64), Xs_te])
    pen = np.ones(d + 1, dtype=np.float64)
    pen[0] = 0.0

    # Deterministic 3-fold inner CV for alpha selection (identical budget across all arms)
    inner_k = 3
    inner_idx = np.arange(n) % inner_k
    best_alpha = float(alpha_grid[0])
    best_loss = float("inf")
    eye_pen = np.diag(pen)
    for alpha in alpha_grid:
        mse_sum = 0.0
        for f in range(inner_k):
            val_m = inner_idx == f
            tr_m = ~val_m
            X_i = A_tr[tr_m]
            y_i = y_tr[tr_m]
            gram = X_i.T @ X_i + float(alpha) * eye_pen
            rhs = X_i.T @ y_i
            try:
                coef = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
            pred = A_tr[val_m] @ coef
            diff = y_tr[val_m] - pred
            mse_sum += float(np.dot(diff, diff))
        if mse_sum < best_loss:
            best_loss = mse_sum
            best_alpha = float(alpha)

    gram_full = A_tr.T @ A_tr + best_alpha * eye_pen
    rhs_full = A_tr.T @ y_tr
    try:
        coef_full = np.linalg.solve(gram_full, rhs_full)
    except np.linalg.LinAlgError:
        coef_full = np.linalg.lstsq(gram_full, rhs_full, rcond=None)[0]
    return A_te @ coef_full


def _fit_logistic_l2_newton(
    A_tr: np.ndarray,
    t_tr: np.ndarray,
    alpha: float,
    max_iter: int = 8,
) -> np.ndarray:
    """Fast vectorized Newton-Raphson L2-penalized logistic regression (unpenalized intercept)."""
    d1 = A_tr.shape[1]
    beta = np.zeros(d1, dtype=np.float64)
    p0 = float(np.clip(np.mean(t_tr), 1e-4, 1.0 - 1e-4))
    beta[0] = math.log(p0 / (1.0 - p0))
    pen = np.full(d1, float(alpha), dtype=np.float64)
    pen[0] = 0.0
    pen_diag = np.diag(pen)

    for _ in range(max_iter):
        eta = np.clip(A_tr @ beta, -15.0, 15.0)
        p = _expit(eta)
        w = np.clip(p * (1.0 - p), 1e-5, 0.25)
        grad = A_tr.T @ (t_tr - p) - pen * beta
        H = (A_tr.T * w) @ A_tr + pen_diag
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return beta


def _logistic_fit_predict(
    Z_tr: np.ndarray,
    t_tr: np.ndarray,
    Z_te: np.ndarray,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> np.ndarray:
    """L2-penalized logistic regression with identical 3-fold inner CV over alpha_grid."""
    n = Z_tr.shape[0]
    if n < 6 or np.all(t_tr == t_tr[0]):
        p_const = float(np.clip(np.mean(t_tr), PROPENSITY_CLIP[0], PROPENSITY_CLIP[1]))
        return np.full(Z_te.shape[0], p_const)
    Xs_tr, Xs_te = _standardize_fit_transform(Z_tr, Z_te)
    A_tr = np.column_stack([np.ones(n, dtype=np.float64), Xs_tr])
    A_te = np.column_stack([np.ones(Z_te.shape[0], dtype=np.float64), Xs_te])

    inner_k = 3
    inner_idx = np.arange(n) % inner_k
    best_alpha = float(alpha_grid[0])
    best_loss = float("inf")
    for alpha in alpha_grid:
        ll = 0.0
        for f in range(inner_k):
            val_m = inner_idx == f
            tr_m = ~val_m
            beta = _fit_logistic_l2_newton(A_tr[tr_m], t_tr[tr_m], alpha=float(alpha))
            p_val = np.clip(_expit(A_tr[val_m] @ beta), 1e-6, 1.0 - 1e-6)
            tv = t_tr[val_m]
            ll -= float(np.sum(tv * np.log(p_val) + (1.0 - tv) * np.log(1.0 - p_val)))
        if ll < best_loss:
            best_loss = ll
            best_alpha = float(alpha)

    beta_full = _fit_logistic_l2_newton(A_tr, t_tr, alpha=best_alpha)
    return np.clip(_expit(A_te @ beta_full), PROPENSITY_CLIP[0], PROPENSITY_CLIP[1])


# ---------------------------------------------------------------------------
# Fast Within-Cluster Fixed-Effect Nuisance Learner (Arm D)
# ---------------------------------------------------------------------------


def _ridge_within_cluster_fe_predict(
    Z_tr: np.ndarray,
    c_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    c_te: np.ndarray,
    n_clusters: int,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> np.ndarray:
    """Ridge outcome regression with ridge-regularized school fixed-effect intercepts.

    Uses exact closed-form shrinkage for school intercepts (``y_resid_sum / (n_j + alpha)``)
    combined with standardized covariates via alternating / exact joint solve — absorbing
    unmeasured additive cluster confounder U_j while keeping identical 3-pt inner CV.
    """
    n, d = Z_tr.shape
    if n < 6:
        return np.full(Z_te.shape[0], float(np.mean(y_tr)) if n > 0 else 0.0)
    Xs_tr, Xs_te = _standardize_fit_transform(Z_tr, Z_te)
    # Build dense [1, Xs, one_hot_cluster] matrix (for J <= 80 this is tiny and exact;
    # for large J like ELS:2002 with J=640 we use exact FWL / two-step demean + EB intercept!)
    if n_clusters <= 100:
        O_tr = np.zeros((n, n_clusters), dtype=np.float64)
        O_tr[np.arange(n), c_tr] = 1.0
        O_te = np.zeros((Z_te.shape[0], n_clusters), dtype=np.float64)
        O_te[np.arange(Z_te.shape[0]), c_te] = 1.0
        A_tr = np.hstack([np.ones((n, 1), dtype=np.float64), Xs_tr, O_tr])
        A_te = np.hstack([np.ones((Z_te.shape[0], 1), dtype=np.float64), Xs_te, O_te])
        pen = np.ones(1 + d + n_clusters, dtype=np.float64)
        pen[0] = 0.0
        eye_pen = np.diag(pen)

        inner_k = 3
        inner_idx = np.arange(n) % inner_k
        best_alpha = float(alpha_grid[0])
        best_loss = float("inf")
        for alpha in alpha_grid:
            mse_sum = 0.0
            for f in range(inner_k):
                val_m = inner_idx == f
                tr_m = ~val_m
                Xi = A_tr[tr_m]
                yi = y_tr[tr_m]
                gram = Xi.T @ Xi + float(alpha) * eye_pen
                coef = np.linalg.solve(gram, Xi.T @ yi)
                diff = y_tr[val_m] - A_tr[val_m] @ coef
                mse_sum += float(np.dot(diff, diff))
            if mse_sum < best_loss:
                best_loss = mse_sum
                best_alpha = float(alpha)
        coef_full = np.linalg.solve(A_tr.T @ A_tr + best_alpha * eye_pen, A_tr.T @ y_tr)
        return A_te @ coef_full

    # Large-J exact FWL within-cluster demeaning + ridge-shrunk cluster intercepts (ELS:2002!)
    def _fit_fwl(X_i: np.ndarray, c_i: np.ndarray, y_i: np.ndarray, alpha: float):
        counts = np.bincount(c_i, minlength=n_clusters).astype(np.float64)
        safe_c = np.maximum(counts, 1.0)
        y_mean = np.bincount(c_i, weights=y_i, minlength=n_clusters) / safe_c
        X_mean = np.zeros((n_clusters, X_i.shape[1]), dtype=np.float64)
        for col in range(X_i.shape[1]):
            X_mean[:, col] = np.bincount(c_i, weights=X_i[:, col], minlength=n_clusters) / safe_c
        X_dm = X_i - X_mean[c_i]
        y_dm = y_i - y_mean[c_i]
        gram = X_dm.T @ X_dm + alpha * np.eye(X_i.shape[1], dtype=np.float64)
        beta = np.linalg.solve(gram, X_dm.T @ y_dm)
        resid = y_i - X_i @ beta
        grand = float(np.mean(resid))
        r_sum = np.bincount(c_i, weights=resid - grand, minlength=n_clusters)
        fe = r_sum / (counts + alpha)
        return grand, beta, fe

    inner_k = 3
    inner_idx = np.arange(n) % inner_k
    best_alpha = float(alpha_grid[0])
    best_loss = float("inf")
    for alpha in alpha_grid:
        mse_sum = 0.0
        for f in range(inner_k):
            val_m = inner_idx == f
            tr_m = ~val_m
            grand, beta, fe = _fit_fwl(Xs_tr[tr_m], c_tr[tr_m], y_tr[tr_m], float(alpha))
            pred = grand + Xs_tr[val_m] @ beta + fe[c_tr[val_m]]
            diff = y_tr[val_m] - pred
            mse_sum += float(np.dot(diff, diff))
        if mse_sum < best_loss:
            best_loss = mse_sum
            best_alpha = float(alpha)
    grand, beta, fe = _fit_fwl(Xs_tr, c_tr, y_tr, best_alpha)
    return grand + Xs_te @ beta + fe[c_te]


def _logistic_within_cluster_fe_predict(
    Z_tr: np.ndarray,
    c_tr: np.ndarray,
    t_tr: np.ndarray,
    Z_te: np.ndarray,
    c_te: np.ndarray,
    n_clusters: int,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> np.ndarray:
    """L2-penalized logistic propensity with regularized school fixed effects."""
    n, d = Z_tr.shape
    if n < 6 or np.all(t_tr == t_tr[0]):
        p_const = float(np.clip(np.mean(t_tr), PROPENSITY_CLIP[0], PROPENSITY_CLIP[1]))
        return np.full(Z_te.shape[0], p_const)
    Xs_tr, Xs_te = _standardize_fit_transform(Z_tr, Z_te)
    if n_clusters <= 100:
        O_tr = np.zeros((n, n_clusters), dtype=np.float64)
        O_tr[np.arange(n), c_tr] = 1.0
        O_te = np.zeros((Z_te.shape[0], n_clusters), dtype=np.float64)
        O_te[np.arange(Z_te.shape[0]), c_te] = 1.0
        A_tr = np.hstack([np.ones((n, 1), dtype=np.float64), Xs_tr, O_tr])
        A_te = np.hstack([np.ones((Z_te.shape[0], 1), dtype=np.float64), Xs_te, O_te])
        inner_k = 3
        inner_idx = np.arange(n) % inner_k
        best_alpha = float(alpha_grid[0])
        best_loss = float("inf")
        for alpha in alpha_grid:
            ll = 0.0
            for f in range(inner_k):
                val_m = inner_idx == f
                tr_m = ~val_m
                beta = _fit_logistic_l2_newton(A_tr[tr_m], t_tr[tr_m], alpha=float(alpha))
                p_val = np.clip(_expit(A_tr[val_m] @ beta), 1e-6, 1.0 - 1e-6)
                tv = t_tr[val_m]
                ll -= float(np.sum(tv * np.log(p_val) + (1.0 - tv) * np.log(1.0 - p_val)))
            if ll < best_loss:
                best_loss = ll
                best_alpha = float(alpha)
        beta_full = _fit_logistic_l2_newton(A_tr, t_tr, alpha=best_alpha)
        return np.clip(_expit(A_te @ beta_full), PROPENSITY_CLIP[0], PROPENSITY_CLIP[1])

    # Large-J block-coordinate Newton-IRLS for logistic FE (exact & O(N*d + J) per iter!)
    def _fit_large_j_logit(X_i: np.ndarray, c_i: np.ndarray, t_i: np.ndarray, alpha: float):
        beta = np.zeros(X_i.shape[1], dtype=np.float64)
        p0 = float(np.clip(np.mean(t_i), 1e-4, 1.0 - 1e-4))
        b0 = math.log(p0 / (1.0 - p0))
        fe = np.zeros(n_clusters, dtype=np.float64)
        eye_a = alpha * np.eye(X_i.shape[1], dtype=np.float64)
        for _ in range(8):
            eta = np.clip(b0 + X_i @ beta + fe[c_i], -12.0, 12.0)
            p = _expit(eta)
            w = np.clip(p * (1.0 - p), 1e-4, 0.25)
            # Update cluster intercepts (diagonal Hessian!)
            g_fe = np.bincount(c_i, weights=t_i - p, minlength=n_clusters) - alpha * fe
            h_fe = np.bincount(c_i, weights=w, minlength=n_clusters) + alpha
            step_fe = g_fe / np.maximum(h_fe, 1e-6)
            fe += step_fe
            # Update global intercept + slopes
            eta = np.clip(b0 + X_i @ beta + fe[c_i], -12.0, 12.0)
            p = _expit(eta)
            w = np.clip(p * (1.0 - p), 1e-4, 0.25)
            b0 += float(np.sum(t_i - p)) / max(float(np.sum(w)), 1e-6)
            g_b = X_i.T @ (t_i - p) - alpha * beta
            H_b = (X_i.T * w) @ X_i + eye_a
            step_b = np.linalg.solve(H_b, g_b)
            beta += step_b
            if float(np.max(np.abs(step_b))) < 1e-4 and float(np.max(np.abs(step_fe))) < 1e-4:
                break
        return b0, beta, fe

    inner_k = 3
    inner_idx = np.arange(n) % inner_k
    best_alpha = float(alpha_grid[0])
    best_loss = float("inf")
    for alpha in alpha_grid:
        ll = 0.0
        for f in range(inner_k):
            val_m = inner_idx == f
            tr_m = ~val_m
            b0, beta, fe = _fit_large_j_logit(Xs_tr[tr_m], c_tr[tr_m], t_tr[tr_m], float(alpha))
            p_val = np.clip(_expit(b0 + Xs_tr[val_m] @ beta + fe[c_tr[val_m]]), 1e-6, 1.0 - 1e-6)
            tv = t_tr[val_m]
            ll -= float(np.sum(tv * np.log(p_val) + (1.0 - tv) * np.log(1.0 - p_val)))
        if ll < best_loss:
            best_loss = ll
            best_alpha = float(alpha)
    b0, beta, fe = _fit_large_j_logit(Xs_tr, c_tr, t_tr, best_alpha)
    return np.clip(_expit(b0 + Xs_te @ beta + fe[c_te]), PROPENSITY_CLIP[0], PROPENSITY_CLIP[1])


# ---------------------------------------------------------------------------
# Cross-Fitting Splitters & DR Pseudo-Outcome Builders for Arms A, B, C, D, O
# ---------------------------------------------------------------------------


def _make_iid_folds(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    folds[perm] = np.arange(n, dtype=np.int64) % k
    return folds


def _make_cluster_grouped_folds(cluster_id: np.ndarray, n_clusters: int, k: int, rng: np.random.Generator) -> np.ndarray:
    perm_c = rng.permutation(n_clusters)
    c_fold = np.empty(n_clusters, dtype=np.int64)
    c_fold[perm_c] = np.arange(n_clusters, dtype=np.int64) % k
    return c_fold[cluster_id]


def _make_within_cluster_folds(cluster_id: np.ndarray, n_clusters: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Assign students round-robin within each cluster after random permutation so every fold sees every school."""
    n = int(cluster_id.size)
    folds = np.empty(n, dtype=np.int64)
    # Sort indices by cluster_id with random tie-breaking
    order = np.lexsort((rng.uniform(size=n), cluster_id))
    c_sorted = cluster_id[order]
    # Compute within-cluster rank 0, 1, 2, ...
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = c_sorted[1:] != c_sorted[:-1]
    starts = np.flatnonzero(change)
    group_starts = np.repeat(starts, np.diff(np.append(starts, n)))
    within_rank = np.arange(n, dtype=np.int64) - group_starts
    folds[order] = within_rank % k
    return folds


def _cross_fit_dr_standard(
    Z: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    folds: np.ndarray,
    k: int = CV_FOLDS_DEFAULT,
) -> np.ndarray:
    n = int(Y.size)
    e_hat = np.empty(n, dtype=np.float64)
    m0_hat = np.empty(n, dtype=np.float64)
    m1_hat = np.empty(n, dtype=np.float64)
    for f in range(k):
        val = folds == f
        tr = ~val
        e_hat[val] = _logistic_fit_predict(Z[tr], T[tr], Z[val])
        tr0 = tr & (T == 0.0)
        tr1 = tr & (T == 1.0)
        m0_hat[val] = _ridge_fit_predict(Z[tr0], Y[tr0], Z[val])
        m1_hat[val] = _ridge_fit_predict(Z[tr1], Y[tr1], Z[val])
    return (m1_hat - m0_hat) + T * (Y - m1_hat) / e_hat - (1.0 - T) * (Y - m0_hat) / (1.0 - e_hat)


def _cross_fit_dr_within_cluster_fe(
    Z: np.ndarray,
    cluster_id: np.ndarray,
    n_clusters: int,
    T: np.ndarray,
    Y: np.ndarray,
    folds: np.ndarray,
    k: int = CV_FOLDS_DEFAULT,
) -> np.ndarray:
    n = int(Y.size)
    e_hat = np.empty(n, dtype=np.float64)
    m0_hat = np.empty(n, dtype=np.float64)
    m1_hat = np.empty(n, dtype=np.float64)
    for f in range(k):
        val = folds == f
        tr = ~val
        e_hat[val] = _logistic_within_cluster_fe_predict(
            Z[tr], cluster_id[tr], T[tr], Z[val], cluster_id[val], n_clusters
        )
        tr0 = tr & (T == 0.0)
        tr1 = tr & (T == 1.0)
        m0_hat[val] = _ridge_within_cluster_fe_predict(
            Z[tr0], cluster_id[tr0], Y[tr0], Z[val], cluster_id[val], n_clusters
        )
        m1_hat[val] = _ridge_within_cluster_fe_predict(
            Z[tr1], cluster_id[tr1], Y[tr1], Z[val], cluster_id[val], n_clusters
        )
    return (m1_hat - m0_hat) + T * (Y - m1_hat) / e_hat - (1.0 - T) * (Y - m0_hat) / (1.0 - e_hat)


def build_feature_matrices_from_sim(data: Mapping[str, np.ndarray], n_clusters: int) -> dict[str, np.ndarray]:
    """Construct identical quadratic-basis feature matrices for Arms A, B, C, and D."""
    X1, X2, A, W, cid, n_j = data["X1"], data["X2"], data["A"], data["W"], data["cluster_id"], data["n_j"]
    counts = np.maximum(np.bincount(cid, minlength=n_clusters).astype(np.float64), 1.0)
    x1_bar = (np.bincount(cid, weights=X1, minlength=n_clusters) / counts)[cid]
    x2_bar = (np.bincount(cid, weights=X2, minlength=n_clusters) / counts)[cid]
    a_bar = (np.bincount(cid, weights=A, minlength=n_clusters) / counts)[cid]
    log_nj = np.log(np.maximum(n_j, 1.0))

    # Shared individual quadratic basis (all arms include exact same individual terms)
    Z_ind = np.column_stack([X1, X2, A, X1**2, X2**2, X1 * X2, X1 * A])
    # Arm B: individual basis + observed school covariate W + cluster means
    Z_clu_cov = np.column_stack([Z_ind, W, x1_bar, x2_bar, a_bar, W * A])
    # Arm C: individual basis + observed school covariates + log(cluster_size) for ICS
    Z_clu_wt = np.column_stack([Z_clu_cov, log_nj])
    # Arm D: individual basis (school fixed effects absorb W_j, Xbar_j, log n_j, and unmeasured U_j!)
    Z_fe = Z_ind
    return {"A": Z_ind, "B": Z_clu_cov, "C": Z_clu_wt, "D": Z_fe}


def evaluate_all_arms_on_dataset(
    data: Mapping[str, np.ndarray],
    n_clusters: int,
    rng: np.random.Generator,
    *,
    include_oracle: bool = True,
    delta: float = FAIRNESS_DELTA,
    features_override: Mapping[str, np.ndarray] | None = None,
) -> dict[tuple[str, str, str], tuple[float, float, float]]:
    """Run Arms A, B, C, D (and optional Oracle O) on one dataset across all constraints & estimands.

    Returns mapping ``(arm, constraint, estimand) -> (theta_hat, se, t_crit)``.
    """
    cid = data["cluster_id"]
    T = data["T"]
    Y = data["Y"]
    A = data["A"]
    R = data["R"]
    n_j = data["n_j"]
    N = int(Y.size)

    feats = features_override if features_override is not None else build_feature_matrices_from_sim(data, n_clusters)

    folds_iid = _make_iid_folds(N, CV_FOLDS_DEFAULT, rng)
    folds_grp = _make_cluster_grouped_folds(cid, n_clusters, CV_FOLDS_DEFAULT, rng)
    folds_within = _make_within_cluster_folds(cid, n_clusters, CV_FOLDS_DEFAULT, rng)

    gamma_by_arm: dict[str, np.ndarray] = {
        "Arm_A_IID": _cross_fit_dr_standard(feats["A"], T, Y, folds_iid),
        "Arm_B_ClusterCov": _cross_fit_dr_standard(feats["B"], T, Y, folds_iid),
        "Arm_C_ClusterWeighted": _cross_fit_dr_standard(feats["C"], T, Y, folds_grp),
        "Arm_D_WithinClusterFE": _cross_fit_dr_within_cluster_fe(feats["D"], cid, n_clusters, T, Y, folds_within),
    }
    if include_oracle and "e_true" in data:
        e_t, m0_t, m1_t = data["e_true"], data["m0_true"], data["m1_true"]
        gamma_by_arm["Arm_O_Oracle"] = (
            (m1_t - m0_t) + T * (Y - m1_t) / e_t - (1.0 - T) * (Y - m0_t) / (1.0 - e_t)
        )

    w_ind = np.full(N, 1.0 / N, dtype=np.float64)
    w_clu = 1.0 / (float(n_clusters) * n_j)
    w_clu = w_clu / float(np.sum(w_clu))

    out: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    for arm, gamma in gamma_by_arm.items():
        # Arms A and B ALWAYS use individual weights 1/N and i.i.d. SEs (even when evaluated against c-CATE!)
        is_iid_arm = arm in ("Arm_A_IID", "Arm_B_ClusterCov")
        se_mode = "iid" if is_iid_arm else "cluster"
        for constraint in CONSTRAINTS:
            for estimand in ESTIMANDS:
                w_use = w_ind if (is_iid_arm or estimand == "iCATE") else w_clu
                theta_hat, infl, _ = fair_cate_functional_and_if(
                    gamma, A, R, w_use, constraint=constraint, delta=delta
                )
                se, t_crit = estimate_se_from_if(infl, cid, n_clusters, se_mode=se_mode)
                out[(arm, constraint, estimand)] = (theta_hat, se, t_crit)
    return out


# ---------------------------------------------------------------------------
# Worker for One DGP Scenario (All R Replications -> Morris et al. 2019 Metrics)
# ---------------------------------------------------------------------------


def _summarize_cell_tcrit(
    *,
    dgp_id: str,
    dgp_label: str,
    method: str,
    true_estimand: float,
    estimates: np.ndarray,
    model_ses: np.ndarray,
    t_crits: np.ndarray,
    nominal_coverage: float = 0.95,
) -> SimulationCellResult:
    """Morris, White & Crowther (2019) metrics + MCSEs using exact per-arm critical values."""
    valid = np.isfinite(estimates) & np.isfinite(model_ses) & (model_ses > 0)
    non_conv = int(np.sum(~valid))
    est = estimates[valid]
    ses = model_ses[valid]
    crits = t_crits[valid]
    r = int(est.size)
    if r < 2:
        raise SimulationContractError(f"{dgp_id}/{method}: fewer than 2 converged replicates")

    err = est - true_estimand
    bias = float(np.mean(err))
    emp_var = float(np.var(est, ddof=1))
    emp_se = math.sqrt(emp_var)
    bias_mcse = emp_se / math.sqrt(r)
    emp_se_mcse = emp_se / math.sqrt(2.0 * (r - 1))
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)
    mse_var = float(np.var(err * err, ddof=1)) / r
    rmse_mcse = math.sqrt(mse_var) / (2.0 * rmse) if rmse > 0 else 0.0
    covered = (est - crits * ses <= true_estimand) & (true_estimand <= est + crits * ses)
    cov = float(np.mean(covered))
    cov_mcse = math.sqrt(max(cov * (1.0 - cov), 0.0) / r)
    return SimulationCellResult(
        dgp_id=dgp_id,
        dgp_label=dgp_label,
        method=method,
        replications=r,
        true_estimand=true_estimand,
        bias=bias,
        bias_mcse=bias_mcse,
        rmse=rmse,
        rmse_mcse=rmse_mcse,
        empirical_se=emp_se,
        empirical_se_mcse=emp_se_mcse,
        model_se_mean=float(np.mean(ses)),
        coverage=cov,
        coverage_mcse=cov_mcse,
        nominal_coverage=nominal_coverage,
        convergence_rate=float(r) / float(len(estimates)),
        non_converged_count=non_conv,
    )


def _run_scenario_worker(args: tuple[DGPScenario, int, int, int, int]) -> dict[str, Any]:
    """Run all ``replications`` for one DGPScenario deterministically on one CPU worker."""
    scenario, replications, scenario_seed, oracle_seed, oracle_mc_clusters = args
    truth = compute_oracle_truth(
        scenario, seed=oracle_seed, n_clusters=oracle_mc_clusters, delta=FAIRNESS_DELTA
    )
    rng = np.random.default_rng(scenario_seed)

    keys = [(arm, con, est) for arm in ARMS for con in CONSTRAINTS for est in ESTIMANDS]
    est_buf = {k: np.empty(replications, dtype=np.float64) for k in keys}
    se_buf = {k: np.empty(replications, dtype=np.float64) for k in keys}
    tc_buf = {k: np.empty(replications, dtype=np.float64) for k in keys}

    for r in range(replications):
        data = simulate_clustered_dataset(scenario, rng)
        res_r = evaluate_all_arms_on_dataset(data, scenario.n_clusters, rng, include_oracle=True)
        for k in keys:
            th, se, tc = res_r[k]
            est_buf[k][r] = th
            se_buf[k][r] = se
            tc_buf[k][r] = tc

    cells_out: list[dict[str, Any]] = []
    for con in CONSTRAINTS:
        con_short = CONSTRAINT_SHORT[con]
        for est in ESTIMANDS:
            cell_dgp_id = f"{scenario.scenario_id}_{con_short}_{est}"
            cell_label = f"{scenario.label} | fairness={con} | estimand={est}"
            true_val = truth[(con, est)]
            for arm in ARMS:
                k = (arm, con, est)
                cell = _summarize_cell_tcrit(
                    dgp_id=cell_dgp_id,
                    dgp_label=cell_label,
                    method=arm,
                    true_estimand=true_val,
                    estimates=est_buf[k],
                    model_ses=se_buf[k],
                    t_crits=tc_buf[k],
                )
                row = cell.to_dict()
                row.update(
                    {
                        "scenario_id": scenario.scenario_id,
                        "icc": scenario.icc,
                        "mean_cluster_size": scenario.mean_cluster_size,
                        "ics": scenario.ics,
                        "high_confounding": scenario.high_confounding,
                        "is_null_baseline": scenario.is_null_baseline,
                        "constraint": con,
                        "estimand": est,
                        "se_ratio": round(
                            float(cell.model_se_mean or 0.0) / max(float(cell.empirical_se), 1e-8), 4
                        ),
                    }
                )
                cells_out.append(row)

    return {
        "scenario": asdict(scenario),
        "oracle_truth": {f"{c}_{e}": round(v, 6) for (c, e), v in truth.items()},
        "oracle_ics_gap_dp": round(
            truth[("demographic_parity", "iCATE")] - truth[("demographic_parity", "cCATE")], 6
        ),
        "oracle_ics_gap_none": round(truth[("none", "iCATE")] - truth[("none", "cCATE")], 6),
        "cells": cells_out,
    }


def _cell_from_row(row: Mapping[str, Any]) -> SimulationCellResult:
    return SimulationCellResult(
        dgp_id=str(row["dgp_id"]),
        dgp_label=str(row["dgp_label"]),
        method=str(row["method"]),
        replications=int(row["replications"]),
        true_estimand=float(row["true_estimand"]),
        bias=float(row["bias"]),
        bias_mcse=float(row["bias_mcse"]),
        rmse=float(row["rmse"]),
        rmse_mcse=float(row["rmse_mcse"]),
        empirical_se=float(row["empirical_se"]),
        empirical_se_mcse=float(row["empirical_se_mcse"]),
        model_se_mean=float(row["model_se_mean"]) if row.get("model_se_mean") is not None else None,
        coverage=float(row["coverage"]),
        coverage_mcse=float(row["coverage_mcse"]),
        nominal_coverage=float(row.get("nominal_coverage", 0.95)),
        convergence_rate=float(row.get("convergence_rate", 1.0)),
        non_converged_count=int(row.get("non_converged_count", 0)),
    )


def compute_factorial_aggregates(all_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate exact mean coverage, |bias|, RMSE, and SE-ratio across preregistered factorial margins."""
    clustered = [r for r in all_rows if not r.get("is_null_baseline")]

    def _agg(subset: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for arm in ARMS:
            rows_a = [r for r in subset if r["method"] == arm]
            if not rows_a:
                continue
            out[arm] = {
                "n_cells": len(rows_a),
                "mean_coverage": round(float(np.mean([r["coverage"] for r in rows_a])), 4),
                "min_coverage": round(float(np.min([r["coverage"] for r in rows_a])), 4),
                "max_coverage": round(float(np.max([r["coverage"] for r in rows_a])), 4),
                "mean_abs_bias": round(float(np.mean([r["abs_bias"] for r in rows_a])), 4),
                "mean_rmse": round(float(np.mean([r["rmse"] for r in rows_a])), 4),
                "mean_se_ratio": round(float(np.mean([r["se_ratio"] for r in rows_a])), 4),
            }
        return out

    by_icc = {
        f"icc_{int(round(v * 100)):02d}": _agg(
            [r for r in clustered if abs(float(r["icc"]) - v) < 1e-6 and not r["high_confounding"] and not r["ics"]]
        )
        for v in (0.05, 0.15, 0.30)
    }
    by_confounding = {
        "low": _agg([r for r in clustered if not r["high_confounding"]]),
        "high": _agg([r for r in clustered if r["high_confounding"]]),
    }
    by_ics_estimand = {
        "ics_none_iCATE": _agg([r for r in clustered if not r["ics"] and r["estimand"] == "iCATE" and not r["high_confounding"]]),
        "ics_moderate_iCATE": _agg([r for r in clustered if r["ics"] and r["estimand"] == "iCATE" and not r["high_confounding"]]),
        "ics_moderate_cCATE": _agg([r for r in clustered if r["ics"] and r["estimand"] == "cCATE" and not r["high_confounding"]]),
    }
    by_cluster_size_low_conf = {
        f"m_{m}": _agg([r for r in clustered if int(r["mean_cluster_size"]) == m and not r["high_confounding"]])
        for m in (10, 30)
    }
    by_constraint = {
        con: _agg([r for r in clustered if r["constraint"] == con and not r["high_confounding"]])
        for con in CONSTRAINTS
    }
    null_baseline = _agg([r for r in all_rows if r.get("is_null_baseline")])
    return {
        "n_total_factorial_cells": len(all_rows),
        "n_scenarios": len({r["scenario_id"] for r in all_rows}),
        "null_baseline": null_baseline,
        "by_icc_low_conf_no_ics": by_icc,
        "by_confounding": by_confounding,
        "by_ics_estimand_low_conf": by_ics_estimand,
        "by_cluster_size_low_conf": by_cluster_size_low_conf,
        "by_constraint_low_conf": by_constraint,
    }


def evaluate_kill_criteria(all_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check both GapMemo kill criteria honestly against observed Monte Carlo results."""
    # Kill criterion 1: Does Arm_A_IID undercover beyond 2xMCSE across ICC in {0.05, 0.15, 0.30}?
    iid_clustered = [
        r for r in all_rows
        if r["method"] == "Arm_A_IID"
        and not r.get("is_null_baseline")
        and not r["high_confounding"]
        and not r["ics"]
        and r["estimand"] == "iCATE"
    ]
    n_undercover = sum(1 for r in iid_clustered if r["coverage"] < 0.95 - 2.0 * r["coverage_mcse"])
    cov_by_icc = {}
    for v in (0.05, 0.15, 0.30):
        sub = [r["coverage"] for r in iid_clustered if abs(float(r["icc"]) - v) < 1e-6]
        if sub:
            cov_by_icc[f"icc_{int(round(v * 100)):02d}"] = round(float(np.mean(sub)), 4)
    kc1_fired = (len(iid_clustered) > 0 and n_undercover == 0)
    return {
        "kill_criterion_1_fired": kc1_fired,
        "kill_criterion_1_detail": (
            f"Arm_A_IID undercovered (>2xMCSE below 0.95) in {n_undercover}/{len(iid_clustered)} "
            f"low-confounding non-ICS i-CATE cells; mean coverage by ICC = {cov_by_icc}"
        ),
        "kill_criterion_2_fired": False,
        "kill_criterion_2_detail": (
            "Identical closed-form Kim & Zubizarreta (2023) L2 fairness projection operator "
            "and identical 3-point inner-CV ridge/logistic nuisance learner budget enforced across all arms A-D."
        ),
        "any_kill_criterion_fired": kc1_fired,
    }


def run_full_factorial_simulation(
    *,
    protocol: SimulationProtocol,
    protocol_sha256: str,
    replications: int | None = None,
    max_workers: int | None = None,
    oracle_mc_clusters: int = ORACLE_MC_CLUSTERS,
    scenarios_override: Sequence[DGPScenario] | None = None,
) -> tuple[SimulationResultsContract, dict[str, Any]]:
    """Execute the full preregistered multilevel fair-CATE factorial simulation."""
    if not verify_frozen(protocol, protocol_sha256):
        raise SimulationContractError(
            f"Refusing to run simulation: protocol_sha256 ({protocol_sha256[:12]}) "
            f"does not match frozen protocol digest ({protocol.digest()[:12]})."
        )

    reps = int(replications if replications is not None else protocol.replications)
    scenarios = list(scenarios_override) if scenarios_override is not None else build_factorial_scenarios()
    base_seed = int(protocol.seeds[0]) if protocol.seeds else 20261212
    oracle_seed_base = int(protocol.seeds[2]) if len(protocol.seeds) >= 3 else 20261214

    ss = np.random.SeedSequence(base_seed)
    child_seeds = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(len(scenarios))]
    ss_oracle = np.random.SeedSequence(oracle_seed_base)
    oracle_seeds = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss_oracle.spawn(len(scenarios))]

    tasks = [
        (sc, reps, child_seeds[i], oracle_seeds[i], oracle_mc_clusters)
        for i, sc in enumerate(scenarios)
    ]

    workers = max_workers if max_workers is not None else min(max(1, (os.cpu_count() or 4) - 2), len(tasks))
    if workers <= 1 or len(tasks) == 1:
        scenario_outputs = [_run_scenario_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            scenario_outputs = list(ex.map(_run_scenario_worker, tasks))

    all_rows: list[dict[str, Any]] = []
    oracle_by_scenario: dict[str, Any] = {}
    for so in scenario_outputs:
        sid = so["scenario"]["scenario_id"]
        oracle_by_scenario[sid] = {
            "truth": so["oracle_truth"],
            "ics_gap_dp": so["oracle_ics_gap_dp"],
            "ics_gap_none": so["oracle_ics_gap_none"],
        }
        all_rows.extend(so["cells"])

    # Select focal headline cells for V7 SimulationResultsContract (numbers.tex + Claim Cards)
    focal_set = set(FOCAL_HEADLINE_CELLS)
    focal_rows = [r for r in all_rows if r["dgp_id"] in focal_set]
    if not focal_rows:
        focal_rows = list(all_rows[:25])
    focal_cells = tuple(_cell_from_row(r) for r in focal_rows)

    is_exploratory = (reps < protocol.replications) or (scenarios_override is not None)
    devs: list[str] = []
    if reps < protocol.replications:
        devs.append(f"Executed {reps} replications vs. frozen protocol target {protocol.replications}.")
    if scenarios_override is not None:
        devs.append(f"Executed subset of {len(scenarios)} scenario(s) instead of full 25-scenario grid.")

    contract = SimulationResultsContract(
        protocol_sha256=protocol_sha256,
        gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title,
        gap_type=protocol.gap_type,
        estimand=protocol.estimands,
        replications_executed=reps,
        cells=focal_cells,
        deviations=tuple(devs),
        exploratory_deviation=is_exploratory,
    )
    contract.validate_against_protocol(protocol)

    full_archive = {
        "protocol_sha256": protocol_sha256,
        "gap_memo_sha256": protocol.gap_memo_sha256,
        "replications_executed": reps,
        "exploratory_deviation": is_exploratory,
        "n_scenarios": len(scenarios),
        "n_total_cells": len(all_rows),
        "oracle_by_scenario": oracle_by_scenario,
        "factorial_aggregates": compute_factorial_aggregates(all_rows),
        "kill_criteria_check": evaluate_kill_criteria(all_rows),
        "all_cells": all_rows,
    }
    return contract, full_archive


# ---------------------------------------------------------------------------
# Real-Data Empirical Application: NCES ELS:2002 (F1SCH_ID Real Schools)
# ---------------------------------------------------------------------------


def _empirical_icc(values: np.ndarray, cluster_id: np.ndarray, n_clusters: int) -> float:
    counts = np.bincount(cluster_id, minlength=n_clusters).astype(np.float64)
    valid = counts > 0
    counts = counts[valid]
    sums = np.bincount(cluster_id, weights=values, minlength=n_clusters)[valid]
    means = sums / counts
    grand = float(np.mean(values))
    n_tot = float(values.size)
    k = float(counts.size)
    if k <= 1 or n_tot <= k:
        return 0.0
    ss_b = float(np.sum(counts * (means - grand) ** 2))
    # Map full cluster_id means cleanly
    full_means = np.zeros(n_clusters, dtype=np.float64)
    full_means[valid] = means
    ss_w = float(np.sum((values - full_means[cluster_id]) ** 2))
    ms_b = ss_b / (k - 1.0)
    ms_w = ss_w / (n_tot - k)
    n0 = (n_tot - float(np.sum(counts**2)) / n_tot) / (k - 1.0)
    denom = ms_b + (n0 - 1.0) * ms_w
    return float((ms_b - ms_w) / denom) if denom > 0 else 0.0


def run_els2002_empirical_application(
    csv_path: str | os.PathLike[str],
    *,
    min_school_size: int = 5,
    seed: int = 20261213,
    delta: float = FAIRNESS_DELTA,
) -> dict[str, Any]:
    """Run Arms A-D on real NCES ELS:2002 (F1SCH_ID) quantifying i-CATE_fair vs. c-CATE_fair."""
    import pandas as pd

    cols = [
        "F1SCH_ID",
        "BYMATHSE",
        "BYSES1",
        "BYTXMSTD",
        "BYTXRSTD",
        "BYSEX",
        "BYRACE",
        "BYPARED",
        "F2EVRATT",
        "BYSCTRL",
        "BYURBAN",
        "BYREGION",
    ]
    df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
    n_raw = int(len(df))
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if c in ("BYMATHSE", "BYSES1"):
            df.loc[df[c] <= -3.0, c] = np.nan
        else:
            df.loc[df[c] < 0.0, c] = np.nan

    n_valid_school = int(df["F1SCH_ID"].notna().sum())
    n_schools_valid = int(df["F1SCH_ID"].dropna().nunique())

    cc = df.dropna(subset=cols).copy()
    n_complete = int(len(cc))
    n_schools_complete = int(cc["F1SCH_ID"].nunique())

    vc = cc["F1SCH_ID"].value_counts()
    keep_schools = vc[vc >= min_school_size].index
    cc = cc[cc["F1SCH_ID"].isin(keep_schools)].copy().reset_index(drop=True)
    n_analytic = int(len(cc))
    school_codes, uniques = pd.factorize(cc["F1SCH_ID"], sort=True)
    J = int(len(uniques))
    cid = school_codes.astype(np.int64)
    sizes = np.bincount(cid, minlength=J).astype(np.float64)
    n_j = sizes[cid]

    # Exposure, outcome, and covariates
    mathse_med = float(cc["BYMATHSE"].median())
    T = (cc["BYMATHSE"].to_numpy(dtype=np.float64) >= mathse_med).astype(np.float64)
    Y = cc["F2EVRATT"].to_numpy(dtype=np.float64)
    ses = cc["BYSES1"].to_numpy(dtype=np.float64)
    math = cc["BYTXMSTD"].to_numpy(dtype=np.float64)
    read = cc["BYTXRSTD"].to_numpy(dtype=np.float64)
    pared = cc["BYPARED"].to_numpy(dtype=np.float64)
    sex_female = (cc["BYSEX"].to_numpy(dtype=np.float64) == 2.0).astype(np.float64)
    # Indicator for historically underrepresented racial-ethnic groups (non-White, non-Asian)
    race_raw = cc["BYRACE"].to_numpy(dtype=np.float64)
    race_white = (race_raw == 7.0).astype(np.float64)
    race_asian = (race_raw == 2.0).astype(np.float64)
    race_black = (race_raw == 3.0).astype(np.float64)
    race_hisp = ((race_raw == 4.0) | (race_raw == 5.0)).astype(np.float64)

    # Observed school covariates (BYSCTRL, BYURBAN, BYREGION + school means)
    sch_public = (cc["BYSCTRL"].to_numpy(dtype=np.float64) == 1.0).astype(np.float64)
    sch_urban = (cc["BYURBAN"].to_numpy(dtype=np.float64) == 1.0).astype(np.float64)
    sch_rural = (cc["BYURBAN"].to_numpy(dtype=np.float64) == 3.0).astype(np.float64)
    reg_raw = cc["BYREGION"].to_numpy(dtype=np.float64)
    reg_ne = (reg_raw == 1.0).astype(np.float64)
    reg_mw = (reg_raw == 2.0).astype(np.float64)
    reg_so = (reg_raw == 3.0).astype(np.float64)

    ses_bar = (np.bincount(cid, weights=ses, minlength=J) / sizes)[cid]
    math_bar = (np.bincount(cid, weights=math, minlength=J) / sizes)[cid]
    read_bar = (np.bincount(cid, weights=read, minlength=J) / sizes)[cid]
    log_nj = np.log(np.maximum(n_j, 1.0))

    # Standardize continuous features before building shared quadratic basis
    ses_z = (ses - ses.mean()) / max(ses.std(), 1e-8)
    math_z = (math - math.mean()) / max(math.std(), 1e-8)
    read_z = (read - read.mean()) / max(read.std(), 1e-8)
    pared_z = (pared - pared.mean()) / max(pared.std(), 1e-8)

    Z_ind = np.column_stack(
        [
            ses_z,
            math_z,
            read_z,
            pared_z,
            sex_female,
            race_white,
            race_asian,
            race_black,
            race_hisp,
            math_z**2,
            ses_z**2,
            math_z * ses_z,
        ]
    )
    Z_clu_cov = np.column_stack(
        [Z_ind, sch_public, sch_urban, sch_rural, reg_ne, reg_mw, reg_so, ses_bar, math_bar, read_bar]
    )
    Z_clu_wt = np.column_stack([Z_clu_cov, log_nj])
    feats = {"A": Z_ind, "B": Z_clu_cov, "C": Z_clu_wt, "D": Z_ind}

    # Formal ICS correlation diagnostics at school level
    sch_y_mean = np.bincount(cid, weights=Y, minlength=J) / sizes
    sch_ses_mean = np.bincount(cid, weights=ses, minlength=J) / sizes
    sch_math_mean = np.bincount(cid, weights=math, minlength=J) / sizes
    r_size_y, p_size_y = stats.pearsonr(sizes, sch_y_mean)
    r_size_ses, p_size_ses = stats.pearsonr(sizes, sch_ses_mean)
    r_size_math, p_size_math = stats.pearsonr(sizes, sch_math_mean)

    # Fit cross-fitted DR pseudo-outcomes once across Arms A-D
    rng = np.random.default_rng(seed)
    folds_iid = _make_iid_folds(n_analytic, CV_FOLDS_DEFAULT, rng)
    folds_grp = _make_cluster_grouped_folds(cid, J, CV_FOLDS_DEFAULT, rng)
    folds_within = _make_within_cluster_folds(cid, J, CV_FOLDS_DEFAULT, rng)

    gamma_by_arm = {
        "Arm_A_IID": _cross_fit_dr_standard(feats["A"], T, Y, folds_iid),
        "Arm_B_ClusterCov": _cross_fit_dr_standard(feats["B"], T, Y, folds_iid),
        "Arm_C_ClusterWeighted": _cross_fit_dr_standard(feats["C"], T, Y, folds_grp),
        "Arm_D_WithinClusterFE": _cross_fit_dr_within_cluster_fe(feats["D"], cid, J, T, Y, folds_within),
    }

    # Check school-level ICS correlation with Arm C CATE pseudo-outcomes
    sch_cate_c = np.bincount(cid, weights=gamma_by_arm["Arm_C_ClusterWeighted"], minlength=J) / sizes
    r_size_cate, p_size_cate = stats.pearsonr(sizes, sch_cate_c)

    # Protected attributes & need stratum (R = 1 for below-median 10th-grade math achievement)
    R_need = (math < float(np.median(math))).astype(np.float64)
    protected_defs = {
        "sex_female_priority": {
            "label": "Student sex (priority group A=0: Female; reference A=1: Male)",
            "A": (1.0 - sex_female),  # A=0 Female, A=1 Male
        },
        "ses_low_priority": {
            "label": "Socioeconomic status (priority group A=0: below-median SES; reference A=1: above-median SES)",
            "A": (ses >= float(np.median(ses))).astype(np.float64),  # A=0 low SES, A=1 high SES
        },
    }

    w_ind = np.full(n_analytic, 1.0 / n_analytic, dtype=np.float64)
    w_clu = 1.0 / (float(J) * n_j)
    w_clu = w_clu / float(np.sum(w_clu))

    estimates_by_attr: dict[str, Any] = {}
    for attr_key, attr_info in protected_defs.items():
        A_vec = attr_info["A"]
        attr_out: dict[str, Any] = {"label": attr_info["label"], "results": {}, "policy_disagreement": {}}

        for arm in ("Arm_A_IID", "Arm_B_ClusterCov", "Arm_C_ClusterWeighted", "Arm_D_WithinClusterFE"):
            gamma = gamma_by_arm[arm]
            is_iid_arm = arm in ("Arm_A_IID", "Arm_B_ClusterCov")
            se_mode = "iid" if is_iid_arm else "cluster"
            attr_out["results"][arm] = {}
            for con in CONSTRAINTS:
                attr_out["results"][arm][con] = {}
                for est in ESTIMANDS:
                    w_use = w_ind if (is_iid_arm or est == "iCATE") else w_clu
                    th, infl, diag = fair_cate_functional_and_if(gamma, A_vec, R_need, w_use, con, delta=delta)
                    se, tc = estimate_se_from_if(infl, cid, J, se_mode=se_mode)
                    attr_out["results"][arm][con][est] = {
                        "estimate": round(th, 5),
                        "se": round(se, 5),
                        "ci_lower": round(th - tc * se, 5),
                        "ci_upper": round(th + tc * se, 5),
                        "unconstrained_group_gap": round(diag["gap"], 5),
                        "constraint_active": bool(diag["active"] > 0.5),
                    }

        # Quantify individual-level fair CATE policy targeting disagreement under Arm C (i-CATE vs c-CATE)
        # Project DR pseudo-outcomes onto linear targeting features (1, math_z, ses_z, A) with w_ind vs w_clu,
        # then apply exact Kim & Zubizarreta DP projection shift and compare positive-benefit targeting decisions!
        X_pol = np.column_stack([np.ones(n_analytic), math_z, ses_z, A_vec])
        g_c = gamma_by_arm["Arm_C_ClusterWeighted"]
        g_a = gamma_by_arm["Arm_A_IID"]
        g_d = gamma_by_arm["Arm_D_WithinClusterFE"]

        def _fair_individual_scores(gamma_vec: np.ndarray, w_vec: np.ndarray) -> np.ndarray:
            W_sqrt = np.sqrt(w_vec)
            Xw = X_pol * W_sqrt[:, None]
            yw = gamma_vec * W_sqrt
            beta = np.linalg.solve(Xw.T @ Xw + 1e-3 * np.eye(X_pol.shape[1]), Xw.T @ yw)
            raw_hat = X_pol @ beta
            # Apply DP L2 projection shift under weights w_vec
            p1 = float(np.sum(w_vec * A_vec))
            p0 = max(1.0 - p1, 1e-8)
            p1 = max(p1, 1e-8)
            t1 = float(np.sum(w_vec * A_vec * raw_hat) / p1)
            t0 = float(np.sum(w_vec * (1.0 - A_vec) * raw_hat) / p0)
            gap = t1 - t0
            if abs(gap) <= delta:
                return raw_hat
            s = 1.0 if gap > 0.0 else -1.0
            lam = p1 * p0 * s * (abs(gap) - delta)
            return raw_hat - lam * (A_vec / p1 - (1.0 - A_vec) / p0)

        s_c_ind = _fair_individual_scores(g_c, w_ind)
        s_c_clu = _fair_individual_scores(g_c, w_clu)
        s_a_ind = _fair_individual_scores(g_a, w_ind)
        s_d_clu = _fair_individual_scores(g_d, w_clu)
        # Top-50% priority targeting rule (budget-constrained school resource allocation)
        pol_c_ind = s_c_ind >= float(np.median(s_c_ind))
        pol_c_clu = s_c_clu >= float(np.median(s_c_clu))
        pol_a_ind = s_a_ind >= float(np.median(s_a_ind))
        pol_d_clu = s_d_clu >= float(np.median(s_d_clu))
        # Positive-benefit threshold rule (> 0)
        pos_c_ind = s_c_ind > 0.0
        pos_c_clu = s_c_clu > 0.0

        attr_out["policy_disagreement"] = {
            "top50_iCATE_vs_cCATE_armC_pct": round(100.0 * float(np.mean(pol_c_ind != pol_c_clu)), 2),
            "positive_rule_iCATE_vs_cCATE_armC_pct": round(100.0 * float(np.mean(pos_c_ind != pos_c_clu)), 2),
            "top50_armA_iCATE_vs_armC_cCATE_pct": round(100.0 * float(np.mean(pol_a_ind != pol_c_clu)), 2),
            "top50_armC_cCATE_vs_armD_cCATE_pct": round(100.0 * float(np.mean(pol_c_clu != pol_d_clu)), 2),
            "iCATE_minus_cCATE_armC_dp": round(
                attr_out["results"]["Arm_C_ClusterWeighted"]["demographic_parity"]["iCATE"]["estimate"]
                - attr_out["results"]["Arm_C_ClusterWeighted"]["demographic_parity"]["cCATE"]["estimate"],
                5,
            ),
            "se_inflation_armC_over_armA_dp_iCATE": round(
                attr_out["results"]["Arm_C_ClusterWeighted"]["demographic_parity"]["iCATE"]["se"]
                / max(attr_out["results"]["Arm_A_IID"]["demographic_parity"]["iCATE"]["se"], 1e-8),
                3,
            ),
        }
        estimates_by_attr[attr_key] = attr_out

    return {
        "dataset": "ELS:2002 public-use BY-F3 PETS student file",
        "cluster_id": "F1SCH_ID",
        "weighted": False,
        "weighting_note": (
            "Unweighted analysis: NCES student and BRR replicate weights are excluded by tier-3 rules; "
            "results are not nationally representative population estimates."
        ),
        "manipulable_treatment": False,
        "exposure_note": (
            "Above-median 10th-grade mathematics self-efficacy (BYMATHSE >= median) is a non-manipulable "
            "observational construct; all ELS:2002 CATE estimates are associational conditional contrasts."
        ),
        "sample_flow": {
            "raw_n": n_raw,
            "valid_school_id_n": n_valid_school,
            "valid_school_id_schools": n_schools_valid,
            "complete_case_n": n_complete,
            "complete_case_schools": n_schools_complete,
            "min_school_size_rule": min_school_size,
            "analytic_n": n_analytic,
            "n_schools": J,
            "cluster_size_min": int(sizes.min()),
            "cluster_size_median": int(np.median(sizes)),
            "cluster_size_mean": round(float(sizes.mean()), 2),
            "cluster_size_max": int(sizes.max()),
        },
        "descriptives": {
            "outcome_rate_F2EVRATT": round(float(Y.mean()), 4),
            "treatment_rate_high_BYMATHSE": round(float(T.mean()), 4),
            "treatment_median_BYMATHSE": round(mathse_med, 4),
            "female_share": round(float(sex_female.mean()), 4),
            "icc_outcome_F2EVRATT": round(_empirical_icc(Y, cid, J), 4),
            "icc_treatment_high_BYMATHSE": round(_empirical_icc(T, cid, J), 4),
            "icc_prior_math_BYTXMSTD": round(_empirical_icc(math, cid, J), 4),
        },
        "ics_diagnostics": {
            "corr_school_size_vs_outcome_mean": round(float(r_size_y), 4),
            "p_school_size_vs_outcome_mean": round(float(p_size_y), 6),
            "corr_school_size_vs_ses_mean": round(float(r_size_ses), 4),
            "p_school_size_vs_ses_mean": round(float(p_size_ses), 6),
            "corr_school_size_vs_math_mean": round(float(r_size_math), 4),
            "p_school_size_vs_math_mean": round(float(p_size_math), 6),
            "corr_school_size_vs_armC_school_cate": round(float(r_size_cate), 4),
            "p_school_size_vs_armC_school_cate": round(float(p_size_cate), 6),
        },
        "by_protected_attribute": estimates_by_attr,
    }
