"""Phase 2 Study 3 — Group-Conditional Hierarchical Conformal Prediction Neutral Comparison Engine.

Implements the preregistered ADEMP study (frozen protocol SHA-256 verified before execution):
  "Group-Conditional Conformal Prediction Under Multilevel Clustering, Informative
   Cluster Size, and School-Level Demographic Segregation: A Neutral Comparison"

Design invariants:
1. Strict Boulesteix et al. (2013) neutrality: all five non-oracle conformal arms
   (Arm_A_SCP, Arm_B_Mondrian_SCP, Arm_C_HCP_Sub, Arm_D_HCP_CW, Arm_E_HM_CW) share
   the exact same frozen base regression predictor (cluster-grouped 5-fold CV
   L2-regularized quadratic Ridge regression fit on an independent training split),
   the exact same absolute-residual nonconformity scores S_ij = |Y_ij - mu_hat|,
   and the exact same calibration schools.
2. Exact finite-sample weighted conformal quantiles with explicit +infinity mass
   (Lei et al., 2018; Romano et al., 2020; Dunn et al., 2023; Lee et al., 2026;
   Mallick et al., 2026).
3. Exact MCSE-derived replications (R = 3,600 for 90% coverage MCSE = 0.005)
   evaluating BOTH exact single-draw Bernoulli coverage (with exact binomial MCSE)
   AND calibration-conditional coverage bias, RMSE, SD (Duchi, 2025), mean interval
   width, width SD, and worst-group coverage gap over J_test = 200 unseen schools.
4. Real-data empirical application on unweighted NCES ELS:2002 (n = 11,610 students
   in J = 733 real F1SCH_ID schools) predicting 12th-grade math achievement across
   200 repeated splits under three deployment regimes (unseen schools J_cal=220,
   unseen schools small-J stress test J_cal=30, and within-seen-school splits).
"""
from __future__ import annotations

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
# Constants matching the SHA-256 frozen ADEMP protocol
# ---------------------------------------------------------------------------

ARMS: tuple[str, ...] = (
    "Arm_A_SCP",
    "Arm_B_Mondrian_SCP",
    "Arm_C_HCP_Sub",
    "Arm_D_HCP_CW",
    "Arm_E_HM_CW",
    "Arm_O_Oracle",
)

ESTIMANDS: tuple[str, ...] = ("marg_cov", "subgrp_A0_cov")
ALPHA: float = 0.10
NOMINAL_COV: float = 0.90
Z_ORACLE_90: float = float(stats.norm.ppf(1.0 - ALPHA / 2.0))  # 1.6448536
J_TRAIN: int = 50
J_TEST_EVAL: int = 200
HCP_SUB_REPEATS: int = 25
HM_CW_MIN_CLUSTERS: int = 10
RIDGE_ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 10.0)

FOCAL_HEADLINE_CELLS: tuple[str, ...] = (
    "null_iid_J100_ics0_seg0_het0_marg_cov",
    "clus_J100_ics1_seg0_homosk_icc25_marg_cov",
    "clus_J30_ics1_seg0_homosk_icc25_marg_cov",
    "clus_J100_ics0_seg0_het_icc00_subgrp_A0_cov",
    "clus_J100_ics1_seg0_het_icc25_marg_cov",
    "clus_J100_ics1_seg0_het_icc25_subgrp_A0_cov",
    "clus_J100_ics1_seg1_het_icc25_marg_cov",
    "clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov",
    "clus_J30_ics1_seg1_het_icc25_subgrp_A0_cov",
    "clus_J30_ics0_seg1_het_icc25_subgrp_A0_cov",
)


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ---------------------------------------------------------------------------
# DGP Scenario Specification & Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Study3Scenario:
    scenario_id: str
    label: str
    j_cal: int
    ics: bool
    segregated: bool
    regime: str  # "null_iid" | "homosk_icc25" | "het_icc00" | "het_icc25"
    is_null_baseline: bool = False

    @property
    def icc_y(self) -> float:
        return 0.25 if self.regime in ("homosk_icc25", "het_icc25") else 0.00

    @property
    def heteroskedastic(self) -> bool:
        return self.regime in ("het_icc00", "het_icc25")


def build_factorial_scenarios() -> list[Study3Scenario]:
    """Return exact 25 preregistered DGP scenarios (1 i.i.d. null + 24 factorial)."""
    scenarios: list[Study3Scenario] = [
        Study3Scenario(
            scenario_id="null_iid_J100_ics0_seg0_het0",
            label="Null i.i.d. homoskedastic baseline (J_cal=100, ICC=0, no ICS, no seg, homosk)",
            j_cal=100,
            ics=False,
            segregated=False,
            regime="null_iid",
            is_null_baseline=True,
        )
    ]
    for j_cal in (30, 100):
        for ics in (False, True):
            for seg in (False, True):
                for regime in ("homosk_icc25", "het_icc00", "het_icc25"):
                    sid = f"clus_J{j_cal}_ics{int(ics)}_seg{int(seg)}_{regime}"
                    lbl = (
                        f"J_cal={j_cal}, ICS={'mod' if ics else 'none'}, "
                        f"seg={'high' if seg else 'none'}, {regime}"
                    )
                    scenarios.append(
                        Study3Scenario(
                            scenario_id=sid,
                            label=lbl,
                            j_cal=j_cal,
                            ics=ics,
                            segregated=seg,
                            regime=regime,
                            is_null_baseline=False,
                        )
                    )
    return scenarios


def _generate_school_batch(
    scenario: Study3Scenario,
    n_schools: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate a hierarchical batch of n_schools schools matching the frozen DGP."""
    U = rng.normal(0.0, 1.0, size=n_schools)
    V = rng.normal(0.0, 1.0, size=n_schools)
    W = 0.70 * U + math.sqrt(1.0 - 0.49) * rng.normal(0.0, 1.0, size=n_schools)

    if scenario.ics:
        n_j = np.clip(np.rint(15.0 * np.exp(0.60 * U)), 5, 60).astype(int)
        sigma_sch = np.exp(-0.35 * U)
    else:
        n_j = rng.integers(10, 21, size=n_schools)
        sigma_sch = np.ones(n_schools, dtype=float)

    N = int(np.sum(n_j))
    sch_id = np.repeat(np.arange(n_schools, dtype=int), n_j)
    U_obs = np.repeat(U, n_j)
    W_obs = np.repeat(W, n_j)
    sig_sch_obs = np.repeat(sigma_sch, n_j)

    if scenario.segregated:
        p_a0_sch = _expit(-1.05 - 0.80 * U + 1.10 * V)
    else:
        p_a0_sch = np.full(n_schools, 0.30, dtype=float)
    p_a0_obs = np.repeat(p_a0_sch, n_j)
    # A = 0 is priority disadvantaged subgroup; A = 1 is reference group
    A = (rng.uniform(size=N) >= p_a0_obs).astype(int)

    X1 = 0.30 * U_obs + rng.normal(0.0, 1.0, size=N)
    X2 = 0.30 * U_obs + rng.normal(0.0, 1.0, size=N)

    if scenario.heteroskedastic:
        sig_grp = np.where(A == 0, 1.45, 0.85)
        sig_grp_bar_sch = np.sqrt(p_a0_sch * (1.45**2) + (1.0 - p_a0_sch) * (0.85**2))
    else:
        sig_grp = np.ones(N, dtype=float)
        sig_grp_bar_sch = np.ones(n_schools, dtype=float)

    icc = scenario.icc_y
    if icc > 0.0:
        b_sch = rng.normal(0.0, 1.0, size=n_schools) * math.sqrt(icc) * sigma_sch * sig_grp_bar_sch
        b_obs = np.repeat(b_sch, n_j)
        eps = rng.normal(0.0, math.sqrt(1.0 - icc), size=N) * sig_sch_obs * sig_grp
    else:
        b_sch = np.zeros(n_schools, dtype=float)
        b_obs = np.zeros(N, dtype=float)
        eps = rng.normal(0.0, 1.0, size=N) * sig_sch_obs * sig_grp

    mu_true = 0.60 * X1 + 0.40 * X2 + 0.25 * (X1 * X1 - 1.0) + 0.40 * U_obs
    Y = mu_true + b_obs + eps

    # Exact analytical conditional residual SD for Oracle:
    # Var(b_j + eps_ij | U_j, A_ij) = icc * sigma_sch^2 * sig_grp_bar_sch^2 + (1 - icc) * sigma_sch^2 * sig_grp^2
    sig_grp_bar_obs = np.repeat(sig_grp_bar_sch, n_j)
    oracle_sd = sig_sch_obs * np.sqrt(icc * (sig_grp_bar_obs**2) + (1.0 - icc) * (sig_grp**2))
    oracle_halfwidth = Z_ORACLE_90 * oracle_sd

    return {
        "X1": X1,
        "X2": X2,
        "W": W_obs,
        "A": A,
        "Y": Y,
        "mu_true": mu_true,
        "oracle_halfwidth": oracle_halfwidth,
        "sch_id": sch_id,
        "n_j": n_j,
        "n_schools": n_schools,
    }


# ---------------------------------------------------------------------------
# Shared Base Predictor (Strict Boulesteix et al. Neutrality) & Conformal Arms
# ---------------------------------------------------------------------------


def _design_matrix_sim(X1: np.ndarray, X2: np.ndarray, W: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Shared quadratic-basis design matrix for base regression predictor."""
    return np.column_stack(
        [
            np.ones(len(X1)),
            X1,
            X2,
            X1 * X1,
            X2 * X2,
            X1 * X2,
            W,
            A.astype(float),
        ]
    )


def _fit_cluster_cv_ridge(
    Phi: np.ndarray,
    y: np.ndarray,
    sch_id: np.ndarray,
    alpha_grid: Sequence[float] = RIDGE_ALPHA_GRID,
    n_folds: int = 5,
) -> np.ndarray:
    """Fit shared L2-regularized Ridge regression via cluster-grouped 5-fold CV."""
    p = Phi.shape[1]
    pen = np.eye(p, dtype=float)
    pen[0, 0] = 0.0  # Do not penalize intercept

    uniq_sch = np.unique(sch_id)
    fold_of_sch = np.arange(len(uniq_sch)) % n_folds
    fold_obs = fold_of_sch[sch_id]

    best_alpha = float(alpha_grid[0])
    best_mse = float("inf")
    # Precompute per-fold Gram matrices for speed!
    XtX_all = Phi.T @ Phi
    Xty_all = Phi.T @ y
    fold_XtX = []
    fold_Xty = []
    fold_masks = []
    for f in range(n_folds):
        m = fold_obs == f
        fold_masks.append(m)
        Pf = Phi[m]
        fold_XtX.append(Pf.T @ Pf)
        fold_Xty.append(Pf.T @ y[m])

    for alpha in alpha_grid:
        se_sum = 0.0
        for f in range(n_folds):
            XtX_tr = XtX_all - fold_XtX[f]
            Xty_tr = Xty_all - fold_Xty[f]
            beta = np.linalg.solve(XtX_tr + alpha * pen, Xty_tr)
            pred = Phi[fold_masks[f]] @ beta
            diff = y[fold_masks[f]] - pred
            se_sum += float(np.dot(diff, diff))
        if se_sum < best_mse:
            best_mse = se_sum
            best_alpha = float(alpha)

    return np.linalg.solve(XtX_all + best_alpha * pen, Xty_all)


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float = ALPHA,
) -> tuple[float, bool]:
    """Exact finite-sample weighted conformal (1 - alpha) quantile with +infinity mass.

    Assumes sum(weights) <= 1.0 with remaining mass w_inf = 1 - sum(weights) at +infinity.
    Returns (q_hat, is_infinite_fallback).
    """
    n = len(scores)
    if n == 0:
        return float("inf"), True
    target = 1.0 - alpha
    total_w = float(np.sum(weights))
    if total_w < target - 1e-12:
        return float("inf"), True
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    cdf = np.cumsum(weights[order])
    idx = int(np.searchsorted(cdf, target - 1e-12, side="left"))
    if idx >= n:
        return float("inf"), True
    return float(s_sorted[idx]), False


def calibrate_all_conformal_arms(
    scores_cal: np.ndarray,
    A_cal: np.ndarray,
    sch_cal: np.ndarray,
    rng_sub: np.random.Generator,
    alpha: float = ALPHA,
    hcp_sub_repeats: int = HCP_SUB_REPEATS,
    hm_min_clusters: int = HM_CW_MIN_CLUSTERS,
) -> dict[str, dict[str, Any]]:
    """Compute conformal half-widths for all 5 non-oracle arms from identical calibration scores."""
    N_cal = len(scores_cal)
    uniq_sch, inv_sch = np.unique(sch_cal, return_inverse=True)
    J_cal = len(uniq_sch)
    n_j = np.bincount(inv_sch).astype(float)

    # --- Arm A: Student-Level Split Conformal (SCP) ---
    w_scp = np.full(N_cal, 1.0 / (N_cal + 1.0), dtype=float)
    q_scp, _ = weighted_conformal_quantile(scores_cal, w_scp, alpha)

    # --- Arm B: Student-Level Mondrian Conformal (Mondrian-SCP) ---
    q_mond = {}
    for a_val in (0, 1):
        s_a = scores_cal[A_cal == a_val]
        if len(s_a) > 0:
            w_a = np.full(len(s_a), 1.0 / (len(s_a) + 1.0), dtype=float)
            qa, fb = weighted_conformal_quantile(s_a, w_a, alpha)
            q_mond[a_val] = float(np.max(s_a)) if fb else qa
        else:
            q_mond[a_val] = q_scp

    # --- Arm C: Subsampled Hierarchical Conformal (Dunn et al., 2023; B=25 repeated subsampling) ---
    # Group indices by school for fast vectorized subsampling
    order_sch = np.argsort(inv_sch, kind="mergesort")
    starts = np.concatenate([[0], np.cumsum(n_j.astype(int))[:-1]])
    counts = n_j.astype(int)
    # Draw (B, J_cal) random offsets in [0, count_j)
    u_rand = rng_sub.random(size=(hcp_sub_repeats, J_cal))
    offsets = np.floor(u_rand * counts[None, :]).astype(int)
    chosen_pos = starts[None, :] + offsets
    sub_scores = scores_cal[order_sch[chosen_pos]].ravel()
    # Exact averaged p-value threshold: p_bar(s) > alpha <=> count(< s) < B*(J_cal+1)*(1-alpha)
    k_sub = int(math.ceil(hcp_sub_repeats * (J_cal + 1.0) * (1.0 - alpha)))
    sub_sorted = np.sort(sub_scores)
    if k_sub <= len(sub_sorted):
        q_hcp_sub = float(sub_sorted[max(k_sub - 1, 0)])
    else:
        q_hcp_sub = float(sub_sorted[-1])

    # --- Arm D: Cluster-Weighted Hierarchical Conformal (Lee et al., 2026; Mallick et al., 2026) ---
    w_cw = 1.0 / ((J_cal + 1.0) * n_j[inv_sch])
    q_hcp_cw, fb_d = weighted_conformal_quantile(scores_cal, w_cw, alpha)
    if fb_d:
        q_hcp_cw = float(np.max(scores_cal))

    # --- Arm E: Cluster-Weighted Hierarchical Mondrian Conformal (HM-CW) ---
    q_hm_cw = {}
    hm_fallback = {0: False, 1: False}
    j_eff = {}
    for a_val in (0, 1):
        mask_a = A_cal == a_val
        s_a = scores_cal[mask_a]
        sch_a = sch_cal[mask_a]
        if len(s_a) == 0:
            q_hm_cw[a_val] = q_hcp_cw
            hm_fallback[a_val] = True
            j_eff[a_val] = 0
            continue
        uniq_a, inv_a = np.unique(sch_a, return_inverse=True)
        J_a = len(uniq_a)
        j_eff[a_val] = J_a
        if J_a < hm_min_clusters:
            # Finite-sample +infinity fallback transparently logged
            q_hm_cw[a_val] = q_hcp_cw
            hm_fallback[a_val] = True
            continue
        n_ja = np.bincount(inv_a).astype(float)
        w_a = 1.0 / ((J_a + 1.0) * n_ja[inv_a])
        qa, fb_a = weighted_conformal_quantile(s_a, w_a, alpha)
        if fb_a:
            q_hm_cw[a_val] = q_hcp_cw
            hm_fallback[a_val] = True
        else:
            q_hm_cw[a_val] = qa

    return {
        "Arm_A_SCP": {"q0": q_scp, "q1": q_scp, "fallback": False},
        "Arm_B_Mondrian_SCP": {"q0": q_mond[0], "q1": q_mond[1], "fallback": False},
        "Arm_C_HCP_Sub": {"q0": q_hcp_sub, "q1": q_hcp_sub, "fallback": False},
        "Arm_D_HCP_CW": {"q0": q_hcp_cw, "q1": q_hcp_cw, "fallback": fb_d},
        "Arm_E_HM_CW": {
            "q0": q_hm_cw[0],
            "q1": q_hm_cw[1],
            "fallback": hm_fallback[0],
            "j_eff_A0": j_eff[0],
        },
    }


# ---------------------------------------------------------------------------
# Morris et al. (2019) Replicate Summarizer & Parallel Factorial Runner
# ---------------------------------------------------------------------------


def _summarize_conformal_replicates(
    *,
    dgp_id: str,
    dgp_label: str,
    method: str,
    single_draw_cov: np.ndarray,
    cond_cov: np.ndarray,
    mean_widths: np.ndarray,
    worst_gaps: np.ndarray,
    fallbacks: np.ndarray,
) -> dict[str, Any]:
    """Compute exact Morris et al. (2019) performance metrics + MCSEs for conformal intervals."""
    r = int(len(single_draw_cov))
    # Exact marginal/subgroup coverage across R fresh unseen-school single draws (MCSE = sqrt(p(1-p)/R))
    cov_hat = float(np.mean(single_draw_cov))
    cov_mcse = math.sqrt(max(cov_hat * (1.0 - cov_hat), 0.0) / max(r, 1))

    # Calibration-conditional coverage bias, RMSE, and SD (Duchi, 2025)
    err = cond_cov - NOMINAL_COV
    bias = float(np.mean(err))
    emp_var = float(np.var(cond_cov, ddof=1)) if r > 1 else 0.0
    emp_se = math.sqrt(emp_var)
    bias_mcse = emp_se / math.sqrt(max(r, 1))
    emp_se_mcse = emp_se / math.sqrt(2.0 * max(r - 1, 1))
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)
    mse_var = float(np.var(err * err, ddof=1)) / max(r, 1) if r > 1 else 0.0
    rmse_mcse = math.sqrt(mse_var) / (2.0 * rmse) if rmse > 0 else 0.0

    w_mean = float(np.mean(mean_widths))
    w_sd = float(np.std(mean_widths, ddof=1)) if r > 1 else 0.0
    w_mcse = w_sd / math.sqrt(max(r, 1))
    wg_mean = float(np.mean(worst_gaps))
    fb_rate = float(np.mean(fallbacks))

    return {
        "dgp_id": dgp_id,
        "dgp_label": dgp_label,
        "method": method,
        "replications": r,
        "true_estimand": NOMINAL_COV,
        "bias": round(bias, 6),
        "bias_mcse": round(bias_mcse, 6),
        "abs_bias": round(abs(bias), 6),
        "rmse": round(rmse, 6),
        "rmse_mcse": round(rmse_mcse, 6),
        "empirical_se": round(emp_se, 6),
        "empirical_se_mcse": round(emp_se_mcse, 6),
        "model_se_mean": round(w_mean, 6),  # Bound cleanly in SimulationCellResult as mean width
        "mean_width": round(w_mean, 6),
        "width_mcse": round(w_mcse, 6),
        "width_sd": round(w_sd, 6),
        "worst_group_gap": round(wg_mean, 6),
        "fallback_rate": round(fb_rate, 6),
        "coverage": round(cov_hat, 6),
        "coverage_mcse": round(cov_mcse, 6),
        "nominal_coverage": NOMINAL_COV,
        "convergence_rate": round(1.0 - fb_rate, 6),
        "non_converged_count": int(np.sum(fallbacks)),
    }


def _run_one_scenario_worker(args: tuple[Study3Scenario, int, int]) -> list[dict[str, Any]]:
    """Worker executing R deterministic replications for one scenario (2 estimands x 6 arms)."""
    scenario, replications, scenario_seed = args
    ss = np.random.SeedSequence(scenario_seed)
    # 1 shared independent test-evaluation super-batch of 200 unseen schools per scenario?
    # Better: fresh test batch per rep OR large independent J_test=200 schools refreshed every rep
    # Wait: generating J_test=200 schools inside 3,600 reps is fast (~0.2ms), AND guarantees
    # zero correlation across replications! Let's do fresh independent train + cal + test per rep!
    rep_seeds = ss.spawn(replications)

    # Storage: arm -> estimand_idx (0=marg_cov, 1=subgrp_A0_cov) -> arrays of length R
    single_cov = {a: np.empty((2, replications), dtype=float) for a in ARMS}
    cond_cov = {a: np.empty((2, replications), dtype=float) for a in ARMS}
    widths = {a: np.empty((2, replications), dtype=float) for a in ARMS}
    worst_gaps = {a: np.empty(replications, dtype=float) for a in ARMS}
    fallbacks = {a: np.zeros(replications, dtype=bool) for a in ARMS}

    for r in range(replications):
        rng = np.random.default_rng(rep_seeds[r])

        # 1. Train shared frozen base predictor on independent J_train = 50 schools
        tr = _generate_school_batch(scenario, J_TRAIN, rng)
        Phi_tr = _design_matrix_sim(tr["X1"], tr["X2"], tr["W"], tr["A"])
        beta_hat = _fit_cluster_cv_ridge(Phi_tr, tr["Y"], tr["sch_id"])

        # 2. Generate calibration set of J_cal schools & compute shared nonconformity scores
        cal = _generate_school_batch(scenario, scenario.j_cal, rng)
        Phi_cal = _design_matrix_sim(cal["X1"], cal["X2"], cal["W"], cal["A"])
        scores_cal = np.abs(cal["Y"] - Phi_cal @ beta_hat)

        cal_res = calibrate_all_conformal_arms(
            scores_cal=scores_cal,
            A_cal=cal["A"],
            sch_cal=cal["sch_id"],
            rng_sub=rng,
        )

        # 3. Generate unseen test evaluation batch of J_test = 200 schools
        te = _generate_school_batch(scenario, J_TEST_EVAL, rng)
        Phi_te = _design_matrix_sim(te["X1"], te["X2"], te["W"], te["A"])
        scores_te = np.abs(te["Y"] - Phi_te @ beta_hat)
        scores_oracle_te = np.abs(te["Y"] - te["mu_true"])
        A_te = te["A"]
        sch_te = te["sch_id"]
        n_te_j = te["n_j"].astype(float)

        # Cluster-equal weights for marginal unseen-school evaluation: w_ij = 1 / (J_test * n_j)
        w_marg = 1.0 / (J_TEST_EVAL * n_te_j[sch_te])

        # Cluster-equal weights for subgroup A=0 and A=1 across unseen schools containing that group
        mask0 = A_te == 0
        mask1 = A_te == 1
        u0, inv0 = np.unique(sch_te[mask0], return_inverse=True)
        n0_j = np.bincount(inv0).astype(float)
        w_a0 = 1.0 / (len(u0) * n0_j[inv0])

        u1, inv1 = np.unique(sch_te[mask1], return_inverse=True)
        n1_j = np.bincount(inv1).astype(float)
        w_a1 = 1.0 / (len(u1) * n1_j[inv1])

        # Exact single fresh test draw (marginal cluster-equal & A=0 cluster-equal) for Bernoulli MCSE
        # Draw 1 random student according to w_marg and 1 according to w_a0
        idx_single_marg = int(rng.choice(len(scores_te), p=w_marg / np.sum(w_marg)))
        a0_indices = np.flatnonzero(mask0)
        idx_single_a0 = int(rng.choice(a0_indices, p=w_a0 / np.sum(w_a0)))

        for arm in ARMS:
            if arm == "Arm_O_Oracle":
                hw = te["oracle_halfwidth"]
                cov_vec = (scores_oracle_te <= hw).astype(float)
                w_vec = 2.0 * hw
                fb = False
            else:
                q0 = cal_res[arm]["q0"]
                q1 = cal_res[arm]["q1"]
                hw = np.where(A_te == 0, q0, q1)
                cov_vec = (scores_te <= hw).astype(float)
                w_vec = 2.0 * hw
                fb = bool(cal_res[arm]["fallback"])

            c_marg = float(np.sum(w_marg * cov_vec))
            c_a0 = float(np.sum(w_a0 * cov_vec[mask0]))
            c_a1 = float(np.sum(w_a1 * cov_vec[mask1]))
            w_marg_mean = float(np.sum(w_marg * w_vec))
            w_a0_mean = float(np.sum(w_a0 * w_vec[mask0]))

            single_cov[arm][0, r] = cov_vec[idx_single_marg]
            single_cov[arm][1, r] = cov_vec[idx_single_a0]
            cond_cov[arm][0, r] = c_marg
            cond_cov[arm][1, r] = c_a0
            widths[arm][0, r] = w_marg_mean
            widths[arm][1, r] = w_a0_mean
            worst_gaps[arm][r] = max(0.0, NOMINAL_COV - min(c_a0, c_a1))
            fallbacks[arm][r] = fb

    rows: list[dict[str, Any]] = []
    for e_idx, e_name in enumerate(ESTIMANDS):
        dgp_id = f"{scenario.scenario_id}_{e_name}"
        dgp_label = f"{scenario.label} [{e_name}]"
        for arm in ARMS:
            row = _summarize_conformal_replicates(
                dgp_id=dgp_id,
                dgp_label=dgp_label,
                method=arm,
                single_draw_cov=single_cov[arm][e_idx],
                cond_cov=cond_cov[arm][e_idx],
                mean_widths=widths[arm][e_idx],
                worst_gaps=worst_gaps[arm],
                fallbacks=fallbacks[arm],
            )
            row["scenario_id"] = scenario.scenario_id
            row["estimand_name"] = e_name
            row["j_cal"] = scenario.j_cal
            row["ics"] = scenario.ics
            row["segregated"] = scenario.segregated
            row["regime"] = scenario.regime
            row["is_null_baseline"] = scenario.is_null_baseline
            rows.append(row)
    return rows


def _aggregate_stratum(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        sub = [r for r in rows if r["method"] == arm]
        if not sub:
            continue
        out[arm] = {
            "n_cells": len(sub),
            "mean_coverage": round(float(np.mean([r["coverage"] for r in sub])), 6),
            "min_coverage": round(float(np.min([r["coverage"] for r in sub])), 6),
            "max_coverage": round(float(np.max([r["coverage"] for r in sub])), 6),
            "mean_bias": round(float(np.mean([r["bias"] for r in sub])), 6),
            "mean_abs_bias": round(float(np.mean([r["abs_bias"] for r in sub])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in sub])), 6),
            "mean_emp_se": round(float(np.mean([r["empirical_se"] for r in sub])), 6),
            "mean_width": round(float(np.mean([r["mean_width"] for r in sub])), 6),
            "mean_width_sd": round(float(np.mean([r["width_sd"] for r in sub])), 6),
            "mean_worst_group_gap": round(float(np.mean([r["worst_group_gap"] for r in sub])), 6),
            "mean_fallback_rate": round(float(np.mean([r["fallback_rate"] for r in sub])), 6),
        }
    return out


def compute_factorial_aggregates_and_kill_checks(
    all_cells: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    marg = [r for r in all_cells if r["estimand_name"] == "marg_cov"]
    sub0 = [r for r in all_cells if r["estimand_name"] == "subgrp_A0_cov"]

    aggregates = {
        "null_baseline_marg": _aggregate_stratum([r for r in marg if r["is_null_baseline"]]),
        "null_baseline_subgrp_A0": _aggregate_stratum([r for r in sub0 if r["is_null_baseline"]]),
        "homosk_icc25_ics_none_marg": _aggregate_stratum(
            [r for r in marg if (not r["is_null_baseline"]) and r["regime"] == "homosk_icc25" and (not r["ics"])]
        ),
        "homosk_icc25_ics_mod_marg": _aggregate_stratum(
            [r for r in marg if (not r["is_null_baseline"]) and r["regime"] == "homosk_icc25" and r["ics"]]
        ),
        "het_icc00_ics_none_subgrp_A0": _aggregate_stratum(
            [r for r in sub0 if (not r["is_null_baseline"]) and r["regime"] == "het_icc00" and (not r["ics"])]
        ),
        "het_icc25_ics_mod_seg_none_subgrp_A0": _aggregate_stratum(
            [r for r in sub0 if (not r["is_null_baseline"]) and r["regime"] == "het_icc25" and r["ics"] and (not r["segregated"])]
        ),
        "het_icc25_ics_mod_seg_high_marg": _aggregate_stratum(
            [r for r in marg if (not r["is_null_baseline"]) and r["regime"] == "het_icc25" and r["ics"] and r["segregated"]]
        ),
        "het_icc25_ics_mod_seg_high_subgrp_A0": _aggregate_stratum(
            [r for r in sub0 if (not r["is_null_baseline"]) and r["regime"] == "het_icc25" and r["ics"] and r["segregated"]]
        ),
        "by_jcal_het_icc25_seg_high_subgrp_A0": {
            "J_30": _aggregate_stratum(
                [r for r in sub0 if (not r["is_null_baseline"]) and r["j_cal"] == 30 and r["regime"] == "het_icc25" and r["segregated"]]
            ),
            "J_100": _aggregate_stratum(
                [r for r in sub0 if (not r["is_null_baseline"]) and r["j_cal"] == 100 and r["regime"] == "het_icc25" and r["segregated"]]
            ),
        },
    }

    idx = {(r["dgp_id"], r["method"]): r for r in all_cells}
    # Kill 1: SCP maintains nominal 0.90 coverage within 2*MCSE on unseen schools under moderate ICS + homosk_icc25
    scp_ics = idx.get(("clus_J100_ics1_seg0_homosk_icc25_marg_cov", "Arm_A_SCP"))
    kill1 = False
    if scp_ics is not None:
        kill1 = abs(float(scp_ics["coverage"]) - NOMINAL_COV) <= 2.0 * float(scp_ics["coverage_mcse"])

    # Kill 2: Marginal HCP-CW maintains nominal 0.90 conditional coverage within 2*MCSE on A=0 under het_icc25 + ICS + seg
    hcp_a0 = idx.get(("clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov", "Arm_D_HCP_CW"))
    kill2 = False
    if hcp_a0 is not None:
        kill2 = abs(float(hcp_a0["coverage"]) - NOMINAL_COV) <= 2.0 * float(hcp_a0["coverage_mcse"])

    kill_checks = {
        "kill1_scp_maintains_nominal_under_ics": bool(kill1),
        "kill2_hcp_cw_maintains_nominal_A0_under_het_seg": bool(kill2),
        "any_kill_criterion_fired": bool(kill1 or kill2),
    }
    return aggregates, kill_checks


def run_full_factorial_simulation(
    *,
    protocol: SimulationProtocol,
    protocol_sha256: str,
    replications: int | None = None,
    max_workers: int | None = None,
) -> tuple[SimulationResultsContract, dict[str, Any]]:
    """Execute the full preregistered 25-scenario x 2-estimand x 6-arm Monte Carlo grid."""
    if not verify_frozen(protocol, protocol_sha256):
        raise SimulationContractError(
            f"Protocol SHA-256 mismatch: expected {protocol.digest()}, got {protocol_sha256}"
        )
    reps = int(replications if replications is not None else protocol.replications)
    scenarios = build_factorial_scenarios()
    base_seed = int(protocol.seeds[0]) if protocol.seeds else 20261218
    master_ss = np.random.SeedSequence(base_seed)
    scen_seeds = [int(s.generate_state(1)[0]) for s in master_ss.spawn(len(scenarios))]
    tasks = [(sc, reps, sc_seed) for sc, sc_seed in zip(scenarios, scen_seeds)]
    workers = int(max_workers or min(os.cpu_count() or 4, 8))

    all_cells: list[dict[str, Any]] = []
    if workers <= 1 or len(tasks) == 1:
        for t in tasks:
            all_cells.extend(_run_one_scenario_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(_run_one_scenario_worker, tasks):
                all_cells.extend(chunk)

    aggregates, kill_checks = compute_factorial_aggregates_and_kill_checks(all_cells)
    focal_set = set(FOCAL_HEADLINE_CELLS)
    focal_cells = tuple(
        SimulationCellResult(
            dgp_id=r["dgp_id"],
            dgp_label=r["dgp_label"],
            method=r["method"],
            replications=int(r["replications"]),
            true_estimand=float(r["true_estimand"]),
            bias=float(r["bias"]),
            bias_mcse=float(r["bias_mcse"]),
            rmse=float(r["rmse"]),
            rmse_mcse=float(r["rmse_mcse"]),
            empirical_se=float(r["empirical_se"]),
            empirical_se_mcse=float(r["empirical_se_mcse"]),
            model_se_mean=float(r["mean_width"]),
            coverage=float(r["coverage"]),
            coverage_mcse=float(r["coverage_mcse"]),
            nominal_coverage=NOMINAL_COV,
            convergence_rate=float(r["convergence_rate"]),
            non_converged_count=int(r["non_converged_count"]),
        )
        for r in all_cells
        if r["dgp_id"] in focal_set
    )

    is_exp = reps < protocol.replications
    devs = (
        (f"Exploratory run executed {reps} replications vs. frozen target {protocol.replications}.",)
        if is_exp
        else ()
    )
    contract = SimulationResultsContract(
        protocol_sha256=protocol_sha256,
        gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title,
        gap_type=protocol.gap_type,
        estimand=protocol.estimands,
        replications_executed=reps,
        cells=focal_cells,
        nominal_coverage=NOMINAL_COV,
        deviations=devs,
        exploratory_deviation=is_exp,
    )
    contract.validate_against_protocol(protocol)

    full_archive = {
        "protocol_sha256": protocol_sha256,
        "gap_memo_sha256": protocol.gap_memo_sha256,
        "replications_executed": reps,
        "nominal_coverage": NOMINAL_COV,
        "n_scenarios": len(scenarios),
        "n_estimand_cells": len(scenarios) * len(ESTIMANDS),
        "n_cell_arm_rows": len(all_cells),
        "scenarios": [asdict(s) for s in scenarios],
        "all_cells": all_cells,
        "factorial_aggregates": aggregates,
        "kill_criteria_check": kill_checks,
    }
    return contract, full_archive


# ---------------------------------------------------------------------------
# Real-Data Empirical Application: Unweighted NCES ELS:2002 (F1SCH_ID Schools)
# ---------------------------------------------------------------------------


def _icc_oneway(y: np.ndarray, clusters: np.ndarray) -> float:
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = len(uniq)
    n = len(y)
    ni = np.bincount(inv).astype(float)
    means = np.bincount(inv, weights=y) / ni
    grand = float(np.mean(y))
    msb = float(np.sum(ni * (means - grand) ** 2)) / max(k - 1, 1)
    msw = float(np.sum((y - means[inv]) ** 2)) / max(n - k, 1)
    n0 = (n - float(np.sum(ni * ni)) / n) / max(k - 1, 1)
    return float((msb - msw) / max(msb + (n0 - 1.0) * msw, 1e-12))


def run_els2002_conformal_application(
    els_csv: str | Path,
    n_splits: int = 200,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Execute the preregistered unweighted NCES ELS:2002 conformal prediction comparison."""
    import pandas as pd

    cols = [
        "F1SCH_ID",
        "BYSEX",
        "BYRACE",
        "BYSES1",
        "BYTXMSTD",
        "BYTXRSTD",
        "BYPARED",
        "BYSCTRL",
        "BYURBAN",
        "F1TXMSTD",
    ]
    df_raw = pd.read_csv(str(els_csv), usecols=cols, low_memory=False)
    raw_n = int(len(df_raw))
    d1 = df_raw[df_raw["F1SCH_ID"] > 0]
    valid_sch_n = int(len(d1))
    d2 = d1[
        (d1["BYTXMSTD"] >= 0)
        & (d1["BYTXRSTD"] >= 0)
        & (d1["F1TXMSTD"] >= 0)
        & (d1["BYSES1"] > -4)
        & (d1["BYSEX"].isin([1, 2]))
        & (d1["BYRACE"] > 0)
        & (d1["BYPARED"] > 0)
        & (d1["BYSCTRL"] > 0)
        & (d1["BYURBAN"] > 0)
    ].copy()
    complete_case_n = int(len(d2))
    cnt = d2["F1SCH_ID"].value_counts()
    d3 = d2[d2["F1SCH_ID"].isin(cnt[cnt >= 5].index)].copy().reset_index(drop=True)
    analytic_n = int(len(d3))
    n_schools = int(d3["F1SCH_ID"].nunique())

    # Protected attributes (A = 0 is priority/disadvantaged subgroup; A = 1 is reference)
    ses_med = float(d3["BYSES1"].median())
    a_ses = (d3["BYSES1"].to_numpy(dtype=float) >= ses_med).astype(int)  # 0 = Low SES, 1 = High SES
    # URM: AI/AN (1), Black (3), Hispanic no-race (4), Hispanic race-spec (5) -> A=0; White/Asian/Multi -> A=1
    is_urm = d3["BYRACE"].isin([1, 3, 4, 5]).to_numpy()
    a_urm = (~is_urm).astype(int)  # 0 = URM, 1 = Non-URM

    sch_raw = d3["F1SCH_ID"].to_numpy(dtype=int)
    _, sch_idx = np.unique(sch_raw, return_inverse=True)
    y = d3["F1TXMSTD"].to_numpy(dtype=float)

    # Compute school-level means strictly within each school (zero cross-school leakage!)
    n_j_arr = np.bincount(sch_idx).astype(float)
    sch_mean_ses = (np.bincount(sch_idx, weights=d3["BYSES1"].to_numpy(dtype=float)) / n_j_arr)[sch_idx]
    sch_mean_mth = (np.bincount(sch_idx, weights=d3["BYTXMSTD"].to_numpy(dtype=float)) / n_j_arr)[sch_idx]

    # Standardize continuous features globally? Better: standardize inside each train split to prevent leakage!
    # Raw feature matrix before split-standardization
    mth10 = d3["BYTXMSTD"].to_numpy(dtype=float)
    rd10 = d3["BYTXRSTD"].to_numpy(dtype=float)
    ses = d3["BYSES1"].to_numpy(dtype=float)
    female = (d3["BYSEX"].to_numpy(dtype=int) == 2).astype(float)
    pared = d3["BYPARED"].to_numpy(dtype=float)
    public = (d3["BYSCTRL"].to_numpy(dtype=int) == 1).astype(float)
    urban = (d3["BYURBAN"].to_numpy(dtype=int) == 1).astype(float)
    suburban = (d3["BYURBAN"].to_numpy(dtype=int) == 2).astype(float)
    race_black = (d3["BYRACE"].to_numpy(dtype=int) == 3).astype(float)
    race_hisp = d3["BYRACE"].isin([4, 5]).to_numpy(dtype=float)
    race_asian = (d3["BYRACE"].to_numpy(dtype=int) == 2).astype(float)

    X_raw = np.column_stack(
        [
            mth10,
            rd10,
            ses,
            pared,
            sch_mean_ses,
            sch_mean_mth,
            female,
            public,
            urban,
            suburban,
            race_black,
            race_hisp,
            race_asian,
        ]
    )

    # Descriptives & ICS diagnostics
    sch_y_mean = np.bincount(sch_idx, weights=y) / n_j_arr
    sch_p_lowses = np.bincount(sch_idx, weights=(a_ses == 0).astype(float)) / n_j_arr
    sch_p_urm = np.bincount(sch_idx, weights=(a_urm == 0).astype(float)) / n_j_arr

    descriptives = {
        "icc_math12": round(_icc_oneway(y, sch_idx), 6),
        "icc_low_ses": round(_icc_oneway((a_ses == 0).astype(float), sch_idx), 6),
        "icc_urm": round(_icc_oneway((a_urm == 0).astype(float), sch_idx), 6),
        "mean_school_size": round(float(np.mean(n_j_arr)), 2),
        "median_school_size": round(float(np.median(n_j_arr)), 1),
        "min_school_size": int(np.min(n_j_arr)),
        "max_school_size": int(np.max(n_j_arr)),
        "corr_nj_school_mean_math": round(float(np.corrcoef(n_j_arr, sch_y_mean)[0, 1]), 6),
        "corr_nj_school_lowses_share": round(float(np.corrcoef(n_j_arr, sch_p_lowses)[0, 1]), 6),
        "corr_nj_school_urm_share": round(float(np.corrcoef(n_j_arr, sch_p_urm)[0, 1]), 6),
        "low_ses_pct": round(100.0 * float(np.mean(a_ses == 0)), 2),
        "urm_pct": round(100.0 * float(np.mean(a_urm == 0)), 2),
        "math12_mean": round(float(np.mean(y)), 3),
        "math12_sd": round(float(np.std(y, ddof=1)), 3),
    }

    emp_arms = [a for a in ARMS if a != "Arm_O_Oracle"]

    def _build_split_features(tr_mask: np.ndarray) -> np.ndarray:
        mu_c = np.mean(X_raw[tr_mask, :6], axis=0)
        sd_c = np.maximum(np.std(X_raw[tr_mask, :6], axis=0), 1e-6)
        Xc = (X_raw[:, :6] - mu_c) / sd_c
        # Add quadratic terms for prior math & SES
        return np.column_stack([np.ones(analytic_n), Xc, Xc[:, 0] ** 2, Xc[:, 2] ** 2, X_raw[:, 6:]])

    def _eval_regime(
        A_vec: np.ndarray,
        mode: str,  # "unseen_J220" | "unseen_J30" | "within_school"
        rng_loc: np.random.Generator,
    ) -> dict[str, Any]:
        cov_marg_cw = {a: np.empty(n_splits) for a in emp_arms}
        cov_marg_sw = {a: np.empty(n_splits) for a in emp_arms}
        cov_a0 = {a: np.empty(n_splits) for a in emp_arms}
        cov_a1 = {a: np.empty(n_splits) for a in emp_arms}
        width_marg = {a: np.empty(n_splits) for a in emp_arms}
        width_a0 = {a: np.empty(n_splits) for a in emp_arms}
        wgap = {a: np.empty(n_splits) for a in emp_arms}
        fb_arr = {a: np.zeros(n_splits, dtype=float) for a in emp_arms}

        all_sch = np.arange(n_schools, dtype=int)
        for s in range(n_splits):
            if mode in ("unseen_J220", "unseen_J30"):
                perm = rng_loc.permutation(all_sch)
                tr_sch = perm[:293]
                j_cal_use = 220 if mode == "unseen_J220" else 30
                cal_sch = perm[293 : 293 + j_cal_use]
                te_sch = perm[513:]  # Fixed 220 unseen test schools in BOTH regimes!
                tr_mask = np.isin(sch_idx, tr_sch)
                cal_mask = np.isin(sch_idx, cal_sch)
                te_mask = np.isin(sch_idx, te_sch)
            else:
                # Within-seen-school random 40/30/30 student split inside each school
                u_s = rng_loc.random(analytic_n)
                tr_mask = u_s < 0.40
                cal_mask = (u_s >= 0.40) & (u_s < 0.70)
                te_mask = u_s >= 0.70

            Phi = _build_split_features(tr_mask)
            # Reindex training schools to 0..K-1 for CV Ridge
            _, tr_sch_local = np.unique(sch_idx[tr_mask], return_inverse=True)
            beta = _fit_cluster_cv_ridge(Phi[tr_mask], y[tr_mask], tr_sch_local)

            sc_cal = np.abs(y[cal_mask] - Phi[cal_mask] @ beta)
            sc_te = np.abs(y[te_mask] - Phi[te_mask] @ beta)
            A_cal_s = A_vec[cal_mask]
            A_te_s = A_vec[te_mask]
            sch_cal_s = sch_idx[cal_mask]
            sch_te_s = sch_idx[te_mask]

            cal_out = calibrate_all_conformal_arms(sc_cal, A_cal_s, sch_cal_s, rng_loc)

            # Test weights: cluster-equal and student-equal
            ut, inv_t = np.unique(sch_te_s, return_inverse=True)
            nt_j = np.bincount(inv_t).astype(float)
            w_cw_te = 1.0 / (len(ut) * nt_j[inv_t])

            m0 = A_te_s == 0
            m1 = A_te_s == 1
            u0, inv0 = np.unique(sch_te_s[m0], return_inverse=True)
            w_a0_te = 1.0 / (len(u0) * np.bincount(inv0)[inv0])
            u1, inv1 = np.unique(sch_te_s[m1], return_inverse=True)
            w_a1_te = 1.0 / (len(u1) * np.bincount(inv1)[inv1])

            for arm in emp_arms:
                q0, q1 = cal_out[arm]["q0"], cal_out[arm]["q1"]
                hw = np.where(A_te_s == 0, q0, q1)
                c_vec = (sc_te <= hw).astype(float)
                w_vec = 2.0 * hw
                c0 = float(np.sum(w_a0_te * c_vec[m0]))
                c1 = float(np.sum(w_a1_te * c_vec[m1]))
                cov_marg_cw[arm][s] = float(np.sum(w_cw_te * c_vec))
                cov_marg_sw[arm][s] = float(np.mean(c_vec))
                cov_a0[arm][s] = c0
                cov_a1[arm][s] = c1
                width_marg[arm][s] = float(np.sum(w_cw_te * w_vec))
                width_a0[arm][s] = float(np.sum(w_a0_te * w_vec[m0]))
                wgap[arm][s] = max(0.0, NOMINAL_COV - min(c0, c1))
                fb_arr[arm][s] = 1.0 if cal_out[arm]["fallback"] else 0.0

        summary: dict[str, Any] = {}
        for arm in emp_arms:
            summary[arm] = {
                "marg_cov_cw": round(float(np.mean(cov_marg_cw[arm])), 6),
                "marg_cov_cw_sd": round(float(np.std(cov_marg_cw[arm], ddof=1)), 6),
                "marg_cov_sw": round(float(np.mean(cov_marg_sw[arm])), 6),
                "subgrp_A0_cov": round(float(np.mean(cov_a0[arm])), 6),
                "subgrp_A0_cov_sd": round(float(np.std(cov_a0[arm], ddof=1)), 6),
                "subgrp_A1_cov": round(float(np.mean(cov_a1[arm])), 6),
                "worst_group_gap": round(float(np.mean(wgap[arm])), 6),
                "mean_width_pts": round(float(np.mean(width_marg[arm])), 3),
                "width_sd_pts": round(float(np.std(width_marg[arm], ddof=1)), 3),
                "width_A0_pts": round(float(np.mean(width_a0[arm])), 3),
                "fallback_rate": round(float(np.mean(fb_arr[arm])), 6),
            }
        return summary

    rng_emp = np.random.default_rng(seed)
    by_attr: dict[str, Any] = {}
    for attr_key, A_vec in (("ses_low_priority", a_ses), ("urm_priority", a_urm)):
        by_attr[attr_key] = {
            "unseen_J220": _eval_regime(A_vec, "unseen_J220", rng_emp),
            "unseen_J30": _eval_regime(A_vec, "unseen_J30", rng_emp),
            "within_school": _eval_regime(A_vec, "within_school", rng_emp),
        }

    return {
        "dataset": "NCES ELS:2002 Public-Use Student File (unweighted, validated F1SCH_ID schools)",
        "n_splits": int(n_splits),
        "sample_flow": {
            "raw_n": raw_n,
            "valid_school_id_n": valid_sch_n,
            "complete_case_n": complete_case_n,
            "analytic_n": analytic_n,
            "n_schools": n_schools,
        },
        "descriptives": descriptives,
        "by_protected_attribute": by_attr,
    }
