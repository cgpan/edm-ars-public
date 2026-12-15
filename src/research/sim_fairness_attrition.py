"""Phase 2 Study 4: Algorithmic Fairness Auditing & Post-Processing Under Informative Longitudinal Attrition.

Implements the preregistered ADEMP simulation grid (25 scenarios = 1 MCAR null baseline
+ 24 orthogonal factorial scenarios crossing sample size n in {1000, 5000} x attrition
mechanism in {MAR_15pct, MAR_35pct_nearpos, MNAR_35pct} x working nuisance specification
in {both_correct, pi_misspec, m_misspec, both_misspec}) x 2 primary estimands
(delta_TPR, delta_FPR) = 50 scenario-estimand cells x 6 arms = 300 cell-arm evaluations,
plus downstream Hardt-Price-Srebro (2016) equal-opportunity post-processing distortion
(delta_PP) and the public-use NCES HSLS:09 empirical application (n=21,444 baseline,
25.8% real differential attrition, official W4W1STU + 200-BRR weighted benchmark, and
closed-form odds-ratio MNAR tipping-point sensitivity curves Gamma).

All arms audit the IDENTICAL frozen baseline early-warning classifier Y_hat on the
IDENTICAL audit sample under strict Boulesteix et al. (2013) neutrality.
"""
from __future__ import annotations

import csv
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t as student_t

from src.research.protocol import SimulationProtocol
from src.research.v7_bridge import SimulationCellResult, SimulationResultsContract

NOMINAL_COV = 0.95
Z_975 = float(norm.ppf(0.975))
PROP_CLIP_LO = 0.05
PROP_CLIP_HI = 0.995

ARMS: tuple[str, ...] = (
    "Arm_A_CC",
    "Arm_B_IPCW",
    "Arm_C_MI",
    "Arm_D_DR_Param",
    "Arm_E_DR_Flex",
    "Arm_O_Oracle",
)

ESTIMANDS: tuple[str, ...] = ("delta_TPR", "delta_FPR")

FOCAL_HEADLINE_CELLS: tuple[str, ...] = (
    "null_mcar_n2500_r25_delta_TPR",
    "mar15_n5000_both_correct_delta_TPR",
    "mar35_np_n1000_both_correct_delta_TPR",
    "mar35_np_n5000_both_correct_delta_TPR",
    "mar35_np_n5000_both_correct_delta_FPR",
    "mar35_np_n5000_pi_misspec_delta_FPR",
    "mar35_np_n5000_m_misspec_delta_FPR",
    "mar35_np_n5000_both_misspec_delta_TPR",
    "mar35_np_n5000_both_misspec_delta_FPR",
    "mnar35_n5000_both_correct_delta_TPR",
)

# Exact preregistered DGP parameters (frozen in protocol SHA-256)
# gamma = (g1, g2, g3, gA, g11, g12, gA1, gA2), delta_mnar = (d_Y, d_AY, d_X1Y)
MECHANISM_SPECS: dict[str, dict[str, Any]] = {
    "mcar25": {
        "target_attrit": 0.25,
        "gamma": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "delta_mnar": (0.0, 0.0, 0.0),
        "pi_min": 0.05,
        "pi_max": 0.98,
    },
    "mar15": {
        "target_attrit": 0.15,
        "gamma": (0.75, 0.45, -0.25, -0.55, -0.45, 0.55, 0.35, -0.45),
        "delta_mnar": (0.0, 0.0, 0.0),
        "pi_min": 0.15,
        "pi_max": 0.98,
    },
    "mar35_np": {
        "target_attrit": 0.35,
        "gamma": (1.35, 0.85, -0.45, -0.95, -0.80, 0.95, 0.55, -0.90),
        "delta_mnar": (0.0, 0.0, 0.0),
        "pi_min": 0.05,
        "pi_max": 0.98,
    },
    "mnar35": {
        "target_attrit": 0.35,
        "gamma": (0.75, 0.35, -0.25, -0.55, -0.35, 0.45, 0.35, 0.0),
        "delta_mnar": (-0.90, -1.10, 0.90),
        "pi_min": 0.05,
        "pi_max": 0.98,
    },
}

PP_GRID = np.linspace(0.05, 0.95, 37)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    label: str
    n: int
    mechanism: str  # mcar25, mar15, mar35_np, mnar35
    nuis_spec: str  # both_correct, pi_misspec, m_misspec, both_misspec
    is_null: bool = False


def build_all_scenarios() -> list[ScenarioSpec]:
    """Return exact 25 preregistered scenarios (1 MCAR null + 2x3x4 factorial)."""
    scenarios: list[ScenarioSpec] = [
        ScenarioSpec(
            scenario_id="null_mcar_n2500_r25",
            label="Null MCAR (n=2,500, 25% attrit.)",
            n=2500,
            mechanism="mcar25",
            nuis_spec="both_correct",
            is_null=True,
        )
    ]
    mech_labels = {
        "mar15": "MAR 15% (overlap)",
        "mar35_np": "MAR 35% (near-pos.)",
        "mnar35": "MNAR 35% (OR=3.0)",
    }
    nuis_labels = {
        "both_correct": "both spec. OK",
        "pi_misspec": "pi misspec.",
        "m_misspec": "m misspec.",
        "both_misspec": "both misspec.",
    }
    for mech in ("mar15", "mar35_np", "mnar35"):
        for n in (1000, 5000):
            for nuis in ("both_correct", "pi_misspec", "m_misspec", "both_misspec"):
                sid = f"{mech}_n{n}_{nuis}"
                lbl = f"{mech_labels[mech]}, n={n:,}, {nuis_labels[nuis]}"
                scenarios.append(
                    ScenarioSpec(
                        scenario_id=sid,
                        label=lbl,
                        n=n,
                        mechanism=mech,
                        nuis_spec=nuis,
                        is_null=False,
                    )
                )
    return scenarios


# ---------------------------------------------------------------------------
# Fast Vectorized L2-Regularized Logistic Regression (Newton-IRLS)
# ---------------------------------------------------------------------------
def fit_logit_irls(
    Z: np.ndarray,
    y: np.ndarray,
    l2: float = 1e-4,
    max_iter: int = 20,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Fast damped Newton-IRLS for binary logistic regression.

    Intercept (column 0) is unpenalized; columns 1..p-1 receive L2 penalty `l2`.
    Returns (beta, inv_hessian_unscaled, converged).
    Note: inv_hessian_unscaled = (Z^T W Z + diag(pen))^{-1} (already 1/n-scaled for Cov(beta_hat)).
    """
    n, p = Z.shape
    pen = np.full(p, l2, dtype=float)
    pen[0] = 0.0
    beta = np.zeros(p, dtype=float)
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    beta[0] = math.log(p_bar / (1.0 - p_bar))

    converged = False
    H = np.eye(p, dtype=float)
    for _ in range(max_iter):
        eta = np.clip(Z @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-8)
        grad = Z.T @ (y - mu) - pen * beta
        H = (Z.T * w) @ Z
        H[np.diag_indices(p)] += pen + 1e-8
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        # Simple step norm damping to guarantee stability under near-separation
        snorm = float(np.linalg.norm(step))
        if snorm > 5.0:
            step *= 5.0 / snorm
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            converged = True
            break

    eta = np.clip(Z @ beta, -30.0, 30.0)
    mu = expit(eta)
    w = np.maximum(mu * (1.0 - mu), 1e-8)
    H = (Z.T * w) @ Z
    H[np.diag_indices(p)] += pen + 1e-8
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H)
    return beta, H_inv, converged


# ---------------------------------------------------------------------------
# DGP Generation, Frozen Historical Classifier & Exact Population Truth
# ---------------------------------------------------------------------------
def _draw_covariates_and_outcome(
    rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw (X1, X2, X3), protected attribute A, true outcome prob m*, binary Y."""
    A = rng.binomial(1, 0.50, size=n).astype(float)
    a0 = 1.0 - A
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    x1 = -0.55 * a0 + z1
    x2 = -0.40 * a0 + 0.35 * z1 + math.sqrt(1.0 - 0.35**2) * z2
    x3 = rng.standard_normal(n)
    X = np.column_stack([x1, x2, x3])

    lin_y = (
        -0.95
        - 1.05 * x1
        - 1.15 * x2
        + 0.35 * x3
        + 0.45 * a0
        + 0.45 * (x1**2 - 1.0)
        - 0.90 * x1 * x2
        + 0.85 * a0 * x2
        + 0.75 * a0 * (x1**2 - 1.0)
    )
    m_star = expit(lin_y)
    Y = rng.binomial(1, m_star).astype(float)
    return X, A, m_star, Y


@dataclass(frozen=True)
class FrozenEWSContext:
    """Frozen baseline early-warning model, exact population truth, and calibrated alpha_R."""
    beta_ews: np.ndarray  # shape (4,) for [1, X1, X2, X3]
    tau_0: float
    true_tpr_1: float
    true_tpr_0: float
    true_delta_tpr: float
    true_fpr_1: float
    true_fpr_0: float
    true_delta_fpr: float
    true_tpr0_curve: np.ndarray  # evaluated on PP_GRID
    alpha_R_by_mech: dict[str, float]


_CACHED_EWS_CONTEXT: FrozenEWSContext | None = None


def get_frozen_ews_context() -> FrozenEWSContext:
    """Build and cache the exact frozen historical EWS classifier & population truth."""
    global _CACHED_EWS_CONTEXT
    if _CACHED_EWS_CONTEXT is not None:
        return _CACHED_EWS_CONTEXT

    # 1. Train frozen fairness-unaware baseline EWS logistic model on independent N=20,000 cohort
    rng_hist = np.random.default_rng(20261215)
    Xh, _, _, Yh = _draw_covariates_and_outcome(rng_hist, 20_000)
    Zh = np.column_stack([np.ones(len(Xh)), Xh])
    beta_ews, _, _ = fit_logit_irls(Zh, Yh, l2=1e-2)
    s_hist = expit(Zh @ beta_ews)
    tau_0 = float(np.quantile(s_hist, 0.65))  # flags top 35% at-risk

    # 2. Compute exact population truth via 500,000-student Monte Carlo integration
    rng_pop = np.random.default_rng(20261215 + 77)
    Xp, Ap, _, Yp = _draw_covariates_and_outcome(rng_pop, 500_000)
    Zp = np.column_stack([np.ones(len(Xp)), Xp])
    sp = expit(Zp @ beta_ews)
    yh_p = (sp >= tau_0).astype(float)

    m1 = Ap == 1.0
    m0 = Ap == 0.0
    true_tpr_1 = float(np.sum(yh_p[m1] * Yp[m1]) / np.sum(Yp[m1]))
    true_tpr_0 = float(np.sum(yh_p[m0] * Yp[m0]) / np.sum(Yp[m0]))
    true_fpr_1 = float(np.sum(yh_p[m1] * (1.0 - Yp[m1])) / np.sum(1.0 - Yp[m1]))
    true_fpr_0 = float(np.sum(yh_p[m0] * (1.0 - Yp[m0])) / np.sum(1.0 - Yp[m0]))

    # True TPR_0(t) curve over PP_GRID for post-processing evaluation
    s0 = sp[m0]
    y0 = Yp[m0]
    denom0 = float(np.sum(y0))
    tpr0_curve = np.array([float(np.sum((s0 >= t) * y0) / denom0) for t in PP_GRID], dtype=float)

    # 3. Calibrate exact retention intercept alpha_R per mechanism via 200,000-draw bisection
    x1, x2, x3 = Xp[:200_000, 0], Xp[:200_000, 1], Xp[:200_000, 2]
    a0 = 1.0 - Ap[:200_000]
    yy = Yp[:200_000]
    alpha_R_by_mech: dict[str, float] = {}
    for mech, spec in MECHANISM_SPECS.items():
        g1, g2, g3, gA, g11, g12, gA1, gA2 = spec["gamma"]
        d_y, d_ay, d_x1y = spec["delta_mnar"]
        p_lo, p_hi = spec["pi_min"], spec["pi_max"]
        target_ret = 1.0 - spec["target_attrit"]
        base_eta = (
            g1 * x1
            + g2 * x2
            + g3 * x3
            + gA * a0
            + g11 * (x1**2 - 1.0)
            + g12 * x1 * x2
            + gA1 * a0 * x1
            + gA2 * a0 * x2
            + d_y * yy
            + d_ay * a0 * yy
            + d_x1y * x1 * yy
        )
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            ret = float(np.mean(np.clip(expit(mid + base_eta), p_lo, p_hi)))
            if ret < target_ret:
                lo = mid
            else:
                hi = mid
        alpha_R_by_mech[mech] = 0.5 * (lo + hi)

    _CACHED_EWS_CONTEXT = FrozenEWSContext(
        beta_ews=beta_ews,
        tau_0=tau_0,
        true_tpr_1=true_tpr_1,
        true_tpr_0=true_tpr_0,
        true_delta_tpr=true_tpr_1 - true_tpr_0,
        true_fpr_1=true_fpr_1,
        true_fpr_0=true_fpr_0,
        true_delta_fpr=true_fpr_1 - true_fpr_0,
        true_tpr0_curve=tpr0_curve,
        alpha_R_by_mech=alpha_R_by_mech,
    )
    return _CACHED_EWS_CONTEXT


def _eval_true_tpr0(t_hat: float, ctx: FrozenEWSContext) -> float:
    return float(np.interp(float(np.clip(t_hat, PP_GRID[0], PP_GRID[-1])), PP_GRID, ctx.true_tpr0_curve))


def _solve_pp_threshold(
    s_score: np.ndarray,
    A: np.ndarray,
    y_pseudo: np.ndarray,
    w_unit: np.ndarray,
    target_tpr1: float,
) -> float:
    """Find Hardt-Price-Srebro (2016) threshold t_hat_0 for A=0 matching target_tpr1."""
    m0 = A == 0.0
    s0 = s_score[m0]
    wy0 = w_unit[m0] * y_pseudo[m0]
    denom = float(np.sum(wy0))
    if denom <= 1e-9:
        return 0.5
    # Vectorized curve on PP_GRID (decreasing in t)
    curve = ((s0[:, None] >= PP_GRID[None, :]) * wy0[:, None]).sum(axis=0) / denom
    # curve is monotonically decreasing (or nearly so for AIPW); find crossing
    diffs = curve - target_tpr1
    idx = int(np.argmin(np.abs(diffs)))
    # Linear interpolation between adjacent grid points if sign changes
    for k in range(len(PP_GRID) - 1):
        if (diffs[k] >= 0.0 >= diffs[k + 1]) or (diffs[k] <= 0.0 <= diffs[k + 1]):
            span = diffs[k] - diffs[k + 1]
            if abs(span) > 1e-12:
                frac = diffs[k] / span
                return float(PP_GRID[k] + frac * (PP_GRID[k + 1] - PP_GRID[k]))
    return float(PP_GRID[idx])


# ---------------------------------------------------------------------------
# Feature Basis Builders (Parametric Full, Parametric Misspecified, Flexible Spline)
# ---------------------------------------------------------------------------
def build_phi_full(X: np.ndarray, A: np.ndarray, s_hat: np.ndarray) -> np.ndarray:
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    a0 = 1.0 - A
    return np.column_stack(
        [
            np.ones(len(A)),
            x1, x2, x3, a0,
            x1**2 - 1.0, x1 * x2,
            a0 * x1, a0 * x2, a0 * (x1**2 - 1.0),
            s_hat,
        ]
    )


def build_phi_miss(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    x1, x3 = X[:, 0], X[:, 2]
    a0 = 1.0 - A
    return np.column_stack([np.ones(len(A)), x1, x3, a0])


def build_phi_flex(X: np.ndarray, A: np.ndarray, s_hat: np.ndarray) -> np.ndarray:
    """Data-adaptive 25-feature natural quadratic/hinge spline + pairwise/group interaction basis.

    Uses strictly raw observed covariates (X1, X2, X3, A, s_hat) standardized without
    encoding the true parametric functional form.
    """
    n = len(A)
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    a0 = 1.0 - A
    s_std = (s_hat - np.mean(s_hat)) / max(float(np.std(s_hat)), 1e-6)
    raw_cols = [
        x1, x2, x3, a0, s_std,
        x1**2, x2**2, x3**2, s_std**2,
        np.maximum(x1, 0.0) ** 2, np.maximum(x2, 0.0) ** 2, np.maximum(s_std, 0.0) ** 2,
        np.maximum(-x1, 0.0) ** 2,
        x1 * x2, x1 * x3, x2 * x3,
        x1 * a0, x2 * a0, x3 * a0, s_std * a0,
        (x1**2) * a0, (x2**2) * a0,
        x1 * s_std, x2 * s_std, x3 * s_std,
    ]
    M = np.column_stack(raw_cols)
    mu = M.mean(axis=0)
    sd = np.maximum(M.std(axis=0), 1e-6)
    M_std = (M - mu) / sd
    return np.column_stack([np.ones(n), M_std])


# ---------------------------------------------------------------------------
# Exact Ratio-Functional Estimators & Variance Engines (Arms A-E + Oracle)
# ---------------------------------------------------------------------------
def _ratio_gap_and_eif_se(
    y_hat: np.ndarray,
    A: np.ndarray,
    y_pseudo: np.ndarray,
    w: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float, bool]:
    """Compute (delta_TPR, se_TPR, delta_FPR, se_FPR, tpr1, tpr0, ok) via exact ratio EIF."""
    n = len(A)
    if w is None:
        w = np.ones(n, dtype=float)
    g1 = (A == 1.0).astype(float)
    g0 = (A == 0.0).astype(float)

    # TPR (using y_pseudo)
    wy = w * y_pseudo
    nu1 = float(np.mean(g1 * wy))
    nu0 = float(np.mean(g0 * wy))
    # FPR (using 1 - y_pseudo)
    w1my = w * (1.0 - y_pseudo)
    d1 = float(np.mean(g1 * w1my))
    d0 = float(np.mean(g0 * w1my))

    if min(nu1, nu0, d1, d0) <= 1e-6:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False

    tpr1 = float(np.mean(g1 * y_hat * wy) / nu1)
    tpr0 = float(np.mean(g0 * y_hat * wy) / nu0)
    fpr1 = float(np.mean(g1 * y_hat * w1my) / d1)
    fpr0 = float(np.mean(g0 * y_hat * w1my) / d0)

    psi_tpr = (g1 * (y_hat - tpr1) * wy) / nu1 - (g0 * (y_hat - tpr0) * wy) / nu0
    psi_fpr = (g1 * (y_hat - fpr1) * w1my) / d1 - (g0 * (y_hat - fpr0) * w1my) / d0

    se_tpr = float(math.sqrt(max(float(np.mean(psi_tpr**2)) / n, 1e-14)))
    se_fpr = float(math.sqrt(max(float(np.mean(psi_fpr**2)) / n, 1e-14)))
    return tpr1 - tpr0, se_tpr, fpr1 - fpr0, se_fpr, tpr1, tpr0, True


def estimate_arm_cc(
    y_hat: np.ndarray, s_hat: np.ndarray, A: np.ndarray, R: np.ndarray, Y_obs: np.ndarray
) -> dict[str, Any]:
    """Arm A: Complete-Case Audit on R=1 with exact ratio delta-method sandwich SE."""
    idx = R == 1.0
    if int(np.sum(idx)) < 20:
        return {"ok": False}
    dtpr, se_tpr, dfpr, se_fpr, tpr1, _, ok = _ratio_gap_and_eif_se(
        y_hat[idx], A[idx], Y_obs[idx]
    )
    if not ok:
        return {"ok": False}
    t0 = _solve_pp_threshold(s_hat[idx], A[idx], Y_obs[idx], np.ones(int(np.sum(idx))), tpr1)
    return {
        "ok": True,
        "delta_TPR": dtpr,
        "se_TPR": se_tpr,
        "ci_half_TPR": Z_975 * se_tpr,
        "delta_FPR": dfpr,
        "se_FPR": se_fpr,
        "ci_half_FPR": Z_975 * se_fpr,
        "t_hat_0": t0,
        "clip_rate": 0.0,
    }


def estimate_arm_ipcw(
    Z_pi: np.ndarray,
    y_hat: np.ndarray,
    s_hat: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    Y_obs: np.ndarray,
    l2: float = 1e-4,
) -> dict[str, Any]:
    """Arm B: Stabilized Parametric IPCW with exact stacked M-estimation sandwich SE."""
    n = len(A)
    gamma_hat, H_inv, conv = fit_logit_irls(Z_pi, R, l2=l2)
    pi_raw = expit(np.clip(Z_pi @ gamma_hat, -30.0, 30.0))
    unclipped = ((pi_raw > PROP_CLIP_LO) & (pi_raw < PROP_CLIP_HI)).astype(float)
    clip_rate = float(np.mean(pi_raw <= PROP_CLIP_LO))
    pi_hat = np.clip(pi_raw, PROP_CLIP_LO, PROP_CLIP_HI)
    w = R / pi_hat

    g1 = (A == 1.0).astype(float)
    g0 = (A == 0.0).astype(float)
    y_safe = np.where(R == 1.0, Y_obs, 0.0)
    om_y = np.where(R == 1.0, 1.0 - Y_obs, 0.0)

    nu1 = float(np.mean(g1 * w * y_safe))
    nu0 = float(np.mean(g0 * w * y_safe))
    d1 = float(np.mean(g1 * w * om_y))
    d0 = float(np.mean(g0 * w * om_y))
    if min(nu1, nu0, d1, d0) <= 1e-6:
        return {"ok": False}

    tpr1 = float(np.mean(g1 * w * y_hat * y_safe) / nu1)
    tpr0 = float(np.mean(g0 * w * y_hat * y_safe) / nu0)
    fpr1 = float(np.mean(g1 * w * y_hat * om_y) / d1)
    fpr0 = float(np.mean(g0 * w * y_hat * om_y) / d0)

    # Stacked M-estimation score U_i = (R_i - pi_raw_i) * Z_pi_i
    # Note: H_inv is (Z^T W Z + pen)^{-1} = (n * H_bar)^{-1}, so n * H_inv = H_bar^{-1}.
    # Thus G_bar @ H_bar^{-1} @ U_i = (G_sum / n) @ (n * H_inv) @ U_i = G_sum @ H_inv @ U_i.
    # Let's compute directly: coeff = (G_sum @ H_inv), projection_i = (Z_pi @ coeff) * (R - pi_raw).
    def _stacked_se(val1: float, val0: float, denom1: float, denom0: float, target_y: np.ndarray) -> float:
        m1 = g1 * w * (y_hat - val1) * target_y / denom1
        m0 = g0 * w * (y_hat - val0) * target_y / denom0
        # Derivative of R/pi_hat w.r.t. gamma is -(R * (1 - pi_raw) / pi_raw) * unclipped * Z_pi
        d_wt = -(R * (1.0 - pi_raw) / np.maximum(pi_raw, PROP_CLIP_LO)) * unclipped
        dm1_vec = (g1 * d_wt * (y_hat - val1) * target_y / denom1) @ Z_pi  # shape (p,)
        dm0_vec = (g0 * d_wt * (y_hat - val0) * target_y / denom0) @ Z_pi
        G_sum = dm1_vec - dm0_vec  # sum_i d(m1_i - m0_i)/d gamma
        adj_i = (Z_pi @ (H_inv @ G_sum)) * (R - pi_raw)
        psi_i = (m1 - m0) + adj_i
        return float(math.sqrt(max(float(np.mean(psi_i**2)) / n, 1e-14)))

    se_tpr = _stacked_se(tpr1, tpr0, nu1, nu0, y_safe)
    se_fpr = _stacked_se(fpr1, fpr0, d1, d0, om_y)
    t0 = _solve_pp_threshold(s_hat, A, y_safe, w, tpr1)
    return {
        "ok": conv,
        "delta_TPR": tpr1 - tpr0,
        "se_TPR": se_tpr,
        "ci_half_TPR": Z_975 * se_tpr,
        "delta_FPR": fpr1 - fpr0,
        "se_FPR": se_fpr,
        "ci_half_FPR": Z_975 * se_fpr,
        "t_hat_0": t0,
        "clip_rate": clip_rate,
    }


def estimate_arm_mi(
    Z_m: np.ndarray,
    y_hat: np.ndarray,
    s_hat: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    Y_obs: np.ndarray,
    rng: np.random.Generator,
    M: int = 10,
    l2: float = 1e-4,
) -> dict[str, Any]:
    """Arm C: Parametric Multiple Imputation (M=10 posterior draws, Rubin's rules + Barnard-Rubin df)."""
    n = len(A)
    obs = R == 1.0
    miss = ~obs
    n_miss = int(np.sum(miss))
    if int(np.sum(obs)) < 20:
        return {"ok": False}

    beta_hat, H_inv, conv = fit_logit_irls(Z_m[obs], Y_obs[obs], l2=l2)
    # Posterior parameter draws beta^(m) ~ N(beta_hat, H_inv)
    H_sym = 0.5 * (H_inv + H_inv.T)
    try:
        L = np.linalg.cholesky(H_sym + 1e-10 * np.eye(H_sym.shape[0]))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(H_sym)
        L = eigvecs * np.sqrt(np.maximum(eigvals, 1e-10))

    Z_miss = Z_m[miss]
    dtpr_m = np.empty(M, dtype=float)
    utpr_m = np.empty(M, dtype=float)
    dfpr_m = np.empty(M, dtype=float)
    ufpr_m = np.empty(M, dtype=float)
    y_imp_avg = np.where(obs, Y_obs, 0.0)
    tpr1_sum = 0.0

    for m in range(M):
        b_draw = beta_hat + L @ rng.standard_normal(len(beta_hat))
        y_comp = Y_obs.copy()
        if n_miss > 0:
            p_miss = expit(np.clip(Z_miss @ b_draw, -30.0, 30.0))
            y_draw = rng.binomial(1, p_miss).astype(float)
            y_comp[miss] = y_draw
            y_imp_avg[miss] += y_draw / M
        dtpr, se_t, dfpr, se_f, tpr1, _, ok = _ratio_gap_and_eif_se(y_hat, A, y_comp)
        if not ok:
            return {"ok": False}
        dtpr_m[m] = dtpr
        utpr_m[m] = se_t**2
        dfpr_m[m] = dfpr
        ufpr_m[m] = se_f**2
        tpr1_sum += tpr1 / M

    def _rubin_pool(q_arr: np.ndarray, u_arr: np.ndarray) -> tuple[float, float, float]:
        q_bar = float(np.mean(q_arr))
        u_bar = float(np.mean(u_arr))
        B = float(np.var(q_arr, ddof=1)) if M > 1 else 0.0
        T = u_bar + (1.0 + 1.0 / M) * B
        se = math.sqrt(max(T, 1e-14))
        # Barnard & Rubin (1999) finite-sample degrees of freedom
        if B <= 1e-14:
            df = float(n - 2)
        else:
            r_m = (1.0 + 1.0 / M) * B / max(u_bar, 1e-14)
            df_old = (M - 1.0) * (1.0 + 1.0 / max(r_m, 1e-12)) ** 2
            lam = (1.0 + 1.0 / M) * B / max(T, 1e-14)
            df_com = max(float(n - 4), 10.0)
            df_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com * (1.0 - lam)
            df = (df_old * df_obs) / max(df_old + df_obs, 1e-9)
        t_crit = float(student_t.ppf(0.975, df=max(df, 3.0)))
        return q_bar, se, t_crit * se

    q_tpr, se_tpr, half_tpr = _rubin_pool(dtpr_m, utpr_m)
    q_fpr, se_fpr, half_fpr = _rubin_pool(dfpr_m, ufpr_m)
    t0 = _solve_pp_threshold(s_hat, A, y_imp_avg, np.ones(n), tpr1_sum)
    return {
        "ok": conv,
        "delta_TPR": q_tpr,
        "se_TPR": se_tpr,
        "ci_half_TPR": half_tpr,
        "delta_FPR": q_fpr,
        "se_FPR": se_fpr,
        "ci_half_FPR": half_fpr,
        "t_hat_0": t0,
        "clip_rate": 0.0,
    }


def estimate_arm_dr_crossfit(
    Z_pi: np.ndarray,
    Z_m: np.ndarray,
    y_hat: np.ndarray,
    s_hat: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    Y_obs: np.ndarray,
    fold_ids: np.ndarray,
    l2_pi: float = 1e-4,
    l2_m: float = 1e-4,
) -> dict[str, Any]:
    """Arms D & E: 5-Fold Cross-Fitted Doubly Robust AIPW with exact ratio-functional EIF SE."""
    n = len(A)
    pi_oof = np.empty(n, dtype=float)
    m_oof = np.empty(n, dtype=float)
    conv_all = True

    n_folds = int(np.max(fold_ids)) + 1
    for k in range(n_folds):
        val = fold_ids == k
        trn = ~val
        b_pi, _, c1 = fit_logit_irls(Z_pi[trn], R[trn], l2=l2_pi)
        trn_obs = trn & (R == 1.0)
        if int(np.sum(trn_obs)) < 15:
            return {"ok": False}
        b_m, _, c2 = fit_logit_irls(Z_m[trn_obs], Y_obs[trn_obs], l2=l2_m)
        conv_all = conv_all and c1 and c2
        pi_oof[val] = expit(np.clip(Z_pi[val] @ b_pi, -30.0, 30.0))
        m_oof[val] = expit(np.clip(Z_m[val] @ b_m, -30.0, 30.0))

    clip_rate = float(np.mean(pi_oof <= PROP_CLIP_LO))
    pi_clip = np.clip(pi_oof, PROP_CLIP_LO, PROP_CLIP_HI)
    y_safe = np.where(R == 1.0, Y_obs, 0.0)
    y_dr = m_oof + (R / pi_clip) * (y_safe - m_oof)

    dtpr, se_tpr, dfpr, se_fpr, tpr1, _, ok = _ratio_gap_and_eif_se(y_hat, A, y_dr)
    if not ok:
        return {"ok": False}
    t0 = _solve_pp_threshold(s_hat, A, y_dr, np.ones(n), tpr1)
    return {
        "ok": conv_all,
        "delta_TPR": dtpr,
        "se_TPR": se_tpr,
        "ci_half_TPR": Z_975 * se_tpr,
        "delta_FPR": dfpr,
        "se_FPR": se_fpr,
        "ci_half_FPR": Z_975 * se_fpr,
        "t_hat_0": t0,
        "clip_rate": clip_rate,
    }


def estimate_arm_oracle(
    y_hat: np.ndarray, s_hat: np.ndarray, A: np.ndarray, Y_true: np.ndarray
) -> dict[str, Any]:
    """Arm O: Full-Cohort Oracle Audit observing Y_true for all n students."""
    dtpr, se_tpr, dfpr, se_fpr, tpr1, _, ok = _ratio_gap_and_eif_se(y_hat, A, Y_true)
    if not ok:
        return {"ok": False}
    t0 = _solve_pp_threshold(s_hat, A, Y_true, np.ones(len(A)), tpr1)
    return {
        "ok": True,
        "delta_TPR": dtpr,
        "se_TPR": se_tpr,
        "ci_half_TPR": Z_975 * se_tpr,
        "delta_FPR": dfpr,
        "se_FPR": se_fpr,
        "ci_half_FPR": Z_975 * se_fpr,
        "t_hat_0": t0,
        "clip_rate": 0.0,
    }


def _make_stratified_folds(A: np.ndarray, R: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic K-fold split stratified by (A, R) so every fold has balanced retained strata."""
    n = len(A)
    folds = np.zeros(n, dtype=int)
    strata = (A.astype(int) * 2 + R.astype(int))
    for s in range(4):
        idx = np.flatnonzero(strata == s)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % K
    return folds


# ---------------------------------------------------------------------------
# Single-Scenario Monte Carlo Runner (Parallelized Across Scenarios)
# ---------------------------------------------------------------------------
def _run_one_scenario(
    spec: ScenarioSpec,
    replications: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    ctx = get_frozen_ews_context()
    mspec = MECHANISM_SPECS[spec.mechanism]
    alpha_R = ctx.alpha_R_by_mech[spec.mechanism]
    g1, g2, g3, gA, g11, g12, gA1, gA2 = mspec["gamma"]
    d_y, d_ay, d_x1y = mspec["delta_mnar"]
    p_lo, p_hi = mspec["pi_min"], mspec["pi_max"]

    rng = np.random.default_rng(base_seed)
    n = spec.n
    # Flexible L2 ridge scales cleanly with dimension: gentle enough for zero bias at n=5000, stable at n=1000
    l2_flex = 0.50 if n <= 1500 else 0.15

    # Pre-allocate per-arm metric arrays
    store: dict[str, dict[str, dict[str, list[float]]]] = {
        est: {
            arm: {"est": [], "se": [], "cov": [], "width": [], "pp_err": [], "clip": [], "conv": []}
            for arm in ARMS
        }
        for est in ESTIMANDS
    }
    true_vals = {"delta_TPR": ctx.true_delta_tpr, "delta_FPR": ctx.true_delta_fpr}

    for _ in range(replications):
        X, A, _, Y_true = _draw_covariates_and_outcome(rng, n)
        Z_ews = np.column_stack([np.ones(n), X])
        s_hat = expit(Z_ews @ ctx.beta_ews)
        y_hat = (s_hat >= ctx.tau_0).astype(float)

        x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
        a0 = 1.0 - A
        eta_R = (
            alpha_R
            + g1 * x1
            + g2 * x2
            + g3 * x3
            + gA * a0
            + g11 * (x1**2 - 1.0)
            + g12 * x1 * x2
            + gA1 * a0 * x1
            + gA2 * a0 * x2
            + d_y * Y_true
            + d_ay * a0 * Y_true
            + d_x1y * x1 * Y_true
        )
        pi_true = np.clip(expit(eta_R), p_lo, p_hi)
        R = rng.binomial(1, pi_true).astype(float)
        Y_obs = np.where(R == 1.0, Y_true, np.nan)

        phi_full = build_phi_full(X, A, s_hat)
        phi_miss = build_phi_miss(X, A)
        phi_flex = build_phi_flex(X, A, s_hat)

        Z_pi = phi_miss if spec.nuis_spec in ("pi_misspec", "both_misspec") else phi_full
        Z_m = phi_miss if spec.nuis_spec in ("m_misspec", "both_misspec") else phi_full
        folds = _make_stratified_folds(A, R, K=5, rng=rng)

        arm_out = {
            "Arm_A_CC": estimate_arm_cc(y_hat, s_hat, A, R, Y_obs),
            "Arm_B_IPCW": estimate_arm_ipcw(Z_pi, y_hat, s_hat, A, R, Y_obs),
            "Arm_C_MI": estimate_arm_mi(Z_m, y_hat, s_hat, A, R, Y_obs, rng=rng, M=10),
            "Arm_D_DR_Param": estimate_arm_dr_crossfit(Z_pi, Z_m, y_hat, s_hat, A, R, Y_obs, folds, l2_pi=1e-4, l2_m=1e-4),
            "Arm_E_DR_Flex": estimate_arm_dr_crossfit(phi_flex, phi_flex, y_hat, s_hat, A, R, Y_obs, folds, l2_pi=l2_flex, l2_m=l2_flex),
            "Arm_O_Oracle": estimate_arm_oracle(y_hat, s_hat, A, Y_true),
        }

        for arm, res in arm_out.items():
            ok = bool(res.get("ok", False))
            if not ok or not np.isfinite(res.get("delta_TPR", np.nan)):
                for est in ESTIMANDS:
                    store[est][arm]["conv"].append(0.0)
                continue
            pp_err = abs(ctx.true_tpr_1 - _eval_true_tpr0(res["t_hat_0"], ctx))
            for est in ESTIMANDS:
                suf = "TPR" if est == "delta_TPR" else "FPR"
                val = float(res[f"delta_{suf}"])
                se = float(res[f"se_{suf}"])
                half = float(res[f"ci_half_{suf}"])
                truth = true_vals[est]
                cov = 1.0 if abs(val - truth) <= half else 0.0
                store[est][arm]["est"].append(val)
                store[est][arm]["se"].append(se)
                store[est][arm]["cov"].append(cov)
                store[est][arm]["width"].append(2.0 * half)
                store[est][arm]["pp_err"].append(pp_err)
                store[est][arm]["clip"].append(float(res.get("clip_rate", 0.0)))
                store[est][arm]["conv"].append(1.0)

    # Summarize Morris et al. (2019) performance metrics & exact MCSEs
    rows: list[dict[str, Any]] = []
    for est in ESTIMANDS:
        truth = true_vals[est]
        dgp_id = f"{spec.scenario_id}_{est}"
        dgp_label = f"{spec.label} ({est.replace('delta_', 'Delta ')})"
        for arm in ARMS:
            st = store[est][arm]
            conv_arr = np.asarray(st["conv"], dtype=float)
            R_ok = len(st["est"])
            non_conv = replications - R_ok
            conv_rate = float(R_ok / replications)

            est_arr = np.asarray(st["est"], dtype=float)
            se_arr = np.asarray(st["se"], dtype=float)
            cov_arr = np.asarray(st["cov"], dtype=float)
            wid_arr = np.asarray(st["width"], dtype=float)
            pp_arr = np.asarray(st["pp_err"], dtype=float)
            clip_arr = np.asarray(st["clip"], dtype=float)

            diffs = est_arr - truth
            bias = float(np.mean(diffs))
            emp_se = float(np.std(est_arr, ddof=1)) if R_ok > 1 else 0.0
            bias_mcse = emp_se / math.sqrt(max(R_ok, 1))
            emp_se_mcse = emp_se / math.sqrt(max(2 * (R_ok - 1), 1))

            sq = diffs**2
            mse = float(np.mean(sq))
            rmse = math.sqrt(max(mse, 0.0))
            mse_var = float(np.var(sq, ddof=1)) if R_ok > 1 else 0.0
            rmse_mcse = math.sqrt(mse_var / max(R_ok, 1)) / max(2.0 * rmse, 1e-12)

            mod_se = float(np.mean(se_arr))
            mod_se_mcse = float(np.std(se_arr, ddof=1) / math.sqrt(max(R_ok, 1))) if R_ok > 1 else 0.0
            se_ratio = mod_se / max(emp_se, 1e-12)

            cov = float(np.mean(cov_arr))
            cov_mcse = math.sqrt(max(cov * (1.0 - cov) / max(R_ok, 1), 0.0))

            mean_width = float(np.mean(wid_arr))
            width_mcse = float(np.std(wid_arr, ddof=1) / math.sqrt(max(R_ok, 1))) if R_ok > 1 else 0.0
            pp_mean = float(np.mean(pp_arr))
            pp_mcse = float(np.std(pp_arr, ddof=1) / math.sqrt(max(R_ok, 1))) if R_ok > 1 else 0.0
            clip_mean = float(np.mean(clip_arr))

            rows.append(
                {
                    "scenario_id": spec.scenario_id,
                    "dgp_id": dgp_id,
                    "dgp_label": dgp_label,
                    "estimand": est,
                    "n": spec.n,
                    "mechanism": spec.mechanism,
                    "nuis_spec": spec.nuis_spec,
                    "is_null": spec.is_null,
                    "method": arm,
                    "replications": replications,
                    "true_estimand": round(truth, 6),
                    "bias": round(bias, 6),
                    "bias_mcse": round(bias_mcse, 6),
                    "abs_bias": round(abs(bias), 6),
                    "rmse": round(rmse, 6),
                    "rmse_mcse": round(rmse_mcse, 6),
                    "empirical_se": round(emp_se, 6),
                    "empirical_se_mcse": round(emp_se_mcse, 6),
                    "model_se_mean": round(mod_se, 6),
                    "model_se_mcse": round(mod_se_mcse, 6),
                    "se_ratio_mod_emp": round(se_ratio, 6),
                    "coverage": round(cov, 6),
                    "coverage_mcse": round(cov_mcse, 6),
                    "mean_ci_width": round(mean_width, 6),
                    "ci_width_mcse": round(width_mcse, 6),
                    "pp_unfairness_mean": round(pp_mean, 6),
                    "pp_unfairness_mcse": round(pp_mcse, 6),
                    "clip_rate": round(clip_mean, 6),
                    "convergence_rate": round(conv_rate, 6),
                    "non_converged_count": int(non_conv),
                }
            )
    return rows


def _aggregate_stratum(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_cells": len({r["dgp_id"] for r in rows})}
    for arm in ARMS:
        ar = [r for r in rows if r["method"] == arm]
        if not ar:
            continue
        out[arm] = {
            "mean_bias": round(float(np.mean([r["bias"] for r in ar])), 6),
            "mean_abs_bias": round(float(np.mean([r["abs_bias"] for r in ar])), 6),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in ar])), 6),
            "mean_emp_se": round(float(np.mean([r["empirical_se"] for r in ar])), 6),
            "mean_mod_se": round(float(np.mean([r["model_se_mean"] for r in ar])), 6),
            "mean_se_ratio": round(float(np.mean([r["se_ratio_mod_emp"] for r in ar])), 6),
            "mean_coverage": round(float(np.mean([r["coverage"] for r in ar])), 6),
            "mean_ci_width": round(float(np.mean([r["mean_ci_width"] for r in ar])), 6),
            "mean_pp_unfairness": round(float(np.mean([r["pp_unfairness_mean"] for r in ar])), 6),
            "mean_clip_rate": round(float(np.mean([r["clip_rate"] for r in ar])), 6),
        }
    return out


def run_full_factorial_simulation(
    *,
    protocol: SimulationProtocol,
    protocol_sha256: str,
    replications: int | None = None,
    max_workers: int = 8,
) -> tuple[SimulationResultsContract, dict[str, Any]]:
    """Execute all 25 scenarios (300 cell-arm rows) deterministically across local CPU workers."""
    R = int(replications or protocol.replications)
    scenarios = build_all_scenarios()
    ctx = get_frozen_ews_context()
    seed_root = int(protocol.seeds[0])

    all_rows: list[dict[str, Any]] = []
    tasks = [(sc, R, seed_root + 1009 * (idx + 1)) for idx, sc in enumerate(scenarios)]

    if max_workers <= 1:
        for sc, r_n, sd in tasks:
            all_rows.extend(_run_one_scenario(sc, r_n, sd))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_one_scenario, sc, r_n, sd): sc.scenario_id for sc, r_n, sd in tasks}
            for fut in as_completed(futs):
                all_rows.extend(fut.result())

    # Deterministic sort order
    sc_order = {sc.scenario_id: i for i, sc in enumerate(scenarios)}
    est_order = {e: i for i, e in enumerate(ESTIMANDS)}
    arm_order = {a: i for i, a in enumerate(ARMS)}
    all_rows.sort(key=lambda r: (sc_order[r["scenario_id"]], est_order[r["estimand"]], arm_order[r["method"]]))

    # Factorial marginal summaries for Table 2
    fac: dict[str, Any] = {
        "null_mcar": _aggregate_stratum([r for r in all_rows if r["is_null"]]),
        "mar15_both_ok": _aggregate_stratum([r for r in all_rows if r["mechanism"] == "mar15" and r["nuis_spec"] == "both_correct"]),
        "mar35_np_both_ok": _aggregate_stratum([r for r in all_rows if r["mechanism"] == "mar35_np" and r["nuis_spec"] == "both_correct"]),
        "mar_pi_misspec": _aggregate_stratum([r for r in all_rows if r["mechanism"] in ("mar15", "mar35_np") and r["nuis_spec"] == "pi_misspec"]),
        "mar_m_misspec": _aggregate_stratum([r for r in all_rows if r["mechanism"] in ("mar15", "mar35_np") and r["nuis_spec"] == "m_misspec"]),
        "mar_both_misspec": _aggregate_stratum([r for r in all_rows if r["mechanism"] in ("mar15", "mar35_np") and r["nuis_spec"] == "both_misspec"]),
        "mnar35_all": _aggregate_stratum([r for r in all_rows if r["mechanism"] == "mnar35"]),
        "by_n_mar35_both_misspec": {
            "n_1000": _aggregate_stratum([r for r in all_rows if r["mechanism"] == "mar35_np" and r["nuis_spec"] == "both_misspec" and r["n"] == 1000]),
            "n_5000": _aggregate_stratum([r for r in all_rows if r["mechanism"] == "mar35_np" and r["nuis_spec"] == "both_misspec" and r["n"] == 5000]),
        },
    }

    # Check preregistered kill criteria K1, K2, K3
    idx_map = {(r["dgp_id"], r["method"]): r for r in all_rows}
    cc_tpr = idx_map[("mar35_np_n5000_both_correct_delta_TPR", "Arm_A_CC")]
    cc_fpr = idx_map[("mar35_np_n5000_both_correct_delta_FPR", "Arm_A_CC")]
    k1_no_mar_distort = (
        cc_tpr["abs_bias"] < 0.015 and cc_tpr["coverage"] >= 0.92
        and cc_fpr["abs_bias"] < 0.015 and cc_fpr["coverage"] >= 0.92
    )
    mnar_d_t = idx_map[("mnar35_n5000_both_correct_delta_TPR", "Arm_D_DR_Param")]
    mnar_e_t = idx_map[("mnar35_n5000_both_correct_delta_TPR", "Arm_E_DR_Flex")]
    mnar_d_f = idx_map[("mnar35_n5000_both_correct_delta_FPR", "Arm_D_DR_Param")]
    mnar_e_f = idx_map[("mnar35_n5000_both_correct_delta_FPR", "Arm_E_DR_Flex")]
    k2_no_mnar_break = (
        mnar_d_t["coverage"] >= 0.92 and mnar_e_t["coverage"] >= 0.92
        and mnar_d_f["coverage"] >= 0.92 and mnar_e_f["coverage"] >= 0.92
    )
    ipcw_pm_t = idx_map[("mar35_np_n5000_pi_misspec_delta_TPR", "Arm_B_IPCW")]
    ipcw_pm_f = idx_map[("mar35_np_n5000_pi_misspec_delta_FPR", "Arm_B_IPCW")]
    mi_mm_t = idx_map[("mar35_np_n5000_m_misspec_delta_TPR", "Arm_C_MI")]
    mi_mm_f = idx_map[("mar35_np_n5000_m_misspec_delta_FPR", "Arm_C_MI")]
    k3_no_dr_sep = (
        (ipcw_pm_t["coverage"] >= 0.92 and ipcw_pm_f["coverage"] >= 0.92)
        or (mi_mm_t["coverage"] >= 0.92 and mi_mm_f["coverage"] >= 0.92)
    )

    kill_check = {
        "k1_cc_unbiased_under_mar35_nearpos": bool(k1_no_mar_distort),
        "k2_dr_maintains_nominal_under_mnar35": bool(k2_no_mnar_break),
        "k3_single_nuisance_misspec_vacuous": bool(k3_no_dr_sep),
        "any_kill_criterion_fired": bool(k1_no_mar_distort or k2_no_mnar_break or k3_no_dr_sep),
    }

    # Build V7 SimulationResultsContract over the 10 preregistered focal headline cells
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
            model_se_mean=float(r["model_se_mean"]),
            coverage=float(r["coverage"]),
            coverage_mcse=float(r["coverage_mcse"]),
            nominal_coverage=NOMINAL_COV,
            convergence_rate=float(r["convergence_rate"]),
            non_converged_count=int(r["non_converged_count"]),
        )
        for r in all_rows
        if r["dgp_id"] in focal_set
    )

    contract = SimulationResultsContract(
        protocol_sha256=protocol_sha256,
        gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title,
        gap_type=protocol.gap_type,
        estimand=protocol.estimands,
        replications_executed=R,
        cells=focal_cells,
        nominal_coverage=NOMINAL_COV,
        exploratory_deviation=False,
    )
    contract.validate_against_protocol(protocol)

    full_archive = {
        "protocol_sha256": protocol_sha256,
        "replications_executed": R,
        "n_scenarios": len(scenarios),
        "n_estimand_cells": len(scenarios) * len(ESTIMANDS),
        "n_cell_arm_rows": len(all_rows),
        "population_truth": {
            "tau_0": round(ctx.tau_0, 6),
            "true_tpr_1": round(ctx.true_tpr_1, 6),
            "true_tpr_0": round(ctx.true_tpr_0, 6),
            "true_delta_tpr": round(ctx.true_delta_tpr, 6),
            "true_fpr_1": round(ctx.true_fpr_1, 6),
            "true_fpr_0": round(ctx.true_fpr_0, 6),
            "true_delta_fpr": round(ctx.true_delta_fpr, 6),
        },
        "all_cells": all_rows,
        "factorial_aggregates": fac,
        "kill_criteria_check": kill_check,
    }
    return contract, full_archive


def write_simulation_csv(rows: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------------
# Public-Use NCES HSLS:09 Empirical Application + Official 200-BRR Benchmark + MNAR Gamma
# ---------------------------------------------------------------------------
def _weighted_fairness_metrics(
    y_hat: np.ndarray, A: np.ndarray, Y: np.ndarray, w: np.ndarray
) -> tuple[float, float, float, float]:
    g1 = (A == 1.0).astype(float)
    g0 = (A == 0.0).astype(float)
    w1 = g1 * w
    w0 = g0 * w
    tpr1 = float(np.sum(w1 * y_hat * Y) / max(np.sum(w1 * Y), 1e-12))
    tpr0 = float(np.sum(w0 * y_hat * Y) / max(np.sum(w0 * Y), 1e-12))
    fpr1 = float(np.sum(w1 * y_hat * (1.0 - Y)) / max(np.sum(w1 * (1.0 - Y)), 1e-12))
    fpr0 = float(np.sum(w0 * y_hat * (1.0 - Y)) / max(np.sum(w0 * (1.0 - Y)), 1e-12))
    return tpr1 - tpr0, fpr1 - fpr0, tpr1, tpr0


def run_hsls09_fairness_application(csv_path: str | Path) -> dict[str, Any]:
    """Run real-data fairness auditing benchmark on public-use NCES HSLS:09.

    Compares five unweighted missing-outcome fairness auditors (Arms A-E) alongside
    NCES's official nonresponse-adjusted longitudinal weight (W4W1STU) with exact 200-BRR
    replicate standard errors (NCES 2020-004 p. 79), Hardt-Price-Srebro post-processing
    thresholds, and closed-form odds-ratio MNAR tipping-point sensitivity curves (Gamma).
    """
    csv_path = Path(csv_path)
    brr_cols = [f"W4W1STU{i:03d}" for i in range(1, 201)]
    core_cols = [
        "X1SEX", "X1RACE", "X1SES", "X1TXMTSCOR",
        "X1MTHEFF", "X1MTHID", "X1MTHUTI", "X1SCHOOLBEL", "X1SCHOOLENG",
        "X1STUEDEXPCT", "X1PAREDU", "X1CONTROL", "X1LOCALE", "X1REGION",
        "X4EVRATNDCLG", "W1STUDENT", "W4W1STU",
    ]
    df = pd.read_csv(csv_path, usecols=core_cols + brr_cols, low_memory=False)
    raw_n = int(len(df))

    cont_cols = ["X1SES", "X1TXMTSCOR", "X1MTHEFF", "X1MTHID", "X1MTHUTI", "X1SCHOOLBEL", "X1SCHOOLENG"]
    for c in cont_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] <= -7, c] = np.nan

    base = df[df["X1SES"].notna() & df["X1TXMTSCOR"].notna() & df["X1SEX"].isin(["Male", "Female"])].copy()
    base = base.reset_index(drop=True)
    n_base = int(len(base))

    # Outcome: Y=1 indicates postsecondary NON-enrollment risk (early-warning target!)
    R_all = base["X4EVRATNDCLG"].isin(["Yes", "No"]).astype(float).to_numpy()
    Y_all = np.where(
        base["X4EVRATNDCLG"] == "No", 1.0, np.where(base["X4EVRATNDCLG"] == "Yes", 0.0, np.nan)
    )
    n_retained = int(np.sum(R_all == 1.0))
    n_attrited = n_base - n_retained

    # Protected attributes (A=0 priority group, A=1 reference group)
    ses_med = float(base["X1SES"].median())
    A_ses = (base["X1SES"].to_numpy() >= ses_med).astype(float)  # 0=Low-SES, 1=High-SES
    urm_set = {
        "Black/African-American, non-Hispanic",
        "Hispanic, race specified",
        "Hispanic, no race specified",
        "Amer. Indian/Alaska Native, non-Hispanic",
        "Native Hawaiian/Pacific Islander, non-Hispanic",
    }
    A_urm = (~base["X1RACE"].isin(urm_set)).astype(float).to_numpy()  # 0=URM, 1=Non-URM

    # Descriptives (verified real differential attrition)
    q_math = pd.qcut(base["X1TXMTSCOR"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    descriptives = {
        "attrition_overall_pct": round(100.0 * (1.0 - float(np.mean(R_all))), 2),
        "attrition_low_ses_pct": round(100.0 * (1.0 - float(np.mean(R_all[A_ses == 0]))), 2),
        "attrition_high_ses_pct": round(100.0 * (1.0 - float(np.mean(R_all[A_ses == 1]))), 2),
        "attrition_urm_pct": round(100.0 * (1.0 - float(np.mean(R_all[A_urm == 0]))), 2),
        "attrition_non_urm_pct": round(100.0 * (1.0 - float(np.mean(R_all[A_urm == 1]))), 2),
        "attrition_math_q1_pct": round(100.0 * (1.0 - float(np.mean(R_all[q_math == "Q1"]))), 2),
        "attrition_math_q4_pct": round(100.0 * (1.0 - float(np.mean(R_all[q_math == "Q4"]))), 2),
        "non_enroll_rate_low_ses_cc_pct": round(100.0 * float(np.nanmean(Y_all[(A_ses == 0) & (R_all == 1)])), 2),
        "non_enroll_rate_high_ses_cc_pct": round(100.0 * float(np.nanmean(Y_all[(A_ses == 1) & (R_all == 1)])), 2),
        "non_enroll_rate_urm_cc_pct": round(100.0 * float(np.nanmean(Y_all[(A_urm == 0) & (R_all == 1)])), 2),
        "non_enroll_rate_non_urm_cc_pct": round(100.0 * float(np.nanmean(Y_all[(A_urm == 1) & (R_all == 1)])), 2),
        "low_ses_share_pct": round(100.0 * float(np.mean(A_ses == 0)), 2),
        "urm_share_pct": round(100.0 * float(np.mean(A_urm == 0)), 2),
    }

    # Build Wave 1 baseline predictors (strictly 9th-grade, zero future-wave leakage)
    # Missing-indicator augmented continuous scales
    feat_cols: list[np.ndarray] = []
    for c in ["X1TXMTSCOR", "X1MTHEFF", "X1MTHID", "X1MTHUTI", "X1SCHOOLBEL", "X1SCHOOLENG"]:
        arr = base[c].to_numpy(dtype=float)
        miss_ind = np.isnan(arr).astype(float)
        med = float(np.nanmedian(arr))
        filled = np.where(np.isnan(arr), med, arr)
        std = (filled - np.mean(filled)) / max(float(np.std(filled)), 1e-6)
        feat_cols.append(std)
        if c != "X1TXMTSCOR":
            feat_cols.append(miss_ind)
    # Categorical Wave 1 indicators (fairness-unaware for EWS: omit SES and Race!)
    exp_ba_plus = base["X1STUEDEXPCT"].isin(
        ["Complete a Bachelor's degree", "Complete a Master's degree", "Complete Ph.D/M.D/Law/other prof degree"]
    ).astype(float).to_numpy()
    exp_dk = (base["X1STUEDEXPCT"] == "Don't know").astype(float).to_numpy()
    par_ba_plus = base["X1PAREDU"].isin(
        ["Bachelor's degree", "Master's degree", "Ph.D/M.D/Law/other high lvl prof degree"]
    ).astype(float).to_numpy()
    par_nonresp = (base["X1PAREDU"] == "Unit non-response").astype(float).to_numpy()
    is_public = (base["X1CONTROL"] == "Public").astype(float).to_numpy()
    is_female = (base["X1SEX"] == "Female").astype(float).to_numpy()
    is_city = (base["X1LOCALE"] == "City").astype(float).to_numpy()
    is_rural = (base["X1LOCALE"] == "Rural").astype(float).to_numpy()
    is_south = (base["X1REGION"] == "South").astype(float).to_numpy()
    ses_std = (base["X1SES"].to_numpy() - float(base["X1SES"].mean())) / float(base["X1SES"].std())

    # EWS matrix (fairness-unaware: excludes SES and Race, uses academic + attitude + school context)
    X_ews_all = np.column_stack(
        [np.ones(n_base)] + feat_cols + [exp_ba_plus, exp_dk, is_public, is_female, is_city, is_rural, is_south]
    )

    # Fixed 50/50 stratified split (by A_ses, A_urm, R) into historical train & held-out audit cohort
    rng = np.random.default_rng(20261215)
    strata_split = A_ses.astype(int) * 4 + A_urm.astype(int) * 2 + R_all.astype(int)
    is_audit = np.zeros(n_base, dtype=bool)
    for st in range(8):
        idx = np.flatnonzero(strata_split == st)
        rng.shuffle(idx)
        is_audit[idx[: len(idx) // 2]] = True
    is_train = ~is_audit

    # Train frozen baseline EWS classifier on retained training cohort
    trn_obs = is_train & (R_all == 1.0)
    b_ews, _, _ = fit_logit_irls(X_ews_all[trn_obs], Y_all[trn_obs], l2=1.0)
    s_all = expit(np.clip(X_ews_all @ b_ews, -30.0, 30.0))
    tau_0 = float(np.quantile(s_all[is_train], 0.70))  # flags top 30% non-enrollment risk
    y_hat_all = (s_all >= tau_0).astype(float)

    # Held-out audit cohort arrays
    s_aud = s_all[is_audit]
    yh_aud = y_hat_all[is_audit]
    R_aud = R_all[is_audit]
    Y_aud = Y_all[is_audit]
    n_aud = int(np.sum(is_audit))
    n_aud_ret = int(np.sum(R_aud == 1.0))

    # Rich Wave 1 audit nuisance feature matrix (includes SES, Race, parental edu, nonresponse, math, attitudes, risk score)
    math_z = feat_cols[0]
    s_z = (s_all - np.mean(s_all)) / max(float(np.std(s_all)), 1e-6)
    Z_lin_all = np.column_stack(
        [np.ones(n_base), ses_std, A_urm, math_z, par_ba_plus, par_nonresp,
         exp_ba_plus, exp_dk, is_public, is_female, is_city, is_rural, is_south, s_z]
        + feat_cols[1:]
    )
    # Flexible spline + interaction basis for Arm E
    Z_flex_extra = np.column_stack([
        ses_std**2, math_z**2, s_z**2,
        np.maximum(math_z, 0.0) ** 2, np.maximum(ses_std, 0.0) ** 2,
        ses_std * math_z, ses_std * s_z, math_z * s_z,
        (1.0 - A_ses) * math_z, (1.0 - A_urm) * math_z,
        (1.0 - A_ses) * par_nonresp, (1.0 - A_urm) * par_nonresp,
        par_nonresp * math_z,
    ])
    Z_flex_extra = (Z_flex_extra - Z_flex_extra.mean(axis=0)) / np.maximum(Z_flex_extra.std(axis=0), 1e-6)
    Z_flex_all = np.column_stack([Z_lin_all, Z_flex_extra])

    Z_lin_aud = Z_lin_all[is_audit]
    Z_flex_aud = Z_flex_all[is_audit]
    w4_aud = base["W4W1STU"].to_numpy(dtype=float)[is_audit]
    brr_aud = base[brr_cols].to_numpy(dtype=float)[is_audit]

    by_attr: dict[str, Any] = {}
    for attr_key, A_full in (("ses_low_priority", A_ses), ("urm_priority", A_urm)):
        A_aud = A_full[is_audit]
        folds = _make_stratified_folds(A_aud, R_aud, K=5, rng=np.random.default_rng(20261216))

        arm_results = {
            "Arm_A_CC": estimate_arm_cc(yh_aud, s_aud, A_aud, R_aud, Y_aud),
            "Arm_B_IPCW": estimate_arm_ipcw(Z_lin_aud, yh_aud, s_aud, A_aud, R_aud, Y_aud, l2=0.5),
            "Arm_C_MI": estimate_arm_mi(Z_lin_aud, yh_aud, s_aud, A_aud, R_aud, Y_aud, rng=np.random.default_rng(20261217), M=20, l2=0.5),
            "Arm_D_DR_Param": estimate_arm_dr_crossfit(Z_lin_aud, Z_lin_aud, yh_aud, s_aud, A_aud, R_aud, Y_aud, folds, l2_pi=0.5, l2_m=0.5),
            "Arm_E_DR_Flex": estimate_arm_dr_crossfit(Z_flex_aud, Z_flex_aud, yh_aud, s_aud, A_aud, R_aud, Y_aud, folds, l2_pi=1.0, l2_m=1.0),
        }

        # Official NCES Longitudinal Panel-Weighted Benchmark (W4W1STU + 200 BRR replicates; NCES 2020-004 p. 79)
        ret_m = R_aud == 1.0
        dtpr_w, dfpr_w, tpr1_w, _ = _weighted_fairness_metrics(
            yh_aud[ret_m], A_aud[ret_m], Y_aud[ret_m], w4_aud[ret_m]
        )
        rep_tpr = np.empty(200, dtype=float)
        rep_fpr = np.empty(200, dtype=float)
        for b in range(200):
            rt, rf, _, _ = _weighted_fairness_metrics(
                yh_aud[ret_m], A_aud[ret_m], Y_aud[ret_m], brr_aud[ret_m, b]
            )
            rep_tpr[b] = rt
            rep_fpr[b] = rf
        se_tpr_brr = float(math.sqrt(np.mean((rep_tpr - dtpr_w) ** 2)))
        se_fpr_brr = float(math.sqrt(np.mean((rep_fpr - dfpr_w) ** 2)))
        t0_w = _solve_pp_threshold(s_aud[ret_m], A_aud[ret_m], Y_aud[ret_m], w4_aud[ret_m], tpr1_w)

        arm_results["NCES_W4W1STU_BRR"] = {
            "ok": True,
            "delta_TPR": dtpr_w,
            "se_TPR": se_tpr_brr,
            "ci_half_TPR": Z_975 * se_tpr_brr,
            "delta_FPR": dfpr_w,
            "se_FPR": se_fpr_brr,
            "ci_half_FPR": Z_975 * se_fpr_brr,
            "t_hat_0": t0_w,
            "clip_rate": 0.0,
        }

        # Clean serializable summary per arm
        arms_clean: dict[str, Any] = {}
        for k, res in arm_results.items():
            arms_clean[k] = {
                "delta_TPR": round(float(res["delta_TPR"]), 4),
                "se_TPR": round(float(res["se_TPR"]), 4),
                "ci_lo_TPR": round(float(res["delta_TPR"] - res["ci_half_TPR"]), 4),
                "ci_hi_TPR": round(float(res["delta_TPR"] + res["ci_half_TPR"]), 4),
                "delta_FPR": round(float(res["delta_FPR"]), 4),
                "se_FPR": round(float(res["se_FPR"]), 4),
                "ci_lo_FPR": round(float(res["delta_FPR"] - res["ci_half_FPR"]), 4),
                "ci_hi_FPR": round(float(res["delta_FPR"] + res["ci_half_FPR"]), 4),
                "pp_threshold_A0": round(float(res["t_hat_0"]), 4),
                "pp_threshold_shift_from_tau0": round(float(res["t_hat_0"] - tau_0), 4),
            }

        # Closed-form Odds-Ratio MNAR Tipping-Point Sensitivity Curve (Gamma in [1.0, 3.0])
        # Fit cross-fitted m_MAR on Z_flex_aud to anchor Gamma=1.0
        m_mar = np.empty(n_aud, dtype=float)
        for k in range(5):
            val = folds == k
            trn_obs_k = (~val) & (R_aud == 1.0)
            bm, _, _ = fit_logit_irls(Z_flex_aud[trn_obs_k], Y_aud[trn_obs_k], l2=1.0)
            m_mar[val] = np.clip(expit(np.clip(Z_flex_aud[val] @ bm, -30.0, 30.0)), 1e-4, 1.0 - 1e-4)

        def _mnar_tilt(m_p: np.ndarray, gamma_vec: np.ndarray) -> tuple[float, float]:
            m_t = (gamma_vec * m_p) / (1.0 - m_p + gamma_vec * m_p)
            y_comb = np.where(R_aud == 1.0, Y_aud, m_t)
            dt, _, df, _, _, _, _ = _ratio_gap_and_eif_se(yh_aud, A_aud, y_comb)
            return float(dt), float(df)

        gamma_grid = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
        sens_curve: list[dict[str, Any]] = []
        for g in gamma_grid:
            # Uniform MNAR (both groups attriters have Gamma x higher non-enrollment odds)
            dt_uni, df_uni = _mnar_tilt(m_mar, np.full(n_aud, g))
            # Adversarial differential bounds: (g_1=g, g_0=1/g) vs (g_1=1/g, g_0=g)
            g_hi_a1 = np.where(A_aud == 1.0, g, 1.0 / g)
            g_hi_a0 = np.where(A_aud == 1.0, 1.0 / g, g)
            dt_a, df_a = _mnar_tilt(m_mar, g_hi_a1)
            dt_b, df_b = _mnar_tilt(m_mar, g_hi_a0)
            sens_curve.append(
                {
                    "gamma": g,
                    "delta_TPR_uniform": round(dt_uni, 4),
                    "delta_TPR_bound_lo": round(min(dt_a, dt_b, dt_uni), 4),
                    "delta_TPR_bound_hi": round(max(dt_a, dt_b, dt_uni), 4),
                    "delta_FPR_uniform": round(df_uni, 4),
                    "delta_FPR_bound_lo": round(min(df_a, df_b, df_uni), 4),
                    "delta_FPR_bound_hi": round(max(df_a, df_b, df_uni), 4),
                }
            )

        # Compute fine tipping-point Gamma* where differential MNAR bound first crosses 0
        fine_g = np.linspace(1.0, 5.0, 81)
        tip_tpr = 5.0
        tip_fpr = 5.0
        for g in fine_g:
            g_hi_a1 = np.where(A_aud == 1.0, g, 1.0 / g)
            g_hi_a0 = np.where(A_aud == 1.0, 1.0 / g, g)
            dt_a, df_a = _mnar_tilt(m_mar, g_hi_a1)
            dt_b, df_b = _mnar_tilt(m_mar, g_hi_a0)
            if tip_tpr == 5.0 and min(dt_a, dt_b) <= 0.0 <= max(dt_a, dt_b):
                tip_tpr = float(g)
            if tip_fpr == 5.0 and min(df_a, df_b) <= 0.0 <= max(df_a, df_b):
                tip_fpr = float(g)

        by_attr[attr_key] = {
            "arms": arms_clean,
            "mnar_sensitivity": {
                "curve": sens_curve,
                "tipping_gamma_delta_TPR": round(tip_tpr, 2),
                "tipping_gamma_delta_FPR": round(tip_fpr, 2),
            },
        }

    return {
        "dataset": "NCES HSLS:09 Public-Use File (2009 Base Year + 2016 Second Follow-Up)",
        "sample_flow": {
            "raw_n": raw_n,
            "baseline_analytic_n": n_base,
            "retained_n": n_retained,
            "attrited_n": n_attrited,
            "train_split_n": int(np.sum(is_train)),
            "audit_split_n": n_aud,
            "audit_retained_n": n_aud_ret,
            "audit_attrited_n": n_aud - n_aud_ret,
        },
        "ews_threshold_tau0": round(tau_0, 4),
        "descriptives": descriptives,
        "by_protected_attribute": by_attr,
    }
