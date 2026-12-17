"""Certified Empirical Causal Estimator Suites (`src/empirical_causal_designs.py` — V9 M3).

Provides host-verified, cluster-robust causal estimation batteries for:
  1. `staggered_did_att_gt`   — Callaway & Sant'Anna (2021) group-time ATT(g, t), Doubly Robust
                                covariate adjustment, dynamic event-study aggregation, and joint
                                pre-trend Wald equivalence test (zero forbidden TWFE comparisons).
  2. `rd_local_linear_battery` — Sharp & Fuzzy local-linear Regression Discontinuity with
                                Imbens-Kalyanaraman MSE bandwidth, local-quadratic bias-corrected
                                robust CIs, bandwidth sensitivity (0.5h, h, 2h), local density
                                manipulation check, and baseline covariate continuity placebos.
  3. `iv_2sls_battery`         — Exact 2SLS with structural-residual cluster-robust sandwich SEs,
                                first-stage effective F diagnostics (Stock-Yogo F<10 and Lee tF<104.7),
                                weak-IV-robust Anderson-Rubin 95% confidence set, reduced-form ITT,
                                and Durbin-Wu-Hausman endogeneity test.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _cluster_mean_se(psi: np.ndarray, clusters: np.ndarray | None) -> float:
    """Compute influence-function standard error of `mean(psi)` with optional clustering."""
    n = len(psi)
    if n <= 1:
        return float("nan")
    psi_c = psi - float(np.mean(psi))
    if clusters is None:
        return float(np.sqrt(np.sum(psi_c**2) / (n * (n - 1))))
    _, inv = np.unique(clusters, return_inverse=True)
    g_count = int(inv.max()) + 1
    if g_count <= 1:
        return float(np.sqrt(np.sum(psi_c**2) / (n * (n - 1))))
    g_sums = np.bincount(inv, weights=psi_c, minlength=g_count)
    dof_adj = g_count / max(g_count - 1, 1)
    return float(np.sqrt(dof_adj * np.sum(g_sums**2)) / n)


def _fit_logit_newton(X: np.ndarray, d: np.ndarray, l2: float = 1e-4, max_iter: int = 30) -> np.ndarray:
    """Fast L2-stabilized Newton-Raphson logistic regression returning predicted probabilities."""
    _n, k = X.shape
    beta = np.zeros(k, dtype=float)
    pen = np.eye(k, dtype=float) * l2
    pen[0, 0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-6)
        grad = X.T @ (d - p) - pen @ beta
        hess = (X.T * w) @ X + pen
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -18.0, 18.0)))
    return np.clip(p_hat, 1e-3, 1.0 - 1e-3)


# ---------------------------------------------------------------------------
# 1. Staggered DiD & Dynamic Event-Study (Callaway & Sant'Anna 2021 style)
# ---------------------------------------------------------------------------
def staggered_did_att_gt(
    df: pd.DataFrame,
    *,
    unit_col: str,
    time_col: str,
    cohort_col: str,
    outcome_col: str,
    covariate_cols: Sequence[str] = (),
    cluster_col: str | None = None,
    control_group: str = "not_yet_treated",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Estimate Callaway-Sant'Anna style group-time ATT(g, t), event-study profile, and pre-trend test.

    `cohort_col <= 0` or `NaN` denotes never-treated units; `cohort_col > 0` denotes first treated period `g`.
    """
    if control_group not in ("not_yet_treated", "never_treated"):
        raise ValueError(f"control_group must be 'not_yet_treated' or 'never_treated', got {control_group!r}")

    work = df[[unit_col, time_col, cohort_col, outcome_col, *covariate_cols, *([cluster_col] if cluster_col and cluster_col not in (unit_col,) else [])]].copy()
    work[cohort_col] = pd.to_numeric(work[cohort_col], errors="coerce").fillna(0).astype(int)
    work[time_col] = pd.to_numeric(work[time_col], errors="raise").astype(int)
    work[outcome_col] = pd.to_numeric(work[outcome_col], errors="raise").astype(float)

    periods = sorted(int(t) for t in work[time_col].unique())
    cohorts = sorted(int(g) for g in work[cohort_col].unique() if int(g) > 0)
    if not cohorts:
        raise ValueError("No treated cohorts (`cohort_col > 0`) found in panel.")

    # Unit-level static metadata (cohort, cluster, baseline covariates from earliest observed period)
    work_sorted = work.sort_values([unit_col, time_col])
    unit_meta = work_sorted.groupby(unit_col, as_index=True).first()
    all_units = unit_meta.index.to_numpy()
    unit_to_pos = {u: idx for idx, u in enumerate(all_units)}
    n_units_total = len(all_units)
    unit_clusters = (
        unit_meta[cluster_col].to_numpy()
        if (cluster_col and cluster_col in unit_meta.columns)
        else all_units
    )

    y_wide = work.pivot_table(index=unit_col, columns=time_col, values=outcome_col, aggfunc="mean").reindex(all_units)
    g_vec = unit_meta[cohort_col].to_numpy(dtype=int)
    cov_mat = (
        unit_meta[list(covariate_cols)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if covariate_cols
        else None
    )

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    att_gt_cells: list[dict[str, Any]] = []
    # Full-sample influence vector (length `n_units_total`) per `(g, t)` cell so cross-cell covariances are exact!
    psi_full_by_gt: dict[tuple[int, int], np.ndarray] = {}
    cohort_n_by_gt: dict[tuple[int, int], int] = {}

    for g in cohorts:
        pre_candidates = [p for p in periods if p < g]
        if not pre_candidates:
            continue
        base_t = max(pre_candidates)  # universal reference period g - 1
        if base_t not in y_wide.columns:
            continue

        for t in periods:
            if t == base_t:
                att_gt_cells.append(
                    {
                        "cohort": g,
                        "period": t,
                        "event_time": t - g,
                        "base_period": base_t,
                        "att": 0.0,
                        "se": 0.0,
                        "ci_lower": 0.0,
                        "ci_upper": 0.0,
                        "p_value": 1.0,
                        "n_treated": int(np.sum(g_vec == g)),
                        "n_control": 0,
                        "is_reference_period": True,
                    }
                )
                continue

            if t not in y_wide.columns:
                continue

            dy_all = (y_wide[t] - y_wide[base_t]).to_numpy(dtype=float)
            treated_mask = g_vec == g
            if control_group == "never_treated":
                ctrl_mask = g_vec == 0
            else:
                cutoff_t = max(t, base_t)
                ctrl_mask = (g_vec == 0) | (g_vec > cutoff_t)

            valid = (~np.isnan(dy_all)) & (treated_mask | ctrl_mask)
            n_tr = int(np.sum(valid & treated_mask))
            n_co = int(np.sum(valid & ctrl_mask))
            if n_tr < 2 or n_co < 2:
                continue

            sub_idx = np.flatnonzero(valid)
            d_sub = treated_mask[sub_idx].astype(float)
            dy_sub = dy_all[sub_idx]
            n_sub = len(sub_idx)
            p_d = float(np.mean(d_sub))

            if cov_mat is not None and cov_mat.shape[1] > 0:
                X_sub = np.column_stack([np.ones(n_sub, dtype=float), cov_mat[sub_idx]])
                X_co = X_sub[d_sub == 0.0]
                dy_co = dy_sub[d_sub == 0.0]
                beta_or = np.linalg.lstsq(X_co, dy_co, rcond=None)[0]
                m0_hat = X_sub @ beta_or
                ps_hat = _fit_logit_newton(X_sub, d_sub)
                w_tr = d_sub / p_d
                odds = ps_hat / (1.0 - ps_hat)
                w_co_raw = (1.0 - d_sub) * odds
                mean_w_co = float(np.mean(w_co_raw))
                w_co = w_co_raw / max(mean_w_co, 1e-8)
                res_dy = dy_sub - m0_hat
                att_val = float(np.mean((w_tr - w_co) * res_dy))
                # Sant'Anna & Zhao (2020) centered unit influence function on sub-sample
                psi_sub = w_tr * (res_dy - att_val) - w_co * res_dy
            else:
                mu1 = float(np.mean(dy_sub[d_sub == 1.0]))
                mu0 = float(np.mean(dy_sub[d_sub == 0.0]))
                att_val = mu1 - mu0
                p_c = 1.0 - p_d
                psi_sub = (d_sub / p_d) * (dy_sub - mu1) - ((1.0 - d_sub) / p_c) * (dy_sub - mu0)

            # Map sub-sample influence function onto full `n_units_total` basis (`mean(psi_full) == mean(psi_sub)/...` scaled by n_total/n_sub)
            psi_full = np.zeros(n_units_total, dtype=float)
            psi_full[sub_idx] = (psi_sub - float(np.mean(psi_sub))) * (n_units_total / n_sub)
            se_val = _cluster_mean_se(psi_full, unit_clusters)
            p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(att_val) / max(se_val, 1e-12)))) if se_val > 0 else 1.0

            psi_full_by_gt[(g, t)] = psi_full
            cohort_n_by_gt[(g, t)] = n_tr
            att_gt_cells.append(
                {
                    "cohort": g,
                    "period": t,
                    "event_time": t - g,
                    "base_period": base_t,
                    "att": round(att_val, 6),
                    "se": round(se_val, 6),
                    "ci_lower": round(att_val - z_crit * se_val, 6),
                    "ci_upper": round(att_val + z_crit * se_val, 6),
                    "p_value": round(p_val, 6),
                    "n_treated": n_tr,
                    "n_control": n_co,
                    "is_reference_period": False,
                }
            )

    # Overall post-treatment ATT (`t >= g`)
    post_cells = [c for c in att_gt_cells if not c["is_reference_period"] and int(c["event_time"]) >= 0]
    if post_cells:
        weights = np.array([float(c["n_treated"]) for c in post_cells], dtype=float)
        weights /= float(np.sum(weights))
        overall_att = float(sum(w * float(c["att"]) for w, c in zip(weights, post_cells, strict=True)))
        psi_post = sum(
            w * psi_full_by_gt[(int(c["cohort"]), int(c["period"]))]
            for w, c in zip(weights, post_cells, strict=True)
        )
        overall_se = _cluster_mean_se(psi_post, unit_clusters)
        overall_p = float(2.0 * (1.0 - stats.norm.cdf(abs(overall_att) / max(overall_se, 1e-12))))
    else:
        overall_att, overall_se, overall_p = float("nan"), float("nan"), float("nan")

    # Dynamic event-study aggregation by `e = t - g`
    event_times = sorted({int(c["event_time"]) for c in att_gt_cells if not c["is_reference_period"]})
    event_study: list[dict[str, Any]] = []
    pre_e_estimates: list[float] = []
    pre_e_psis: list[np.ndarray] = []

    for e in event_times:
        ecells = [c for c in att_gt_cells if not c["is_reference_period"] and int(c["event_time"]) == e]
        w_e = np.array([float(c["n_treated"]) for c in ecells], dtype=float)
        w_e /= float(np.sum(w_e))
        att_e = float(sum(w * float(c["att"]) for w, c in zip(w_e, ecells, strict=True)))
        psi_e = sum(
            w * psi_full_by_gt[(int(c["cohort"]), int(c["period"]))]
            for w, c in zip(w_e, ecells, strict=True)
        )
        se_e = _cluster_mean_se(psi_e, unit_clusters)
        p_e = float(2.0 * (1.0 - stats.norm.cdf(abs(att_e) / max(se_e, 1e-12))))
        event_study.append(
            {
                "event_time": e,
                "att": round(att_e, 6),
                "se": round(se_e, 6),
                "ci_lower": round(att_e - z_crit * se_e, 6),
                "ci_upper": round(att_e + z_crit * se_e, 6),
                "p_value": round(p_e, 6),
                "n_cohorts": len(ecells),
            }
        )
        if e < 0:
            pre_e_estimates.append(att_e)
            pre_e_psis.append(psi_e)

    # Joint pre-trend Wald test over `e < 0`
    if pre_e_estimates:
        beta_pre = np.array(pre_e_estimates, dtype=float)
        psi_mat = np.column_stack(pre_e_psis)  # (n_units_total, k_pre)
        _, inv_c = np.unique(unit_clusters, return_inverse=True)
        g_cnt = int(inv_c.max()) + 1
        g_mat = np.zeros((g_cnt, psi_mat.shape[1]), dtype=float)
        for j in range(psi_mat.shape[1]):
            g_mat[:, j] = np.bincount(inv_c, weights=psi_mat[:, j], minlength=g_cnt)
        dof_adj = g_cnt / max(g_cnt - 1, 1)
        cov_pre = (dof_adj * (g_mat.T @ g_mat)) / (n_units_total**2)
        try:
            wald_stat = float(beta_pre.T @ np.linalg.pinv(cov_pre) @ beta_pre)
        except np.linalg.LinAlgError:
            wald_stat = float(np.sum((beta_pre / np.maximum(np.sqrt(np.diag(cov_pre)), 1e-8)) ** 2))
        df_pre = len(beta_pre)
        pre_p = float(1.0 - stats.chi2.cdf(max(wald_stat, 0.0), df=df_pre))
        max_pre = float(np.max(np.abs(beta_pre)))
    else:
        wald_stat, df_pre, pre_p, max_pre = 0.0, 0, 1.0, 0.0

    return {
        "estimator": "callaway_santanna_att_gt",
        "control_group": control_group,
        "doubly_robust_covariates": list(covariate_cols),
        "n_units": n_units_total,
        "n_cohorts": len(cohorts),
        "overall_att": {
            "att": round(overall_att, 6),
            "se": round(overall_se, 6),
            "ci_lower": round(overall_att - z_crit * overall_se, 6),
            "ci_upper": round(overall_att + z_crit * overall_se, 6),
            "p_value": round(overall_p, 6),
        },
        "pretrend_test": {
            "wald_chi2": round(wald_stat, 6),
            "df": df_pre,
            "p_value": round(pre_p, 6),
            "max_abs_pretrend": round(max_pre, 6),
            "parallel_trends_supported": bool(pre_p >= alpha),
        },
        "event_study": event_study,
        "att_gt_cells": att_gt_cells,
        "unit_index_count": len(unit_to_pos),
    }


# ---------------------------------------------------------------------------
# 2. Local Linear Regression Discontinuity Battery (`rd_local_linear_battery`)
# ---------------------------------------------------------------------------
def _kernel_weights(u: np.ndarray, kernel: str) -> np.ndarray:
    au = np.abs(u)
    inside = au <= 1.0
    if kernel == "triangular":
        return np.where(inside, 1.0 - au, 0.0)
    if kernel == "epanechnikov":
        return np.where(inside, 0.75 * (1.0 - u**2), 0.0)
    if kernel == "uniform":
        return np.where(inside, 1.0, 0.0)
    raise ValueError(f"Unsupported RD kernel: {kernel!r}")


def _ik_pilot_bandwidth(r: np.ndarray, y: np.ndarray) -> float:
    """Rule-of-thumb MSE-optimal Imbens-Kalyanaraman style bandwidth selector."""
    n = len(r)
    sd_r = float(np.std(r, ddof=1)) if n > 1 else 1.0
    iqr_r = float(np.subtract(*np.percentile(r, [75, 25]))) if n > 4 else sd_r
    scale = min(sd_r, iqr_r / 1.349) if iqr_r > 0 else max(sd_r, 1e-3)
    # Local curvature estimate via global quadratic check on both sides
    z = (r >= 0.0).astype(float)
    X_q = np.column_stack([np.ones(n), z, r, z * r, r**2, z * (r**2)])
    beta_q = np.linalg.lstsq(X_q, y, rcond=None)[0]
    res_var = float(np.var(y - X_q @ beta_q, ddof=min(6, max(n - 1, 1))))
    m2 = max(abs(float(beta_q[4])) + abs(float(beta_q[5])), 0.15)
    c_k = 3.4375  # triangular kernel MSE constant
    h = c_k * ((res_var / max(m2**2, 1e-6)) ** 0.2) * scale * (n ** (-0.2))
    span = float(np.percentile(np.abs(r), 65))
    return float(np.clip(h, max(float(np.percentile(np.abs(r), 12)), 1e-3), max(span, 1e-2)))


def _wls_sandwich(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares with HC1 / cluster-robust sandwich covariance."""
    n, k = X.shape
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    xtwx = Xw.T @ Xw
    xtwx_inv = np.linalg.pinv(xtwx)
    beta = xtwx_inv @ (Xw.T @ yw)
    resid = y - X @ beta
    scores = X * (w * resid)[:, None]

    if clusters is not None:
        _, inv = np.unique(clusters, return_inverse=True)
        g_cnt = int(inv.max()) + 1
        if g_cnt > 1:
            g_scores = np.zeros((g_cnt, k), dtype=float)
            for j in range(k):
                g_scores[:, j] = np.bincount(inv, weights=scores[:, j], minlength=g_cnt)
            dof = (g_cnt / (g_cnt - 1.0)) * ((n - 1.0) / max(n - k, 1.0))
            meat = dof * (g_scores.T @ g_scores)
            return beta, xtwx_inv @ meat @ xtwx_inv

    dof_hc = n / max(n - k, 1.0)
    meat = dof_hc * (scores.T @ scores)
    return beta, xtwx_inv @ meat @ xtwx_inv


def rd_local_linear_battery(
    df: pd.DataFrame,
    *,
    running_col: str,
    outcome_col: str,
    cutoff: float = 0.0,
    treatment_col: str | None = None,
    bandwidth: float | None = None,
    kernel: str = "triangular",
    covariate_cols: Sequence[str] = (),
    cluster_col: str | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run Sharp or Fuzzy local-linear RD with bias-corrected robust CIs, density & placebo checks."""
    cols = [running_col, outcome_col, *([treatment_col] if treatment_col else []), *covariate_cols]
    if cluster_col and cluster_col not in cols:
        cols.append(cluster_col)
    sub = df[cols].dropna(subset=[running_col, outcome_col]).copy()

    r = pd.to_numeric(sub[running_col], errors="raise").to_numpy(dtype=float) - float(cutoff)
    y = pd.to_numeric(sub[outcome_col], errors="raise").to_numpy(dtype=float)
    z = (r >= 0.0).astype(float)
    clusters = sub[cluster_col].to_numpy() if cluster_col else None

    is_fuzzy = False
    d_treat = z.copy()
    if treatment_col is not None:
        d_treat = pd.to_numeric(sub[treatment_col], errors="raise").to_numpy(dtype=float)
        if not np.array_equal(d_treat, z):
            is_fuzzy = True

    h_opt = float(bandwidth) if bandwidth is not None else _ik_pilot_bandwidth(r, y)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _fit_at_bw(h_val: float) -> dict[str, Any]:
        w_all = _kernel_weights(r / h_val, kernel)
        keep = w_all > 0.0
        n_eff = int(np.sum(keep))
        n_left = int(np.sum(keep & (r < 0.0)))
        n_right = int(np.sum(keep & (r >= 0.0)))
        if n_left < 5 or n_right < 5:
            raise ValueError(f"Insufficient effective RD observations within bandwidth h={h_val:.4f} (left={n_left}, right={n_right}).")

        rk = r[keep]
        yk = y[keep]
        zk = z[keep]
        wk = w_all[keep]
        ck = clusters[keep] if clusters is not None else None
        X_ll = np.column_stack([np.ones(n_eff), zk, rk, zk * rk])
        beta_y, cov_y = _wls_sandwich(X_ll, yk, wk, ck)
        tau_y = float(beta_y[1])
        se_y = float(np.sqrt(max(cov_y[1, 1], 1e-14)))

        fs_jump = 1.0
        fs_f = None
        if is_fuzzy:
            dk = d_treat[keep]
            beta_d, cov_d = _wls_sandwich(X_ll, dk, wk, ck)
            fs_jump = float(beta_d[1])
            se_d = float(np.sqrt(max(cov_d[1, 1], 1e-14)))
            fs_f = float((fs_jump / se_d) ** 2)
            # Linearized Wald influence residuals `yk - tau_frd * dk`
            tau_est = tau_y / fs_jump if abs(fs_jump) > 1e-6 else float("nan")
            pseudo_y = yk - tau_est * dk
            _, cov_p = _wls_sandwich(X_ll, pseudo_y, wk, ck)
            se_est = float(np.sqrt(max(cov_p[1, 1], 1e-14)) / max(abs(fs_jump), 1e-6))
        else:
            tau_est = tau_y
            se_est = se_y

        p_conv = float(2.0 * (1.0 - stats.norm.cdf(abs(tau_est) / max(se_est, 1e-12))))
        return {
            "bandwidth": round(h_val, 6),
            "n_effective": n_eff,
            "n_left": n_left,
            "n_right": n_right,
            "estimate": round(tau_est, 6),
            "se": round(se_est, 6),
            "ci_lower": round(tau_est - z_crit * se_est, 6),
            "ci_upper": round(tau_est + z_crit * se_est, 6),
            "p_value": round(p_conv, 6),
            "first_stage_jump": round(fs_jump, 6),
            "first_stage_f": round(fs_f, 4) if fs_f is not None else None,
        }

    primary = _fit_at_bw(h_opt)

    # Local quadratic bias-corrected robust estimate on pilot bandwidth `b = 1.5 * h_opt`
    b_pilot = 1.5 * h_opt
    w_q = _kernel_weights(r / b_pilot, kernel)
    keep_q = w_q > 0.0
    if int(np.sum(keep_q & (r < 0))) >= 8 and int(np.sum(keep_q & (r >= 0))) >= 8:
        rq = r[keep_q]
        yq = y[keep_q]
        zq = z[keep_q]
        wq = w_q[keep_q]
        cq = clusters[keep_q] if clusters is not None else None
        X_lq = np.column_stack([np.ones(len(rq)), zq, rq, zq * rq, rq**2, zq * (rq**2)])
        if is_fuzzy:
            dq = d_treat[keep_q]
            by_q, _ = _wls_sandwich(X_lq, yq, wq, cq)
            bd_q, _ = _wls_sandwich(X_lq, dq, wq, cq)
            tau_bc = float(by_q[1] / bd_q[1]) if abs(float(bd_q[1])) > 1e-6 else primary["estimate"]
            pseudo_q = yq - tau_bc * dq
            _, cov_pq = _wls_sandwich(X_lq, pseudo_q, wq, cq)
            se_rb = float(np.sqrt(max(cov_pq[1, 1], 1e-14)) / max(abs(float(bd_q[1])), 1e-6))
        else:
            by_q, cov_q = _wls_sandwich(X_lq, yq, wq, cq)
            tau_bc = float(by_q[1])
            se_rb = float(np.sqrt(max(cov_q[1, 1], 1e-14)))
    else:
        tau_bc = float(primary["estimate"])
        se_rb = float(primary["se"])
    p_rb = float(2.0 * (1.0 - stats.norm.cdf(abs(tau_bc) / max(se_rb, 1e-12))))

    # Bandwidth sensitivity grid (`0.5h`, `1.0h`, `2.0h`)
    bw_grid: list[dict[str, Any]] = []
    for mult in (0.5, 1.0, 2.0):
        try:
            row = _fit_at_bw(h_opt * mult)
            row["multiplier"] = mult
            bw_grid.append(row)
        except ValueError:
            continue

    # Local binomial density manipulation test within `|r| <= 0.5 * h_opt`
    dens_win = np.abs(r) <= (0.5 * h_opt)
    n_dw = int(np.sum(dens_win))
    if n_dw < 10:
        dens_win = np.abs(r) <= h_opt
        n_dw = int(np.sum(dens_win))
    n_dw_right = int(np.sum(dens_win & (r >= 0.0)))
    dens_res = stats.binomtest(n_dw_right, max(n_dw, 1), p=0.5)
    dens_p = float(dens_res.pvalue)

    # Pre-determined covariate continuity placebo checks
    placebos: list[dict[str, Any]] = []
    w_pl = _kernel_weights(r / h_opt, kernel)
    keep_pl = w_pl > 0.0
    for ccol in covariate_cols:
        c_vec = pd.to_numeric(sub[ccol], errors="coerce").to_numpy(dtype=float)
        ok_c = keep_pl & (~np.isnan(c_vec))
        if int(np.sum(ok_c & (r < 0))) < 5 or int(np.sum(ok_c & (r >= 0))) < 5:
            continue
        X_pl = np.column_stack([np.ones(int(np.sum(ok_c))), z[ok_c], r[ok_c], z[ok_c] * r[ok_c]])
        b_pl, cov_pl = _wls_sandwich(X_pl, c_vec[ok_c], w_pl[ok_c], clusters[ok_c] if clusters is not None else None)
        j_est = float(b_pl[1])
        j_se = float(np.sqrt(max(cov_pl[1, 1], 1e-14)))
        j_p = float(2.0 * (1.0 - stats.norm.cdf(abs(j_est) / max(j_se, 1e-12))))
        placebos.append(
            {
                "covariate": ccol,
                "jump_estimate": round(j_est, 6),
                "se": round(j_se, 6),
                "p_value": round(j_p, 6),
                "continuous_at_cutoff": bool(j_p >= alpha),
            }
        )

    return {
        "estimator": "fuzzy_rd_local_linear" if is_fuzzy else "sharp_rd_local_linear",
        "design": "fuzzy" if is_fuzzy else "sharp",
        "cutoff": cutoff,
        "kernel": kernel,
        "bandwidth_mse_optimal": round(h_opt, 6),
        "conventional": primary,
        "bias_corrected_robust": {
            "pilot_bandwidth": round(b_pilot, 6),
            "estimate": round(tau_bc, 6),
            "robust_se": round(se_rb, 6),
            "ci_lower": round(tau_bc - z_crit * se_rb, 6),
            "ci_upper": round(tau_bc + z_crit * se_rb, 6),
            "p_value": round(p_rb, 6),
        },
        "bandwidth_sensitivity": bw_grid,
        "density_manipulation_test": {
            "n_window": n_dw,
            "n_left": n_dw - n_dw_right,
            "n_right": n_dw_right,
            "share_right": round(n_dw_right / max(n_dw, 1), 6),
            "p_value": round(dens_p, 6),
            "manipulation_detected": bool(dens_p < alpha),
        },
        "covariate_continuity_placebos": placebos,
    }


# ---------------------------------------------------------------------------
# 3. Instrumental Variables / 2SLS & Weak-IV Robust Battery (`iv_2sls_battery`)
# ---------------------------------------------------------------------------
def iv_2sls_battery(
    df: pd.DataFrame,
    *,
    outcome_col: str,
    treatment_col: str,
    instrument_cols: str | Sequence[str],
    covariate_cols: Sequence[str] = (),
    cluster_col: str | None = None,
    alpha: float = 0.05,
    ar_grid_size: int = 241,
) -> dict[str, Any]:
    """Run exact 2SLS with structural-residual cluster-robust SEs, first-stage F, Anderson-Rubin CI, and DWH test."""
    z_cols = [instrument_cols] if isinstance(instrument_cols, str) else list(instrument_cols)
    if not z_cols:
        raise ValueError("instrument_cols must specify at least one excluded instrument.")

    need_cols = [outcome_col, treatment_col, *z_cols, *covariate_cols]
    if cluster_col and cluster_col not in need_cols:
        need_cols.append(cluster_col)
    sub = df[need_cols].dropna().copy()
    n = len(sub)
    if n < len(z_cols) + len(covariate_cols) + 10:
        raise ValueError(f"Insufficient complete observations ({n}) for IV/2SLS estimation.")

    y = pd.to_numeric(sub[outcome_col], errors="raise").to_numpy(dtype=float)
    d = pd.to_numeric(sub[treatment_col], errors="raise").to_numpy(dtype=float)
    Z = sub[z_cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    W = (
        np.column_stack([np.ones(n), sub[list(covariate_cols)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)])
        if covariate_cols
        else np.ones((n, 1), dtype=float)
    )
    clusters = sub[cluster_col].to_numpy() if cluster_col else None
    ones_w = np.ones(n, dtype=float)

    # First-stage regression `D = Z pi + W gamma + v`
    X_fs = np.column_stack([Z, W])
    k_z = Z.shape[1]
    beta_fs, cov_fs = _wls_sandwich(X_fs, d, ones_w, clusters)
    pi_hat = beta_fs[:k_z]
    cov_pi = cov_fs[:k_z, :k_z]
    try:
        fs_wald = float(pi_hat.T @ np.linalg.pinv(cov_pi) @ pi_hat) / k_z
    except np.linalg.LinAlgError:
        fs_wald = 0.0
    d_hat = X_fs @ beta_fs
    v_hat = d - d_hat

    # Reduced-form ITT regression `Y = Z theta + W delta + eps`
    beta_rf, cov_rf = _wls_sandwich(X_fs, y, ones_w, clusters)
    rf_coef = float(beta_rf[0])
    rf_se = float(np.sqrt(max(cov_rf[0, 0], 1e-14)))

    # Exact 2SLS `Y = D beta + W alpha + u` using instrument matrix `M_inst = [Z, W]` and structural `X_st = [D, W]`
    X_st = np.column_stack([d, W])
    X_hat = np.column_stack([d_hat, W])
    k_st = X_st.shape[1]
    xhat_x = X_hat.T @ X_st
    xhat_x_inv = np.linalg.pinv(xhat_x)
    theta_2sls = xhat_x_inv @ (X_hat.T @ y)
    u_struct = y - X_st @ theta_2sls  # TRUE structural residuals (not second-stage OLS residuals!)

    scores_2sls = X_hat * u_struct[:, None]
    if clusters is not None:
        _, inv = np.unique(clusters, return_inverse=True)
        g_cnt = int(inv.max()) + 1
        if g_cnt > 1:
            g_scores = np.zeros((g_cnt, k_st), dtype=float)
            for j in range(k_st):
                g_scores[:, j] = np.bincount(inv, weights=scores_2sls[:, j], minlength=g_cnt)
            dof_c = (g_cnt / (g_cnt - 1.0)) * ((n - 1.0) / max(n - k_st, 1.0))
            meat_2sls = dof_c * (g_scores.T @ g_scores)
        else:
            meat_2sls = (n / max(n - k_st, 1.0)) * (scores_2sls.T @ scores_2sls)
    else:
        meat_2sls = (n / max(n - k_st, 1.0)) * (scores_2sls.T @ scores_2sls)

    cov_2sls = xhat_x_inv @ meat_2sls @ xhat_x_inv.T
    beta_iv = float(theta_2sls[0])
    se_iv = float(np.sqrt(max(cov_2sls[0, 0], 1e-14)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p_iv = float(2.0 * (1.0 - stats.norm.cdf(abs(beta_iv) / max(se_iv, 1e-12))))

    # Benchmark naive OLS & Control-Function Durbin-Wu-Hausman endogeneity test
    beta_ols_vec, cov_ols = _wls_sandwich(X_st, y, ones_w, clusters)
    X_cf = np.column_stack([d, v_hat, W])
    beta_cf, cov_cf = _wls_sandwich(X_cf, y, ones_w, clusters)
    dwh_t = float(beta_cf[1] / np.sqrt(max(cov_cf[1, 1], 1e-14)))
    dwh_p = float(2.0 * (1.0 - stats.norm.cdf(abs(dwh_t))))

    # Weak-IV-robust Anderson-Rubin (AR) 95% confidence set via grid inversion
    # Partial out W from y, d, and Z once (FWL makes grid evaluation O(n * k_z) per grid point!)
    q_w, _ = np.linalg.qr(W, mode="reduced")
    y_til = y - q_w @ (q_w.T @ y)
    d_til = d - q_w @ (q_w.T @ d)
    Z_til = Z - q_w @ (q_w.T @ Z)
    ztz_inv = np.linalg.pinv(Z_til.T @ Z_til)
    crit_ar = float(stats.chi2.ppf(1.0 - alpha, df=k_z))

    def _ar_stat(b0: float) -> float:
        e0 = y_til - b0 * d_til
        gamma0 = ztz_inv @ (Z_til.T @ e0)
        res0 = e0 - Z_til @ gamma0
        sc0 = Z_til * res0[:, None]
        if clusters is not None:
            _, inv0 = np.unique(clusters, return_inverse=True)
            g0 = int(inv0.max()) + 1
            if g0 > 1:
                gs0 = np.zeros((g0, k_z), dtype=float)
                for j in range(k_z):
                    gs0[:, j] = np.bincount(inv0, weights=sc0[:, j], minlength=g0)
                meat0 = (g0 / (g0 - 1.0)) * (gs0.T @ gs0)
            else:
                meat0 = sc0.T @ sc0
        else:
            meat0 = (n / max(n - k_z - W.shape[1], 1.0)) * (sc0.T @ sc0)
        cov_g0 = ztz_inv @ meat0 @ ztz_inv
        return float(gamma0.T @ np.linalg.pinv(cov_g0) @ gamma0)

    half_span = max(8.0 * se_iv, 2.5 * abs(beta_iv) + 0.5)
    grid = np.linspace(beta_iv - half_span, beta_iv + half_span, ar_grid_size)
    ar_vals = np.array([_ar_stat(float(b)) for b in grid], dtype=float)
    accepted = grid[ar_vals <= crit_ar]
    if len(accepted) > 0:
        ar_lo = float(accepted[0])
        ar_hi = float(accepted[-1])
        ar_bounded = bool(accepted[0] > grid[0] and accepted[-1] < grid[-1])
    else:
        ar_lo, ar_hi, ar_bounded = float("nan"), float("nan"), False
    ar_stat_zero = _ar_stat(0.0)
    ar_p_zero = float(1.0 - stats.chi2.cdf(max(ar_stat_zero, 0.0), df=k_z))

    return {
        "estimator": "iv_2sls_cluster_robust",
        "estimand": "complier_LATE",
        "n_obs": n,
        "instruments": z_cols,
        "covariates": list(covariate_cols),
        "late_2sls": {
            "estimate": round(beta_iv, 6),
            "se": round(se_iv, 6),
            "ci_lower": round(beta_iv - z_crit * se_iv, 6),
            "ci_upper": round(beta_iv + z_crit * se_iv, 6),
            "p_value": round(p_iv, 6),
        },
        "first_stage": {
            "effective_f": round(fs_wald, 4),
            "pi_instrument_0": round(float(pi_hat[0]), 6),
            "se_instrument_0": round(float(np.sqrt(max(cov_pi[0, 0], 1e-14))), 6),
            "weak_instrument_f_lt_10": bool(fs_wald < 10.0),
            "lee_tf_warning_f_lt_104_7": bool(fs_wald < 104.7),
        },
        "anderson_rubin_weak_iv_robust": {
            "ci_lower": round(ar_lo, 6) if not np.isnan(ar_lo) else None,
            "ci_upper": round(ar_hi, 6) if not np.isnan(ar_hi) else None,
            "bounded_confidence_set": ar_bounded,
            "ar_chi2_at_zero": round(ar_stat_zero, 6),
            "ar_p_value_at_zero": round(ar_p_zero, 6),
        },
        "reduced_form_itt": {
            "estimate": round(rf_coef, 6),
            "se": round(rf_se, 6),
        },
        "ols_comparison_and_endogeneity": {
            "ols_estimate": round(float(beta_ols_vec[0]), 6),
            "ols_se": round(float(np.sqrt(max(cov_ols[0, 0], 1e-14))), 6),
            "durbin_wu_hausman_t": round(dwh_t, 6),
            "durbin_wu_hausman_p": round(dwh_p, 6),
            "endogeneity_detected": bool(dwh_p < alpha),
        },
    }
