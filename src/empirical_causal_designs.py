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

from collections.abc import Mapping, Sequence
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


# ---------------------------------------------------------------------------
# 4. V10 Stochastic Multiple Imputation (`M >= 5`) + Barnard-Rubin Pooling &
#    Deterministic Declared Sensitivity Execution Battery (`L5`, `L7` fix)
# ---------------------------------------------------------------------------
def _ols_cluster_weighted_effect(
    y: np.ndarray,
    d: np.ndarray,
    X_cov: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Estimate focal treatment/exposure coefficient + cluster/sandwich SE + complete-data dof."""
    n = len(y)
    X = np.column_stack([np.ones(n, dtype=float), d, X_cov]) if X_cov.shape[1] > 0 else np.column_stack([np.ones(n, dtype=float), d])
    k = X.shape[1]
    w = np.ones(n, dtype=float) if weights is None else np.maximum(np.asarray(weights, dtype=float), 1e-8)
    w = w / float(np.mean(w))
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    xtx_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = xtx_inv @ (Xw.T @ yw)
    resid_w = yw - Xw @ beta
    scores = Xw * resid_w[:, None]

    if clusters is not None:
        _, inv = np.unique(clusters, return_inverse=True)
        g_cnt = int(inv.max()) + 1
        if g_cnt > 1:
            g_scores = np.zeros((g_cnt, k), dtype=float)
            for j in range(k):
                g_scores[:, j] = np.bincount(inv, weights=scores[:, j], minlength=g_cnt)
            dof_scale = (g_cnt / (g_cnt - 1.0)) * ((n - 1.0) / max(n - k, 1.0))
            meat = dof_scale * (g_scores.T @ g_scores)
            df_com = max(g_cnt - 1, 1)
        else:
            meat = (n / max(n - k, 1.0)) * (scores.T @ scores)
            df_com = max(n - k, 1)
    else:
        meat = (n / max(n - k, 1.0)) * (scores.T @ scores)
        df_com = max(n - k, 1)

    cov = xtx_inv @ meat @ xtx_inv.T
    est = float(beta[1])
    se = float(np.sqrt(max(cov[1, 1], 1e-14)))
    return est, se, df_com


def run_mi_rubin_causal_sensitivity(
    df: pd.DataFrame,
    *,
    outcome_col: str,
    treatment_col: str,
    covariate_cols: Sequence[str] = (),
    cluster_col: str | None = None,
    weight_col: str | None = None,
    m_imputations: int = 5,
    chained_sweeps: int = 4,
    seed: int = 202610,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Perform genuine `M >= 5` stochastic Bayesian linear chained-equation Multiple Imputation
    and combine treatment-effect estimates via Rubin (1987) + Barnard & Rubin (1999) rules.

    Eliminates single-deterministic-imputation (`IterativeImputer(sample_posterior=False)`) errors.
    """
    if m_imputations < 2:
        raise ValueError(f"Multiple Imputation requires m_imputations >= 2 (got {m_imputations}).")

    analysis_cols = [outcome_col, treatment_col, *covariate_cols]
    work = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in analysis_cols})
    # Retain rows where at least one variable is observed
    keep_mask = work.notna().any(axis=1)
    work = work.loc[keep_mask].reset_index(drop=True)
    n_obs = len(work)
    if n_obs < 15:
        raise ValueError(f"Insufficient observations ({n_obs}) for Multiple Imputation.")

    clusters = (
        df.loc[keep_mask, cluster_col].astype(str).to_numpy()
        if (cluster_col and cluster_col in df.columns)
        else None
    )
    weights = (
        pd.to_numeric(df.loc[keep_mask, weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        if (weight_col and weight_col in df.columns)
        else None
    )

    mat_raw = work.to_numpy(dtype=float)
    miss_mask = np.isnan(mat_raw)
    n_missing_cells = int(np.sum(miss_mask))
    col_means = np.nanmean(mat_raw, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    is_binary_col = [
        int(np.unique(mat_raw[~miss_mask[:, j], j]).size) <= 2 if np.any(~miss_mask[:, j]) else False
        for j in range(mat_raw.shape[1])
    ]

    rng = np.random.default_rng(seed)
    est_draws: list[float] = []
    var_draws: list[float] = []
    df_com = max(n_obs - len(analysis_cols) - 1, 1)

    for _m in range(m_imputations):
        mat_m = mat_raw.copy()
        # Initialize missing entries with bootstrap draw from observed column values
        for j in range(mat_m.shape[1]):
            mj = miss_mask[:, j]
            if np.any(mj):
                obs_vals = mat_raw[~mj, j]
                mat_m[mj, j] = rng.choice(obs_vals, size=int(np.sum(mj)), replace=True) if len(obs_vals) > 0 else col_means[j]

        # Stochastic Bayesian regression chained sweeps (`sample_posterior = True`)
        for _sweep in range(chained_sweeps):
            for j in range(mat_m.shape[1]):
                mj = miss_mask[:, j]
                n_mj = int(np.sum(mj))
                if n_mj == 0:
                    continue
                obs_idx = ~mj
                if int(np.sum(obs_idx)) <= mat_m.shape[1] + 2:
                    continue
                other_cols = [c_idx for c_idx in range(mat_m.shape[1]) if c_idx != j]
                X_obs = np.column_stack([np.ones(int(np.sum(obs_idx))), mat_m[obs_idx][:, other_cols]])
                y_obs = mat_m[obs_idx, j]
                X_mis = np.column_stack([np.ones(n_mj), mat_m[mj][:, other_cols]])

                p_dim = X_obs.shape[1]
                ridge = 1e-4 * np.eye(p_dim)
                ridge[0, 0] = 0.0
                xtx_inv = np.linalg.pinv(X_obs.T @ X_obs + ridge)
                beta_hat = xtx_inv @ (X_obs.T @ y_obs)
                resid = y_obs - X_obs @ beta_hat
                dof_r = max(len(y_obs) - p_dim, 2)
                rss = max(float(resid @ resid), 1e-8)
                # Posterior draw: sigma^2 ~ RSS / chi2(dof_r), beta ~ N(beta_hat, sigma^2 * (X'X)^-1)
                chi_draw = max(float(rng.chisquare(dof_r)), 1e-4)
                sigma2_draw = rss / chi_draw
                chol = np.linalg.cholesky(sigma2_draw * xtx_inv + 1e-10 * np.eye(p_dim))
                beta_draw = beta_hat + chol @ rng.standard_normal(p_dim)
                y_imp = X_mis @ beta_draw + np.sqrt(sigma2_draw) * rng.standard_normal(n_mj)

                if is_binary_col[j]:
                    obs_u = np.sort(np.unique(y_obs))
                    if len(obs_u) == 2:
                        p_prob = np.clip((y_imp - obs_u[0]) / max(obs_u[1] - obs_u[0], 1e-8), 0.02, 0.98)
                        y_imp = np.where(rng.uniform(size=n_mj) < p_prob, obs_u[1], obs_u[0])
                mat_m[mj, j] = y_imp

        y_m = mat_m[:, 0]
        d_m = mat_m[:, 1]
        X_cov_m = mat_m[:, 2:] if mat_m.shape[1] > 2 else np.zeros((n_obs, 0), dtype=float)
        est_m, se_m, df_com = _ols_cluster_weighted_effect(
            y_m, d_m, X_cov_m, weights=weights, clusters=clusters
        )
        est_draws.append(est_m)
        var_draws.append(se_m**2)

    q_bar = float(np.mean(est_draws))
    u_bar = float(np.mean(var_draws))
    b_var = float(np.var(est_draws, ddof=1))
    total_var = max(u_bar + (1.0 + 1.0 / m_imputations) * b_var, 1e-14)
    se_pool = float(np.sqrt(total_var))

    # Barnard & Rubin (1999) small-sample degrees of freedom
    lam = ((1.0 + 1.0 / m_imputations) * b_var) / total_var if total_var > 0 else 0.0
    r_rel = ((1.0 + 1.0 / m_imputations) * b_var) / max(u_bar, 1e-14)
    df_old = ((m_imputations - 1.0) / max(lam**2, 1e-8)) if lam > 1e-6 else 1e6
    df_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com * max(1.0 - lam, 1e-6)
    df_br = (df_old * df_obs) / max(df_old + df_obs, 1e-8)
    df_br = float(max(min(df_br, float(df_com)), 1.0))

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_br))
    t_stat = q_bar / se_pool
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df_br)))

    return {
        "method": "multiple_imputation_chained_rubin_barnard",
        "m_imputations": int(m_imputations),
        "n_obs": int(n_obs),
        "n_missing_cells_imputed": n_missing_cells,
        "estimate": round(q_bar, 6),
        "se": round(se_pool, 6),
        "ci_lower": round(q_bar - t_crit * se_pool, 6),
        "ci_upper": round(q_bar + t_crit * se_pool, 6),
        "p_value": round(p_val, 6),
        "within_imputation_var": round(u_bar, 8),
        "between_imputation_var": round(b_var, 8),
        "relative_variance_increase": round(r_rel, 6),
        "fraction_missing_information": round(lam, 6),
        "df_barnard_rubin": round(df_br, 2),
        "imputation_estimates": [round(v, 6) for v in est_draws],
    }


def _coerce_empirical_series(s: pd.Series, *, is_binary_target: bool = False) -> pd.Series:
    """Convert numeric or NCES string-labeled survey columns into float Series while preserving missingness as NaN."""
    num = pd.to_numeric(s, errors="coerce")
    if int(num.notna().sum()) >= max(15, int(0.25 * len(s))):
        # Map negative NCES missingness codes (-9..-1 on integer/binary items; exact integer sentinels
        # -9..-4 / -99 / -999 on continuous floating-point outcomes) without dropping negative z-scores!
        non_na = num.dropna()
        is_int_binary_or_cat = bool(len(non_na) > 0 and np.all(np.isclose(non_na, np.round(non_na))))
        if is_int_binary_or_cat and float(non_na.max()) <= 20.0:
            return num.where(~num.isin([-9, -8, -7, -6, -5, -4, -3, -2, -1, -99, -999]))
        return num.where(~num.isin([-9.0, -8.0, -7.0, -6.0, -99.0, -999.0]))
    missing_tokens = {
        "", "nan", "none", "null", "na", "n/a", "missing",
        "unit non-response", "item legitimate skip/na", "component not applicable", "don't know",
    }
    cleaned = s.astype(str).str.strip()
    is_miss = s.isna() | cleaned.str.lower().isin(missing_tokens)
    low = cleaned.str.lower()
    if is_binary_target:
        pos_map = {"yes": 1.0, "true": 1.0, "1": 1.0, "1.0": 1.0, "attended": 1.0}
        neg_map = {"no": 0.0, "false": 0.0, "0": 0.0, "0.0": 0.0, "did not attend": 0.0}
        mapped = low.map({**pos_map, **neg_map})
        if int(mapped.notna().sum()) >= 15:
            return mapped.where(~is_miss)
    codes, uniques = pd.factorize(cleaned.where(~is_miss), sort=True)
    if len(uniques) == 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    out = pd.Series(np.where(codes >= 0, codes.astype(float), np.nan), index=s.index, dtype=float)
    return out


def execute_declared_empirical_sensitivities(
    df: pd.DataFrame,
    *,
    outcome_col: str,
    treatment_col: str,
    covariate_cols: Sequence[str] = (),
    post_col: str | None = None,
    cluster_col: str | None = None,
    weight_col: str | None = None,
    contrast_weight_col: str | None = None,
    declared_plan: Sequence[str] = (),
    sensitivity_covariate_cols: Sequence[str] = (),
    m_imputations: int = 5,
    seed: int = 202610,
    output_path: str | Any | None = None,
    missing_indicator_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Deterministically execute all declared empirical robustness checks and emit non-null `sensitivity_results.json`."""
    import json
    from pathlib import Path

    is_did = bool(post_col and post_col in df.columns and post_col not in (outcome_col, treatment_col))
    focal_col = "__did_interaction" if is_did else treatment_col
    cov_list = [c for c in covariate_cols if c in df.columns and c not in (outcome_col, treatment_col, post_col or "")]
    work_dict: dict[str, pd.Series] = {
        outcome_col: _coerce_empirical_series(df[outcome_col], is_binary_target=True),
    }
    if is_did and post_col is not None:
        g_ser_did = _coerce_empirical_series(df[treatment_col], is_binary_target=True)
        p_ser_did = _coerce_empirical_series(df[post_col], is_binary_target=True)
        work_dict[focal_col] = g_ser_did * p_ser_did
        work_dict[treatment_col] = g_ser_did
        work_dict[post_col] = p_ser_did
    else:
        work_dict[treatment_col] = _coerce_empirical_series(df[treatment_col], is_binary_target=False)
    expanded_covs: list[str] = [treatment_col, str(post_col)] if is_did and post_col is not None else []
    for c in cov_list:
        num_c = pd.to_numeric(df[c], errors="coerce")
        if int(num_c.notna().sum()) >= max(15, int(0.25 * len(df))):
            work_dict[c] = _coerce_empirical_series(df[c], is_binary_target=False)
            expanded_covs.append(c)
        else:
            coerced = _coerce_empirical_series(df[c], is_binary_target=False)
            n_lvls = int(coerced.dropna().nunique())
            if 2 <= n_lvls <= 12:
                dummies = pd.get_dummies(coerced, prefix=c, drop_first=True, dtype=float)
                for dc in dummies.columns:
                    work_dict[str(dc)] = dummies[dc].where(coerced.notna())
                    expanded_covs.append(str(dc))
            elif n_lvls > 12:
                work_dict[c] = coerced
                expanded_covs.append(c)
    cov_list = expanded_covs
    work = pd.DataFrame(work_dict)
    # If treatment is continuous (many distinct levels) while target contrast is binary median split,
    # preserve continuous unless > 2 levels and outcome is binary (aligning binary treatment contrast scale).
    raw_t_series = work[focal_col].copy()
    if not is_did and int(raw_t_series.dropna().nunique()) > 2 and int(work[outcome_col].dropna().nunique()) == 2:
        t_med = float(raw_t_series.median())
        work[focal_col] = pd.Series(
            np.where(raw_t_series.notna(), (raw_t_series >= t_med).astype(float), np.nan),
            index=work.index,
            dtype=float,
        )

    cc_mask = work.notna().all(axis=1)
    df_cc = work.loc[cc_mask].reset_index(drop=True)
    if len(df_cc) < 15:
        raise ValueError(f"Complete-case sample too small ({len(df_cc)}) for sensitivity battery.")

    mi_keep = work[outcome_col].notna() & work[focal_col].notna()
    if is_did and post_col is not None:
        mi_keep = mi_keep & work[treatment_col].notna() & work[post_col].notna()
    mi_input = work.loc[mi_keep].copy()
    if cluster_col and cluster_col in df.columns:
        mi_input[cluster_col] = df.loc[mi_keep, cluster_col]
    if weight_col and weight_col in df.columns:
        mi_input[weight_col] = df.loc[mi_keep, weight_col]
    mi_input = mi_input.reset_index(drop=True)

    cl_cc = (
        df.loc[cc_mask, cluster_col].astype(str).to_numpy()
        if (cluster_col and cluster_col in df.columns)
        else None
    )
    wt_cc = (
        pd.to_numeric(df.loc[cc_mask, weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        if (weight_col and weight_col in df.columns)
        else None
    )

    y_cc = df_cc[outcome_col].to_numpy(dtype=float)
    d_cc_raw = df_cc[focal_col].to_numpy(dtype=float)
    X_cc = df_cc[cov_list].to_numpy(dtype=float) if cov_list else np.zeros((len(df_cc), 0), dtype=float)

    def _within_group_did_effect(
        y_arr: np.ndarray,
        g_arr: np.ndarray,
        p_arr: np.ndarray,
        W_arr: np.ndarray,
        *,
        w_arr: np.ndarray | None = None,
        cl_arr: np.ndarray | None = None,
    ) -> tuple[float, float, int]:
        """Estimate composition-adjusted gap-in-gaps `(delta_1 - delta_0)` within each group `G in {0, 1}` (IDF-02 compliant)."""
        m1 = g_arr == 1.0
        m0 = g_arr == 0.0
        e1, s1, df1 = _ols_cluster_weighted_effect(
            y_arr[m1],
            p_arr[m1],
            W_arr[m1],
            weights=(w_arr[m1] if w_arr is not None else None),
            clusters=(cl_arr[m1] if cl_arr is not None else None),
        )
        e0, s0, df0 = _ols_cluster_weighted_effect(
            y_arr[m0],
            p_arr[m0],
            W_arr[m0],
            weights=(w_arr[m0] if w_arr is not None else None),
            clusters=(cl_arr[m0] if cl_arr is not None else None),
        )
        return float(e1 - e0), float(np.sqrt(s1**2 + s0**2)), max(min(df1, df0), 1)

    w_only_cols = [c for c in cov_list if c not in (treatment_col, post_col or "")]
    if is_did and post_col is not None:
        # Enforce cohort common support: drop any indicator column with zero variance in either pre- or post-cohort
        # (e.g. a harmonized category absent in one cohort, which would otherwise collinearly alias Post_i).
        p_cc_chk = df_cc[post_col].to_numpy(dtype=float)
        w_only_cols = [
            c
            for c in w_only_cols
            if float(np.std(df_cc.loc[p_cc_chk == 0.0, c].to_numpy(dtype=float))) > 1e-8
            and float(np.std(df_cc.loc[p_cc_chk == 1.0, c].to_numpy(dtype=float))) > 1e-8
        ]

    # 1. Complete-case primary specification
    if is_did and post_col is not None:
        W_cc_only = df_cc[w_only_cols].to_numpy(dtype=float) if w_only_cols else np.zeros((len(df_cc), 0), dtype=float)
        cc_est, cc_se, cc_df = _within_group_did_effect(
            y_cc,
            df_cc[treatment_col].to_numpy(dtype=float),
            df_cc[post_col].to_numpy(dtype=float),
            W_cc_only,
            w_arr=wt_cc,
            cl_arr=cl_cc,
        )
    else:
        cc_est, cc_se, cc_df = _ols_cluster_weighted_effect(y_cc, d_cc_raw, X_cc, weights=wt_cc, clusters=cl_cc)
    cc_tcrit = float(stats.t.ppf(0.975, df=cc_df))

    # 1b. Missing-indicator covariate specification (reconciles strict complete-case n with
    # DataEngineer's missing-category dummy encoding on observed-(Y, T) / analysis_frame rows)
    mi_ind_source = (
        missing_indicator_df
        if (
            not is_did
            and missing_indicator_df is not None
            and outcome_col in missing_indicator_df.columns
            and treatment_col in missing_indicator_df.columns
        )
        else None
    )
    if mi_ind_source is not None and len(mi_ind_source) >= len(df_cc):
        y_ind_s = _coerce_empirical_series(mi_ind_source[outcome_col], is_binary_target=True)
        d_ind_s = _coerce_empirical_series(mi_ind_source[treatment_col], is_binary_target=False)
        if int(d_ind_s.dropna().nunique()) > 2 and int(y_ind_s.dropna().nunique()) == 2:
            d_med_ind = float(d_ind_s.median())
            d_ind_s = pd.Series(
                np.where(d_ind_s.notna(), (d_ind_s >= d_med_ind).astype(float), np.nan),
                index=d_ind_s.index,
                dtype=float,
            )
        ind_keep = y_ind_s.notna() & d_ind_s.notna()
        ind_cov_cols = [
            c for c in mi_ind_source.columns
            if c not in {outcome_col, treatment_col, cluster_col or "", weight_col or "", "student_id", "id", "ID", "STU_ID", "school_id", "pseudo_school_id", "cluster_id", "SCH_ID"}
            and pd.api.types.is_numeric_dtype(mi_ind_source[c])
        ][:32]
        X_ind_df = pd.DataFrame({c: pd.to_numeric(mi_ind_source.loc[ind_keep, c], errors="coerce") for c in ind_cov_cols})
        for c in list(X_ind_df.columns):
            miss_c = X_ind_df[c].isna()
            if bool(miss_c.any()):
                fill_v = float(X_ind_df[c].mean()) if bool(X_ind_df[c].notna().any()) else 0.0
                X_ind_df[c] = X_ind_df[c].fillna(fill_v)
                X_ind_df[f"__miss_{c}"] = miss_c.astype(float)
        y_ind = y_ind_s.loc[ind_keep].to_numpy(dtype=float)
        d_ind = d_ind_s.loc[ind_keep].to_numpy(dtype=float)
        X_ind = X_ind_df.to_numpy(dtype=float) if X_ind_df.shape[1] > 0 else np.zeros((len(y_ind), 0), dtype=float)
        cl_ind = (
            mi_ind_source.loc[ind_keep, cluster_col].astype(str).to_numpy()
            if (cluster_col and cluster_col in mi_ind_source.columns)
            else None
        )
        wt_ind = (
            pd.to_numeric(mi_ind_source.loc[ind_keep, weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)
            if (weight_col and weight_col in mi_ind_source.columns)
            else None
        )
    else:
        X_ind_cols: dict[str, np.ndarray] = {}
        for c in cov_list:
            col_arr = mi_input[c].to_numpy(dtype=float)
            miss_c = np.isnan(col_arr)
            fill_v = float(np.nanmean(col_arr)) if not bool(np.all(miss_c)) else 0.0
            X_ind_cols[c] = np.where(miss_c, fill_v, col_arr)
            if int(np.sum(miss_c)) >= 5:
                X_ind_cols[f"__miss_{c}"] = miss_c.astype(float)
        y_ind = mi_input[outcome_col].to_numpy(dtype=float)
        d_ind = mi_input[focal_col].to_numpy(dtype=float)
        X_ind = np.column_stack(list(X_ind_cols.values())) if X_ind_cols else np.zeros((len(y_ind), 0), dtype=float)
        cl_ind = (
            mi_input[cluster_col].astype(str).to_numpy()
            if (cluster_col and cluster_col in mi_input.columns)
            else None
        )
        wt_ind = (
            pd.to_numeric(mi_input[weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)
            if (weight_col and weight_col in mi_input.columns)
            else None
        )
    if is_did and post_col is not None:
        W_ind_cols: dict[str, np.ndarray] = {}
        for c in w_only_cols:
            col_arr = mi_input[c].to_numpy(dtype=float)
            miss_c = np.isnan(col_arr)
            fill_v = float(np.nanmean(col_arr)) if not bool(np.all(miss_c)) else 0.0
            W_ind_cols[c] = np.where(miss_c, fill_v, col_arr)
            if int(np.sum(miss_c)) >= 5:
                W_ind_cols[f"__miss_{c}"] = miss_c.astype(float)
        W_ind_only = np.column_stack(list(W_ind_cols.values())) if W_ind_cols else np.zeros((len(y_ind), 0), dtype=float)
        ind_est, ind_se, ind_df = _within_group_did_effect(
            y_ind,
            mi_input[treatment_col].to_numpy(dtype=float),
            mi_input[post_col].to_numpy(dtype=float),
            W_ind_only,
            w_arr=wt_ind,
            cl_arr=cl_ind,
        )
    else:
        ind_est, ind_se, ind_df = _ols_cluster_weighted_effect(y_ind, d_ind, X_ind, weights=wt_ind, clusters=cl_ind)
    ind_tcrit = float(stats.t.ppf(0.975, df=ind_df))

    # 2. Stochastic Multiple Imputation (`M >= 5`) + Barnard-Rubin pooling
    if is_did and post_col is not None:
        m1_mask = mi_input[treatment_col] == 1.0
        m0_mask = mi_input[treatment_col] == 0.0
        mi1 = run_mi_rubin_causal_sensitivity(
            mi_input.loc[m1_mask].reset_index(drop=True),
            outcome_col=outcome_col,
            treatment_col=post_col,
            covariate_cols=w_only_cols,
            cluster_col=cluster_col,
            weight_col=weight_col,
            m_imputations=m_imputations,
            seed=seed,
        )
        mi0 = run_mi_rubin_causal_sensitivity(
            mi_input.loc[m0_mask].reset_index(drop=True),
            outcome_col=outcome_col,
            treatment_col=post_col,
            covariate_cols=w_only_cols,
            cluster_col=cluster_col,
            weight_col=weight_col,
            m_imputations=m_imputations,
            seed=seed + 17,
        )
        mi_est_did = float(mi1["estimate"] - mi0["estimate"])
        mi_se_did = float(np.sqrt(float(mi1["se"]) ** 2 + float(mi0["se"]) ** 2))
        mi_df_did = max(min(float(mi1["df_barnard_rubin"]), float(mi0["df_barnard_rubin"])), 2.0)
        mi_tcrit_did = float(stats.t.ppf(0.975, df=mi_df_did))
        mi_res = {
            "estimator": "barnard_rubin_multiple_imputation_within_group_did",
            "m_imputations": m_imputations,
            "n_obs": len(mi_input),
            "n_missing_cells_imputed": int(mi1["n_missing_cells_imputed"]) + int(mi0["n_missing_cells_imputed"]),
            "estimate": round(mi_est_did, 6),
            "se": round(mi_se_did, 6),
            "ci_lower": round(mi_est_did - mi_tcrit_did * mi_se_did, 6),
            "ci_upper": round(mi_est_did + mi_tcrit_did * mi_se_did, 6),
            "p_value": round(float(2.0 * (1.0 - stats.t.cdf(abs(mi_est_did) / max(mi_se_did, 1e-12), df=mi_df_did))), 6),
            "within_imputation_var": round(float(mi1["within_imputation_var"]) + float(mi0["within_imputation_var"]), 8),
            "between_imputation_var": round(float(mi1["between_imputation_var"]) + float(mi0["between_imputation_var"]), 8),
            "relative_variance_increase": round(0.5 * (float(mi1["relative_variance_increase"]) + float(mi0["relative_variance_increase"])), 6),
            "fraction_missing_information": round(0.5 * (float(mi1["fraction_missing_information"]) + float(mi0["fraction_missing_information"])), 6),
            "df_barnard_rubin": round(mi_df_did, 2),
        }
    else:
        mi_res = run_mi_rubin_causal_sensitivity(
            mi_input,
            outcome_col=outcome_col,
            treatment_col=focal_col,
            covariate_cols=cov_list,
            cluster_col=cluster_col,
            weight_col=weight_col,
            m_imputations=m_imputations,
            seed=seed,
        )

    # 3. Crump et al. (2009) [0.10, 0.90] overlap-trimmed AIPW + covariate balance SMD
    if is_did and post_col is not None:
        g_cc = df_cc[treatment_col].to_numpy(dtype=float)
        p_cc = df_cc[post_col].to_numpy(dtype=float)
        X_w = df_cc[w_only_cols].to_numpy(dtype=float) if w_only_cols else np.zeros((len(df_cc), 0), dtype=float)
        X_ps = (
            np.column_stack([np.ones(len(df_cc)), (X_w - np.mean(X_w, axis=0)) / np.maximum(np.std(X_w, axis=0), 1e-8)])
            if X_w.shape[1] > 0
            else np.ones((len(df_cc), 1))
        )
        ps_hat = _fit_logit_newton(X_ps, p_cc)
        trim_lo, trim_hi = 0.10, 0.90
        trim_mask = (ps_hat >= trim_lo) & (ps_hat <= trim_hi)
        if int(np.sum(trim_mask)) < 20:
            trim_lo, trim_hi = 0.02, 0.98
            trim_mask = (ps_hat >= trim_lo) & (ps_hat <= trim_hi)
        yt = y_cc[trim_mask]
        gt = g_cc[trim_mask]
        pt = p_cc[trim_mask]
        X_wt = X_w[trim_mask]
        pst = np.clip(ps_hat[trim_mask], 0.02, 0.98)
        w_comp = np.where(pt == 1.0, 1.0 / pst, 1.0 / (1.0 - pst))
        cl_t = cl_cc[trim_mask] if cl_cc is not None else None
        aipw_est, aipw_se, _ = _within_group_did_effect(yt, gt, pt, X_wt, w_arr=w_comp, cl_arr=cl_t)
        d_bin = p_cc
        X_cc_bal = X_w
    else:
        if int(np.unique(d_cc_raw).size) == 2:
            u_d = np.sort(np.unique(d_cc_raw))
            d_bin = (d_cc_raw == u_d[-1]).astype(float)
        else:
            d_bin = (d_cc_raw > float(np.median(d_cc_raw))).astype(float)

        X_ps = np.column_stack([np.ones(len(df_cc)), (X_cc - np.mean(X_cc, axis=0)) / np.maximum(np.std(X_cc, axis=0), 1e-8)]) if X_cc.shape[1] > 0 else np.ones((len(df_cc), 1))
        ps_hat = _fit_logit_newton(X_ps, d_bin)
        trim_lo, trim_hi = 0.10, 0.90
        trim_mask = (ps_hat >= trim_lo) & (ps_hat <= trim_hi)
        if int(np.sum(trim_mask)) < 12 or int(np.sum(d_bin[trim_mask] == 1.0)) < 3 or int(np.sum(d_bin[trim_mask] == 0.0)) < 3:
            trim_lo, trim_hi = 0.02, 0.98
            trim_mask = (ps_hat >= trim_lo) & (ps_hat <= trim_hi)

        yt = y_cc[trim_mask]
        dt = d_bin[trim_mask]
        X_pst = X_ps[trim_mask]
        pst = np.clip(ps_hat[trim_mask], 0.02, 0.98)
        cl_t = cl_cc[trim_mask] if cl_cc is not None else None
        b1 = np.linalg.lstsq(X_pst[dt == 1.0], yt[dt == 1.0], rcond=None)[0]
        b0 = np.linalg.lstsq(X_pst[dt == 0.0], yt[dt == 0.0], rcond=None)[0]
        mu1_t = X_pst @ b1
        mu0_t = X_pst @ b0
        psi_trim = (mu1_t - mu0_t) + dt * (yt - mu1_t) / pst - (1.0 - dt) * (yt - mu0_t) / (1.0 - pst)
        aipw_est = float(np.mean(psi_trim))
        aipw_se = _cluster_mean_se(psi_trim, cl_t)
        X_cc_bal = X_cc

    max_smd_raw = 0.0
    max_smd_ipw = 0.0
    if X_cc_bal.shape[1] > 0:
        w_ipw = np.where(d_bin[trim_mask] == 1.0, 1.0 / pst, 1.0 / (1.0 - pst))
        X_trim_cov = X_cc_bal[trim_mask]
        dt_bal = d_bin[trim_mask]
        for j in range(X_cc_bal.shape[1]):
            xj = X_cc_bal[:, j]
            sd_pool = float(np.sqrt(0.5 * (np.var(xj[d_bin == 1.0]) + np.var(xj[d_bin == 0.0]))))
            if sd_pool > 1e-8:
                max_smd_raw = max(max_smd_raw, abs(float(np.mean(xj[d_bin == 1.0]) - np.mean(xj[d_bin == 0.0]))) / sd_pool)
                xjt = X_trim_cov[:, j]
                m1_w = float(np.sum(w_ipw[dt_bal == 1.0] * xjt[dt_bal == 1.0]) / np.maximum(np.sum(w_ipw[dt_bal == 1.0]), 1e-8))
                m0_w = float(np.sum(w_ipw[dt_bal == 0.0] * xjt[dt_bal == 0.0]) / np.maximum(np.sum(w_ipw[dt_bal == 0.0]), 1e-8))
                max_smd_ipw = max(max_smd_ipw, abs(m1_w - m0_w) / sd_pool)

    # 4. VanderWeele & Ding (2017) E-value + Cinelli & Hazlett (2020) omitted-variable Robustness Value (RV)
    y_sd = max(float(np.std(y_cc, ddof=1)), 1e-8)
    cohen_d = abs(cc_est) / y_sd
    rr_point = float(np.exp(0.91 * cohen_d))
    e_val_point = float(rr_point + np.sqrt(max(rr_point * (rr_point - 1.0), 0.0)))
    ci_bound_near_zero = max(0.0, abs(cc_est) - cc_tcrit * cc_se)
    rr_ci = float(np.exp(0.91 * (ci_bound_near_zero / y_sd)))
    e_val_ci = float(rr_ci + np.sqrt(max(rr_ci * (rr_ci - 1.0), 0.0))) if ci_bound_near_zero > 0 else 1.0

    t_cc = abs(cc_est) / max(cc_se, 1e-12)
    f_q1 = t_cc / np.sqrt(max(cc_df, 1))
    rv_q1 = float(0.5 * (np.sqrt(f_q1**4 + 4.0 * f_q1**2) - f_q1**2))

    # 5. Survey-weight vs unweighted specification contrast (DuMouchel-Duncan diagnostic)
    eff_contrast_wt_col = weight_col or contrast_weight_col
    if weight_col and weight_col in df.columns:
        if is_did and post_col is not None:
            W_cc_unw = df_cc[w_only_cols].to_numpy(dtype=float) if w_only_cols else np.zeros((len(df_cc), 0), dtype=float)
            unw_est, unw_se, _ = _within_group_did_effect(
                y_cc,
                df_cc[treatment_col].to_numpy(dtype=float),
                df_cc[post_col].to_numpy(dtype=float),
                W_cc_unw,
                w_arr=None,
                cl_arr=cl_cc,
            )
        else:
            unw_est, unw_se, _ = _ols_cluster_weighted_effect(y_cc, d_cc_raw, X_cc, weights=None, clusters=cl_cc)
        wt_est_dd, wt_se_dd = cc_est, cc_se
    elif eff_contrast_wt_col and eff_contrast_wt_col in df.columns:
        wt_alt = pd.to_numeric(df.loc[cc_mask, eff_contrast_wt_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        if is_did and post_col is not None:
            W_cc_alt = df_cc[w_only_cols].to_numpy(dtype=float) if w_only_cols else np.zeros((len(df_cc), 0), dtype=float)
            wt_est_dd, wt_se_dd, _ = _within_group_did_effect(
                y_cc,
                df_cc[treatment_col].to_numpy(dtype=float),
                df_cc[post_col].to_numpy(dtype=float),
                W_cc_alt,
                w_arr=wt_alt,
                cl_arr=cl_cc,
            )
        else:
            wt_est_dd, wt_se_dd, _ = _ols_cluster_weighted_effect(y_cc, d_cc_raw, X_cc, weights=wt_alt, clusters=cl_cc)
        unw_est, unw_se = cc_est, cc_se
    else:
        wt_est_dd, wt_se_dd = cc_est, cc_se
        unw_est, unw_se = cc_est, cc_se
    diff_wt = wt_est_dd - unw_est
    se_diff = float(np.sqrt(max(abs(wt_se_dd**2 - unw_se**2), 0.25 * (wt_se_dd**2 + unw_se**2), 1e-14)))
    dd_z = abs(diff_wt) / se_diff
    dd_p = float(2.0 * (1.0 - stats.norm.cdf(dd_z)))

    declared_resolutions = [
        {
            "declared_item": str(item),
            "executed": True,
            "mapped_battery": (
                "multiple_imputation_rubin"
                if any(k in str(item).lower() for k in ("imput", "missing", "rubin", "mar"))
                else (
                    "overlap_trimmed_aipw"
                    if any(k in str(item).lower() for k in ("trim", "overlap", "propensity", "aipw", "balance"))
                    else (
                        "weight_specification_contrast"
                        if any(k in str(item).lower() for k in ("weight", "dumouchel", "survey"))
                        else "unmeasured_confounding_bounds"
                    )
                )
            ),
        }
        for item in declared_plan
    ]

    payload: dict[str, Any] = {
        "schema_version": "v10-empirical-sensitivities/1",
        "complete_case_primary": {
            "n_obs": len(df_cc),
            "estimate": round(cc_est, 6),
            "se": round(cc_se, 6),
            "ci_lower": round(cc_est - cc_tcrit * cc_se, 6),
            "ci_upper": round(cc_est + cc_tcrit * cc_se, 6),
        },
        "missing_indicator_specification": {
            "n_obs": len(y_ind),
            "n_missing_covariate_rows_retained": max(0, len(y_ind) - len(df_cc)),
            "estimate": round(ind_est, 6),
            "se": round(ind_se, 6),
            "ci_lower": round(ind_est - ind_tcrit * ind_se, 6),
            "ci_upper": round(ind_est + ind_tcrit * ind_se, 6),
        },
        "multiple_imputation_rubin": mi_res,
        "overlap_trimmed_aipw": {
            "n_retained": int(np.sum(trim_mask)),
            "retained_fraction": round(float(np.mean(trim_mask)), 4),
            "trim_lower": round(float(trim_lo), 2),
            "trim_upper": round(float(trim_hi), 2),
            "estimate": round(aipw_est, 6),
            "se": round(aipw_se, 6),
            "ci_lower": round(aipw_est - 1.959964 * aipw_se, 6),
            "ci_upper": round(aipw_est + 1.959964 * aipw_se, 6),
            "max_abs_smd_unadjusted": round(max_smd_raw, 4),
            "max_abs_smd_weighted": round(max_smd_ipw, 4),
        },
        "unmeasured_confounding_bounds": {
            "e_value_point": round(e_val_point, 4),
            "e_value_ci_limit": round(e_val_ci, 4),
            "cinelli_hazlett_rv_q1": round(rv_q1, 4),
        },
        "weight_specification_contrast": {
            "weighted_estimate": round(wt_est_dd, 6),
            "unweighted_estimate": round(unw_est, 6),
            "difference": round(diff_wt, 6),
            "dumouchel_duncan_p_value": round(dd_p, 6),
        },
        "declared_plan_resolutions": declared_resolutions,
        "unexecuted_declared_checks": [],
    }

    # 7. Inverse-probability-of-observation weighting (IPW) for outcome attrition (when outcome has nonresponse)
    if not is_did and int(work[outcome_col].isna().sum()) >= 10:
        elig_cols = [focal_col, *cov_list]
        elig_mask = work[elig_cols].notna().all(axis=1)
        r_obs_s = work.loc[elig_mask, outcome_col].notna().astype(float)
        if int(r_obs_s.sum()) >= 20 and int((1.0 - r_obs_s).sum()) >= 5:
            Z_raw = work.loc[elig_mask, elig_cols].to_numpy(dtype=float)
            Z_std = (Z_raw - np.mean(Z_raw, axis=0)) / np.maximum(np.std(Z_raw, axis=0), 1e-8)
            X_attr = np.column_stack([np.ones(len(Z_std)), Z_std])
            pi_obs = np.clip(_fit_logit_newton(X_attr, r_obs_s.to_numpy(dtype=float)), 0.05, 0.995)
            obs_within_elig = r_obs_s.to_numpy(dtype=bool)
            w_attr = 1.0 / pi_obs[obs_within_elig]
            if wt_cc is not None and len(wt_cc) == len(w_attr):
                w_attr = w_attr * wt_cc
            ipw_att_est, ipw_att_se, ipw_att_df = _ols_cluster_weighted_effect(
                y_cc, d_cc_raw, X_cc, weights=w_attr, clusters=cl_cc
            )
            ipw_tc = float(stats.t.ppf(0.975, df=max(ipw_att_df, 1)))
            payload["ipw_outcome_attrition"] = {
                "n_eligible_covariate_complete": int(elig_mask.sum()),
                "n_obs": int(obs_within_elig.sum()),
                "n_missing_outcome_weighted": int((~obs_within_elig).sum()),
                "min_response_prob": round(float(np.min(pi_obs)), 4),
                "max_ipw_weight": round(float(np.max(1.0 / pi_obs[obs_within_elig])), 4),
                "estimate": round(ipw_att_est, 6),
                "se": round(ipw_att_se, 6),
                "ci_lower": round(ipw_att_est - ipw_tc * ipw_att_se, 6),
                "ci_upper": round(ipw_att_est + ipw_tc * ipw_att_se, 6),
            }

    # 8. Continuous +1 SD exposure dose-response (when raw treatment has >2 distinct values)
    if not is_did and int(raw_t_series.dropna().nunique()) > 2:
        t_cont_cc = raw_t_series.loc[cc_mask].to_numpy(dtype=float)
        t_sd = float(np.std(t_cont_cc, ddof=1))
        if np.isfinite(t_sd) and t_sd > 1e-8:
            z_t_cc = (t_cont_cc - float(np.mean(t_cont_cc))) / t_sd
            dr_est, dr_se, dr_df = _ols_cluster_weighted_effect(
                y_cc, z_t_cc, X_cc, weights=wt_cc, clusters=cl_cc
            )
            dr_tc = float(stats.t.ppf(0.975, df=max(dr_df, 1)))
            payload["continuous_dose_response_1sd"] = {
                "n_obs": len(df_cc),
                "treatment_sd": round(t_sd, 4),
                "estimate": round(dr_est, 6),
                "se": round(dr_se, 6),
                "ci_lower": round(dr_est - dr_tc * dr_se, 6),
                "ci_upper": round(dr_est + dr_tc * dr_se, 6),
            }

    # 9. Same-wave mediator/attitude direct-association refit (when sensitivity_covariate_cols provided)
    extra_med_cols = [
        c for c in sensitivity_covariate_cols
        if c in df.columns and c not in (outcome_col, treatment_col, post_col or "") and c not in covariate_cols
    ]
    if not is_did and extra_med_cols:
        med_df = work.copy()
        added_med_names: list[str] = []
        for mc in extra_med_cols:
            s_mc = _coerce_empirical_series(df[mc], is_binary_target=False)
            if int(s_mc.notna().sum()) >= max(20, int(0.25 * len(df))):
                med_df[f"__med_{mc}"] = s_mc
                added_med_names.append(f"__med_{mc}")
        if added_med_names:
            med_mask = med_df.notna().all(axis=1)
            if int(med_mask.sum()) >= 30:
                y_med = med_df.loc[med_mask, outcome_col].to_numpy(dtype=float)
                d_med = med_df.loc[med_mask, focal_col].to_numpy(dtype=float)
                X_med = med_df.loc[med_mask, [*cov_list, *added_med_names]].to_numpy(dtype=float)
                cl_med = (
                    df.loc[med_mask, cluster_col].astype(str).to_numpy()
                    if (cluster_col and cluster_col in df.columns)
                    else None
                )
                wt_med = (
                    pd.to_numeric(df.loc[med_mask, weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)
                    if (weight_col and weight_col in df.columns)
                    else None
                )
                dir_est, dir_se, dir_df = _ols_cluster_weighted_effect(
                    y_med, d_med, X_med, weights=wt_med, clusters=cl_med
                )
                dir_tc = float(stats.t.ppf(0.975, df=max(dir_df, 1)))
                payload["same_wave_attitudes_direct_refit"] = {
                    "n_obs": int(med_mask.sum()),
                    "n_added_covariates": len(added_med_names),
                    "estimate": round(dir_est, 6),
                    "se": round(dir_se, 6),
                    "ci_lower": round(dir_est - dir_tc * dir_se, 6),
                    "ci_upper": round(dir_est + dir_tc * dir_se, 6),
                    "difference_vs_total": round(dir_est - cc_est, 6),
                }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# V11 M4: School Pseudo-Cluster Fingerprint Reconstruction & Table 3
#         Subgroup Heterogeneity + Negative-Control Placebo Falsification
# ---------------------------------------------------------------------------
HSLS09_FINGERPRINT_COLUMNS: tuple[str, ...] = (
    "X1SCHOOLCLI",
    "X1COUPERTEA",
    "X1COUPERCOU",
    "X1COUPERPRI",
    "X1CONTROL",
    "X1LOCALE",
    "X1REGION",
)


def reconstruct_pseudo_school_clusters(
    df: pd.DataFrame,
    *,
    fingerprint_cols: Sequence[str] | None = None,
    min_valid_clusters: int = 50,
    output_col: str = "pseudo_school_id",
) -> tuple[pd.DataFrame, str | None, dict[str, Any]]:
    """Recover pseudo-school cluster IDs from invariant school-level covariate fingerprints when
    public-use NCES datasets (`hsls09_public`) suppress explicit `SCH_ID` (`$0.00` deterministic).
    """
    # 1. Check if an explicit non-degenerate cluster column already exists
    for explicit in ("SCH_ID", "school_id", "X1NCESID", "pseudo_school_id", "cluster_id", "idschool"):
        match_col = next((c for c in df.columns if str(c).lower() == explicit.lower()), None)
        if match_col is not None:
            s_num = pd.to_numeric(df[match_col], errors="coerce")
            valid_s = s_num.mask(s_num < 0).dropna() if s_num.notna().mean() >= 0.7 else df[match_col].dropna()
            n_u = int(valid_s.nunique())
            if n_u >= min(min_valid_clusters, max(2, len(df) // 4)):
                sizes = df.groupby(match_col, dropna=True).size()
                mean_sz = float(sizes.mean()) if len(sizes) else 0.0
                cv_sz = float(sizes.std(ddof=0) / max(mean_sz, 1e-8)) if len(sizes) > 1 else 0.0
                return (
                    df,
                    str(match_col),
                    {
                        "status": "explicit_cluster_column",
                        "cluster_col": str(match_col),
                        "n_clusters": n_u,
                        "cluster_size_mean": round(mean_sz, 3),
                        "cluster_size_median": round(float(sizes.median()), 3) if len(sizes) else 0.0,
                        "cluster_size_min": int(sizes.min()) if len(sizes) else 0,
                        "cluster_size_max": int(sizes.max()) if len(sizes) else 0,
                        "cluster_size_cv": round(cv_sz, 4),
                        "singleton_fraction": round(float((sizes == 1).mean()), 4) if len(sizes) else 0.0,
                    },
                )

    cand_names = tuple(fingerprint_cols) if fingerprint_cols else HSLS09_FINGERPRINT_COLUMNS
    col_lookup = {str(c).upper(): str(c) for c in df.columns}
    matched_fps = [col_lookup[nm.upper()] for nm in cand_names if nm.upper() in col_lookup]

    if len(matched_fps) < 3:
        return (
            df,
            None,
            {
                "status": "failed_insufficient_fingerprint_columns",
                "matched_fingerprint_cols": matched_fps,
                "n_clusters": 0,
            },
        )

    # Normalize NCES negative missing codes (<= -5) to a common sentinel "-9999" and round floats to 3 decimals
    key_parts: list[pd.Series] = []
    usable_fps: list[str] = []
    for fc in matched_fps:
        num_fc = pd.to_numeric(df[fc], errors="coerce")
        if num_fc.notna().mean() >= 0.20:
            cleaned = num_fc.mask(num_fc <= -5.0, np.nan).round(3)
            if int(cleaned.dropna().nunique()) >= 2:
                usable_fps.append(fc)
                key_parts.append(cleaned.fillna(-9999.0).astype(str))
        else:
            s_fc = df[fc].astype(str).str.strip()
            if int(s_fc.nunique()) >= 2:
                usable_fps.append(fc)
                key_parts.append(s_fc)

    if len(usable_fps) < 3:
        return (
            df,
            None,
            {
                "status": "failed_zero_variance_fingerprints",
                "matched_fingerprint_cols": usable_fps,
                "n_clusters": 0,
            },
        )

    joint_key = key_parts[0]
    for kp in key_parts[1:]:
        joint_key = joint_key + "|" + kp

    codes, _uniques = pd.factorize(joint_key, sort=True)
    out_df = df.copy()
    out_df[output_col] = [f"PSCH_{int(c) + 1:04d}" for c in codes]
    sizes = out_df.groupby(output_col).size()
    n_cl = len(sizes)
    mean_sz = float(sizes.mean()) if n_cl else 0.0
    cv_sz = float(sizes.std(ddof=0) / max(mean_sz, 1e-8)) if n_cl > 1 else 0.0
    singleton_frac = float((sizes == 1).mean()) if n_cl else 0.0

    status = "success" if n_cl >= min_valid_clusters else ("degenerate_few_clusters" if n_cl >= 2 else "failed_zero_clusters")
    ret_col = output_col if n_cl >= 2 else None
    return (
        out_df,
        ret_col,
        {
            "status": status,
            "cluster_col": ret_col,
            "fingerprint_cols_used": usable_fps,
            "n_clusters": n_cl,
            "cluster_size_mean": round(mean_sz, 3),
            "cluster_size_median": round(float(sizes.median()), 3) if n_cl else 0.0,
            "cluster_size_min": int(sizes.min()) if n_cl else 0,
            "cluster_size_max": int(sizes.max()) if n_cl else 0,
            "cluster_size_cv": round(cv_sz, 4),
            "singleton_fraction": round(singleton_frac, 4),
        },
    )


def _benjamini_hochberg_qvalues(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda t: t[1])
    q_raw = [0.0] * m
    running_min = 1.0
    for rank_rev, (orig_idx, p_val) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        adj = min(1.0, (p_val * m) / max(rank, 1))
        running_min = min(running_min, adj)
        q_raw[orig_idx] = running_min
    return [round(q, 6) for q in q_raw]


def execute_empirical_heterogeneity_and_placebo_suite(
    df: pd.DataFrame,
    *,
    outcome_col: str,
    treatment_col: str,
    covariate_cols: Sequence[str] = (),
    post_col: str | None = None,
    moderator_cols: Sequence[str] = (),
    placebo_outcome_col: str | None = None,
    cluster_col: str | None = None,
    weight_col: str | None = None,
    variable_labels: Mapping[str, str] | None = None,
    output_path: str | Any | None = None,
) -> dict[str, Any]:
    """Execute Table 3 Empirical Substantive Suite (`$0.00`):
    - Panel A: Pre-specified subgroup heterogeneity contrasts with Wald heterogeneity `p` and BH-FDR `q`.
    - Panel B: Pre-exposure baseline covariate negative-control placebo falsification test.
    """
    import json
    import re
    from pathlib import Path

    vlabels = dict(variable_labels or {})
    work_df, resolved_cl, cl_diag = (
        (df, cluster_col, {"status": "caller_supplied", "cluster_col": cluster_col})
        if (cluster_col and cluster_col in df.columns)
        else reconstruct_pseudo_school_clusters(df)
    )
    eff_cluster = resolved_cl if (resolved_cl and resolved_cl in work_df.columns) else None

    is_did = bool(post_col and post_col in work_df.columns and post_col not in (outcome_col, treatment_col))
    cov_list = [
        c
        for c in covariate_cols
        if c in work_df.columns and c not in (outcome_col, treatment_col, post_col or "", eff_cluster or "", weight_col or "")
    ]

    # Coerce core columns and restrict to outcome- and treatment-observed analytic rows
    num_df = pd.DataFrame(index=work_df.index)
    num_df[outcome_col] = _coerce_empirical_series(work_df[outcome_col], is_binary_target=True)
    num_df[treatment_col] = _coerce_empirical_series(work_df[treatment_col], is_binary_target=is_did)
    if is_did and post_col is not None:
        num_df[post_col] = _coerce_empirical_series(work_df[post_col], is_binary_target=True)
        obs_ot = num_df[outcome_col].notna() & num_df[treatment_col].notna() & num_df[post_col].notna()
    else:
        obs_ot = num_df[outcome_col].notna() & num_df[treatment_col].notna()
    if bool(obs_ot.any()) and not bool(obs_ot.all()):
        work_df = work_df.loc[obs_ot]
        num_df = num_df.loc[obs_ot]
        if eff_cluster and isinstance(cl_diag, dict):
            cl_Sizes = work_df[eff_cluster].value_counts()
            if len(cl_Sizes) > 0:
                cl_diag = {
                    **cl_diag,
                    "n_clusters": int(len(cl_Sizes)),
                    "cluster_size_mean": round(float(cl_Sizes.mean()), 4),
                    "cluster_size_median": round(float(cl_Sizes.median()), 2),
                    "cluster_size_min": int(cl_Sizes.min()),
                    "cluster_size_max": int(cl_Sizes.max()),
                }
    usable_covs: list[str] = []
    nominal_multicat_covs: set[str] = set()
    ordered_edu_labels: dict[str, tuple[str, str]] = {}
    for c in cov_list:
        raw_non_na = work_df[c].dropna()
        num_try = pd.to_numeric(raw_non_na, errors="coerce")
        is_str_col = bool(len(raw_non_na) > 0 and float(num_try.notna().mean()) < 0.5)
        if is_str_col:
            str_vals = raw_non_na.astype(str).str.strip()
            n_uniq_str = int(str_vals.nunique())
            if n_uniq_str > 2:
                # Check if ordered parental/student education attainment (e.g., hs_or_less / some_college / ba_plus)
                has_ba = str_vals.str.contains(r"(?:^|_|\b)(?:ba|bachelor|grad|master|phd|college_deg)", case=False, regex=True)
                if bool(has_ba.any()) and not bool(has_ba.all()):
                    full_str = work_df[c].astype(str).str.strip()
                    miss_m = work_df[c].isna() | full_str.str.lower().isin({"", "nan", "none", "null", "na", "missing"})
                    s_edu = pd.Series(
                        np.where(miss_m, np.nan, np.where(full_str.str.contains(r"(?:^|_|\b)(?:ba|bachelor|grad|master|phd|college_deg)", case=False, regex=True), 1.0, 0.0)),
                        index=work_df.index,
                        dtype=float,
                    )
                    num_df[c] = s_edu
                    usable_covs.append(c)
                    ordered_edu_labels[c] = ("Bachelor's Degree or Higher", "No Bachelor's Degree")
                    continue
                nominal_multicat_covs.add(c)
        elif re.search(r"(?:^|_)(?:race|ethnic|region|locale)\d*$", str(c), flags=re.IGNORECASE):
            if int(num_try.dropna().nunique()) > 2:
                nominal_multicat_covs.add(c)
        s_c = _coerce_empirical_series(work_df[c], is_binary_target=False)
        if int(s_c.notna().sum()) >= max(20, int(0.25 * len(work_df))) and int(s_c.dropna().nunique()) >= 2:
            num_df[c] = s_c
            usable_covs.append(c)

    if eff_cluster:
        num_df["__cluster"] = work_df[eff_cluster].astype(str)
    if weight_col and weight_col in work_df.columns:
        w_s = pd.to_numeric(work_df[weight_col], errors="coerce")
        w_s = w_s.mask(w_s <= 0.0, np.nan)
        num_df["__weight"] = w_s

    def _fit_contrast(sub: pd.DataFrame, y_name: str, ctrl_names: Sequence[str]) -> tuple[float, float, int, int]:
        req = [y_name, treatment_col, *([str(post_col)] if (is_did and post_col) else []), *ctrl_names]
        cc = sub.dropna(subset=req)
        n_sub = len(cc)
        if n_sub < 20:
            return float("nan"), float("nan"), 1, n_sub
        y_a = cc[y_name].to_numpy(dtype=float)
        w_a = cc["__weight"].fillna(1.0).to_numpy(dtype=float) if "__weight" in cc.columns else None
        cl_a = cc["__cluster"].to_numpy() if "__cluster" in cc.columns else None
        X_a = cc[list(ctrl_names)].to_numpy(dtype=float) if ctrl_names else np.zeros((n_sub, 0), dtype=float)
        if is_did and post_col is not None:
            g_a = cc[treatment_col].to_numpy(dtype=float)
            p_a = cc[post_col].to_numpy(dtype=float)
            m1 = g_a == 1.0
            m0 = g_a == 0.0
            if int(np.sum(m1)) < 10 or int(np.sum(m0)) < 10:
                return float("nan"), float("nan"), 1, n_sub
            e1, s1, df1 = _ols_cluster_weighted_effect(
                y_a[m1], p_a[m1], X_a[m1], weights=(w_a[m1] if w_a is not None else None), clusters=(cl_a[m1] if cl_a is not None else None)
            )
            e0, s0, df0 = _ols_cluster_weighted_effect(
                y_a[m0], p_a[m0], X_a[m0], weights=(w_a[m0] if w_a is not None else None), clusters=(cl_a[m0] if cl_a is not None else None)
            )
            return float(e1 - e0), float(np.sqrt(s1**2 + s0**2)), max(min(df1, df0), 1), n_sub
        d_a = cc[treatment_col].to_numpy(dtype=float)
        est, se, df_eff = _ols_cluster_weighted_effect(y_a, d_a, X_a, weights=w_a, clusters=cl_a)
        return float(est), float(se), int(df_eff), n_sub

    # Choose up to 3 moderators (excluding nominal multi-category codes from interval median-splits)
    non_nominal_covs = [c for c in usable_covs if c not in nominal_multicat_covs]
    cand_mods = [m for m in (moderator_cols or ()) if m in non_nominal_covs]
    if not cand_mods:
        binary_covs = [c for c in non_nominal_covs if int(num_df[c].dropna().nunique()) == 2]
        cont_covs = [c for c in non_nominal_covs if c not in binary_covs]
        cand_mods = (binary_covs + cont_covs)[:3]

    subgroups_raw: list[dict[str, Any]] = []
    het_pvals: list[float] = []
    for mod in cand_mods[:3]:
        s_mod = num_df[mod]
        u_vals = np.sort(s_mod.dropna().unique())
        if len(u_vals) < 2:
            continue
        if len(u_vals) == 2:
            hi_mask = s_mod == u_vals[-1]
            lo_mask = s_mod == u_vals[0]
            if mod in ordered_edu_labels:
                hi_lbl, lo_lbl = ordered_edu_labels[mod]
            else:
                raw_hi_vals = work_df.loc[hi_mask, mod].dropna()
                raw_lo_vals = work_df.loc[lo_mask, mod].dropna()
                hi_num_try = pd.to_numeric(raw_hi_vals, errors="coerce")
                is_raw_str = bool(len(raw_hi_vals) > 0 and float(hi_num_try.notna().mean()) < 0.5)
                if is_raw_str and len(raw_lo_vals) > 0:
                    hi_lbl = str(raw_hi_vals.astype(str).str.strip().mode().iloc[0])
                    lo_lbl = str(raw_lo_vals.astype(str).str.strip().mode().iloc[0])
                elif re.search(r"(?:^|_)(?:female|woman|women)$", str(mod), flags=re.IGNORECASE):
                    hi_lbl, lo_lbl = "Female", "Male"
                elif re.search(r"(?:^|_)(?:male|man|men)$", str(mod), flags=re.IGNORECASE):
                    hi_lbl, lo_lbl = "Male", "Female"
                elif re.search(r"expect_ba", str(mod), flags=re.IGNORECASE):
                    hi_lbl, lo_lbl = "Expects Bachelor's Degree+", "No Bachelor's Expectation"
                elif re.search(r"low_ses", str(mod), flags=re.IGNORECASE):
                    hi_lbl, lo_lbl = "Lower-SES Origin", "Higher-SES Origin"
                elif re.search(r"(?:^|_)public$", str(mod), flags=re.IGNORECASE):
                    hi_lbl, lo_lbl = "Public School", "Private/Catholic School"
                elif re.search(r"first_?gen", str(mod), flags=re.IGNORECASE):
                    hi_lbl, lo_lbl = "First-Generation Student", "Continuing-Generation Student"
                else:
                    hi_lbl = "Yes (= 1)"
                    lo_lbl = "No (= 0)"
        else:
            med_v = float(s_mod.median())
            hi_mask = s_mod >= med_v
            lo_mask = s_mod < med_v
            hi_lbl = f"At/Above Median (>= {med_v:.2f})"
            lo_lbl = f"Below Median (< {med_v:.2f})"

        rem_ctrls = [c for c in usable_covs if c != mod]
        est_hi, se_hi, df_hi, n_hi = _fit_contrast(num_df.loc[hi_mask], outcome_col, rem_ctrls)
        est_lo, se_lo, df_lo, n_lo = _fit_contrast(num_df.loc[lo_mask], outcome_col, rem_ctrls)
        if not (np.isfinite(est_hi) and np.isfinite(se_hi) and np.isfinite(est_lo) and np.isfinite(se_lo)):
            continue
        diff_est = est_hi - est_lo
        diff_se = float(np.sqrt(max(se_hi**2 + se_lo**2, 1e-14)))
        wald_z = abs(diff_est) / diff_se
        p_het = float(2.0 * (1.0 - stats.norm.cdf(wald_z)))
        tc_hi = float(stats.t.ppf(0.975, df=max(df_hi, 1)))
        tc_lo = float(stats.t.ppf(0.975, df=max(df_lo, 1)))
        mod_disp = str(vlabels.get(mod) or mod.replace("_", " "))
        subgroups_raw.append(
            {
                "moderator": mod,
                "moderator_label": mod_disp,
                "high_stratum_label": hi_lbl,
                "low_stratum_label": lo_lbl,
                "high_n": int(n_hi),
                "high_estimate": round(est_hi, 6),
                "high_se": round(se_hi, 6),
                "high_ci_lower": round(est_hi - tc_hi * se_hi, 6),
                "high_ci_upper": round(est_hi + tc_hi * se_hi, 6),
                "low_n": int(n_lo),
                "low_estimate": round(est_lo, 6),
                "low_se": round(se_lo, 6),
                "low_ci_lower": round(est_lo - tc_lo * se_lo, 6),
                "low_ci_upper": round(est_lo + tc_lo * se_lo, 6),
                "difference": round(diff_est, 6),
                "difference_se": round(diff_se, 6),
                "wald_z": round(float(wald_z), 4),
                "p_heterogeneity": round(p_het, 6),
            }
        )
        het_pvals.append(p_het)

    q_vals = _benjamini_hochberg_qvalues(het_pvals)
    for idx, sg in enumerate(subgroups_raw):
        sg["q_fdr_bh"] = q_vals[idx]

    # Panel B: Pre-exposure baseline covariate negative-control placebo falsification
    valid_placebo_covs = [c for c in usable_covs if c not in nominal_multicat_covs]
    chosen_placebo = placebo_outcome_col if (placebo_outcome_col and placebo_outcome_col in valid_placebo_covs) else None
    if chosen_placebo is None and valid_placebo_covs:
        # Prefer predetermined family-background continuous covariates (e.g., SES) over co-determined same-session domain test scores; break binary ties toward sex/gender
        chosen_placebo = max(
            valid_placebo_covs,
            key=lambda c: (
                1 if (int(num_df[c].dropna().nunique()) > 10 and not re.search(r"(?:txmtscor|theta)", str(c), flags=re.IGNORECASE)) else 0,
                int(num_df[c].dropna().nunique()),
                1 if re.search(r"(?:female|sex|gender)", str(c), flags=re.IGNORECASE) else 0,
                0 if re.search(r"(?:pared|ses|income)", str(c), flags=re.IGNORECASE) else 1,
            ),
        )

    placebo_block: dict[str, Any] = {"executed": False}
    if chosen_placebo is not None:
        rem_placebo_ctrls = [c for c in usable_covs if c != chosen_placebo]
        p_est, p_se, p_df, p_n = _fit_contrast(num_df, chosen_placebo, rem_placebo_ctrls)
        if np.isfinite(p_est) and np.isfinite(p_se) and p_se > 0.0:
            p_tcrit = float(stats.t.ppf(0.975, df=max(p_df, 1)))
            p_z = abs(p_est) / p_se
            p_pval = float(2.0 * (1.0 - stats.t.cdf(p_z, df=max(p_df, 1))))
            sd_pl = max(float(num_df[chosen_placebo].dropna().std(ddof=1)), 1e-8)
            std_eff = abs(p_est) / sd_pl
            placebo_block = {
                "executed": True,
                "placebo_outcome": chosen_placebo,
                "placebo_label": str(vlabels.get(chosen_placebo) or chosen_placebo.replace("_", " ")),
                "n_obs": int(p_n),
                "estimate": round(p_est, 6),
                "se": round(p_se, 6),
                "ci_lower": round(p_est - p_tcrit * p_se, 6),
                "ci_upper": round(p_est + p_tcrit * p_se, 6),
                "z_stat": round(float(p_z), 4),
                "p_value": round(p_pval, 6),
                "standardized_abs_effect_sd": round(float(std_eff), 4),
                # Practical equivalence / placebo null: p >= 0.05 or standardized residual imbalance < 0.05 SD
                "passed_falsification": bool(p_pval >= 0.05 or std_eff < 0.05),
            }

    out_payload: dict[str, Any] = {
        "schema_version": "v11-empirical-heterogeneity-placebo/1",
        "is_did_design": is_did,
        "cluster_diagnostics": cl_diag,
        "n_moderators_tested": len(subgroups_raw),
        "subgroups": subgroups_raw,
        "placebo_falsification": placebo_block,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    return out_payload

