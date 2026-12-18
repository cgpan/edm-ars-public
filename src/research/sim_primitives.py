"""Deterministic Monte Carlo simulation primitives & Morris et al. (2019) MCSE calculators.

Provides tested, fast vectorized building blocks that autonomously generated
simulation scripts (`generated_sim.py`) and benchmark studies can import directly,
eliminating hand-rolled MCSE bugs, broken variance formulas, and logistic
prevalence/missingness miscalibration.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from src.research.v7_bridge import SimulationCellResult, SimulationContractError


def _jackknife_se(stat_fn: Any, arrays: Sequence[np.ndarray]) -> float:
    """Compute leave-one-out jackknife standard error over aligned 1-D arrays."""
    n = int(len(arrays[0]))
    if n < 3:
        return 0.0
    loo_vals = np.empty(n, dtype=float)
    idx_all = np.arange(n)
    for i in range(n):
        mask = idx_all != i
        loo_vals[i] = float(stat_fn(*[a[mask] for a in arrays]))
    mean_loo = float(np.mean(loo_vals))
    var_jk = ((n - 1.0) / n) * float(np.sum((loo_vals - mean_loo) ** 2))
    return math.sqrt(max(var_jk, 0.0))


def _fast_jackknife_rmse_mcse(sq_errors: np.ndarray) -> float:
    """O(R) exact leave-one-out jackknife MCSE for RMSE = sqrt(mean(sq_errors))."""
    n = int(len(sq_errors))
    if n < 3:
        return 0.0
    total_sq = float(np.sum(sq_errors))
    loo_mse = np.maximum((total_sq - sq_errors) / (n - 1.0), 0.0)
    loo_rmse = np.sqrt(loo_mse)
    mean_loo = float(np.mean(loo_rmse))
    var_jk = ((n - 1.0) / n) * float(np.sum((loo_rmse - mean_loo) ** 2))
    return math.sqrt(max(var_jk, 0.0))


def compute_cell_metrics_with_mcse(
    estimates: Sequence[float] | np.ndarray,
    model_ses: Sequence[float] | np.ndarray,
    true_estimand: float | Sequence[float] | np.ndarray,
    *,
    dgp_id: str = "cell",
    dgp_label: str = "",
    method: str = "method",
    nominal_coverage: float = 0.95,
    total_replications: int | None = None,
    ci_lowers: Sequence[float] | np.ndarray | None = None,
    ci_uppers: Sequence[float] | np.ndarray | None = None,
) -> SimulationCellResult:
    """Compute exact Morris, White, & Crowther (2019) cell metrics and MCSEs.

    Automatically separates converged finite replicates (`isfinite(est) & isfinite(se) & (se >= 0)`)
    from non-converged replicates and computes:
    - Bias & MCSE(Bias) = S_theta / sqrt(R_conv)
    - Empirical SE & MCSE(EmpSE) = S_theta / sqrt(2 * (R_conv - 1))
    - RMSE & exact O(R) leave-one-out jackknife MCSE(RMSE)
    - Mean model SE
    - Empirical CI coverage (using explicit Satterthwaite/design `[ci_lowers, ci_uppers]` when supplied,
      else symmetric normal intervals) & binomial MCSE(Cov) = sqrt(Cov * (1 - Cov) / R_conv)
    - Convergence rate & non-converged count.
    """
    est_arr = np.asarray(estimates, dtype=float).ravel()
    se_arr = np.asarray(model_ses, dtype=float).ravel()
    if est_arr.shape != se_arr.shape:
        raise ValueError(
            f"estimates shape {est_arr.shape} != model_ses shape {se_arr.shape} for {dgp_id}/{method}"
        )
    theta_arr_raw = np.asarray(true_estimand, dtype=float)
    is_vec_theta = theta_arr_raw.ndim >= 1 and theta_arr_raw.size == est_arr.size
    theta_vec = theta_arr_raw.ravel() if is_vec_theta else np.full_like(est_arr, float(theta_arr_raw.ravel()[0]))

    ci_lo_arr = np.asarray(ci_lowers, dtype=float).ravel() if ci_lowers is not None else None
    ci_hi_arr = np.asarray(ci_uppers, dtype=float).ravel() if ci_uppers is not None else None

    total_r = int(total_replications if total_replications is not None else len(est_arr))
    if total_r < 1:
        raise SimulationContractError(f"{dgp_id}/{method}: total_replications must be >= 1")

    valid = np.isfinite(est_arr) & np.isfinite(se_arr) & (se_arr >= 0.0) & np.isfinite(theta_vec)
    if ci_lo_arr is not None and ci_hi_arr is not None and len(ci_lo_arr) == len(est_arr) and len(ci_hi_arr) == len(est_arr):
        valid = valid & np.isfinite(ci_lo_arr) & np.isfinite(ci_hi_arr)
    else:
        ci_lo_arr = None
        ci_hi_arr = None

    est_c = est_arr[valid]
    se_c = se_arr[valid]
    theta_c = theta_vec[valid]
    r_conv = int(len(est_c))
    non_conv = max(0, total_r - r_conv)
    conv_rate = float(r_conv) / float(total_r)
    if r_conv < 1:
        raise SimulationContractError(
            f"{dgp_id}/{method}: zero converged replications out of {total_r}"
        )

    theta = float(np.mean(theta_c))
    errors = est_c - theta_c
    bias = float(np.mean(errors))
    emp_var = float(np.var(errors if is_vec_theta else est_c, ddof=1)) if r_conv > 1 else 0.0
    emp_se = math.sqrt(max(emp_var, 0.0))
    bias_mcse = emp_se / math.sqrt(r_conv)
    emp_se_mcse = emp_se / math.sqrt(2.0 * max(r_conv - 1, 1))

    sq_err = errors ** 2
    mse = float(np.mean(sq_err))
    rmse = math.sqrt(max(mse, 0.0))
    if r_conv >= 3:
        rmse_mcse = _fast_jackknife_rmse_mcse(sq_err)
    elif r_conv == 2 and rmse > 0.0:
        mse_var = float(np.var(sq_err, ddof=1)) / r_conv
        rmse_mcse = math.sqrt(max(mse_var, 0.0)) / (2.0 * rmse)
    else:
        rmse_mcse = 0.0

    model_se_mean = float(np.mean(se_c))
    if ci_lo_arr is not None and ci_hi_arr is not None:
        covered = (ci_lo_arr[valid] <= theta_c) & (theta_c <= ci_hi_arr[valid])
    else:
        alpha = 1.0 - float(nominal_coverage)
        z_crit = float(norm.ppf(1.0 - alpha / 2.0))
        covered = (est_c - z_crit * se_c <= theta_c) & (theta_c <= est_c + z_crit * se_c)
    cov = float(np.mean(covered))
    cov_mcse = math.sqrt(max(cov * (1.0 - cov), 0.0) / r_conv)

    return SimulationCellResult(
        dgp_id=str(dgp_id),
        dgp_label=str(dgp_label or dgp_id),
        method=str(method),
        replications=r_conv,
        true_estimand=theta,
        bias=bias,
        bias_mcse=bias_mcse,
        rmse=rmse,
        rmse_mcse=rmse_mcse,
        empirical_se=emp_se,
        empirical_se_mcse=emp_se_mcse,
        model_se_mean=model_se_mean,
        coverage=cov,
        coverage_mcse=cov_mcse,
        nominal_coverage=float(nominal_coverage),
        convergence_rate=conv_rate,
        non_converged_count=non_conv,
    )


def compute_conformal_cell_metrics_with_mcse(
    replicate_coverages: Sequence[float] | np.ndarray,
    replicate_widths: Sequence[float] | np.ndarray,
    *,
    target_coverage: float = 0.95,
    dgp_id: str = "cell",
    dgp_label: str = "",
    method: str = "method",
    total_replications: int | None = None,
) -> SimulationCellResult:
    """Compute Morris et al. (2019) cell metrics for prediction-interval / conformal studies.

    In conformal / predictive-interval studies, each replication r yields an empirical
    test-set predictive coverage rate ``c_r in [0, 1]`` and mean interval width ``w_r > 0``:
    - ``coverage`` = mean(c_r), ``coverage_mcse`` = std(c_r, ddof=1) / sqrt(R_conv)
    - ``bias`` = mean(c_r - target_coverage), ``rmse`` = sqrt(mean((c_r - target_coverage)^2))
    - ``model_se_mean`` = mean(w_r) (mean prediction-interval width).
    """
    cov_arr = np.asarray(replicate_coverages, dtype=float).ravel()
    wid_arr = np.asarray(replicate_widths, dtype=float).ravel()
    if cov_arr.shape != wid_arr.shape:
        raise ValueError(
            f"replicate_coverages shape {cov_arr.shape} != replicate_widths shape {wid_arr.shape}"
        )
    total_r = int(total_replications if total_replications is not None else len(cov_arr))
    valid = np.isfinite(cov_arr) & np.isfinite(wid_arr) & (wid_arr >= 0.0)
    c_c = cov_arr[valid]
    w_c = wid_arr[valid]
    r_conv = int(len(c_c))
    if r_conv < 1:
        raise SimulationContractError(f"{dgp_id}/{method}: zero valid conformal replications")

    target = float(target_coverage)
    errors = c_c - target
    bias = float(np.mean(errors))
    emp_se = math.sqrt(max(float(np.var(c_c, ddof=1)) if r_conv > 1 else 0.0, 0.0))
    emp_se_mcse = emp_se / math.sqrt(2.0 * max(r_conv - 1, 1))
    sq_err = errors ** 2
    rmse = math.sqrt(max(float(np.mean(sq_err)), 0.0))
    rmse_mcse = _fast_jackknife_rmse_mcse(sq_err) if r_conv >= 3 else 0.0
    cov_mean = float(np.mean(c_c))
    binom_mcse = math.sqrt(max(cov_mean * (1.0 - cov_mean), 0.0) / float(r_conv))
    bias_mcse = binom_mcse
    cov_mcse = binom_mcse
    width_mean = float(np.mean(w_c))

    return SimulationCellResult(
        dgp_id=str(dgp_id),
        dgp_label=str(dgp_label or dgp_id),
        method=str(method),
        replications=r_conv,
        true_estimand=target,
        bias=bias,
        bias_mcse=bias_mcse,
        rmse=rmse,
        rmse_mcse=rmse_mcse,
        empirical_se=emp_se,
        empirical_se_mcse=emp_se_mcse,
        model_se_mean=width_mean,
        coverage=cov_mean,
        coverage_mcse=cov_mcse,
        nominal_coverage=target,
        convergence_rate=float(r_conv) / float(total_r),
        non_converged_count=max(0, total_r - r_conv),
    )


def compute_pairwise_contrasts(
    estimates_by_method: Mapping[str, Sequence[float] | np.ndarray],
    true_estimand: float,
    *,
    model_ses_by_method: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    nominal_coverage: float = 0.95,
    dgp_id: str = "cell",
) -> dict[str, Any]:
    """Compute paired replicate-level differences & paired MCSEs (Morris et al., 2019, Sec 5.3).

    Uses common-random-number replicate pairing across competing methods in the same DGP cell
    to compute exact paired differences (`delta_bias`, `delta_abs_bias`, `delta_mse`,
    `delta_rmse`, and optional `delta_coverage`) with paired MCSEs and `exceeds_2x_mcse` flags.
    """
    methods = list(estimates_by_method.keys())
    est_arrays = {m: np.asarray(estimates_by_method[m], dtype=float).ravel() for m in methods}
    se_arrays = (
        {m: np.asarray(model_ses_by_method[m], dtype=float).ravel() for m in model_ses_by_method}
        if model_ses_by_method is not None
        else {}
    )
    theta = float(true_estimand)
    z_crit = float(norm.ppf(1.0 - (1.0 - float(nominal_coverage)) / 2.0))

    contrasts: list[dict[str, Any]] = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            ma, mb = methods[i], methods[j]
            ea, eb = est_arrays[ma], est_arrays[mb]
            if ea.shape != eb.shape:
                raise ValueError(f"Replicate array length mismatch between {ma} and {mb}")
            valid = np.isfinite(ea) & np.isfinite(eb)
            has_se = ma in se_arrays and mb in se_arrays
            if has_se:
                valid = valid & np.isfinite(se_arrays[ma]) & np.isfinite(se_arrays[mb])
            ea_c, eb_c = ea[valid], eb[valid]
            n_pair = int(len(ea_c))
            if n_pair < 2:
                continue

            err_a = ea_c - theta
            err_b = eb_c - theta

            # 1. Paired signed bias difference: (est_A - theta) - (est_B - theta) = est_A - est_B
            d_bias_r = ea_c - eb_c
            delta_bias = float(np.mean(d_bias_r))
            mcse_delta_bias = float(np.std(d_bias_r, ddof=1)) / math.sqrt(n_pair)

            # 2. Paired |Bias| difference via O(R) leave-one-out jackknife
            abs_bias_a = abs(float(np.mean(err_a)))
            abs_bias_b = abs(float(np.mean(err_b)))
            delta_abs_bias = abs_bias_a - abs_bias_b
            if n_pair >= 3:
                sum_a, sum_b = float(np.sum(err_a)), float(np.sum(err_b))
                loo_d_abs = np.abs((sum_a - err_a) / (n_pair - 1.0)) - np.abs(
                    (sum_b - err_b) / (n_pair - 1.0)
                )
                m_loo = float(np.mean(loo_d_abs))
                mcse_delta_abs_bias = math.sqrt(
                    max(((n_pair - 1.0) / n_pair) * float(np.sum((loo_d_abs - m_loo) ** 2)), 0.0)
                )
            else:
                mcse_delta_abs_bias = mcse_delta_bias

            # 3. Paired MSE difference
            sq_a = err_a ** 2
            sq_b = err_b ** 2
            d_mse_r = sq_a - sq_b
            delta_mse = float(np.mean(d_mse_r))
            mcse_delta_mse = float(np.std(d_mse_r, ddof=1)) / math.sqrt(n_pair)

            # 4. Paired RMSE difference via O(R) leave-one-out jackknife
            rmse_a = math.sqrt(max(float(np.mean(sq_a)), 0.0))
            rmse_b = math.sqrt(max(float(np.mean(sq_b)), 0.0))
            delta_rmse = rmse_a - rmse_b
            if n_pair >= 3:
                tot_sq_a, tot_sq_b = float(np.sum(sq_a)), float(np.sum(sq_b))
                loo_rmse_diff = np.sqrt(np.maximum((tot_sq_a - sq_a) / (n_pair - 1.0), 0.0)) - np.sqrt(
                    np.maximum((tot_sq_b - sq_b) / (n_pair - 1.0), 0.0)
                )
                m_rloo = float(np.mean(loo_rmse_diff))
                mcse_delta_rmse = math.sqrt(
                    max(((n_pair - 1.0) / n_pair) * float(np.sum((loo_rmse_diff - m_rloo) ** 2)), 0.0)
                )
            else:
                mcse_delta_rmse = 0.0

            def _winner(val_a: float, val_b: float, delta: float, mcse_d: float, lower_better: bool = True) -> tuple[bool, str]:
                sep = abs(delta) > 2.0 * mcse_d if mcse_d > 0.0 else (abs(delta) > 1e-12)
                if not sep:
                    return False, "indistinguishable_within_2mcse"
                if lower_better:
                    return True, (ma if val_a < val_b else mb)
                return True, (ma if val_a > val_b else mb)

            sep_abs, win_abs = _winner(abs_bias_a, abs_bias_b, delta_abs_bias, mcse_delta_abs_bias, True)
            sep_mse, win_mse = _winner(float(np.mean(sq_a)), float(np.mean(sq_b)), delta_mse, mcse_delta_mse, True)
            sep_rmse, win_rmse = _winner(rmse_a, rmse_b, delta_rmse, mcse_delta_rmse, True)

            rec: dict[str, Any] = {
                "dgp_id": dgp_id,
                "method_a": ma,
                "method_b": mb,
                "paired_replications": n_pair,
                "delta_bias": round(delta_bias, 6),
                "mcse_delta_bias": round(mcse_delta_bias, 6),
                "bias_exceeds_2x_mcse": bool(abs(delta_bias) > 2.0 * mcse_delta_bias),
                "delta_abs_bias": round(delta_abs_bias, 6),
                "mcse_delta_abs_bias": round(mcse_delta_abs_bias, 6),
                "abs_bias_exceeds_2x_mcse": sep_abs,
                "abs_bias_winner": win_abs,
                "delta_mse": round(delta_mse, 6),
                "mcse_delta_mse": round(mcse_delta_mse, 6),
                "mse_exceeds_2x_mcse": sep_mse,
                "mse_winner": win_mse,
                "delta_rmse": round(delta_rmse, 6),
                "mcse_delta_rmse": round(mcse_delta_rmse, 6),
                "rmse_exceeds_2x_mcse": sep_rmse,
                "rmse_winner": win_rmse,
            }

            if has_se:
                sa_c, sb_c = se_arrays[ma][valid], se_arrays[mb][valid]
                cov_a_r = ((ea_c - z_crit * sa_c <= theta) & (theta <= ea_c + z_crit * sa_c)).astype(float)
                cov_b_r = ((eb_c - z_crit * sb_c <= theta) & (theta <= eb_c + z_crit * sb_c)).astype(float)
                d_cov_r = cov_a_r - cov_b_r
                delta_cov = float(np.mean(d_cov_r))
                mcse_delta_cov = float(np.std(d_cov_r, ddof=1)) / math.sqrt(n_pair)
                cov_a, cov_b = float(np.mean(cov_a_r)), float(np.mean(cov_b_r))
                sep_cov = abs(delta_cov) > 2.0 * mcse_delta_cov if mcse_delta_cov > 0.0 else (abs(delta_cov) > 1e-12)
                if not sep_cov:
                    win_cov = "indistinguishable_within_2mcse"
                else:
                    win_cov = ma if abs(cov_a - nominal_coverage) < abs(cov_b - nominal_coverage) else mb
                rec.update(
                    {
                        "coverage_a": round(cov_a, 6),
                        "coverage_b": round(cov_b, 6),
                        "delta_coverage": round(delta_cov, 6),
                        "mcse_delta_coverage": round(mcse_delta_cov, 6),
                        "coverage_exceeds_2x_mcse": bool(sep_cov),
                        "coverage_winner": win_cov,
                    }
                )
            contrasts.append(rec)

    return {
        "dgp_id": dgp_id,
        "true_estimand": theta,
        "nominal_coverage": float(nominal_coverage),
        "n_methods": len(methods),
        "contrasts": contrasts,
    }


def calibrate_logistic_intercept(
    linear_predictor: Sequence[float] | np.ndarray,
    target_rate: float,
    *,
    tol: float = 1e-6,
    max_iter: int = 120,
) -> float:
    """Deterministic monotone bisection solver for logistic prevalence / missingness rates.

    Finds `alpha` such that `mean(expit(alpha + linear_predictor)) == target_rate` within `tol`.
    """
    rate = float(target_rate)
    if not (0.0 < rate < 1.0):
        raise ValueError(f"target_rate must lie strictly in (0, 1), got {rate}")
    eta = np.asarray(linear_predictor, dtype=float).ravel()
    if len(eta) == 0:
        raise ValueError("linear_predictor cannot be empty")

    lo, hi = -40.0, 40.0
    while float(np.mean(expit(lo + eta))) > rate:
        lo *= 2.0
    while float(np.mean(expit(hi + eta))) < rate:
        hi *= 2.0

    mid = 0.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cur = float(np.mean(expit(mid + eta)))
        if abs(cur - rate) <= tol:
            return float(mid)
        if cur < rate:
            lo = mid
        else:
            hi = mid
    return float(mid)


def cluster_robust_ols_se(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_id: Sequence[Any] | np.ndarray,
) -> np.ndarray:
    """CR1 Liang-Zeger finite-cluster sandwich standard errors for OLS `(G/(G-1) * (N-1)/(N-k))`."""
    X_arr = np.asarray(X, dtype=float)
    e_arr = np.asarray(residuals, dtype=float).ravel()
    cl_arr = np.asarray([str(x) for x in cluster_id], dtype=str)
    n_obs, k_params = X_arr.shape
    _, inv_idx = np.unique(cl_arr, return_inverse=True)
    n_clusters = int(inv_idx.max()) + 1 if n_obs > 0 else 0
    if n_clusters < 2:
        s2 = float(np.sum(e_arr ** 2)) / max(n_obs - k_params, 1)
        cov = s2 * np.linalg.pinv(X_arr.T @ X_arr)
        return np.sqrt(np.maximum(np.diag(cov), 0.0))

    scores = X_arr * e_arr[:, None]
    cluster_scores = np.zeros((n_clusters, k_params), dtype=float)
    np.add.at(cluster_scores, inv_idx, scores)
    meat = cluster_scores.T @ cluster_scores
    bread = np.linalg.pinv(X_arr.T @ X_arr)
    dof_scale = (n_clusters / (n_clusters - 1.0)) * ((n_obs - 1.0) / max(n_obs - k_params, 1.0))
    cov_cr1 = dof_scale * (bread @ meat @ bread)
    return np.sqrt(np.maximum(np.diag(cov_cr1), 0.0))


def generate_clustered_panel(
    rng: np.random.Generator,
    *,
    n_clusters: int = 50,
    cluster_size: int = 20,
    icc: float = 0.15,
    informative_cluster_size: float = 0.0,
    treatment_confounding: float = 0.5,
    true_ate: float = 0.5,
    target_treat_rate: float = 0.5,
) -> dict[str, Any]:
    """Generate a two-level clustered observational/experimental panel DGP."""
    if not (0.0 <= icc < 1.0):
        raise ValueError(f"icc must lie in [0, 1), got {icc}")
    u_j = rng.normal(0.0, 1.0, size=n_clusters)
    if abs(informative_cluster_size) > 1e-12:
        raw_sizes = np.round(cluster_size * np.exp(informative_cluster_size * u_j)).astype(int)
        sizes = np.clip(raw_sizes, 4, max(cluster_size * 4, 10))
    else:
        sizes = np.full(n_clusters, int(cluster_size), dtype=int)

    cluster_id = np.repeat(np.arange(n_clusters), sizes)
    n_total = int(len(cluster_id))
    u_obs = u_j[cluster_id]
    x1 = rng.normal(0.0, 1.0, size=n_total) + 0.3 * u_obs
    x2 = rng.normal(0.0, 1.0, size=n_total)

    eta_t = treatment_confounding * (0.7 * x1 + 0.3 * x2 + 0.6 * u_obs)
    alpha_t = calibrate_logistic_intercept(eta_t, target_treat_rate)
    p_true = expit(alpha_t + eta_t)
    treat = (rng.uniform(size=n_total) < p_true).astype(float)

    tau_sq = icc / max(1.0 - icc, 1e-8)
    sigma_u = math.sqrt(tau_sq)
    y0 = 0.6 * x1 - 0.3 * x2 + (sigma_u + 0.4 * treatment_confounding) * u_obs + rng.normal(0.0, 1.0, size=n_total)
    tau_i = float(true_ate) + 0.2 * informative_cluster_size * u_obs
    y = y0 + tau_i * treat

    return {
        "cluster_id": cluster_id,
        "cluster_sizes": sizes,
        "u_cluster": u_j,
        "X": np.column_stack([x1, x2]),
        "treat": treat,
        "y": y,
        "propensity_true": p_true,
        "true_ate": float(np.mean(tau_i)),
    }


def apply_missingness_mechanism(
    rng: np.random.Generator,
    y: Sequence[float] | np.ndarray,
    covariates: np.ndarray,
    *,
    mechanism: str = "MAR",
    target_missing_rate: float = 0.25,
    covariate_slope: float = 0.8,
    mnar_outcome_log_or: float = 0.9,
) -> dict[str, Any]:
    """Apply calibrated MCAR, MAR, or MNAR outcome missingness hitting `target_missing_rate`."""
    y_arr = np.asarray(y, dtype=float).ravel()
    X_arr = np.asarray(covariates, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    mech = mechanism.strip().upper()
    if mech not in {"MCAR", "MAR", "MNAR"}:
        raise ValueError(f"Unsupported mechanism {mechanism!r}; expected MCAR, MAR, or MNAR")

    if mech == "MCAR":
        eta_miss = np.zeros(len(y_arr), dtype=float)
    else:
        z_cov = (X_arr[:, 0] - float(np.mean(X_arr[:, 0]))) / max(float(np.std(X_arr[:, 0])), 1e-8)
        eta_miss = covariate_slope * z_cov
        if mech == "MNAR":
            z_y = (y_arr - float(np.mean(y_arr))) / max(float(np.std(y_arr)), 1e-8)
            eta_miss = eta_miss + mnar_outcome_log_or * z_y

    alpha_miss = calibrate_logistic_intercept(eta_miss, target_missing_rate)
    p_missing = expit(alpha_miss + eta_miss)
    is_missing = rng.uniform(size=len(y_arr)) < p_missing
    observed_mask = ~is_missing
    y_obs = y_arr.copy()
    y_obs[is_missing] = np.nan

    return {
        "mechanism": mech,
        "observed_mask": observed_mask,
        "y_obs": y_obs,
        "prob_observed_true": 1.0 - p_missing,
        "realized_missing_rate": float(np.mean(is_missing)),
        "intercept": alpha_miss,
    }


def generate_likert_irt_responses(
    rng: np.random.Generator,
    *,
    n_examinees: int = 500,
    n_items: int = 10,
    n_categories: int = 4,
    discriminations: Sequence[float] | np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
    group_mean_shift: float = 0.0,
    dif_items: Sequence[int] = (),
    dif_shift: float = 0.0,
) -> dict[str, Any]:
    """Generate polytomous Samejima Graded Response Model (GRM) Likert item responses (0..K-1)."""
    if n_categories < 2:
        raise ValueError("n_categories must be >= 2")
    group = (rng.uniform(size=n_examinees) >= 0.5).astype(int)
    theta = rng.normal(0.0, 1.0, size=n_examinees) + group_mean_shift * group

    if discriminations is None:
        a = np.linspace(1.0, 1.8, n_items)
    else:
        a = np.asarray(discriminations, dtype=float).ravel()
    if thresholds is None:
        base_b = np.linspace(-1.2, 1.2, n_categories - 1)
        item_offsets = np.linspace(-0.4, 0.4, n_items)[:, None]
        b = item_offsets + base_b[None, :]
    else:
        b = np.asarray(thresholds, dtype=float)

    dif_set = set(int(i) for i in dif_items)
    responses = np.zeros((n_examinees, n_items), dtype=int)
    u = rng.uniform(size=(n_examinees, n_items))

    for j in range(n_items):
        shift_j = dif_shift * group if j in dif_set else np.zeros(n_examinees)
        # P*(Y >= k) = expit(a_j * (theta - (b_{j,k} - shift_j))) for k = 1..K-1
        lin = a[j] * (theta[:, None] - (b[j][None, :] - shift_j[:, None]))
        p_star = expit(lin)  # shape (N, K-1), strictly decreasing across columns
        responses[:, j] = np.sum(u[:, j : j + 1] < p_star, axis=1)

    return {
        "responses": responses,
        "theta": theta,
        "group": group,
        "discriminations": a,
        "thresholds": b,
        "n_categories": n_categories,
    }
