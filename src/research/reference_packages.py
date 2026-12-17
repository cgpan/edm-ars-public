"""Canonical Python & CRAN R reference-package availability detector & certified batch adapter.

Inspects runtime availability of Python scientific libraries (`numpy`, `scipy`, `pandas`,
`statsmodels`, `sklearn`, `pyreadstat`) and installed R packages via `src/r_bridge.py`
(`lavaan`, `mirt`, `psych`, `semTools`, `difR`, `CDM`, `lme4`, `sandwich`, `mice`, `survey`),
auto-detecting what is actually executable on the host without failing when optional R
packages are absent.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.r_bridge import R_HELPERS_DIR, RBridgeError, find_rscript, run_r_script

PYTHON_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("numpy", "numpy", "Vectorized linear algebra, Monte Carlo DGPs, sandwich influence functions"),
    ("scipy", "scipy", "Exact distributions, optimization, sparse matrices, expit/logit"),
    ("pandas", "pandas", "Tabular panel/survey manipulation and missing-value handling"),
    ("statsmodels", "statsmodels", "Canonical OLS/WLS/GLM/RLM/GEE/MixedLM + HC3 & cluster-robust SEs"),
    ("sklearn", "scikit-learn", "Cross-fitted nuisance learners (Ridge, LogisticRegression, RandomForest, HistGradientBoosting)"),
    ("pyreadstat", "pyreadstat", "SPSS (.sav) and Stata (.dta) dataset & user-missing metadata reader"),
)

CRAN_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("lavaan", "Structural equation modeling, CFA, multigroup invariance (`cfa_fit.R`, `invariance_ladder.R`)"),
    ("mirt", "Multidimensional & Graded Response IRT calibration (`irt_grm.R`)"),
    ("psych", "Classical psychometric reliability, omega, parallel analysis"),
    ("CDM", "Cognitive Diagnosis Models (`cdm_fit.R`)"),
    ("semTools", "Extended SEM invariance & plausible-value utilities"),
    ("difR", "Differential item functioning utilities"),
    ("lme4", "Generalized linear mixed-effects models"),
    ("sandwich", "Heteroskedasticity- and cluster-robust covariance estimators"),
    ("mice", "Multivariate imputation by chained equations"),
    ("survey", "Design-based complex survey & replicate-weight inference"),
)

_CACHED_CATALOG: dict[str, Any] | None = None


def detect_available_reference_packages(
    *,
    check_r: bool = True,
    rscript_path: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Detect installed Python and CRAN R reference packages plus certified `r_helpers/*.R`."""
    global _CACHED_CATALOG
    if _CACHED_CATALOG is not None and not force_refresh and rscript_path is None and check_r:
        return dict(_CACHED_CATALOG)

    py_available: dict[str, dict[str, Any]] = {}
    for import_name, dist_name, capability in PYTHON_CANDIDATES:
        spec_ok = importlib.util.find_spec(import_name) is not None
        ver = ""
        if spec_ok:
            try:
                ver = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                ver = "installed"
        py_available[import_name] = {
            "available": bool(spec_ok),
            "package": dist_name,
            "version": ver,
            "capability": capability,
        }

    r_available = False
    resolved_rscript = ""
    cran_status: dict[str, dict[str, Any]] = {
        pkg: {"available": False, "capability": cap} for pkg, cap in CRAN_CANDIDATES
    }
    certified_r_helpers = (
        sorted(p.name for p in Path(R_HELPERS_DIR).glob("*.R")) if Path(R_HELPERS_DIR).is_dir() else []
    )

    if check_r:
        try:
            resolved_rscript = find_rscript(rscript_path)
            r_available = True
            pkg_vec = ",".join(f"'{pkg}'" for pkg, _ in CRAN_CANDIDATES)
            expr = (
                f"pkgs <- c({pkg_vec}); "
                "avail <- sapply(pkgs, requireNamespace, quietly=TRUE); "
                "cat(paste(pkgs, ifelse(avail, '1', '0'), sep='='), sep=';')"
            )
            proc = subprocess.run(
                [resolved_rscript, "--vanilla", "-e", expr],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for token in proc.stdout.strip().split(";"):
                    name, _, flag = token.partition("=")
                    name = name.strip()
                    if name in cran_status:
                        cran_status[name]["available"] = flag.strip() == "1"
        except (RBridgeError, OSError, subprocess.TimeoutExpired):
            r_available = False

    catalog = {
        "python_packages": py_available,
        "r_runtime_available": r_available,
        "rscript_path": resolved_rscript,
        "cran_packages": cran_status,
        "certified_r_helpers": certified_r_helpers,
    }
    if check_r and rscript_path is None:
        _CACHED_CATALOG = dict(catalog)
    return catalog


def format_reference_packages_prompt_block(catalog: Mapping[str, Any] | None = None) -> str:
    """Format an explicit host-verified package catalog for `protocol_drafter` and `sim_codegen`."""
    cat = dict(catalog) if catalog is not None else detect_available_reference_packages()
    py_pkgs = cat.get("python_packages") or {}
    cran_pkgs = cat.get("cran_packages") or {}
    helpers = cat.get("certified_r_helpers") or []

    py_yes = [
        f"{k} ({v.get('version') or 'ok'}: {v.get('capability')})"
        for k, v in py_pkgs.items()
        if isinstance(v, Mapping) and v.get("available")
    ]
    cran_yes = [k for k, v in cran_pkgs.items() if isinstance(v, Mapping) and v.get("available")]
    cran_no = [k for k, v in cran_pkgs.items() if isinstance(v, Mapping) and not v.get("available")]

    lines = [
        "## AVAILABLE VERIFIED REFERENCE IMPLEMENTATIONS ON THIS HOST",
        "- **Verified Python Reference Libraries (import directly):** " + (", ".join(py_yes) or "numpy, scipy"),
        (
            "- **Tested QMARS Simulation Primitives (`from src.research.sim_primitives import ...`):** "
            "`compute_cell_metrics_with_mcse`, `compute_pairwise_contrasts`, `calibrate_logistic_intercept`, "
            "`cluster_robust_ols_se`, `generate_clustered_panel`, `apply_missingness_mechanism`, `generate_likert_irt_responses`."
        ),
        (
            "- **Canonical Python Reference-Package Adapters (`from src.research.reference_packages import ...`):** "
            "`ref_ols_cluster_robust` (statsmodels OLS + HC3/cluster SEs), `ref_mixedlm_random_intercept` "
            "(statsmodels REML MixedLM), `ref_gee_exchangeable` (statsmodels Exchangeable GEE), "
            "`ref_mice_rubin_pool` (stochastic IterativeImputer + Barnard-Rubin 1999 pooling)."
        ),
    ]
    if cat.get("r_runtime_available") and cran_yes:
        lines.append(
            f"- **Installed CRAN R Reference Packages (via `src.research.reference_packages.run_r_estimator_batch` "
            f"over certified helpers {list(helpers)}):** {', '.join(cran_yes)}."
        )
    if cran_no:
        lines.append(
            f"- **NOT Installed in R on This Host (DO NOT promise or invoke these CRAN packages):** "
            f"{', '.join(cran_no)}. Use `statsmodels` (`OLS`, `WLS`, `GLM`, `GEE`, `MixedLM`, `cov_type='cluster'`/`'HC3'`), "
            "`scipy`, `scikit-learn` (`IterativeImputer`, `Ridge`, `LogisticRegression`, `HistGradientBoostingRegressor`), "
            "or `src.research.sim_primitives.cluster_robust_ols_se` instead."
        )
    return "\n".join(lines)


def run_r_estimator_batch(
    helper_script: str,
    payloads: Sequence[Mapping[str, Any]],
    *,
    timeout_s: int = 300,
    rscript_path: str | None = None,
) -> list[dict[str, Any]]:
    """Execute a certified `r_helpers/<helper_script>` across a batch of replicate JSON payloads."""
    results: list[dict[str, Any]] = []
    for payload in payloads:
        out = run_r_script(
            helper_script,
            dict(payload),
            timeout_s=timeout_s,
            rscript_path=rscript_path,
        )
        results.append(out)
    return results


# ---------------------------------------------------------------------------
# V9 M4: Canonical Python & CRAN R Reference-Package Adapters
# ---------------------------------------------------------------------------
def ref_ols_cluster_robust(
    X: Any,
    y: Any,
    *,
    cluster_ids: Any | None = None,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Canonical `statsmodels.api.OLS` reference estimator with HC3 or cluster-robust covariance."""
    import numpy as np
    import statsmodels.api as sm

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float)
    design = sm.add_constant(X_arr, has_constant="add") if add_intercept else X_arr

    if cluster_ids is not None:
        groups = np.asarray(cluster_ids)
        fit = sm.OLS(y_arr, design).fit(cov_type="cluster", cov_kwds={"groups": groups})
        cov_kind = "cluster"
    else:
        fit = sm.OLS(y_arr, design).fit(cov_type="HC3")
        cov_kind = "HC3"

    ci = np.asarray(fit.conf_int())
    return {
        "engine": "statsmodels.OLS",
        "version": importlib.metadata.version("statsmodels"),
        "cov_type": cov_kind,
        "params": [float(v) for v in np.asarray(fit.params)],
        "bse": [float(v) for v in np.asarray(fit.bse)],
        "pvalues": [float(v) for v in np.asarray(fit.pvalues)],
        "ci_lower": [float(v) for v in ci[:, 0]],
        "ci_upper": [float(v) for v in ci[:, 1]],
    }


def ref_mixedlm_random_intercept(
    df: Any,
    *,
    outcome_col: str,
    predictor_cols: Sequence[str],
    group_col: str,
) -> dict[str, Any]:
    """Canonical `statsmodels` REML Random-Intercept MixedLM reference adapter (with cluster-OLS fallback on singular boundary)."""
    import warnings

    import numpy as np
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM

    y_arr = np.asarray(df[outcome_col], dtype=float)
    X_df = sm.add_constant(df[list(predictor_cols)].astype(float), has_constant="add")
    groups = np.asarray(df[group_col])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mdl = MixedLM(y_arr, X_df, groups=groups)
            fit = mdl.fit(reml=True, disp=False)
            fe = fit.fe_params
            bse = fit.bse_fe
            re_var = float(np.asarray(fit.cov_re)[0, 0]) if fit.cov_re is not None else 0.0
            return {
                "engine": "statsmodels.MixedLM",
                "version": importlib.metadata.version("statsmodels"),
                "converged": bool(getattr(fit, "converged", True)),
                "params": {str(k): float(fe[k]) for k in fe.index},
                "bse": {str(k): float(bse[k]) for k in bse.index},
                "random_intercept_var": max(re_var, 0.0),
            }
        except Exception:  # noqa: BLE001
            fb = ref_ols_cluster_robust(df[list(predictor_cols)].to_numpy(dtype=float), y_arr, cluster_ids=groups)
            names = ["const", *list(predictor_cols)]
            return {
                "engine": "statsmodels.OLS_cluster_fallback",
                "version": fb["version"],
                "converged": False,
                "params": dict(zip(names, fb["params"], strict=True)),
                "bse": dict(zip(names, fb["bse"], strict=True)),
                "random_intercept_var": 0.0,
            }


def ref_gee_exchangeable(
    df: Any,
    *,
    outcome_col: str,
    predictor_cols: Sequence[str],
    group_col: str,
) -> dict[str, Any]:
    """Canonical `statsmodels` Exchangeable-Correlation GEE with Liang-Zeger sandwich SEs."""
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.genmod.cov_struct import Exchangeable
    from statsmodels.genmod.generalized_estimating_equations import GEE

    work = df[[outcome_col, group_col, *predictor_cols]].sort_values(group_col).copy()
    y_arr = np.asarray(work[outcome_col], dtype=float)
    X_df = sm.add_constant(work[list(predictor_cols)].astype(float), has_constant="add")
    groups = np.asarray(work[group_col])

    mdl = GEE(y_arr, X_df, groups=groups, cov_struct=Exchangeable())
    fit = mdl.fit()
    return {
        "engine": "statsmodels.GEE_Exchangeable",
        "version": importlib.metadata.version("statsmodels"),
        "params": {str(k): float(fit.params[k]) for k in fit.params.index},
        "bse": {str(k): float(fit.bse[k]) for k in fit.bse.index},
        "dep_params": float(np.asarray(fit.cov_struct.dep_params).ravel()[0])
        if getattr(fit.cov_struct, "dep_params", None) is not None
        else 0.0,
    }


def ref_mice_rubin_pool(
    df_incomplete: Any,
    *,
    outcome_col: str,
    predictor_cols: Sequence[str],
    cluster_col: str | None = None,
    m: int = 5,
    max_iter: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Canonical Multiple Imputation (`IterativeImputer(sample_posterior=True)`) + Barnard-Rubin (1999) pooling."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    imp_cols = [outcome_col, *predictor_cols]
    if len(imp_cols) < 2:
        raise ValueError("ref_mice_rubin_pool requires at least 2 variables (outcome + >=1 predictor).")

    raw_mat = df_incomplete[imp_cols].to_numpy(dtype=float)
    n_obs = raw_mat.shape[0]
    clusters = df_incomplete[cluster_col].to_numpy() if (cluster_col and cluster_col in df_incomplete.columns) else None
    k_params = 1 + len(predictor_cols)

    q_draws = np.zeros((m, k_params), dtype=float)
    u_draws = np.zeros((m, k_params), dtype=float)

    for j in range(m):
        imp = IterativeImputer(sample_posterior=True, max_iter=max_iter, random_state=seed + j)
        filled = imp.fit_transform(raw_mat)
        filled_df = pd.DataFrame(filled, columns=imp_cols)
        fit_j = ref_ols_cluster_robust(
            filled_df[list(predictor_cols)].to_numpy(dtype=float),
            filled_df[outcome_col].to_numpy(dtype=float),
            cluster_ids=clusters,
        )
        q_draws[j, :] = np.asarray(fit_j["params"], dtype=float)
        u_draws[j, :] = np.asarray(fit_j["bse"], dtype=float) ** 2

    q_bar = np.mean(q_draws, axis=0)
    u_bar = np.mean(u_draws, axis=0)
    b_var = np.var(q_draws, axis=0, ddof=1) if m > 1 else np.zeros(k_params, dtype=float)
    t_var = u_bar + (1.0 + 1.0 / max(m, 1)) * b_var
    se_pool = np.sqrt(np.maximum(t_var, 1e-14))

    # Barnard-Rubin (1999) finite-sample degrees of freedom
    nu_com = max(n_obs - k_params, 1)
    nu_obs_factor = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com
    names = ["const", *list(predictor_cols)]
    pooled: dict[str, dict[str, float]] = {}

    for idx, name in enumerate(names):
        lam = float(((1.0 + 1.0 / m) * b_var[idx]) / max(t_var[idx], 1e-14)) if m > 1 else 0.0
        lam = min(max(lam, 0.0), 0.9999)
        nu_old = ((m - 1.0) / (lam**2)) if lam > 1e-6 and m > 1 else 1e6
        nu_obs = (1.0 - lam) * nu_obs_factor
        df_br = float((nu_old * nu_obs) / max(nu_old + nu_obs, 1e-6))
        t_crit = float(stats.t.ppf(0.975, df=max(df_br, 1.0)))
        est = float(q_bar[idx])
        se = float(se_pool[idx])
        pooled[name] = {
            "estimate": round(est, 6),
            "se": round(se, 6),
            "ci_lower": round(est - t_crit * se, 6),
            "ci_upper": round(est + t_crit * se, 6),
            "fmi": round(lam, 4),
            "df_barnard_rubin": round(df_br, 2),
        }

    return {
        "engine": "sklearn.IterativeImputer+BarnardRubin1999",
        "version": importlib.metadata.version("scikit-learn"),
        "m_imputations": m,
        "params": pooled,
    }
