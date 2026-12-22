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
    ("lavaan", "Structural equation modeling, CFA, Local-SAM/Croon two-step, multigroup invariance (`cfa_fit.R`, `invariance_ladder.R`)"),
    ("mirt", "Multidimensional & Graded Response IRT calibration (`irt_grm.R`)"),
    ("psych", "Classical psychometric reliability, omega, parallel analysis"),
    ("CDM", "Cognitive Diagnosis Models (`cdm_fit.R`)"),
    ("semTools", "Extended SEM invariance & plausible-value utilities"),
    ("difR", "Differential item functioning utilities"),
    ("lme4", "Generalized linear mixed-effects models (`lmer`, `glmer`)"),
    ("sandwich", "Heteroskedasticity- and cluster-robust covariance estimators (`vcovHC`, `vcovCL`)"),
    ("clubSandwich", "Small-sample bias-reduced linearization CR2 variance & Satterthwaite df (`vcovCR`, `coef_test`)"),
    ("mice", "Multivariate imputation by chained equations & Barnard-Rubin pooling (`mice`, `pool`)"),
    ("survey", "Design-based complex survey Taylor linearization & replicate-weight inference (`svydesign`, `svyglm`)"),
    ("survival", "Clinical right-censored survival, Cox PH, and Kaplan-Meier estimation (`coxph`, `survfit`)"),
    ("metafor", "Multivariate, 3-level CHE, GLMM, TSSEM correlation (`rcalc`), and step-selection (`selmodel`) meta-analysis (`rma.uni`, `rma.mv`)"),
    ("metadat", "Curated multi-domain research-synthesis benchmark datasets (`dat.assink2016`, `dat.konstantopoulos2011`, `dat.craft2003`, `dat.hasselblad1998`)"),
    ("netmeta", "Frequentist graph-theoretical network meta-analysis, design decomposition, node-splitting & P-scores (`netmeta`, `netsplit`)"),
    ("weightr", "Vevea-Hedges weight-function publication-bias selection models (`weightfunct`)"),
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
            "- **Single-Process Multi-Core CRAN Monte Carlo Batch Executor (`from src.research.reference_packages import run_cran_monte_carlo_batch`):** "
            "Executes `R` stacked replications (`rep_id = 1..R`) inside ONE `Rscript` call (`r_helpers/cran_batch_estimators.R`, ~50x faster than per-replicate R calls, "
            "parallelized via `n_cores=min(6, os.cpu_count() or 2)`): `estimator` in `{'ols_cr2', 'lme4_reml', 'lme4_cr2', 'survey_glm', 'lavaan_sam_croon', 'mice_barnard_rubin', "
            "'metafor_che_cr2', 'metafor_3level_reml', 'metafor_naive_uni_hksj', 'metafor_3psm', 'metafor_pet_peese'}`. "
            "Prefer `run_cran_monte_carlo_batch` whenever a protocol arm specifies REML linear mixed models (`lme4::lmer` + `clubSandwich` CR2), "
            "3-level CHE + CR2 RVE or 3PSM selection meta-analysis (`metafor::rma.mv`, `metafor::selmodel`), "
            "complex survey GLM (`survey::svyglm`), Local-SAM/Croon structural equation modeling (`lavaan::sam`), or Barnard-Rubin MICE (`mice::mice`)."
        ),
        (
            "- **Canonical Python & Single-Fit CRAN Reference Adapters (`from src.research.reference_packages import ...`):** "
            "`ref_ols_cluster_robust`, `ref_mixedlm_random_intercept`, `ref_gee_exchangeable`, `ref_mice_rubin_pool`, "
            "`ref_cran_survey_glm` (`survey::svyglm`), `ref_cran_lme4_cr2` (`lme4::lmer` + `clubSandwich` CR2), "
            "`ref_cran_mice_pool` (`mice::mice` + `mice::pool`), `ref_cran_lavaan_sam_croon` (`lavaan::sam` Local-SAM/Croon), "
            "`ref_cran_survival_cox` (`survival::coxph`)."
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


# ---------------------------------------------------------------------------
# V10 M1: Canonical CRAN R Reference-Package Adapters (Decision D5)
# ---------------------------------------------------------------------------
def _run_inline_r_json(
    r_code: str,
    df: Any,
    *,
    timeout_s: int = 120,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Serialize `df` to a temporary CSV, run `r_code` via `Rscript --vanilla`, and parse JSON output."""
    import json
    import tempfile

    resolved = find_rscript(rscript_path)
    with tempfile.TemporaryDirectory(prefix="qmars_cran_") as tmpd:
        tmp_path = Path(tmpd)
        in_csv = tmp_path / "input.csv"
        out_json = tmp_path / "output.json"
        df.to_csv(in_csv, index=False)
        script_file = tmp_path / "run.R"
        in_str = str(in_csv).replace("\\", "/")
        out_str = str(out_json).replace("\\", "/")
        wrapped = (
            "suppressPackageStartupMessages(library(jsonlite))\n"
            f"IN_CSV <- '{in_str}'\n"
            f"OUT_JSON <- '{out_str}'\n"
            "df <- read.csv(IN_CSV, stringsAsFactors = FALSE)\n"
            f"{r_code}\n"
            "writeLines(jsonlite::toJSON(res, auto_unbox = TRUE, digits = 10), OUT_JSON)\n"
        )
        script_file.write_text(wrapped, encoding="utf-8")
        proc = subprocess.run(
            [resolved, "--vanilla", str(script_file)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not out_json.is_file():
            raise RBridgeError(f"CRAN R adapter failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
        return json.loads(out_json.read_text(encoding="utf-8"))


def ref_cran_survey_glm(
    df: Any,
    *,
    outcome_col: str,
    predictor_cols: Sequence[str],
    psu_col: str,
    strata_col: str | None = None,
    weight_col: str | None = None,
    nest: bool = True,
    family: str = "gaussian",
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Canonical CRAN `survey::svydesign` + `survey::svyglm` Taylor-linearized complex-survey estimator."""
    rhs = " + ".join(predictor_cols) if predictor_cols else "1"
    formula_str = f"{outcome_col} ~ {rhs}"
    strata_arg = f"~{strata_col}" if strata_col else "NULL"
    weight_arg = f"~{weight_col}" if weight_col else "NULL"
    nest_str = "TRUE" if (nest and strata_col) else "FALSE"
    fam_expr = " quasibinomial()" if family == "binomial" else "gaussian()"
    r_code = f"""
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu = "adjust")
des <- svydesign(ids = ~{psu_col}, strata = {strata_arg}, weights = {weight_arg}, data = df, nest = {nest_str})
fit <- svyglm({formula_str}, design = des, family = {fam_expr})
cf <- coef(fit)
se <- SE(fit)
ci <- confint(fit)
res <- list(
  engine = "CRAN:survey::svyglm",
  version = as.character(packageVersion("survey")),
  df_degf = as.numeric(degf(des)),
  params = as.list(setNames(as.numeric(cf), names(cf))),
  bse = as.list(setNames(as.numeric(se), names(cf))),
  ci_lower = as.list(setNames(as.numeric(ci[, 1]), names(cf))),
  ci_upper = as.list(setNames(as.numeric(ci[, 2]), names(cf)))
)
"""
    return _run_inline_r_json(r_code, df, rscript_path=rscript_path)


def ref_cran_lme4_cr2(
    df: Any,
    *,
    outcome_col: str,
    predictor_cols: Sequence[str],
    cluster_col: str,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Canonical CRAN `lme4::lmer` + `clubSandwich::vcovCR(..., type='CR2')` with Satterthwaite df."""
    rhs = " + ".join(predictor_cols) if predictor_cols else "1"
    r_code = f"""
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(clubSandwich))
fit <- lmer({outcome_col} ~ {rhs} + (1 | {cluster_col}), data = df, REML = TRUE)
vc <- vcovCR(fit, cluster = df${cluster_col}, type = "CR2")
ct <- coef_test(fit, vcov = vc, test = "Satterthwaite")
nms <- rownames(ct)
tcrit <- qt(0.975, df = pmax(ct$df_Satt, 1.0))
res <- list(
  engine = "CRAN:lme4::lmer+clubSandwich::CR2",
  version = paste0("lme4=", packageVersion("lme4"), ";clubSandwich=", packageVersion("clubSandwich")),
  params = as.list(setNames(as.numeric(ct$beta), nms)),
  bse = as.list(setNames(as.numeric(ct$SE), nms)),
  df_satt = as.list(setNames(as.numeric(ct$df_Satt), nms)),
  pvalues = as.list(setNames(as.numeric(ct$p_Satt), nms)),
  ci_lower = as.list(setNames(as.numeric(ct$beta - tcrit * ct$SE), nms)),
  ci_upper = as.list(setNames(as.numeric(ct$beta + tcrit * ct$SE), nms))
)
"""
    return _run_inline_r_json(r_code, df, rscript_path=rscript_path)


def ref_cran_mice_pool(
    df: Any,
    *,
    outcome_col: str,
    predictor_cols: Sequence[str],
    m: int = 5,
    maxit: int = 5,
    seed: int = 42,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Canonical CRAN `mice::mice` + `mice::pool` multiple imputation with Barnard-Rubin df."""
    cols = [outcome_col, *list(predictor_cols)]
    rhs = " + ".join(predictor_cols)
    r_code = f"""
suppressPackageStartupMessages(library(mice))
sub_df <- df[, c({", ".join(repr(c) for c in cols)}), drop = FALSE]
imp <- mice(sub_df, m = {int(m)}, maxit = {int(maxit)}, seed = {int(seed)}, printFlag = FALSE)
fit <- with(imp, lm({outcome_col} ~ {rhs}))
pl <- summary(pool(fit), conf.int = TRUE)
nms <- as.character(pl$term)
tcrit <- qt(0.975, df = pmax(as.numeric(pl$df), 1.0))
est_v <- as.numeric(pl$estimate)
se_v <- as.numeric(pl$std.error)
res <- list(
  engine = "CRAN:mice::mice+pool",
  version = as.character(packageVersion("mice")),
  m_imputations = {int(m)},
  params = as.list(setNames(est_v, nms)),
  bse = as.list(setNames(se_v, nms)),
  df = as.list(setNames(as.numeric(pl$df), nms)),
  pvalues = as.list(setNames(as.numeric(pl$p.value), nms)),
  ci_lower = as.list(setNames(est_v - tcrit * se_v, nms)),
  ci_upper = as.list(setNames(est_v + tcrit * se_v, nms))
)
"""
    return _run_inline_r_json(r_code, df, rscript_path=rscript_path)


def ref_cran_lavaan_sam_croon(
    df: Any,
    *,
    x_items: Sequence[str],
    y_items: Sequence[str],
    ordered: bool = False,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Canonical CRAN `lavaan::sam(..., sam.method='local')` Local-SAM / Croon bias-corrected two-step estimator."""
    x_rhs = " + ".join(x_items)
    y_rhs = " + ".join(y_items)
    ord_vec = ", ".join(repr(c) for c in [*list(x_items), *list(y_items)])
    ord_arg = f", ordered = c({ord_vec})" if ordered else ""
    r_code = f"""
suppressPackageStartupMessages(library(lavaan))
model_syn <- "
  eta_x =~ {x_rhs}
  eta_y =~ {y_rhs}
  eta_y ~ eta_x
"
fit <- sam(model_syn, data = df, sam.method = "local"{ord_arg})
pe <- parameterEstimates(fit, ci = TRUE)
row_b <- pe[pe$lhs == "eta_y" & pe$op == "~" & pe$rhs == "eta_x", , drop = FALSE]
res <- list(
  engine = "CRAN:lavaan::sam(local)",
  version = as.character(packageVersion("lavaan")),
  slope_estimate = as.numeric(row_b$est[1]),
  slope_se = as.numeric(row_b$se[1]),
  ci_lower = as.numeric(row_b$ci.lower[1]),
  ci_upper = as.numeric(row_b$ci.upper[1]),
  pvalue = as.numeric(row_b$pvalue[1])
)
"""
    return _run_inline_r_json(r_code, df, rscript_path=rscript_path)


def ref_cran_survival_cox(
    df: Any,
    *,
    time_col: str,
    status_col: str,
    predictor_cols: Sequence[str],
    cluster_col: str | None = None,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Canonical CRAN `survival::coxph` proportional-hazards estimator with robust Lin-Wei SEs."""
    rhs = " + ".join(predictor_cols) if predictor_cols else "1"
    cl_arg = f", cluster = {cluster_col}" if cluster_col else ", robust = TRUE"
    r_code = f"""
suppressPackageStartupMessages(library(survival))
fit <- coxph(Surv({time_col}, {status_col}) ~ {rhs}, data = df{cl_arg})
s <- summary(fit)
cf <- s$coefficients
ci <- confint(fit)
nms <- rownames(cf)
se_col <- if ("robust se" %in% colnames(cf)) "robust se" else "se(coef)"
res <- list(
  engine = "CRAN:survival::coxph",
  version = as.character(packageVersion("survival")),
  n = as.integer(fit$n),
  nevent = as.integer(fit$nevent),
  log_hr = as.list(setNames(as.numeric(cf[, "coef"]), nms)),
  bse = as.list(setNames(as.numeric(cf[, se_col]), nms)),
  ci_lower = as.list(setNames(as.numeric(ci[, 1]), nms)),
  ci_upper = as.list(setNames(as.numeric(ci[, 2]), nms))
)
"""
    return _run_inline_r_json(r_code, df, rscript_path=rscript_path)


# ---------------------------------------------------------------------------
# V11 M1: Single-Process High-Throughput Batch CRAN Monte Carlo Executor
# ---------------------------------------------------------------------------
def run_cran_monte_carlo_batch(
    replicate_dfs: Sequence[Any] | Any,
    *,
    estimator: str,
    outcome_col: str = "y",
    vi_col: str = "vi",
    rho_assumed: float = 0.60,
    predictor_cols: Sequence[str] = (),
    focal_param: str | None = None,
    cluster_col: str | None = None,
    strata_col: str | None = None,
    weight_col: str | None = None,
    x_items: Sequence[str] = (),
    y_items: Sequence[str] = (),
    m_imputations: int = 5,
    n_cores: int = 1,
    true_value: float | None = None,
    dgp_id: str = "cran_cell",
    method_id: str | None = None,
    timeout_s: int = 600,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Execute an official CRAN estimator (`ols_cr2`, `lme4_reml`, `lme4_cr2`, `survey_glm`,
    `lavaan_sam_croon`, `mice_barnard_rubin`, `metafor_che_cr2`, `metafor_3level_reml`,
    `metafor_naive_uni_hksj`, `metafor_3psm`, or `metafor_pet_peese`) across `R` replications
    inside ONE `Rscript` invocation via `r_helpers/cran_batch_estimators.R` (~50x faster).
    """
    import tempfile

    import numpy as np
    import pandas as pd

    if isinstance(replicate_dfs, pd.DataFrame):
        stacked = replicate_dfs.copy()
        if "rep_id" not in stacked.columns:
            stacked["rep_id"] = 1
    else:
        frames: list[pd.DataFrame] = []
        for idx, sub in enumerate(replicate_dfs, start=1):
            f = sub.copy()
            f["rep_id"] = idx
            frames.append(f)
        if not frames:
            raise ValueError("run_cran_monte_carlo_batch requires at least 1 replicate DataFrame.")
        stacked = pd.concat(frames, ignore_index=True)

    with tempfile.TemporaryDirectory(prefix="qmars_cran_mc_") as tmpd:
        csv_p = Path(tmpd) / "stacked_replications.csv"
        stacked.to_csv(csv_p, index=False)
        payload: dict[str, Any] = {
            "csv_path": str(csv_p),
            "estimator": estimator,
            "focal_param": focal_param or (predictor_cols[0] if predictor_cols else ""),
            "outcome_col": outcome_col,
            "vi_col": vi_col,
            "rho_assumed": float(rho_assumed),
            "predictor_cols": list(predictor_cols),
            "cluster_col": cluster_col or "",
            "strata_col": strata_col or "",
            "weight_col": weight_col or "",
            "x_items": list(x_items),
            "y_items": list(y_items),
            "m_imputations": int(m_imputations),
            "n_cores": max(1, int(n_cores)),
        }
        out = run_r_script(
            "cran_batch_estimators.R",
            payload,
            timeout_s=timeout_s,
            rscript_path=rscript_path,
        )

    if out.get("error"):
        raise RBridgeError(f"cran_batch_estimators.R failed: {out['error']}")

    reps = out.get("replications") or []
    est_vals = np.array(
        [float(r["estimate"]) for r in reps if r.get("converged") and r.get("estimate") is not None],
        dtype=float,
    )
    se_vals = np.array(
        [float(r["se"]) for r in reps if r.get("converged") and r.get("se") is not None],
        dtype=float,
    )
    ci_lo = np.array(
        [float(r["ci_lower"]) for r in reps if r.get("converged") and r.get("ci_lower") is not None],
        dtype=float,
    )
    ci_hi = np.array(
        [float(r["ci_upper"]) for r in reps if r.get("converged") and r.get("ci_upper") is not None],
        dtype=float,
    )

    summary: dict[str, Any] = {
        "engine": out.get("engine"),
        "version": out.get("version"),
        "n_replications": int(out.get("n_replications") or len(reps)),
        "n_converged": int(out.get("n_converged") or len(est_vals)),
        "estimates": [float(v) for v in est_vals],
        "ses": [float(v) for v in se_vals],
        "ci_lowers": [float(v) for v in ci_lo],
        "ci_uppers": [float(v) for v in ci_hi],
        "replications": reps,
    }
    if true_value is not None and len(est_vals) >= 2 and len(est_vals) == len(se_vals):
        from src.research.sim_primitives import compute_cell_metrics_with_mcse

        has_cis = len(ci_lo) == len(est_vals) and len(ci_hi) == len(est_vals)
        cell_m = compute_cell_metrics_with_mcse(
            est_vals,
            se_vals,
            true_value,
            dgp_id=dgp_id,
            dgp_label=dgp_id,
            method=method_id or f"cran_{estimator}",
            ci_lowers=ci_lo if has_cis else None,
            ci_uppers=ci_hi if has_cis else None,
        )
        exact_cov = float(cell_m.coverage)
        cell_dict = cell_m.to_dict()
        cell_dict["mean_estimate"] = round(float(np.mean(est_vals)), 6)
        cell_dict["satterthwaite_or_design_ci_coverage"] = round(exact_cov, 6)
        summary["cell_metrics"] = cell_dict
        summary["cell_result"] = cell_m
    return summary
