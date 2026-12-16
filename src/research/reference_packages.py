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
from pathlib import Path
from typing import Any, Mapping, Sequence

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
        "- **Tested QMARS Simulation Primitives (`from src.research.sim_primitives import ...`):** "
        "`compute_cell_metrics_with_mcse`, `compute_pairwise_contrasts`, `calibrate_logistic_intercept`, "
        "`cluster_robust_ols_se`, `generate_clustered_panel`, `apply_missingness_mechanism`, `generate_likert_irt_responses`.",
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
