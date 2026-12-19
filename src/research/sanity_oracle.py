"""Pre-run Anti-Strawman Sanity Oracle (`R_sanity = 25` at `N_small` and `2 * N_small`).

Executes automatically after the simulation smoke test and BEFORE the full `R = 1,900`
local-CPU Monte Carlo run, catching broken codegen strawmen before wasting CPU or
drafting prose on defective numbers:
  1. Constant estimator bug: any non-Oracle arm has `empirical_se < 1e-10`.
  2. Low baseline convergence: any arm has `convergence_rate < 0.80` in the null/baseline cell.
  3. Broken variance formula: any arm's `model_se_mean` differs from `empirical_se` by `> 5x`
     in the null/baseline validity cell.
  4. Copy-paste duplicate arm bug: every competing non-Oracle arm yields bit-identical
     estimates (`max |est_A - est_B| < 1e-12`).
"""
from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "v8-sanity-oracle/1"

_PRIMARY_BASELINE_RE = re.compile(
    r"(?:^|_)(?:null_baseline|null|baseline|well_spec)(?:_|$)",
    re.IGNORECASE,
)
_BASELINE_DGP_HINT_RE = re.compile(
    r"(null|baseline|well_spec|mcar|iid|icc0(?!\d)|icc_0(?!\d)|homosked|equal_weight|linear_good|dgp1|s0(?!\d))",
    re.IGNORECASE,
)
_ORACLE_ARM_RE = re.compile(r"(?:^|_)(?:oracle)(?:_|$)|^arm_o_", re.IGNORECASE)


def is_oracle_arm(method_name: str) -> bool:
    """Return True if *method_name* denotes a known-truth Oracle benchmark arm."""
    clean = str(method_name or "").strip()
    return bool(_ORACLE_ARM_RE.search(clean))


_FE_ARM_NAME_RE = re.compile(r"(?:^|_)(?:fe|fixed_effects?|within_cluster)(?:_|$)", re.IGNORECASE)
_FE_IMPLEMENTATION_RE = re.compile(
    r"(?:demean|group_mean|grp_mean|cluster_mean|cl_mean|within|groupby|bincount|add\.at|C\(|dummy|dummies|get_dummies|fixed_effect|PanelOLS|y_dm|X_dm|y_c|X_c)",
    re.IGNORECASE,
)


def _comparable_estimand_group(method_name: str) -> str:
    low = str(method_name or "").strip().lower()
    for suffix in ("_iate", "_cate", "_mu", "_mean", "_gap", "_diff", "_tau0", "_phi"):
        if low.endswith(suffix):
            return suffix
    return "primary"


def validate_estimator_semantics_ast(
    code: str,
    arms: Sequence[str] = (),
    methods_description: str = "",
) -> list[str]:
    """Detect semantic drift between estimator arm identifiers and generated code/protocol.

    Catches the exact B2 defect where an arm is named `arm_a_fe_crve` (Fixed-Effects CRVE)
    while the protocol or generated script explicitly omits cluster fixed effects.
    """
    errors: list[str] = []
    fe_arms = [str(a) for a in arms if _FE_ARM_NAME_RE.search(str(a))]
    if not fe_arms:
        return errors

    low_desc = (methods_description or "").lower()
    if re.search(r"\bno\s+(?:cluster\s+)?fixed\s+effects?\b|\bwithout\s+(?:cluster\s+)?fixed\s+effects?\b", low_desc):
        errors.append(
            f"ARM_LABEL_SEMANTIC_MISMATCH: Arm(s) {fe_arms} carry a fixed-effects ('fe') identifier, "
            "but protocol methods state 'no fixed effects'. Rename the arm (e.g. 'ols_crve') or implement true cluster fixed effects."
        )
    if (code or "").strip() and not _FE_IMPLEMENTATION_RE.search(code):
        errors.append(
            f"ARM_CODE_SEMANTIC_MISMATCH: Arm(s) {fe_arms} are labeled Fixed-Effects ('fe'), "
            "but generated Python code contains no within-cluster demeaning or cluster fixed-effect projection."
        )
    return errors


@dataclass(frozen=True)
class SanityViolation:
    code: str
    dgp_id: str
    method: str
    message: str
    remediation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "dgp_id": self.dgp_id,
            "method": self.method,
            "message": self.message,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class SanityOracleReport:
    passed: bool
    replications_sanity: int
    baseline_dgp_id: str
    n_small_vs_large_checked: bool
    violations: tuple[SanityViolation, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    scaling_diagnostics: dict[str, Any] = field(default_factory=dict)

    def failure_summary(self) -> str:
        if self.passed:
            return "Sanity Oracle PASSED (0 anti-strawman violations)."
        lines = [f"Sanity Oracle FAILED on baseline cell '{self.baseline_dgp_id}':"]
        for v in self.violations:
            lines.append(f"- [{v.code}] ({v.dgp_id} / {v.method}): {v.message} Fix: {v.remediation}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "passed": self.passed,
            "replications_sanity": self.replications_sanity,
            "baseline_dgp_id": self.baseline_dgp_id,
            "n_small_vs_large_checked": self.n_small_vs_large_checked,
            "n_violations": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "warnings": list(self.warnings),
            "scaling_diagnostics": dict(self.scaling_diagnostics),
        }

    def save(self, path: str | Path) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_p


def select_baseline_dgp_id(
    simulation_cells: Mapping[str, Mapping[str, Any]],
    explicit_baseline_id: str | None = None,
) -> str:
    """Identify the null / well-specified validity baseline cell."""
    if not simulation_cells:
        raise ValueError("simulation_cells is empty")
    if explicit_baseline_id and explicit_baseline_id in simulation_cells:
        return explicit_baseline_id
    if "null_baseline" in simulation_cells:
        return "null_baseline"
    for dgp_id in simulation_cells:
        if _PRIMARY_BASELINE_RE.search(str(dgp_id)):
            return str(dgp_id)
    for dgp_id, arm_map in simulation_cells.items():
        sample_lbl = ""
        for m_rec in (arm_map or {}).values():
            if isinstance(m_rec, Mapping) and m_rec.get("dgp_label"):
                sample_lbl = str(m_rec["dgp_label"])
                break
        if _BASELINE_DGP_HINT_RE.search(f"{dgp_id} {sample_lbl}"):
            return str(dgp_id)
    return str(next(iter(simulation_cells.keys())))


def evaluate_sanity_on_results(
    results_small: Mapping[str, Any],
    results_large: Mapping[str, Any] | None = None,
    *,
    baseline_dgp_id: str | None = None,
    replicate_estimates_by_arm: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    min_convergence_rate: float = 0.80,
    max_se_ratio: float = 5.0,
    constant_se_tol: float = 1e-10,
    duplicate_tol: float = 1e-12,
    strict_baseline_validity: bool = False,
) -> SanityOracleReport:
    """ deterministically audit simulation outputs for the 4 anti-strawman failure modes."""
    sim_cells = results_small.get("simulation_cells") or {}
    if not isinstance(sim_cells, Mapping) or not sim_cells:
        return SanityOracleReport(
            passed=False,
            replications_sanity=int(results_small.get("replications_executed") or 0),
            baseline_dgp_id="<missing>",
            n_small_vs_large_checked=False,
            violations=(
                SanityViolation(
                    code="EMPTY_SIMULATION_CELLS",
                    dgp_id="<missing>",
                    method="<all>",
                    message="results.json contains no simulation_cells.",
                    remediation="Populate results.json via SimulationResultsContract.to_v7_results_object().",
                ),
            ),
        )

    base_id = select_baseline_dgp_id(sim_cells, baseline_dgp_id)
    base_arms = sim_cells.get(base_id) or {}
    r_sanity = int(results_small.get("replications_executed") or 25)

    violations: list[SanityViolation] = []
    warnings_out: list[str] = []

    # Rule 1: Constant-estimator bug across ANY cell for non-Oracle arms
    for dgp_id, arm_map in sim_cells.items():
        if not isinstance(arm_map, Mapping):
            continue
        for method, rec in arm_map.items():
            if not isinstance(rec, Mapping) or is_oracle_arm(method):
                continue
            emp_se = float(rec.get("empirical_se", 0.0))
            if emp_se < constant_se_tol:
                violations.append(
                    SanityViolation(
                        code="CONSTANT_ESTIMATOR_BUG",
                        dgp_id=str(dgp_id),
                        method=str(method),
                        message=f"Non-Oracle arm '{method}' has empirical_se={emp_se:.3e} (< {constant_se_tol:.1e}).",
                        remediation="Compute the estimator from each replicate's generated sample rather than returning a constant.",
                    )
                )

    # Rule 2 & Rule 3: Convergence >= 0.80 and Model SE within 5x of Empirical SE in baseline cell
    study_meta_blob = (
        f"{results_small.get('title', '')} {results_small.get('estimand', '')} {base_id}"
    ).lower()
    is_prediction_interval_study = any(
        kw in study_meta_blob
        for kw in (
            "conformal",
            "prediction interval",
            "prediction set",
            "interval width",
            "predictive coverage",
        )
    )
    pos_base_mod_ses = [
        float(r.get("model_se_mean", 0.0))
        for r in base_arms.values()
        if isinstance(r, Mapping) and r.get("model_se_mean") is not None and float(r.get("model_se_mean", 0.0)) > 0.0
    ]
    median_base_mod_se = float(np.median(pos_base_mod_ses)) if pos_base_mod_ses else 0.0

    for method, rec in base_arms.items():
        if not isinstance(rec, Mapping):
            continue
        conv = float(rec.get("convergence_rate", 1.0))
        if conv < min_convergence_rate:
            violations.append(
                SanityViolation(
                    code="LOW_BASELINE_CONVERGENCE",
                    dgp_id=base_id,
                    method=str(method),
                    message=(
                        f"Arm '{method}' has convergence_rate={conv:.3f} (< {min_convergence_rate:.2f}) "
                        f"in baseline validity cell '{base_id}'."
                    ),
                    remediation="Fix numerical instability, initialization, or singular matrix inversion in baseline DGP.",
                )
            )

        emp_se = float(rec.get("empirical_se", 0.0))
        mod_se_raw = rec.get("model_se_mean")
        if mod_se_raw is not None and emp_se >= constant_se_tol:
            mod_se = float(mod_se_raw)
            if mod_se <= 0.0:
                violations.append(
                    SanityViolation(
                        code="BROKEN_VARIANCE_FORMULA_5X",
                        dgp_id=base_id,
                        method=str(method),
                        message=f"Arm '{method}' has non-positive model_se_mean={mod_se:.3e} in baseline cell '{base_id}'.",
                        remediation="Provide a strictly positive standard error (e.g., sandwich/analytic SE) for every arm.",
                    )
                )
            else:
                ref_se = (
                    median_base_mod_se
                    if (is_prediction_interval_study and median_base_mod_se > 0.0)
                    else emp_se
                )
                ref_label = "median_interval_width" if (is_prediction_interval_study and median_base_mod_se > 0.0) else "empirical_se"
                ratio = max(mod_se / ref_se, ref_se / mod_se)
                if ratio > max_se_ratio:
                    violations.append(
                        SanityViolation(
                            code="BROKEN_VARIANCE_FORMULA_5X",
                            dgp_id=base_id,
                            method=str(method),
                            message=(
                                f"Arm '{method}' has model_se_mean={mod_se:.5f} vs {ref_label}={ref_se:.5f} "
                                f"(mismatch factor {ratio:.2f}x > {max_se_ratio:.1f}x) in baseline cell '{base_id}'."
                            ),
                            remediation=(
                                "Check variance / SE scaling (e.g., missing 1/sqrt(N), variance instead of SE, "
                                "dividing cluster influence functions by N_tot instead of mean(N_j), "
                                "or wrong cluster degrees-of-freedom correction)."
                            ),
                        )
                    )

    # Rule 3b (Strict pre-run sim_codegen validity check on baseline cell):
    # Catches 1.7x-4.9x SE miscalibration (e.g. missing Rubin within-imputation variance or unweighted WLS sandwich bread),
    # wrong target estimand / broken posterior draws (large systematic bias in null_baseline), and severe undercoverage (<0.78).
    if strict_baseline_validity:
        naive_arm_re = re.compile(
            r"(?:naive|iid|unweighted|uncentered|uncorrected|unadj|pooled|fsr|sum_score|raw_score|personmeancentered|person_mean|within_ols|fe_ar|preavg|pre_avg|single_pv|singlepv)",
            re.IGNORECASE,
        )
        any_valid_non_oracle = False
        for method, rec in base_arms.items():
            if not isinstance(rec, Mapping):
                continue
            if is_oracle_arm(method):
                o_emp_se = float(rec.get("empirical_se", 0.0))
                o_bias = abs(float(rec.get("bias", 0.0)))
                o_cov = float(rec.get("coverage", 0.95))
                if o_cov < 0.80 or (not is_prediction_interval_study and o_emp_se >= constant_se_tol and o_bias > max(2.0 * o_emp_se, 0.05)):
                    violations.append(
                        SanityViolation(
                            code="ORACLE_BROKEN_IN_BASELINE",
                            dgp_id=base_id,
                            method=str(method),
                            message=(
                                f"Oracle arm '{method}' failed baseline validity in '{base_id}' "
                                f"(coverage={o_cov:.3f}, |bias|={o_bias:.4f}, emp_se={o_emp_se:.4f})."
                            ),
                            remediation=(
                                "Fix the Oracle benchmark in the baseline cell: an Oracle given true nuisance parameters "
                                "must be unbiased and achieve ~95% nominal coverage (>=0.80 at R=30) with properly scaled SE."
                            ),
                        )
                    )
                continue
            emp_se = float(rec.get("empirical_se", 0.0))
            mod_se_raw = rec.get("model_se_mean")
            bias_val = abs(float(rec.get("bias", 0.0)))
            cov_val = float(rec.get("coverage", 0.95))
            is_naive = bool(naive_arm_re.search(str(method)))
            max_allowed_bias = max(2.0 * emp_se, 0.05)

            if cov_val >= 0.78 and (is_prediction_interval_study or bias_val <= max_allowed_bias):
                any_valid_non_oracle = True

            if is_naive:
                continue

            if not is_prediction_interval_study and mod_se_raw is not None and emp_se >= constant_se_tol:
                mod_se = float(mod_se_raw)
                if mod_se > 0.0:
                    se_ratio = max(mod_se / emp_se, emp_se / mod_se)
                    if 1.65 < se_ratio <= max_se_ratio:
                        violations.append(
                            SanityViolation(
                                code="BASELINE_SE_MISCALIBRATION",
                                dgp_id=base_id,
                                method=str(method),
                                message=(
                                    f"Competing arm '{method}' has model_se_mean={mod_se:.5f} vs empirical_se={emp_se:.5f} "
                                    f"(mismatch {se_ratio:.2f}x > 1.65x) in baseline validity cell '{base_id}'."
                                ),
                                remediation=(
                                    "Fix the variance estimator in the baseline validity cell: e.g., for WLS cluster sandwich "
                                    "pass sqrt(w)-weighted X and sqrt(w)-weighted residuals into cluster_robust_ols_se; for MICE "
                                    "include within-imputation variance bar_U + (1 + 1/M)*B in Rubin's rules; for Croon/two-step "
                                    "propagate first-step variance via delta method or analytical sandwich."
                                ),
                            )
                        )

            if not is_prediction_interval_study and emp_se >= constant_se_tol and bias_val > max_allowed_bias:
                violations.append(
                    SanityViolation(
                        code="BASELINE_TARGET_BIAS_BUG",
                        dgp_id=base_id,
                        method=str(method),
                        message=(
                            f"Competing arm '{method}' has large systematic |bias|={bias_val:.4f} "
                            f"(> {max_allowed_bias:.4f}, empirical_se={emp_se:.4f}) in baseline validity cell '{base_id}'."
                        ),
                        remediation=(
                            "Verify that ALL competing arms estimate the EXACT same population parameter as `true_estimand` "
                            "(e.g., marginal mean E[Y] vs group-0 intercept E[Y|G=0], or true structural slope beta) and "
                            "that baseline nuisance distortions (MNAR, confounding, ICS) are off in the baseline validity cell."
                        ),
                    )
                )

            if cov_val < 0.78:
                violations.append(
                    SanityViolation(
                        code="BASELINE_UNDERCOVERAGE_BUG",
                        dgp_id=base_id,
                        method=str(method),
                        message=(
                            f"Competing arm '{method}' has coverage={cov_val:.3f} (< 0.780) in baseline validity cell '{base_id}'."
                        ),
                        remediation=(
                            "Fix point-estimator bias, under-estimated SE, or small-group t_{G-1} critical-value scaling "
                            "(e.g., for jackknife with G groups scale SE by scipy.stats.t.ppf(0.975, df=G-1)/1.959964) "
                            "so nominal 95% coverage holds in the baseline validity cell."
                        ),
                    )
                )

        if base_arms and not any_valid_non_oracle:
            violations.append(
                SanityViolation(
                    code="ALL_ARMS_INVALID_IN_BASELINE",
                    dgp_id=base_id,
                    method="<all>",
                    message=f"Zero non-Oracle arms achieved >=0.78 coverage and low bias in baseline cell '{base_id}'.",
                    remediation="Reconcile `true_estimand` computation with the DGP and estimator target parameter.",
                )
            )

        # Ensure every arm in baseline cell is evaluated across ALL DGP cells (full factorial parity)
        expected_arms = set(base_arms.keys())
        for dgp_id, arm_map in sim_cells.items():
            if not isinstance(arm_map, Mapping):
                continue
            missing_arms = sorted(expected_arms - set(arm_map.keys()))
            if missing_arms:
                violations.append(
                    SanityViolation(
                        code="INCOMPLETE_FACTORIAL_ARMS",
                        dgp_id=str(dgp_id),
                        method=",".join(missing_arms),
                        message=f"Cell '{dgp_id}' omitted arm(s) {missing_arms} present in baseline cell '{base_id}'.",
                        remediation="Evaluate ALL competing arms across every preregistered DGP cell for full parity.",
                    )
                )
            if not is_prediction_interval_study and str(dgp_id) != base_id:
                for method, rec in arm_map.items():
                    if not isinstance(rec, Mapping) or is_oracle_arm(method) or naive_arm_re.search(str(method)):
                        continue
                    e_se = float(rec.get("empirical_se", 0.0))
                    m_se = float(rec.get("model_se_mean") or 0.0)
                    if e_se >= constant_se_tol and m_se > 0.0:
                        s_ratio = max(m_se / e_se, e_se / m_se)
                        if s_ratio > 8.0:
                            violations.append(
                                SanityViolation(
                                    code="STRESS_CELL_EXTREME_SE_BUG",
                                    dgp_id=str(dgp_id),
                                    method=str(method),
                                    message=(
                                        f"Non-naive arm '{method}' has extreme {s_ratio:.1f}x SE mismatch "
                                        f"(model_se={m_se:.5f} vs empirical_se={e_se:.5f}) in cell '{dgp_id}'."
                                    ),
                                    remediation=(
                                        "Check variance scaling in stress cells (avoid dividing by total N instead of "
                                        "cluster count J, or omitting random-intercept variance in LMM SEs)."
                                    ),
                                )
                            )

                # Cross-arm same-estimand variance explosion check (catches B2's 8x unstabilized weight blowup)
                by_est_grp: dict[str, list[tuple[str, float, float]]] = {}
                for method, rec in arm_map.items():
                    if not isinstance(rec, Mapping) or is_oracle_arm(method):
                        continue
                    e_se = float(rec.get("empirical_se", 0.0))
                    m_se = float(rec.get("model_se_mean") or 0.0)
                    if e_se >= constant_se_tol:
                        by_est_grp.setdefault(_comparable_estimand_group(str(method)), []).append(
                            (str(method), e_se, m_se)
                        )
                for grp_key, grp_items in by_est_grp.items():
                    if len(grp_items) < 2:
                        continue
                    min_m, min_ese, _ = min(grp_items, key=lambda t: t[1])
                    max_m, max_ese, _ = max(grp_items, key=lambda t: t[1])
                    cross_ratio = max_ese / max(min_ese, constant_se_tol)
                    if cross_ratio > 6.0 and not naive_arm_re.search(max_m):
                        violations.append(
                            SanityViolation(
                                code="CROSS_ARM_SE_EXPLOSION",
                                dgp_id=str(dgp_id),
                                method=max_m,
                                message=(
                                    f"Non-naive arm '{max_m}' has {cross_ratio:.2f}x larger empirical_se "
                                    f"({max_ese:.4f}) than same-estimand competitor '{min_m}' ({min_ese:.4f}) "
                                    f"in cell '{dgp_id}' (group='{grp_key}')."
                                ),
                                remediation=(
                                    "Clip/stabilize propensity and cluster weights (e.g., propensity in [0.05, 0.95], "
                                    "normalized Hajek weights sum(w*psi)/sum(w)), and verify small-cluster cross-fitting "
                                    "folds do not divide by near-zero denominators."
                                ),
                            )
                        )
                    elif cross_ratio > 5.0:
                        warnings_out.append(
                            f"Cross-arm SE ratio is {cross_ratio:.2f}x (>5.0x) in '{dgp_id}' "
                            f"between '{max_m}' ({max_ese:.4f}) and '{min_m}' ({min_ese:.4f}); "
                            "manuscript Results MUST explicitly discuss this finite-sample variance inflation."
                        )

    # Rule 4: Copy-paste duplicate arms check (all competing non-Oracle arms bit-identical)
    non_oracle_methods = [m for m in base_arms if not is_oracle_arm(m)]
    if len(non_oracle_methods) >= 2:
        if replicate_estimates_by_arm is not None:
            avail_rep = [
                np.asarray(replicate_estimates_by_arm[m], dtype=float).ravel()
                for m in non_oracle_methods
                if m in replicate_estimates_by_arm
            ]
            if len(avail_rep) >= 2 and all(a.shape == avail_rep[0].shape for a in avail_rep):
                max_pairwise_diff = max(
                    float(np.nanmax(np.abs(avail_rep[0] - other))) for other in avail_rep[1:]
                )
                if max_pairwise_diff < duplicate_tol:
                    violations.append(
                        SanityViolation(
                            code="DUPLICATE_COPY_PASTE_ARMS",
                            dgp_id=base_id,
                            method=",".join(non_oracle_methods),
                            message=(
                                f"All {len(non_oracle_methods)} competing non-Oracle arms produced bit-identical "
                                f"replicate estimates (max |est_A - est_B| = {max_pairwise_diff:.2e} < {duplicate_tol:.1e})."
                            ),
                            remediation="Implement genuinely distinct estimator logic for each competing arm.",
                        )
                    )
        else:
            # Summary-level check across cells: if every non-Oracle arm has identical (bias, rmse, emp_se)
            first_m = non_oracle_methods[0]
            all_same = True
            for dgp_id, arm_map in sim_cells.items():
                if not isinstance(arm_map, Mapping) or first_m not in arm_map:
                    continue
                ref = arm_map[first_m]
                for other_m in non_oracle_methods[1:]:
                    oth = arm_map.get(other_m)
                    if not isinstance(oth, Mapping):
                        continue
                    diff = max(
                        abs(float(ref.get("bias", 0.0)) - float(oth.get("bias", 0.0))),
                        abs(float(ref.get("rmse", 0.0)) - float(oth.get("rmse", 0.0))),
                        abs(float(ref.get("empirical_se", 0.0)) - float(oth.get("empirical_se", 0.0))),
                        abs(float(ref.get("model_se_mean") or 0.0) - float(oth.get("model_se_mean") or 0.0)),
                    )
                    if diff >= duplicate_tol:
                        all_same = False
                        break
                if not all_same:
                    break
            if all_same:
                violations.append(
                    SanityViolation(
                        code="DUPLICATE_COPY_PASTE_ARMS",
                        dgp_id=base_id,
                        method=",".join(non_oracle_methods),
                        message=(
                            f"All {len(non_oracle_methods)} competing non-Oracle arms yielded bit-identical "
                            f"bias, RMSE, and empirical SE (< {duplicate_tol:.1e}) across evaluated cells."
                        ),
                        remediation="Ensure each competing arm executes its own estimator rather than aliasing one array.",
                    )
                )

    # Optional N_small vs 2 * N_small consistency diagnostics
    scaling_diag: dict[str, Any] = {}
    checked_scale = False
    if results_large is not None:
        large_cells = (results_large.get("simulation_cells") or {}).get(base_id) or {}
        if isinstance(large_cells, Mapping) and large_cells:
            checked_scale = True
            for method in non_oracle_methods:
                s_rec = base_arms.get(method)
                l_rec = large_cells.get(method)
                if not isinstance(s_rec, Mapping) or not isinstance(l_rec, Mapping):
                    continue
                se_s = float(s_rec.get("empirical_se", 0.0))
                se_l = float(l_rec.get("empirical_se", 0.0))
                rmse_s = float(s_rec.get("rmse", 0.0))
                rmse_l = float(l_rec.get("rmse", 0.0))
                ratio_se = (se_l / se_s) if se_s > 1e-10 else 1.0
                ratio_rmse = (rmse_l / rmse_s) if rmse_s > 1e-10 else 1.0
                scaling_diag[str(method)] = {
                    "emp_se_small": round(se_s, 6),
                    "emp_se_large": round(se_l, 6),
                    "emp_se_ratio_large_over_small": round(ratio_se, 4),
                    "rmse_small": round(rmse_s, 6),
                    "rmse_large": round(rmse_l, 6),
                    "rmse_ratio_large_over_small": round(ratio_rmse, 4),
                }
                if ratio_se > 1.35:
                    warnings_out.append(
                        f"Arm '{method}' empirical SE increased at 2x sample size "
                        f"({se_s:.4f} -> {se_l:.4f}); verify QMARS_SAMPLE_SIZE_SCALE handling."
                    )

    # Rule 5 (V10 M3): Pairwise non-Oracle arm degeneracy, bias-correction directionality,
    # DGP target realization, and crossover grid non-collapse checks.
    violations.extend(
        evaluate_v10_execution_oracles(
            results_small,
            baseline_dgp_id=base_id,
            duplicate_tol=max(duplicate_tol, 1e-10),
        )
    )

    return SanityOracleReport(
        passed=len(violations) == 0,
        replications_sanity=r_sanity,
        baseline_dgp_id=base_id,
        n_small_vs_large_checked=checked_scale,
        violations=tuple(violations),
        warnings=tuple(warnings_out),
        scaling_diagnostics=scaling_diag,
    )


def run_sanity_oracle_subprocess(
    *,
    sim_script: str | Path,
    frozen_protocol_path: str | Path,
    candidate_dir: str | Path,
    repo_root: str | Path,
    sanity_reps: int = 30,
    timeout_s: int = 180,
    strict_baseline_validity: bool = True,
) -> SanityOracleReport:
    """Execute `generated_sim.py` at `R = 25` for `N_small` (1.0x) and `2 * N_small` (2.0x) and audit."""
    cdir = Path(candidate_dir)
    root = Path(repo_root)
    work_small = cdir / "_sanity_small"
    work_large = cdir / "_sanity_large"
    shutil.rmtree(work_small, ignore_errors=True)
    shutil.rmtree(work_large, ignore_errors=True)
    work_small.mkdir(parents=True, exist_ok=True)
    work_large.mkdir(parents=True, exist_ok=True)

    try:
        from qmars.kernel.sandbox_runner import UnifiedSandboxRunner

        sb_runner = UnifiedSandboxRunner(root)
        results_by_scale: dict[str, dict[str, Any]] = {}
        for label, scale, wdir in (("small", "1.0", work_small), ("large", "2.0", work_large)):
            run_res = sb_runner.run_python_script(
                sim_script,
                [
                    "--frozen-protocol",
                    str(frozen_protocol_path),
                    "--output-dir",
                    str(wdir),
                    "--replications",
                    str(sanity_reps),
                ],
                work_dir=wdir,
                timeout_s=timeout_s,
                extra_env={"QMARS_SAMPLE_SIZE_SCALE": scale},
            )
            if run_res.timed_out:
                rep = SanityOracleReport(
                    passed=False,
                    replications_sanity=sanity_reps,
                    baseline_dgp_id="<subprocess_timeout>",
                    n_small_vs_large_checked=False,
                    violations=(
                        SanityViolation(
                            code="SANITY_SUBPROCESS_TIMEOUT",
                            dgp_id=f"scale_{scale}",
                            method="<all>",
                            message=(
                                f"generated_sim.py timed out after {timeout_s}s during R={sanity_reps} "
                                f"sanity run (scale={scale})."
                            ),
                            remediation=(
                                "Vectorize per-replicate computations in NumPy (avoid nested Python/scipy "
                                "scalar optimization loops such as multivariate_normal.cdf per item pair, "
                                "inner bootstrap loops, or per-cluster DataFrame allocations) so R=25 runs in <5s."
                            ),
                        ),
                    ),
                )
                rep.save(cdir / "sanity_oracle_report.json")
                return rep
            res_p = wdir / "results.json"
            if run_res.returncode != 0 or not res_p.is_file():
                rep = SanityOracleReport(
                    passed=False,
                    replications_sanity=sanity_reps,
                    baseline_dgp_id="<subprocess_error>",
                    n_small_vs_large_checked=False,
                    violations=(
                        SanityViolation(
                            code="SANITY_SUBPROCESS_CRASH",
                            dgp_id=f"scale_{scale}",
                            method="<all>",
                            message=(
                                f"generated_sim.py failed during R={sanity_reps} sanity run (scale={scale}, "
                                f"rc={run_res.returncode}): {run_res.stderr[-800:]}"
                            ),
                            remediation="Fix runtime exception in generated_sim.py across sample size scales.",
                        ),
                    ),
                )
                rep.save(cdir / "sanity_oracle_report.json")
                return rep
            results_by_scale[label] = json.loads(res_p.read_text(encoding="utf-8"))

        report = evaluate_sanity_on_results(
            results_by_scale["small"],
            results_by_scale.get("large"),
            strict_baseline_validity=strict_baseline_validity,
        )
        report.save(cdir / "sanity_oracle_report.json")
        return report
    finally:
        shutil.rmtree(work_small, ignore_errors=True)
        shutil.rmtree(work_large, ignore_errors=True)


_VARIANCE_ONLY_SUFFIX_RE = re.compile(
    r"_(?:iid|ols_se|naivese|naive_se|twostep_se|robust_se|hc[0-4]|cr[0-3]|crve|jackknife|dagjk|jk|boot|bootstrap|wild|sandwich|satterthwaite|bm|kr|reml)$",
    re.IGNORECASE,
)
_SE_COMPARATOR_TOKEN_RE = re.compile(
    r"(?:naivese|naive_se|twostep|local_sam|hc[0-4]|cr[0-3]|crve|jackknife|dagjk|boot|sandwich|satterthwaite|_bm$|_kr$)",
    re.IGNORECASE,
)
_BIAS_CORRECTED_ARM_RE = re.compile(
    r"(?:croon|bias_corr|biascorr|debiased|nickell_corr|nickellcorr|bc_fsr)",
    re.IGNORECASE,
)
_UNCORRECTED_COUNTERPART_RE = re.compile(
    r"(?:naive|uncorrected|raw_fsr|fsr_naive|sum_score|person_mean|personmeancentered|within_ols)",
    re.IGNORECASE,
)


def _point_estimator_stem(arm_name: str) -> str:
    s = re.sub(r"^arm_[a-z0-9]+_", "", str(arm_name or "").strip().lower())
    prev = None
    while s != prev:
        prev = s
        s = _VARIANCE_ONLY_SUFFIX_RE.sub("", s)
    return s


def evaluate_v10_execution_oracles(
    results_obj: Mapping[str, Any],
    *,
    protocol_extra: Mapping[str, Any] | None = None,
    baseline_dgp_id: str | None = None,
    duplicate_tol: float = 1e-10,
    strict_replications: bool = False,
) -> list[SanityViolation]:
    """Deterministic V10 Milestone M3 execution oracles (`L4`, `L5`, `L7` hard guards).

    Enforces:
      1. `DGP_TARGET_NOT_REALIZED`: realized DGP moments (`icc`, `missing_rate`,
         `cluster_size_cv`, `treatment_prevalence`, `overlap_rate`) match nominal targets.
      2. `COLLAPSED_CROSSOVER_GRID`: `assumption_relaxation` studies realize >= 4 distinct
         violation-severity points when a severity grid is specified.
      3. `PAIRWISE_DUPLICATE_ARM_BUG` & `EMPIRICAL_ARM_CLONE_BUG`: no two distinct competing
         non-Oracle point estimators alias to bit-identical estimates across stress cells or
         real-data empirical illustrations (`B1` TIMSS 30.623 == 30.623 & `B3` MICE == CC guard).
      4. `BIAS_CORRECTED_ARM_WORSE_THAN_NAIVE`: any named bias-corrected arm (`croon`,
         `nickell_corrected`, `bias_corrected`) must reduce `|bias|` below its naive counterpart
         in at least one bias-active regime (`B1` broken Croon formula guard).
      5. `UNDERPOWERED_EXPLORATORY_REPLICATIONS`: when `strict_replications=True`,
         `replications_executed >= target_replications` (`M3` R=250/1900 guard).
    """
    violations: list[SanityViolation] = []
    sim_cells = results_obj.get("simulation_cells") or {}
    p_extra = dict(protocol_extra or {})

    # 1. Strict confirmatory replication count check (when requested)
    if strict_replications:
        r_exec = int(results_obj.get("replications_executed") or 0)
        r_targ = int(results_obj.get("target_replications") or p_extra.get("target_replications") or 0)
        if r_targ > 0 and r_exec < r_targ:
            violations.append(
                SanityViolation(
                    code="UNDERPOWERED_EXPLORATORY_REPLICATIONS",
                    dgp_id="<global>",
                    method="<all>",
                    message=f"Executed replications ({r_exec}) < frozen confirmatory target ({r_targ}).",
                    remediation="Re-execute generated_sim.py at the full frozen confirmatory replication count R.",
                )
            )

    # 2. DGP Target-Realization Gate
    cell_targets = results_obj.get("cell_targets") or p_extra.get("cell_targets") or {}
    cell_diags = results_obj.get("cell_diagnostics") or {}
    if isinstance(cell_targets, Mapping) and isinstance(cell_diags, Mapping):
        checked_metrics = ("icc", "missing_rate", "cluster_size_cv", "treatment_prevalence", "overlap_rate")
        for dgp_id, targ_map in cell_targets.items():
            diag_map = cell_diags.get(dgp_id)
            if not isinstance(targ_map, Mapping) or not isinstance(diag_map, Mapping):
                continue
            for mkey in checked_metrics:
                if mkey not in targ_map or targ_map[mkey] is None:
                    continue
                obs_raw = diag_map.get(f"realized_{mkey}", diag_map.get(mkey))
                if obs_raw is None:
                    continue
                targ_v = float(targ_map[mkey])
                obs_v = float(obs_raw)
                tol = max(0.08, 0.35 * abs(targ_v))
                if abs(obs_v - targ_v) > tol:
                    violations.append(
                        SanityViolation(
                            code="DGP_TARGET_NOT_REALIZED",
                            dgp_id=str(dgp_id),
                            method="<dgp>",
                            message=(
                                f"Cell '{dgp_id}' nominal {mkey}={targ_v:.3f} but realized {obs_v:.3f} "
                                f"(|diff|={abs(obs_v - targ_v):.3f} > tol={tol:.3f})."
                            ),
                            remediation=f"Calibrate the data-generating mechanism in '{dgp_id}' so realized {mkey} matches {targ_v:.3f}.",
                        )
                    )

    # 3. Assumption-Relaxation >= 4 Distinct Severity Points Gate (`M2` collapsed crossover fix)
    gap_type = str(results_obj.get("gap_type") or p_extra.get("gap_type") or "").strip().lower()
    if gap_type == "assumption_relaxation" and isinstance(sim_cells, Mapping) and sim_cells:
        severities: set[float] = set()
        for dgp_id in sim_cells:
            for src_map in (
                cell_diags.get(dgp_id) if isinstance(cell_diags, Mapping) else None,
                cell_targets.get(dgp_id) if isinstance(cell_targets, Mapping) else None,
            ):
                if isinstance(src_map, Mapping):
                    for skey in ("violation_severity", "delta", "severity"):
                        if skey in src_map and src_map[skey] is not None:
                            severities.add(round(float(src_map[skey]), 5))
        if severities and len(severities) < 4:
            violations.append(
                SanityViolation(
                    code="COLLAPSED_CROSSOVER_GRID",
                    dgp_id="<crossover_grid>",
                    method="<dgp>",
                    message=(
                        f"assumption_relaxation grid realized only {len(severities)} distinct violation_severity "
                        f"level(s) {sorted(severities)}; >= 4 distinct severity levels (including delta=0) required."
                    ),
                    remediation="Span at least 4 monotone violation-severity levels (delta = 0, mild, moderate, severe) to locate the 2xMCSE crossover.",
                )
            )

    # 4. Pairwise Non-Oracle Arm Degeneracy in Stress Cells (`B3` MICE == CC guard)
    if isinstance(sim_cells, Mapping) and sim_cells:
        base_id = baseline_dgp_id or select_baseline_dgp_id(sim_cells)
        stress_ids = [str(k) for k in sim_cells if str(k) != base_id]
        check_ids = stress_ids or [base_id]
        first_map = sim_cells.get(base_id) or next(iter(sim_cells.values()))
        non_oracle = [str(m) for m in (first_map or {}) if not is_oracle_arm(str(m))]

        for idx_a, arm_a in enumerate(non_oracle):
            for arm_b in non_oracle[idx_a + 1 :]:
                if _comparable_estimand_group(arm_a) != _comparable_estimand_group(arm_b):
                    continue
                same_point_stem = _point_estimator_stem(arm_a) == _point_estimator_stem(arm_b)
                max_point_diff = 0.0
                max_se_diff = 0.0
                compared_cells = 0
                for cid in check_ids:
                    cmap = sim_cells.get(cid) or {}
                    ra = cmap.get(arm_a)
                    rb = cmap.get(arm_b)
                    if not isinstance(ra, Mapping) or not isinstance(rb, Mapping):
                        continue
                    compared_cells += 1
                    max_point_diff = max(
                        max_point_diff,
                        abs(float(ra.get("bias", 0.0)) - float(rb.get("bias", 0.0))),
                        abs(float(ra.get("rmse", 0.0)) - float(rb.get("rmse", 0.0))),
                    )
                    max_se_diff = max(
                        max_se_diff,
                        abs(float(ra.get("model_se_mean") or 0.0) - float(rb.get("model_se_mean") or 0.0)),
                    )
                if compared_cells > 0:
                    has_se_comp = same_point_stem or bool(
                        _SE_COMPARATOR_TOKEN_RE.search(arm_a) or _SE_COMPARATOR_TOKEN_RE.search(arm_b)
                    )
                    is_clone = (
                        (max_point_diff < duplicate_tol and max_se_diff < duplicate_tol)
                        if has_se_comp
                        else (max_point_diff < duplicate_tol and len(stress_ids) >= 1)
                    )
                    if is_clone:
                        violations.append(
                            SanityViolation(
                                code="PAIRWISE_DUPLICATE_ARM_BUG",
                                dgp_id=check_ids[0],
                                method=f"{arm_a},{arm_b}",
                                message=(
                                    f"Distinct non-Oracle arms '{arm_a}' and '{arm_b}' produced identical "
                                    f"point/RMSE metrics (max diff={max_point_diff:.2e}, SE diff={max_se_diff:.2e}) across {compared_cells} cell(s)."
                                ),
                                remediation=f"Implement distinct estimation mechanics for '{arm_a}' vs '{arm_b}' (do not alias one estimator to another).",
                            )
                        )

        # 5. Bias-Corrected Arm Directionality Check (`B1` Croon formula bug guard)
        r_exec_val = max(int(results_obj.get("replications_executed") or 25), 1)
        bc_arms = [m for m in non_oracle if _BIAS_CORRECTED_ARM_RE.search(m)]
        naive_arms = [m for m in non_oracle if _UNCORRECTED_COUNTERPART_RE.search(m) and m not in bc_arms]
        for bc_m in bc_arms:
            matched_naives = [n for n in naive_arms if _comparable_estimand_group(n) == _comparable_estimand_group(bc_m)]
            for nv_m in matched_naives:
                active_bias_cells = 0
                any_improvement = False
                worst_pair: tuple[str, float, float] | None = None
                for cid, cmap in sim_cells.items():
                    if not isinstance(cmap, Mapping):
                        continue
                    r_bc = cmap.get(bc_m)
                    r_nv = cmap.get(nv_m)
                    if not isinstance(r_bc, Mapping) or not isinstance(r_nv, Mapping):
                        continue
                    b_bc = abs(float(r_bc.get("bias", 0.0)))
                    b_nv = abs(float(r_nv.get("bias", 0.0)))
                    se_bc = float(r_bc.get("empirical_se", 0.01))
                    bias_mcse = float(r_bc.get("bias_mcse") or (se_bc / np.sqrt(r_exec_val)))
                    if b_nv >= 0.025:
                        active_bias_cells += 1
                        if b_bc < b_nv:
                            any_improvement = True
                        if b_bc > max(1.15 * b_nv, b_nv + 2.5 * bias_mcse):
                            worst_pair = (str(cid), b_bc, b_nv)
                if active_bias_cells >= 1 and not any_improvement and worst_pair is not None:
                    w_cid, w_bbc, w_bnv = worst_pair
                    violations.append(
                        SanityViolation(
                            code="BIAS_CORRECTED_ARM_WORSE_THAN_NAIVE",
                            dgp_id=w_cid,
                            method=bc_m,
                            message=(
                                f"Bias-corrected arm '{bc_m}' never reduced |bias| below naive counterpart '{nv_m}' "
                                f"and had strictly larger |bias| ({w_bbc:.4f} vs {w_bnv:.4f}) in '{w_cid}'."
                            ),
                            remediation=f"Check sign, reliability matrix, or variance-covariance attenuation denominator in '{bc_m}'.",
                        )
                    )

    # 6. Real-Data Empirical Illustration Pairwise Arm Clone Check (`B1` TIMSS 30.623 == 30.623 guard)
    emp = results_obj.get("empirical_illustration")
    if isinstance(emp, Mapping):
        emp_arms = emp.get("arm_estimates") or emp.get("estimates") or {}
        if isinstance(emp_arms, Mapping):
            e_names = [str(k) for k, v in emp_arms.items() if isinstance(v, Mapping) and not is_oracle_arm(str(k))]
            for idx_a, arm_a in enumerate(e_names):
                for arm_b in e_names[idx_a + 1 :]:
                    if _comparable_estimand_group(arm_a) != _comparable_estimand_group(arm_b):
                        continue
                    va = emp_arms[arm_a]
                    vb = emp_arms[arm_b]
                    est_a = va.get("estimate", va.get("point_estimate"))
                    est_b = vb.get("estimate", vb.get("point_estimate"))
                    se_a = va.get("se", va.get("std_error", 0.0))
                    se_b = vb.get("se", vb.get("std_error", 0.0))
                    if est_a is None or est_b is None:
                        continue
                    same_stem = _point_estimator_stem(arm_a) == _point_estimator_stem(arm_b)
                    p_diff = abs(float(est_a) - float(est_b))
                    s_diff = abs(float(se_a or 0.0) - float(se_b or 0.0))
                    has_se_comp = same_stem or bool(
                        _SE_COMPARATOR_TOKEN_RE.search(arm_a) or _SE_COMPARATOR_TOKEN_RE.search(arm_b)
                    )
                    if (has_se_comp and p_diff < duplicate_tol and s_diff < duplicate_tol) or (
                        not has_se_comp and p_diff < duplicate_tol
                    ):
                        violations.append(
                            SanityViolation(
                                code="EMPIRICAL_ARM_CLONE_BUG",
                                dgp_id=str(emp.get("dataset_id") or "empirical_illustration"),
                                method=f"{arm_a},{arm_b}",
                                message=(
                                    f"Empirical illustration arms '{arm_a}' and '{arm_b}' produced identical "
                                    f"real-data estimate ({float(est_a):.6f}) and SE ({float(se_a or 0.0):.6f})."
                                ),
                                remediation="Apply each competing estimator's distinct weighting/imputation/score logic on the empirical dataset.",
                            )
                        )

    return violations


def verify_table_figure_value_consistency(
    run_dir: str | Path,
    *,
    max_magnitude_factor: float = 1e4,
) -> list[SanityViolation]:
    """Catch extreme Table-vs-Figure numerical desynchronizations (such as `E2`'s `10^13` singular-matrix plot leak)."""
    rdir = Path(run_dir)
    res_p = rdir / "results.json"
    if not res_p.is_file():
        return []
    try:
        res_obj = json.loads(res_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    ref_magnitudes: list[float] = []

    def _collect_reasonable_scalars(node: Any, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(node, Mapping):
            for k, v in node.items():
                kl = str(k).lower()
                if any(tok in kl for tok in ("estimate", "att", "ate", "late", "bias", "rmse", "coef", "effect")):
                    if isinstance(v, (int, float)) and np.isfinite(float(v)):
                        ref_magnitudes.append(abs(float(v)))
                elif isinstance(v, (Mapping, list)):
                    _collect_reasonable_scalars(v, depth + 1)
        elif isinstance(node, list):
            for item in node[:30]:
                _collect_reasonable_scalars(item, depth + 1)

    _collect_reasonable_scalars(res_obj)
    ref_scale = float(np.median(ref_magnitudes)) if ref_magnitudes else 10.0
    scale_cap = max(ref_scale * max_magnitude_factor, 1e6)

    def _collect_json_floats(node: Any, acc: list[float], parent_key: str = "") -> None:
        if isinstance(node, bool) or node is None:
            return
        if isinstance(node, (int, float)):
            # Skip epoch timestamps / byte sizes that are metadata integers rather than plotted coordinates
            if any(tok in parent_key.lower() for tok in ("timestamp", "mtime", "bytes", "size", "seed")):
                return
            val = float(node)
            if np.isfinite(val):
                acc.append(abs(val))
        elif isinstance(node, Mapping):
            for k, v in node.items():
                _collect_json_floats(v, acc, str(k))
        elif isinstance(node, list):
            for item in node:
                _collect_json_floats(item, acc, parent_key)

    violations: list[SanityViolation] = []
    fig_json_candidates = list(rdir.glob("fig_*.json")) + list((rdir / "figures").glob("*.json"))
    for fp in sorted(fig_json_candidates):
        try:
            fobj = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        blob_nums: list[float] = []
        _collect_json_floats(fobj, blob_nums)
        exploding = [v for v in blob_nums if v > scale_cap]
        if exploding:
            violations.append(
                SanityViolation(
                    code="DISPLAY_METADATA_TABLE_DESYNC",
                    dgp_id=fp.name,
                    method="<figure_metadata>",
                    message=(
                        f"Figure metadata '{fp.name}' contains exploding numerical magnitude {max(exploding):.3e} "
                        f"(exceeding table reference scale cap {scale_cap:.3e})."
                    ),
                    remediation="Regularize singular design matrices and assert plotted series match tabular estimates before rendering figures.",
                )
            )
    return violations

