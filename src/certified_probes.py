"""V7 M3.2 — Deterministic Certified Probes & Diagnostics Self-Heal Host Actions.

Zero free-form LLM statistical code. Every recovery action and adaptive probe
in this module is pre-certified, deterministic host Python (with optional
sandboxed R/lavaan execution for psychometric CFA/invariance probes when a
Docker/R executor is provided).

Outputs from adaptive probes are strictly tagged with:
    ``"role": "adaptive_sensitivity"``
    ``"headline_eligible": False``
so the primary pre-specified estimand remains 100% immutable and
``src/claim_ledger.py`` compiles every probe into an atomic Claim Card.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

SCHEMA_VERSION = "v7-adaptive-probes/1"

# ---------------------------------------------------------------------------
# Menu catalogs (shown to Investigator / Diagnostics LLM; strictly enforced)
# ---------------------------------------------------------------------------

CERTIFIED_RECOVERY_ACTIONS: dict[str, dict[str, str]] = {
    "prune_collinear_nuisance_dummies": {
        "description": (
            "Drop constant, near-constant (<5 minority obs), rank-deficient, or "
            "high-VIF unprotected nuisance covariates from analysis_frame.csv / "
            "train_X.csv / test_X.csv while preserving treatment, outcome, cluster, "
            "and grouping columns."
        ),
        "when_to_use": (
            "Rank-deficient design matrix, singular matrix, LinAlgError, "
            "quasi-separation, or collinearity failure."
        ),
    },
    "fallback_overlap_05_95": {
        "description": (
            "Switch causal engine population to overlap_05_95 (pooled propensity "
            "in [0.05, 0.95]) to recover from extreme propensity tails or positivity failure."
        ),
        "when_to_use": (
            "Positivity violation, extreme propensity weights, or empty common support."
        ),
    },
    "drop_sparse_missing_covariates": {
        "description": (
            "Drop unprotected covariates in analysis_frame.csv that contain NaN "
            "or non-numeric values causing EngineError on covariate validation."
        ),
        "when_to_use": (
            "EngineError reporting covariate has missing or non-numeric values."
        ),
    },
    "adjust_bootstrap_strata": {
        "description": (
            "Prune singleton cluster strata (<2 rows per cluster) in analysis_frame.csv "
            "or disable degenerate cluster stratification when bootstrap/sandwich SE fails."
        ),
        "when_to_use": (
            "Cluster bootstrap failure, degenerate strata, or single-observation clusters."
        ),
    },
    "prune_incompatible_secondary_method": {
        "description": (
            "Drop an incompatible secondary method (e.g. M2 matching under ATE) from "
            "secondary_methods / add to exclude_methods while preserving the primary method."
        ),
        "when_to_use": (
            "EngineError reporting M2 matching estimates ATT only or unsupported secondary method."
        ),
    },
    "noop_unrecoverable": {
        "description": (
            "Declare failure unrecoverable by certified host actions so the run fails "
            "closed honestly without fabricating estimates."
        ),
        "when_to_use": (
            "Missing raw outcome/treatment column, zero rows, missing R/Python package, "
            "or structural failure outside the certified actions."
        ),
    },
}

CERTIFIED_PROBE_MENU: dict[str, dict[str, dict[str, Any]]] = {
    "causal_soo": {
        "causal_tighter_caliper": {
            "description": (
                "Re-estimate 1:1 nearest-neighbor propensity matching with tighter "
                "caliper (0.10 SD vs default 0.20 SD) and compare ATT, SE, matched pairs, "
                "and post-match max |SMD|."
            ),
            "params": {"caliper_sd": "float in [0.05, 0.15], default 0.10"},
        },
        "causal_overlap_trim_comparison": {
            "description": (
                "Compare ATT/ATE under [0.05, 0.95] vs tighter [0.10, 0.90] propensity "
                "overlap trimming via interacted regression adjustment and IPW."
            ),
            "params": {},
        },
        "causal_covariate_subset_sensitivity": {
            "description": (
                "Drop the most imbalanced unprotected covariate (or specified covariate) "
                "and re-estimate ATT/ATE + post-adjustment max |SMD| to assess imbalance sensitivity."
            ),
            "params": {"drop_covariate": "optional exact column name"},
        },
        "causal_subgroup_att_stratification": {
            "description": (
                "Stratify ATT across levels of a baseline covariate (enforcing n_treated >= 30 "
                "per subgroup) to inspect effect heterogeneity."
            ),
            "params": {"stratify_by": "optional covariate column name"},
        },
    },
    "causal_itr": {
        "itr_alt_tree_depth": {
            "description": (
                "Compare cross-fitted doubly-robust policy trees at max_depth=2 vs "
                "max_depth=3 on policy value, gain over treat-all/treat-none, and treat share."
            ),
            "params": {},
        },
        "itr_continuous_vs_binary_split": {
            "description": (
                "Compare continuous-threshold DR policy tree against median-binarized "
                "feature splits on cross-fitted value and assignment agreement."
            ),
            "params": {},
        },
        "itr_subgroup_value_decomposition": {
            "description": (
                "Decompose cross-fitted DR CATE and learned-rule value gains across "
                "baseline subgroups (binary indicator or top-covariate tertiles)."
            ),
            "params": {"subgroup_col": "optional covariate column name"},
        },
    },
    "psychometrics": {
        "psy_two_factor_cfa": {
            "description": (
                "Compare 1-factor vs 2-factor CFA (splitting positively worded vs "
                "reverse-keyed items when available, else loading/half split) to diagnose "
                "wording/method factor misfit."
            ),
            "params": {},
        },
        "psy_partial_scalar_invariance": {
            "description": (
                "Free intercept/threshold of the highest-DIF / largest group-residual item "
                "to test partial scalar invariance against metric invariance."
            ),
            "params": {"group_var": "optional grouping variable", "free_item": "optional item name"},
        },
        "psy_item_drop_reliability": {
            "description": (
                "Leave-one-item-out Cronbach's alpha and item-rest correlation sensitivity "
                "identifying whether dropping a weak item improves reliability."
            ),
            "params": {},
        },
    },
    "prediction": {
        "pred_feature_group_ablation": {
            "description": (
                "Ablate the top SHAP predictor's parent feature group from train_X/test_X "
                "and quantify out-of-sample AUC drop relative to the full feature set."
            ),
            "params": {"feature_group": "optional base variable prefix to ablate"},
        },
        "pred_recalibration_brier": {
            "description": (
                "Compare uncalibrated, Platt-sigmoid, and isotonic post-hoc recalibration "
                "via cross-validated OOF Brier score and ECE on held-out test predictions."
            ),
            "params": {},
        },
        "pred_threshold_sensitivity_sweep": {
            "description": (
                "Sweep decision thresholds (0.05..0.50, prevalence, Youden) on best-model "
                "probabilities to report precision, recall, F1, F2, specificity, and flagged rate."
            ),
            "params": {},
        },
    },
}


# ---------------------------------------------------------------------------
# Generic numeric / file helpers
# ---------------------------------------------------------------------------


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _r(val: Any, digits: int = 4) -> float | None:
    x = _finite(val)
    return round(x, digits) if x is not None else None


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_family(task_type: str | None) -> str:
    t = str(task_type or "prediction").strip().lower()
    if t in CERTIFIED_PROBE_MENU:
        return t
    if "itr" in t:
        return "causal_itr"
    if "causal" in t or "soo" in t:
        return "causal_soo"
    if "psy" in t:
        return "psychometrics"
    return "prediction"


def _read_json(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    try:
        data = json.loads(open(path, encoding="utf-8").read())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _extract_post_smds(results: Mapping[str, Any]) -> dict[str, float]:
    """Extract {covariate: abs_post_smd} from nested or flat balance_diagnostics."""
    bd = results.get("balance_diagnostics")
    out: dict[str, float] = {}
    if not isinstance(bd, Mapping):
        return out
    direct = bd.get("post_adjustment_smd")
    if isinstance(direct, Mapping):
        for k, v in direct.items():
            fv = _finite(v)
            if fv is not None:
                out[str(k)] = abs(fv)
        return out
    # Nested by method (e.g., {"M2": {"post_adjustment_smd": ...}, "M3": ...})
    for _method, sub in bd.items():
        if not isinstance(sub, Mapping):
            continue
        ps = sub.get("post_adjustment_smd")
        if isinstance(ps, Mapping):
            for k, v in ps.items():
                fv = _finite(v)
                if fv is not None:
                    prev = out.get(str(k), 0.0)
                    out[str(k)] = max(prev, abs(fv))
    return out


# ---------------------------------------------------------------------------
# Deterministic Anomaly Trigger Detector ($0)
# ---------------------------------------------------------------------------


def detect_diagnostic_anomalies(
    *,
    task_type: str | None,
    results_object: Mapping[str, Any] | None,
    research_spec: Mapping[str, Any] | None = None,
    data_report: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically detect empirical anomalies warranting adaptive probes."""
    family = _normalize_family(task_type or (research_spec or {}).get("task_type"))
    res = results_object if isinstance(results_object, Mapping) else {}
    dr = data_report if isinstance(data_report, Mapping) else {}
    anomalies: list[dict[str, Any]] = []

    if family == "causal_soo":
        post_smds = _extract_post_smds(res)
        if post_smds:
            worst_cov = max(post_smds, key=lambda k: post_smds[k])
            max_smd = post_smds[worst_cov]
            if max_smd > 0.10:
                anomalies.append(
                    {
                        "anomaly_id": "post_smd_imbalance",
                        "metric": "max_post_smd",
                        "value": round(max_smd, 4),
                        "threshold": 0.10,
                        "worst_covariate": worst_cov,
                        "summary": f"Post-adjustment |SMD| exceeds 0.10 ({worst_cov}={max_smd:.3f}).",
                        "suggested_probes": [
                            "causal_tighter_caliper",
                            "causal_covariate_subset_sensitivity",
                        ],
                    }
                )
        # Estimator disagreement > 2 SE
        engine = res.get("engine") if isinstance(res.get("engine"), Mapping) else {}
        disagreements = engine.get("method_disagreements")
        if isinstance(disagreements, list) and disagreements:
            max_se_gap = max(
                (_finite(d.get("standard_errors")) or 0.0 for d in disagreements if isinstance(d, Mapping)),
                default=0.0,
            )
            anomalies.append(
                {
                    "anomaly_id": "estimator_disagreement",
                    "metric": "max_se_disagreement",
                    "value": round(max_se_gap, 3),
                    "threshold": 2.0,
                    "summary": (
                        f"{len(disagreements)} secondary estimator(s) diverge from primary "
                        f"by >2 SE (max {max_se_gap:.2f} SE)."
                    ),
                    "suggested_probes": [
                        "causal_overlap_trim_comparison",
                        "causal_tighter_caliper",
                    ],
                }
            )
        else:
            # Compute spread across M1..M5 estimates if engine record absent
            estimates = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
            pts: list[tuple[str, float, float | None]] = []
            for m, blk in estimates.items():
                if not isinstance(blk, Mapping) or blk.get("role") == "sensitivity":
                    continue
                pt = _finite(blk.get("point_estimate") if blk.get("point_estimate") is not None else blk.get("ate"))
                se = _finite(blk.get("se"))
                if pt is not None:
                    pts.append((str(m), pt, se))
            if len(pts) >= 2:
                spread = max(p[1] for p in pts) - min(p[1] for p in pts)
                ses = [p[2] for p in pts if p[2] is not None and p[2] > 0]
                ref_se = min(ses) if ses else None
                if ref_se and spread > 2.0 * ref_se:
                    anomalies.append(
                        {
                            "anomaly_id": "estimator_disagreement",
                            "metric": "estimator_spread_se_ratio",
                            "value": round(spread / ref_se, 3),
                            "threshold": 2.0,
                            "summary": f"Cross-estimator spread ({spread:.4f}) exceeds 2x SE ({ref_se:.4f}).",
                            "suggested_probes": [
                                "causal_overlap_trim_comparison",
                                "causal_tighter_caliper",
                            ],
                        }
                    )
        # Propensity extreme tail
        pos = res.get("positivity_diagnostics") if isinstance(res.get("positivity_diagnostics"), Mapping) else {}
        tail = _finite(pos.get("extreme_tail_fraction"))
        if tail is not None and tail > 0.05:
            anomalies.append(
                {
                    "anomaly_id": "propensity_extreme_tails",
                    "metric": "extreme_tail_fraction",
                    "value": round(tail, 4),
                    "threshold": 0.05,
                    "summary": f"Propensity extreme tail fraction is {tail:.3f} (> 0.05).",
                    "suggested_probes": [
                        "causal_overlap_trim_comparison",
                        "causal_tighter_caliper",
                    ],
                }
            )
        # Subgroup spread
        sub_att = res.get("subgroup_att") if isinstance(res.get("subgroup_att"), Mapping) else {}
        for attr, groups in sub_att.items():
            if not isinstance(groups, Mapping):
                continue
            vals = [
                _finite(g.get("att") if g.get("att") is not None else g.get("point_estimate"))
                for g in groups.values()
                if isinstance(g, Mapping) and g.get("estimable") is not False and g.get("low_n") is not True
            ]
            clean_vals = [v for v in vals if v is not None]
            if len(clean_vals) >= 2 and (max(clean_vals) - min(clean_vals)) > 0.05:
                anomalies.append(
                    {
                        "anomaly_id": f"subgroup_att_spread_{attr}",
                        "metric": "subgroup_att_range",
                        "value": round(max(clean_vals) - min(clean_vals), 4),
                        "threshold": 0.05,
                        "summary": f"Subgroup ATT spread across {attr} is {max(clean_vals) - min(clean_vals):.3f} (> 0.05).",
                        "suggested_probes": ["causal_subgroup_att_stratification"],
                    }
                )
                break

    elif family == "causal_itr":
        est = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
        m6 = est.get("M6") if isinstance(est.get("M6"), Mapping) else {}
        m7 = est.get("M7") if isinstance(est.get("M7"), Mapping) else {}
        share = _finite(m6.get("share_treated_by_rule"))
        gain = _finite(m7.get("value_gain_vs_best_constant"))
        gain_lo = _finite(m7.get("gain_ci_lower"))
        gain_hi = _finite(m7.get("gain_ci_upper"))
        if (
            (share is not None and (share >= 0.90 or share <= 0.10))
            or (gain is not None and gain <= 0.0)
            or (gain_lo is not None and gain_hi is not None and gain_lo <= 0.0 <= gain_hi)
        ):
            anomalies.append(
                {
                    "anomaly_id": "degenerate_or_null_policy_tree",
                    "metric": "value_gain_vs_best_constant",
                    "value": round(gain, 5) if gain is not None else share,
                    "threshold": 0.0,
                    "summary": (
                        f"Learned ITR policy shows near-constant assignment (treat_share={share}) "
                        f"or non-positive/CI-overlapping gain vs best constant (gain={gain})."
                    ),
                    "suggested_probes": [
                        "itr_alt_tree_depth",
                        "itr_continuous_vs_binary_split",
                    ],
                }
            )
        # Subgroup value parity spread
        parity = m7.get("subgroup_value_parity") if isinstance(m7.get("subgroup_value_parity"), Mapping) else {}
        for attr, groups in parity.items():
            if not isinstance(groups, Mapping):
                continue
            vals = [
                _finite(g.get("policy_value"))
                for g in groups.values()
                if isinstance(g, Mapping)
            ]
            clean_vals = [v for v in vals if v is not None]
            if len(clean_vals) >= 2 and (max(clean_vals) - min(clean_vals)) > 0.05:
                anomalies.append(
                    {
                        "anomaly_id": f"itr_subgroup_spread_{attr}",
                        "metric": "subgroup_value_range",
                        "value": round(max(clean_vals) - min(clean_vals), 4),
                        "threshold": 0.05,
                        "summary": f"ITR subgroup policy value spread across {attr} is {max(clean_vals) - min(clean_vals):.3f}.",
                        "suggested_probes": ["itr_subgroup_value_decomposition"],
                    }
                )
                break

    elif family == "psychometrics":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        cfa = mr.get("P3_cfa") if isinstance(mr.get("P3_cfa"), Mapping) else {}
        fit = cfa.get("fit") if isinstance(cfa.get("fit"), Mapping) else {}
        fit_r = cfa.get("fit_robust") if isinstance(cfa.get("fit_robust"), Mapping) else {}
        rmsea = max(
            [v for v in (_finite(fit.get("rmsea")), _finite(fit_r.get("rmsea.robust")), _finite(fit_r.get("rmsea"))) if v is not None],
            default=None,
        )
        cfi = min(
            [v for v in (_finite(fit.get("cfi")), _finite(fit_r.get("cfi.robust")), _finite(fit_r.get("cfi"))) if v is not None],
            default=None,
        )
        if (rmsea is not None and rmsea > 0.08) or (cfi is not None and cfi < 0.95):
            anomalies.append(
                {
                    "anomaly_id": "cfa_misfit",
                    "metric": "rmsea_or_cfi",
                    "value": round(rmsea, 4) if rmsea is not None else round(cfi or 0.0, 4),
                    "threshold": 0.08,
                    "summary": f"CFA fit indicates misfit (RMSEA={rmsea}, CFI={cfi}).",
                    "suggested_probes": ["psy_two_factor_cfa", "psy_item_drop_reliability"],
                }
            )
        # Invariance below scalar
        inv = mr.get("P6_invariance") if isinstance(mr.get("P6_invariance"), Mapping) else {}
        for gvar, blk in inv.items():
            if not isinstance(blk, Mapping):
                continue
            highest = str(blk.get("highest_level_held") or "").strip().lower()
            if highest and highest not in ("scalar", "strict"):
                anomalies.append(
                    {
                        "anomaly_id": f"invariance_below_scalar_{gvar}",
                        "metric": "highest_level_held",
                        "value": highest,
                        "threshold": "scalar",
                        "summary": f"Measurement invariance across {gvar} stopped at {highest!r} (< scalar).",
                        "suggested_probes": ["psy_partial_scalar_invariance"],
                    }
                )
        # DIF flagged items
        dif_flagged = res.get("dif_flagged_items")
        if isinstance(dif_flagged, list) and dif_flagged:
            anomalies.append(
                {
                    "anomaly_id": "dif_items_flagged",
                    "metric": "n_dif_flagged",
                    "value": len(dif_flagged),
                    "threshold": 0,
                    "summary": f"{len(dif_flagged)} item(s) flagged for DIF: {dif_flagged[:5]}.",
                    "suggested_probes": ["psy_partial_scalar_invariance", "psy_item_drop_reliability"],
                }
            )
        # Weak reliability or item loading < 0.40
        ctt = mr.get("P1_ctt") if isinstance(mr.get("P1_ctt"), Mapping) else {}
        alpha = _finite(ctt.get("cronbach_alpha") if ctt.get("cronbach_alpha") is not None else ctt.get("alpha"))
        loadings = cfa.get("loadings") if isinstance(cfa.get("loadings"), list) else []
        min_loading = min(
            (
                abs(v)
                for row in loadings
                if isinstance(row, Mapping)
                for v in (_finite(row.get("std_loading") if row.get("std_loading") is not None else row.get("est_std")),)
                if v is not None
            ),
            default=None,
        )
        if (alpha is not None and alpha < 0.75) or (min_loading is not None and min_loading < 0.50):
            anomalies.append(
                {
                    "anomaly_id": "reliability_or_weak_loading",
                    "metric": "alpha_or_min_loading",
                    "value": round(min_loading if min_loading is not None and min_loading < 0.50 else (alpha or 0.0), 4),
                    "threshold": 0.50,
                    "summary": f"Borderline reliability (alpha={alpha}) or weak item loading (min={min_loading}).",
                    "suggested_probes": ["psy_item_drop_reliability", "psy_two_factor_cfa"],
                }
            )

    else:  # prediction
        cal = res.get("calibration") if isinstance(res.get("calibration"), Mapping) else {}
        ece = _finite(cal.get("ece"))
        brier = _finite(cal.get("brier"))
        slope = _finite(cal.get("calibration_slope"))
        base_rate = _finite(cal.get("base_rate") if cal.get("base_rate") is not None else dr.get("class_balance"))
        if (
            (ece is not None and ece > 0.05)
            or (brier is not None and brier > 0.15)
            or (slope is not None and (slope < 0.85 or slope > 1.15))
        ):
            anomalies.append(
                {
                    "anomaly_id": "calibration_drift",
                    "metric": "ece_brier_slope",
                    "value": round(ece if ece is not None else (brier or 0.0), 4),
                    "threshold": 0.05,
                    "summary": f"Calibration warrants recalibration check (ECE={ece}, Brier={brier}, slope={slope}).",
                    "suggested_probes": ["pred_recalibration_brier"],
                }
            )
        if base_rate is not None and (base_rate < 0.20 or base_rate > 0.80):
            anomalies.append(
                {
                    "anomaly_id": "class_imbalance_threshold_sensitivity",
                    "metric": "base_rate",
                    "value": round(base_rate, 4),
                    "threshold": 0.20,
                    "summary": f"Outcome base rate is imbalanced ({base_rate:.3f}); decision threshold tradeoff is material.",
                    "suggested_probes": ["pred_threshold_sensitivity_sweep", "pred_recalibration_brier"],
                }
            )
        top_feats = res.get("top_features") if isinstance(res.get("top_features"), list) else []
        shap_vals = [
            _finite(f.get("shap_mean_abs") if f.get("shap_mean_abs") is not None else f.get("importance"))
            for f in top_feats
            if isinstance(f, Mapping)
        ]
        clean_shaps = [v for v in shap_vals if v is not None and v > 0]
        if len(clean_shaps) >= 2 and (clean_shaps[0] / sum(clean_shaps)) > 0.35:
            anomalies.append(
                {
                    "anomaly_id": "dominant_feature_concentration",
                    "metric": "top_feature_shap_share",
                    "value": round(clean_shaps[0] / sum(clean_shaps), 4),
                    "threshold": 0.35,
                    "summary": (
                        f"Top predictor accounts for {clean_shaps[0] / sum(clean_shaps):.1%} "
                        "of top-feature attribution; ablation tests reliance on single construct."
                    ),
                    "suggested_probes": ["pred_feature_group_ablation"],
                }
            )
        sub_perf = res.get("subgroup_performance") if isinstance(res.get("subgroup_performance"), Mapping) else {}
        for attr, groups in sub_perf.items():
            if not isinstance(groups, Mapping):
                continue
            vals = [
                _finite(g.get("auc"))
                for g in groups.values()
                if isinstance(g, Mapping)
                and g.get("estimable") is not False
                and g.get("low_n") is not True
            ]
            clean_vals = [v for v in vals if v is not None]
            if len(clean_vals) >= 2 and (max(clean_vals) - min(clean_vals)) > 0.05:
                anomalies.append(
                    {
                        "anomaly_id": f"subgroup_auc_gap_{attr}",
                        "metric": "subgroup_auc_gap",
                        "value": round(max(clean_vals) - min(clean_vals), 4),
                        "threshold": 0.05,
                        "summary": (
                            f"Subgroup AUC gap across {attr} (estimable cells only) is "
                            f"{max(clean_vals) - min(clean_vals):.3f} (> 0.05)."
                        ),
                        "suggested_probes": ["pred_threshold_sensitivity_sweep", "pred_feature_group_ablation"],
                    }
                )
                break

    return anomalies


# ---------------------------------------------------------------------------
# Diagnostics Self-Heal Certified Host Recovery Actions
# ---------------------------------------------------------------------------


def apply_certified_recovery_action(
    action_id: str,
    *,
    output_dir: str,
    research_spec: dict[str, Any],
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one pre-certified host recovery action on disk/spec safely.

    Never invents estimates or touches protected treatment/outcome/cluster
    columns. Returns a structured audit record describing exact changes made.
    """
    action = str(action_id or "").strip()
    if action not in CERTIFIED_RECOVERY_ACTIONS:
        return {
            "action_id": action,
            "applied": False,
            "error": f"Unknown recovery action {action!r}",
        }
    if action == "noop_unrecoverable":
        return {"action_id": action, "applied": False, "reason": "declared_unrecoverable"}

    if action == "fallback_overlap_05_95":
        spec_mut = copy.deepcopy(research_spec)
        spec_mut["overlap_population"] = {
            "propensity_min": 0.05,
            "propensity_max": 0.95,
            "source": "v7_diagnostics_self_heal",
        }
        return {
            "action_id": action,
            "applied": True,
            "updated_spec": spec_mut,
            "detail": "Set overlap_population to [0.05, 0.95] for engine recovery.",
        }

    if action == "prune_incompatible_secondary_method":
        spec_mut = copy.deepcopy(research_spec)
        estimand = str(spec_mut.get("target_estimand_hint") or spec_mut.get("estimand") or "").upper()
        primary = str(spec_mut.get("primary_method") or "")
        excluded = list(spec_mut.get("exclude_methods") or [])
        secondaries = list(spec_mut.get("secondary_methods") or [])
        dropped: list[str] = []
        target_method = str((params or {}).get("method") or "").strip()
        if target_method and target_method != primary and target_method in secondaries:
            secondaries.remove(target_method)
            if target_method not in excluded:
                excluded.append(target_method)
            dropped.append(target_method)
        elif estimand == "ATE" and "M2" in secondaries and primary != "M2":
            secondaries.remove("M2")
            if "M2" not in excluded:
                excluded.append("M2")
            dropped.append("M2")
        if not dropped:
            return {
                "action_id": action,
                "applied": False,
                "detail": "No incompatible non-primary secondary method found to prune.",
            }
        spec_mut["secondary_methods"] = secondaries
        spec_mut["exclude_methods"] = excluded
        return {
            "action_id": action,
            "applied": True,
            "updated_spec": spec_mut,
            "dropped_methods": dropped,
            "detail": f"Pruned incompatible secondary method(s): {dropped}.",
        }

    # Frame-level actions operate on analysis_frame.csv + analysis_frame.json
    meta_path = os.path.join(output_dir, "analysis_frame.json")
    frame_path = os.path.join(output_dir, "analysis_frame.csv")
    if not os.path.isfile(frame_path):
        return {
            "action_id": action,
            "applied": False,
            "detail": "analysis_frame.csv not present on disk.",
        }

    meta = _read_json(meta_path)
    df = pd.read_csv(frame_path)
    protected: set[str] = {"_split", "_school_id"}
    for key in ("treatment_col", "outcome_col", "group_col"):
        val = meta.get(key)
        if val:
            protected.add(str(val))
    for key in ("treatment", "outcome", "outcome_variable", "group_variable"):
        val = research_spec.get(key)
        if isinstance(val, str) and val:
            protected.add(val)
        elif isinstance(val, Mapping) and val.get("variable"):
            protected.add(str(val["variable"]))

    if action == "drop_sparse_missing_covariates":
        bad_cols: list[str] = []
        for col in list(df.columns):
            if col in protected:
                continue
            num = pd.to_numeric(df[col], errors="coerce")
            if num.isna().any() or np.isinf(num.to_numpy(dtype=float)).any():
                bad_cols.append(col)
        if not bad_cols:
            return {
                "action_id": action,
                "applied": False,
                "detail": "No unprotected covariates with missing/non-numeric/infinite values found.",
            }
        df_clean = df.drop(columns=bad_cols)
        df_clean.to_csv(frame_path, index=False)
        new_sha = _sha256_file(frame_path)
        if meta:
            meta["columns"] = list(df_clean.columns)
            meta["sha256"] = new_sha
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
        spec_mut = _prune_orphaned_adjustment_vars(research_spec, list(df_clean.columns))
        return {
            "action_id": action,
            "applied": True,
            "dropped_columns": bad_cols,
            "updated_spec": spec_mut,
            "new_frame_sha256": new_sha,
            "detail": f"Dropped {len(bad_cols)} covariate(s) with NaN/non-numeric values.",
        }

    if action == "prune_collinear_nuisance_dummies":
        # Drop constant, near-constant (<5 obs in minority value for binary dummies),
        # or rank-deficient unprotected columns.
        candidate_cols = [c for c in df.columns if c not in protected]
        to_drop: list[str] = []
        for col in candidate_cols:
            vals = pd.to_numeric(df[col], errors="coerce")
            if vals.isna().any():
                to_drop.append(col)
                continue
            arr = vals.to_numpy(dtype=float)
            if float(np.nanstd(arr)) == 0.0:
                to_drop.append(col)
                continue
            uniq = np.unique(arr)
            if len(uniq) == 2 and set(uniq).issubset({0.0, 1.0}):
                minor_cnt = min(int((arr == 0.0).sum()), int((arr == 1.0).sum()))
                if minor_cnt < 5:
                    to_drop.append(col)
        surviving = [c for c in candidate_cols if c not in to_drop]
        if surviving:
            n_rows = len(df)
            basis = np.ones((n_rows, 1), dtype=float)
            rank = 1
            for col in surviving:
                vec = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
                cand = np.column_stack([basis, vec])
                new_rank = int(np.linalg.matrix_rank(cand))
                if new_rank > rank:
                    basis, rank = cand, new_rank
                else:
                    to_drop.append(col)
        if not to_drop:
            return {
                "action_id": action,
                "applied": False,
                "detail": "No rank-deficient or near-constant unprotected covariates found.",
            }
        df_clean = df.drop(columns=to_drop)
        df_clean.to_csv(frame_path, index=False)
        new_sha = _sha256_file(frame_path)
        if meta:
            meta["columns"] = list(df_clean.columns)
            meta["sha256"] = new_sha
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
        spec_mut = _prune_orphaned_adjustment_vars(research_spec, list(df_clean.columns))
        return {
            "action_id": action,
            "applied": True,
            "dropped_columns": to_drop,
            "updated_spec": spec_mut,
            "new_frame_sha256": new_sha,
            "detail": f"Pruned {len(to_drop)} collinear/near-constant nuisance column(s).",
        }

    if action == "adjust_bootstrap_strata":
        cluster_col = "_school_id" if "_school_id" in df.columns else None
        if not cluster_col:
            return {
                "action_id": action,
                "applied": False,
                "detail": "No _school_id cluster column in analysis_frame.csv.",
            }
        counts = df[cluster_col].value_counts()
        singletons = counts[counts < 2].index
        if len(singletons) == 0 or len(singletons) >= len(counts) - 2:
            return {
                "action_id": action,
                "applied": False,
                "detail": (
                    f"Cluster strata adjustment not applicable "
                    f"(singleton_clusters={len(singletons)}, total_clusters={len(counts)})."
                ),
            }
        df_clean = df[~df[cluster_col].isin(singletons)].reset_index(drop=True)
        df_clean.to_csv(frame_path, index=False)
        new_sha = _sha256_file(frame_path)
        if meta:
            meta["n"] = len(df_clean)
            meta["sha256"] = new_sha
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
        return {
            "action_id": action,
            "applied": True,
            "n_rows_before": len(df),
            "n_rows_after": len(df_clean),
            "n_singleton_clusters_removed": int(len(singletons)),
            "new_frame_sha256": new_sha,
            "detail": f"Removed {len(singletons)} singleton cluster strata (<2 obs).",
        }

    return {"action_id": action, "applied": False, "detail": "Unhandled action."}


def _prune_orphaned_adjustment_vars(
    research_spec: dict[str, Any],
    remaining_columns: Sequence[str],
) -> dict[str, Any]:
    """Keep adjustment_set vars that still have >=1 column in ``remaining_columns``."""
    spec_mut = copy.deepcopy(research_spec)
    adj = spec_mut.get("adjustment_set")
    if not isinstance(adj, list):
        return spec_mut
    col_set = set(remaining_columns)
    kept_adj = [
        v
        for v in adj
        if str(v) in col_set or any(str(c).startswith(str(v) + "_") for c in remaining_columns)
    ]
    if kept_adj:
        spec_mut["adjustment_set"] = kept_adj
    return spec_mut


# ---------------------------------------------------------------------------
# Causal SOO Certified Probes
# ---------------------------------------------------------------------------


def _load_causal_frame(
    output_dir: str,
    research_spec: Mapping[str, Any],
) -> tuple[pd.DataFrame, str, str, list[str], str | None, str]:
    """Load analysis_frame.csv + metadata + resolved full-rank covariates."""
    from src import analysis_engine as eng

    meta = _read_json(os.path.join(output_dir, "analysis_frame.json"))
    frame_path = os.path.join(output_dir, "analysis_frame.csv")
    if not os.path.isfile(frame_path):
        raise FileNotFoundError("analysis_frame.csv not found")
    frame = pd.read_csv(frame_path)
    treatment = str(meta.get("treatment_col") or research_spec.get("treatment") or "")
    outcome = str(meta.get("outcome_col") or research_spec.get("outcome") or research_spec.get("outcome_variable") or "")
    if treatment not in frame.columns or outcome not in frame.columns:
        raise ValueError(f"treatment ({treatment!r}) or outcome ({outcome!r}) missing from analysis_frame.csv")
    plan_rec = _read_json(os.path.join(output_dir, "engine_plan.json")).get("plan") or {}
    raw_covs = list(plan_rec.get("covariates") or [])
    if not raw_covs:
        adj = list(research_spec.get("adjustment_set") or research_spec.get("adjustment_covariates") or [])
        if adj:
            raw_covs = [
                c
                for v in adj
                for c in frame.columns
                if c == v or str(c).startswith(str(v) + "_")
            ]
        else:
            raw_covs = [
                c
                for c in frame.columns
                if c not in {treatment, outcome, "_split", "_school_id"}
            ]
    raw_covs = [c for c in dict.fromkeys(raw_covs) if c in frame.columns and c not in {treatment, outcome}]
    kept_covs, _ = eng.full_rank_covariates(frame, raw_covs)
    cluster = "_school_id" if "_school_id" in frame.columns else None
    estimand = str(plan_rec.get("estimand") or research_spec.get("target_estimand_hint") or research_spec.get("estimand") or "ATT").upper()
    if estimand not in ("ATT", "ATE"):
        estimand = "ATT"
    return frame, treatment, outcome, kept_covs, cluster, estimand


def _ols_interacted_effect(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    clusters: np.ndarray,
    estimand: str = "ATT",
) -> tuple[float, float, float, float]:
    """Fast deterministic arm-interacted regression adjustment + CR1/HC3 SE."""
    from scipy import stats

    mask_t = T == 1
    mask_c = T == 0
    if mask_t.sum() < 5 or mask_c.sum() < 5:
        raise ValueError("Insufficient treated or control units for estimation")
    ref_mean = X[mask_t].mean(axis=0) if estimand == "ATT" else X.mean(axis=0)
    Xc = X - ref_mean
    # Design: [1, T, Xc, T * Xc]
    n = len(Y)
    D = np.column_stack([np.ones(n), T, Xc, T[:, None] * Xc])
    coef, _, _, _ = np.linalg.lstsq(D, Y, rcond=None)
    resid = Y - D @ coef
    # Cluster-robust sandwich on coefficient index 1 (T at centered ref_mean)
    pinv_xtx = np.linalg.pinv(D.T @ D)
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    p = D.shape[1]
    scores = D * resid[:, None]
    cluster_sums = np.zeros((n_c, p), dtype=float)
    np.add.at(cluster_sums, inv, scores)
    meat = cluster_sums.T @ cluster_sums
    dof_adj = (n_c / max(n_c - 1, 1)) * ((n - 1) / max(n - p, 1)) if n_c > 1 else 1.0
    vcov = dof_adj * (pinv_xtx @ meat @ pinv_xtx)
    est = float(coef[1])
    se = float(math.sqrt(max(vcov[1, 1], 0.0)))
    crit = float(stats.t.ppf(0.975, max(n_c - 1, 1)))
    return est, se, est - crit * se, est + crit * se


def _ipw_effect(
    ps: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    clusters: np.ndarray,
    estimand: str = "ATT",
) -> tuple[float, float, float, float, np.ndarray]:
    """Fast deterministic Hájek IPW ATT/ATE estimate + cluster sandwich SE."""
    from scipy import stats

    ps_c = np.clip(ps, 0.01, 0.99)
    if estimand == "ATT":
        w = np.where(T == 1, 1.0, ps_c / (1.0 - ps_c))
    else:
        p_t = float(T.mean())
        w = np.where(T == 1, p_t / ps_c, (1.0 - p_t) / (1.0 - ps_c))
    n = len(Y)
    D = np.column_stack([np.ones(n), T])
    W_sqrt = np.sqrt(w)
    Dw = D * W_sqrt[:, None]
    Yw = Y * W_sqrt
    coef, _, _, _ = np.linalg.lstsq(Dw, Yw, rcond=None)
    resid = Y - D @ coef
    xtwx_inv = np.linalg.pinv(D.T @ (D * w[:, None]))
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    scores = D * (w * resid)[:, None]
    cluster_sums = np.zeros((n_c, 2), dtype=float)
    np.add.at(cluster_sums, inv, scores)
    meat = cluster_sums.T @ cluster_sums
    dof_adj = (n_c / max(n_c - 1, 1)) if n_c > 1 else 1.0
    vcov = dof_adj * (xtwx_inv @ meat @ xtwx_inv)
    est = float(coef[1])
    se = float(math.sqrt(max(vcov[1, 1], 0.0)))
    crit = float(stats.t.ppf(0.975, max(n_c - 1, 1)))
    return est, se, est - crit * se, est + crit * se, w


def _load_engine_propensity_scores(output_dir: str, T: np.ndarray) -> np.ndarray | None:
    """Reuse exact persisted propensity scores from ``engine_results.json`` when counts match."""
    eng_res = _read_json(os.path.join(output_dir, "engine_results.json")) or {}
    ps_blk = eng_res.get("propensity_scores") if isinstance(eng_res, Mapping) else None
    if not isinstance(ps_blk, Mapping):
        return None
    ps_tr = ps_blk.get("treated")
    ps_co = ps_blk.get("comparison")
    if (
        isinstance(ps_tr, list)
        and isinstance(ps_co, list)
        and len(ps_tr) == int((T == 1).sum())
        and len(ps_co) == int((T == 0).sum())
    ):
        ps_arr = np.empty(len(T), dtype=float)
        ps_arr[T == 1] = np.asarray(ps_tr, dtype=float)
        ps_arr[T == 0] = np.asarray(ps_co, dtype=float)
        if np.all(np.isfinite(ps_arr)):
            return ps_arr
    return None


def _probe_causal_tighter_caliper(
    output_dir: str,
    research_spec: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    from scipy import stats
    from src import analysis_engine as eng

    caliper = float(params.get("caliper_sd", 0.10))
    caliper = max(0.02, min(0.19, caliper))
    frame, treatment, outcome, covs, cluster, estimand = _load_causal_frame(output_dir, research_spec)
    plan_raw = (_read_json(os.path.join(output_dir, "engine_plan.json")) or {}).get("plan")
    ps: np.ndarray | None = None
    if isinstance(plan_raw, Mapping) and plan_raw.get("treatment") == treatment and plan_raw.get("outcome") == outcome:
        try:
            plan = eng.CausalPlan(**dict(plan_raw))
            df_clean = frame.dropna(subset=[treatment, outcome, *covs]).reset_index(drop=True)
            X_all = df_clean[covs].to_numpy(dtype=float)
            T_all = df_clean[treatment].to_numpy(dtype=int)
            pop = eng.population(df_clean, plan, X_all, T_all)
            sample = df_clean.loc[pop.keep].reset_index(drop=True)
            X = X_all[pop.keep]
            T = sample[treatment].to_numpy(dtype=int)
            Y = sample[outcome].to_numpy(dtype=float)
            ps = _load_engine_propensity_scores(output_dir, T)
            if ps is None:
                ps = (
                    pop.propensity[pop.keep]
                    if plan.population == "analytic"
                    else eng._propensity(X, T, plan.random_state)
                )
        except Exception:  # noqa: BLE001
            X = frame[covs].to_numpy(dtype=float)
            T = frame[treatment].to_numpy(dtype=int)
            Y = frame[outcome].to_numpy(dtype=float)
            ps = _load_engine_propensity_scores(output_dir, T)
            if ps is None:
                ps = eng._propensity(X, T, random_state=42)
    else:
        X = frame[covs].to_numpy(dtype=float)
        T = frame[treatment].to_numpy(dtype=int)
        Y = frame[outcome].to_numpy(dtype=float)
        ps = _load_engine_propensity_scores(output_dir, T)
        if ps is None:
            ps = eng._propensity(X, T, random_state=42)

    m_tight = eng.match_nearest_neighbor(ps, T, caliper_sd=caliper)
    m_base = eng.match_nearest_neighbor(ps, T, caliper_sd=eng.CALIPER_SD)

    tight_pairs = np.asarray(m_tight["pairs"], dtype=int) if m_tight["pairs"] else np.empty((0, 2), dtype=int)
    base_pairs = np.asarray(m_base["pairs"], dtype=int) if m_base["pairs"] else np.empty((0, 2), dtype=int)
    tr_idx = tight_pairs[:, 0]
    co_idx = tight_pairs[:, 1]
    if len(tr_idx) < 10:
        return {
            "probe_id": "causal_tighter_caliper",
            "family": "causal_soo",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {"caliper_sd": caliper},
            "metrics": {"n_matched_pairs": int(len(tr_idx))},
            "interpretation_note": "Too few matched pairs retained under tighter caliper.",
        }
    diffs = Y[tr_idx] - Y[co_idx]
    est = float(diffs.mean())
    se = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
    crit = float(stats.t.ppf(0.975, max(len(diffs) - 1, 1)))
    ci_lo, ci_hi = est - crit * se, est + crit * se

    X_post = np.vstack([X[tr_idx], X[co_idx]])
    t_post = np.concatenate([np.ones(len(tr_idx), dtype=int), np.zeros(len(co_idx), dtype=int)])
    smds_tight = [eng._smd(X_post[:, k], t_post) for k in range(X.shape[1])]
    max_smd_tight = max(smds_tight) if smds_tight else 0.0

    tr_b, co_b = base_pairs[:, 0], base_pairs[:, 1]
    base_est = float((Y[tr_b] - Y[co_b]).mean()) if len(tr_b) >= 5 else None
    X_pb = np.vstack([X[tr_b], X[co_b]]) if len(tr_b) >= 5 else X_post
    t_pb = np.concatenate([np.ones(len(tr_b), dtype=int), np.zeros(len(co_b), dtype=int)]) if len(tr_b) >= 5 else t_post
    max_smd_base = max((eng._smd(X_pb[:, k], t_pb) for k in range(X.shape[1])), default=0.0)
    cal_ps_tight = float(m_tight.get("caliper") or 0.0)
    cal_ps_base = float(m_base.get("caliper") or 0.0)

    return {
        "probe_id": "causal_tighter_caliper",
        "family": "causal_soo",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"caliper_sd": caliper, "baseline_caliper_sd": eng.CALIPER_SD},
        "metrics": {
            "point_estimate": _r(est, 4),
            "se": _r(se, 4),
            "ci_lower": _r(ci_lo, 4),
            "ci_upper": _r(ci_hi, 4),
            "caliper_ps": _r(cal_ps_tight, 4),
            "baseline_caliper_ps": _r(cal_ps_base, 4),
            "baseline_point_estimate": _r(base_est, 4) if base_est is not None else None,
            "n_matched_pairs": int(len(tr_idx)),
            "baseline_n_matched_pairs": int(len(tr_b)),
            "max_post_smd": _r(max_smd_tight, 4),
            "baseline_max_post_smd": _r(max_smd_base, 4),
            "estimate_shift_vs_baseline": _r(est - base_est, 4) if base_est is not None else None,
        },
        "interpretation_note": (
            f"Tighter {caliper:.2f} SD propensity-score caliper (width={cal_ps_tight:.4f} vs "
            f"{eng.CALIPER_SD:.2f} SD baseline width={cal_ps_base:.4f}) retained {len(tr_idx)} matched pairs "
            f"(vs {len(tr_b)} baseline), ATT={est:.4f} (SE={se:.4f}; baseline={base_est:.4f}), "
            f"max |SMD|={max_smd_tight:.3f}."
            if base_est is not None
            else (
                f"Tighter {caliper:.2f} SD propensity-score caliper retained {len(tr_idx)} matched pairs, "
                f"ATT={est:.4f} (SE={se:.4f}), max |SMD|={max_smd_tight:.3f}."
            )
        ),
    }


def _probe_causal_overlap_trim_comparison(
    output_dir: str,
    research_spec: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    from src import analysis_engine as eng

    frame, treatment, outcome, covs, cluster, estimand = _load_causal_frame(output_dir, research_spec)
    X = frame[covs].to_numpy(dtype=float)
    T = frame[treatment].to_numpy(dtype=int)
    Y = frame[outcome].to_numpy(dtype=float)
    clusters = frame[cluster].to_numpy() if cluster else np.arange(len(frame))
    ps = eng._propensity(X, T, random_state=42)

    out_metrics: dict[str, Any] = {}
    for label, lo, hi in (("trim_05_95", 0.05, 0.95), ("trim_10_90", 0.10, 0.90)):
        keep = (ps >= lo) & (ps <= hi)
        if keep.sum() < 20 or (T[keep] == 1).sum() < 5 or (T[keep] == 0).sum() < 5:
            out_metrics[f"{label}_n_retained"] = int(keep.sum())
            continue
        Xk, Tk, Yk, Ck, psk = X[keep], T[keep], Y[keep], clusters[keep], ps[keep]
        ra_est, ra_se, ra_lo, ra_hi = _ols_interacted_effect(Xk, Tk, Yk, Ck, estimand=estimand)
        ipw_est, ipw_se, ipw_lo, ipw_hi, w = _ipw_effect(psk, Tk, Yk, Ck, estimand=estimand)
        max_smd = max((eng._smd(Xk[:, k], Tk, w) for k in range(Xk.shape[1])), default=0.0)
        out_metrics[f"{label}_n_retained"] = int(keep.sum())
        out_metrics[f"{label}_ra_estimate"] = _r(ra_est, 4)
        out_metrics[f"{label}_ra_se"] = _r(ra_se, 4)
        out_metrics[f"{label}_ipw_estimate"] = _r(ipw_est, 4)
        out_metrics[f"{label}_ipw_se"] = _r(ipw_se, 4)
        out_metrics[f"{label}_ipw_ci_lower"] = _r(ipw_lo, 4)
        out_metrics[f"{label}_ipw_ci_upper"] = _r(ipw_hi, 4)
        out_metrics[f"{label}_max_post_smd"] = _r(max_smd, 4)

    ra_05 = out_metrics.get("trim_05_95_ra_estimate")
    ra_10 = out_metrics.get("trim_10_90_ra_estimate")
    if ra_05 is not None and ra_10 is not None:
        out_metrics["ra_shift_10_90_vs_05_95"] = _r(ra_10 - ra_05, 4)
    ipw_05 = out_metrics.get("trim_05_95_ipw_estimate")
    ipw_10 = out_metrics.get("trim_10_90_ipw_estimate")
    if ipw_05 is not None and ipw_10 is not None:
        out_metrics["ipw_shift_10_90_vs_05_95"] = _r(ipw_10 - ipw_05, 4)

    return {
        "probe_id": "causal_overlap_trim_comparison",
        "family": "causal_soo",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"estimand": estimand, "bounds": [[0.05, 0.95], [0.10, 0.90]]},
        "metrics": out_metrics,
        "interpretation_note": (
            f"Overlap sensitivity ({estimand}): [0.05,0.95] n={out_metrics.get('trim_05_95_n_retained')} "
            f"(RA={ra_05}, IPW={out_metrics.get('trim_05_95_ipw_estimate')}) vs "
            f"[0.10,0.90] n={out_metrics.get('trim_10_90_n_retained')} "
            f"(RA={ra_10}, IPW={out_metrics.get('trim_10_90_ipw_estimate')})."
        ),
    }


def _probe_causal_covariate_subset_sensitivity(
    output_dir: str,
    research_spec: Mapping[str, Any],
    results_object: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    from src import analysis_engine as eng

    frame, treatment, outcome, covs, cluster, estimand = _load_causal_frame(output_dir, research_spec)
    if len(covs) < 2:
        return {
            "probe_id": "causal_covariate_subset_sensitivity",
            "family": "causal_soo",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "Too few covariates to run leave-one-covariate sensitivity.",
        }
    requested = str(params.get("drop_covariate") or "").strip()
    post_smds = _extract_post_smds(results_object)
    drop_col = requested if requested in covs else ""
    if not drop_col and post_smds:
        ranked = [c for c in sorted(post_smds, key=lambda k: -post_smds[k]) if c in covs]
        if ranked:
            drop_col = ranked[0]
    if not drop_col:
        # Fall back to covariate with largest unadjusted |SMD|
        T_all = frame[treatment].to_numpy(dtype=int)
        drop_col = max(covs, key=lambda c: eng._smd(frame[c].to_numpy(dtype=float), T_all))

    sub_covs = [c for c in covs if c != drop_col]
    X_full = frame[covs].to_numpy(dtype=float)
    X_sub = frame[sub_covs].to_numpy(dtype=float)
    T = frame[treatment].to_numpy(dtype=int)
    Y = frame[outcome].to_numpy(dtype=float)
    clusters = frame[cluster].to_numpy() if cluster else np.arange(len(frame))

    full_est, full_se, _, _ = _ols_interacted_effect(X_full, T, Y, clusters, estimand=estimand)
    sub_est, sub_se, sub_lo, sub_hi = _ols_interacted_effect(X_sub, T, Y, clusters, estimand=estimand)
    ps_sub = eng._propensity(X_sub, T, random_state=42)
    ipw_est, ipw_se, _, _, w_sub = _ipw_effect(ps_sub, T, Y, clusters, estimand=estimand)
    max_smd_sub = max((eng._smd(X_sub[:, k], T, w_sub) for k in range(X_sub.shape[1])), default=0.0)

    return {
        "probe_id": "causal_covariate_subset_sensitivity",
        "family": "causal_soo",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"dropped_covariate": drop_col, "estimand": estimand},
        "metrics": {
            "full_ra_estimate": _r(full_est, 4),
            "subset_ra_estimate": _r(sub_est, 4),
            "subset_ra_se": _r(sub_se, 4),
            "subset_ra_ci_lower": _r(sub_lo, 4),
            "subset_ra_ci_upper": _r(sub_hi, 4),
            "subset_ipw_estimate": _r(ipw_est, 4),
            "subset_ipw_se": _r(ipw_se, 4),
            "estimate_shift": _r(sub_est - full_est, 4),
            "subset_max_post_smd": _r(max_smd_sub, 4),
        },
        "interpretation_note": (
            f"Dropping imbalanced covariate '{drop_col}' shifted {estimand} RA estimate "
            f"from {full_est:.4f} to {sub_est:.4f} (shift={sub_est - full_est:+.4f}, "
            f"subset IPW max |SMD|={max_smd_sub:.3f})."
        ),
    }


def _probe_causal_subgroup_att_stratification(
    output_dir: str,
    research_spec: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    frame, treatment, outcome, covs, cluster, estimand = _load_causal_frame(output_dir, research_spec)
    requested = str(params.get("stratify_by") or "").strip()
    strat_col = requested if requested in frame.columns and requested not in {treatment, outcome} else ""
    if not strat_col:
        # Prefer a binary indicator in covs, else first continuous covariate (median split)
        for c in covs:
            uniq = set(pd.unique(frame[c].dropna()))
            if uniq <= {0, 1, 0.0, 1.0} and len(uniq) == 2:
                strat_col = c
                break
        if not strat_col and covs:
            strat_col = covs[0]
    if not strat_col:
        return {
            "probe_id": "causal_subgroup_att_stratification",
            "family": "causal_soo",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "No suitable stratification covariate available.",
        }

    s = pd.to_numeric(frame[strat_col], errors="coerce")
    uniq = sorted(set(s.dropna().unique()))
    if len(uniq) == 2:
        groups = {"low_or_0": s == uniq[0], "high_or_1": s == uniq[1]}
    else:
        med = float(s.median())
        groups = {"below_median": s <= med, "above_median": s > med}

    sub_covs = [c for c in covs if c != strat_col] or covs
    metrics: dict[str, Any] = {}
    ests: list[float] = []
    for gname, mask in groups.items():
        sub = frame[mask].reset_index(drop=True)
        T_s = sub[treatment].to_numpy(dtype=int)
        n_tr = int((T_s == 1).sum())
        n_co = int((T_s == 0).sum())
        metrics[f"{gname}_n_treated"] = n_tr
        metrics[f"{gname}_n_control"] = n_co
        if n_tr < 30 or n_co < 30:
            continue
        X_s = sub[sub_covs].to_numpy(dtype=float)
        Y_s = sub[outcome].to_numpy(dtype=float)
        C_s = sub[cluster].to_numpy() if cluster else np.arange(len(sub))
        est, se, lo, hi = _ols_interacted_effect(X_s, T_s, Y_s, C_s, estimand=estimand)
        metrics[f"{gname}_estimate"] = _r(est, 4)
        metrics[f"{gname}_se"] = _r(se, 4)
        metrics[f"{gname}_ci_lower"] = _r(lo, 4)
        metrics[f"{gname}_ci_upper"] = _r(hi, 4)
        ests.append(est)

    if len(ests) == 2:
        metrics["subgroup_difference"] = _r(ests[1] - ests[0], 4)

    return {
        "probe_id": "causal_subgroup_att_stratification",
        "family": "causal_soo",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok" if ests else "skipped",
        "params": {"stratify_by": strat_col, "estimand": estimand},
        "metrics": metrics,
        "interpretation_note": (
            f"Stratified {estimand} across '{strat_col}' (min n_treated>=30 enforced): "
            f"subgroup estimates={ests}."
        ),
    }


# ---------------------------------------------------------------------------
# Causal ITR Certified Probes
# ---------------------------------------------------------------------------


def _compute_crossfit_dr_scores(
    frame: pd.DataFrame,
    treatment: str,
    outcome: str,
    covs: list[str],
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-fitted doubly-robust pseudo-outcomes (gamma_0, gamma_1, tau_dr)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import KFold

    X = frame[covs].to_numpy(dtype=float)
    T = frame[treatment].to_numpy(dtype=int)
    Y = frame[outcome].to_numpy(dtype=float)
    n = len(Y)
    e_hat = np.full(n, float(T.mean()), dtype=float)
    mu0 = np.full(n, float(Y[T == 0].mean()), dtype=float)
    mu1 = np.full(n, float(Y[T == 1].mean()), dtype=float)

    kf = KFold(n_splits=min(n_splits, max(2, n // 20)), shuffle=True, random_state=random_state)
    for tr, va in kf.split(X):
        if len(np.unique(T[tr])) < 2:
            continue
        ps_mod = LogisticRegression(max_iter=2000, random_state=random_state)
        ps_mod.fit(X[tr], T[tr])
        e_hat[va] = np.clip(ps_mod.predict_proba(X[va])[:, 1], 0.05, 0.95)
        for arm, out_arr in ((0, mu0), (1, mu1)):
            m_tr = tr[T[tr] == arm]
            if len(m_tr) >= 5:
                reg = Ridge(alpha=1.0)
                reg.fit(X[m_tr], Y[m_tr])
                out_arr[va] = reg.predict(X[va])

    gamma1 = mu1 + (T / e_hat) * (Y - mu1)
    gamma0 = mu0 + ((1 - T) / (1.0 - e_hat)) * (Y - mu0)
    tau_dr = gamma1 - gamma0
    return gamma0, gamma1, tau_dr


def _eval_itr_tree(
    X_rule: np.ndarray,
    gamma0: np.ndarray,
    gamma1: np.ndarray,
    *,
    max_depth: int,
    random_state: int = 42,
) -> dict[str, Any]:
    """Cross-fitted policy tree value & SE for a given ``max_depth``."""
    from sklearn.model_selection import KFold
    from sklearn.tree import DecisionTreeClassifier

    tau = gamma1 - gamma0
    n = len(tau)
    assign = np.zeros(n, dtype=int)
    n_leaves_list: list[int] = []
    kf = KFold(n_splits=min(5, max(2, n // 20)), shuffle=True, random_state=random_state)
    for tr, va in kf.split(X_rule):
        y_opt = (tau[tr] > 0).astype(int)
        weights = np.abs(tau[tr]) + 1e-6
        if len(np.unique(y_opt)) < 2:
            assign[va] = int(y_opt[0])
            n_leaves_list.append(1)
            continue
        tree = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=max(20, int(0.02 * len(tr))),
            random_state=random_state,
        )
        tree.fit(X_rule[tr], y_opt, sample_weight=weights)
        assign[va] = tree.predict(X_rule[va])
        n_leaves_list.append(int(tree.get_n_leaves()))

    val_vec = np.where(assign == 1, gamma1, gamma0)
    val = float(val_vec.mean())
    val_all = float(gamma1.mean())
    val_none = float(gamma0.mean())
    best_const = max(val_all, val_none)
    gain_vec = val_vec - (gamma1 if val_all >= val_none else gamma0)
    gain = float(gain_vec.mean())
    gain_se = float(gain_vec.std(ddof=1) / math.sqrt(max(n, 1)))
    return {
        "policy_value": _r(val, 4),
        "value_treat_all": _r(val_all, 4),
        "value_treat_none": _r(val_none, 4),
        "gain_vs_best_constant": _r(gain, 4),
        "gain_se": _r(gain_se, 4),
        "share_treated": _r(float(assign.mean()), 4),
        "median_n_leaves": int(round(float(np.median(n_leaves_list)))) if n_leaves_list else 1,
        "assignments": assign,
    }


def _resolve_itr_rule_cols(
    frame: pd.DataFrame,
    research_spec: Mapping[str, Any],
    covs: list[str],
) -> list[str]:
    declared = list(research_spec.get("rule_covariates") or [])
    rule_cols: list[str] = []
    for v in declared:
        for c in frame.columns:
            if c == v or str(c).startswith(str(v) + "_"):
                if c not in rule_cols:
                    rule_cols.append(c)
    return rule_cols or covs[:6]


def _probe_itr_alt_tree_depth(
    output_dir: str,
    research_spec: Mapping[str, Any],
) -> dict[str, Any]:
    frame, treatment, outcome, covs, _cluster, _estimand = _load_causal_frame(output_dir, research_spec)
    rule_cols = _resolve_itr_rule_cols(frame, research_spec, covs)
    gamma0, gamma1, _ = _compute_crossfit_dr_scores(frame, treatment, outcome, covs)
    X_rule = frame[rule_cols].to_numpy(dtype=float)

    d2 = _eval_itr_tree(X_rule, gamma0, gamma1, max_depth=2)
    d3 = _eval_itr_tree(X_rule, gamma0, gamma1, max_depth=3)
    agree = float((d2["assignments"] == d3["assignments"]).mean())

    return {
        "probe_id": "itr_alt_tree_depth",
        "family": "causal_itr",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"depths": [2, 3], "n_rule_covariates": len(rule_cols)},
        "metrics": {
            "depth2_policy_value": d2["policy_value"],
            "depth2_gain_vs_best_constant": d2["gain_vs_best_constant"],
            "depth2_gain_se": d2["gain_se"],
            "depth2_share_treated": d2["share_treated"],
            "depth2_n_leaves": d2["median_n_leaves"],
            "depth3_policy_value": d3["policy_value"],
            "depth3_gain_vs_best_constant": d3["gain_vs_best_constant"],
            "depth3_gain_se": d3["gain_se"],
            "depth3_share_treated": d3["share_treated"],
            "depth3_n_leaves": d3["median_n_leaves"],
            "value_diff_d3_minus_d2": _r((d3["policy_value"] or 0.0) - (d2["policy_value"] or 0.0), 4),
            "assignment_agreement_rate": _r(agree, 4),
        },
        "interpretation_note": (
            f"Depth sensitivity: depth-2 value={d2['policy_value']} (gain={d2['gain_vs_best_constant']}) "
            f"vs depth-3 value={d3['policy_value']} (gain={d3['gain_vs_best_constant']}); "
            f"assignment agreement={agree:.1%}."
        ),
    }


def _probe_itr_continuous_vs_binary_split(
    output_dir: str,
    research_spec: Mapping[str, Any],
) -> dict[str, Any]:
    frame, treatment, outcome, covs, _cluster, _estimand = _load_causal_frame(output_dir, research_spec)
    rule_cols = _resolve_itr_rule_cols(frame, research_spec, covs)
    gamma0, gamma1, _ = _compute_crossfit_dr_scores(frame, treatment, outcome, covs)
    X_cont = frame[rule_cols].to_numpy(dtype=float)
    X_bin = np.column_stack(
        [(X_cont[:, j] > np.median(X_cont[:, j])).astype(float) for j in range(X_cont.shape[1])]
    )

    c_res = _eval_itr_tree(X_cont, gamma0, gamma1, max_depth=2)
    b_res = _eval_itr_tree(X_bin, gamma0, gamma1, max_depth=2)
    agree = float((c_res["assignments"] == b_res["assignments"]).mean())

    return {
        "probe_id": "itr_continuous_vs_binary_split",
        "family": "causal_itr",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"n_rule_covariates": len(rule_cols)},
        "metrics": {
            "continuous_policy_value": c_res["policy_value"],
            "continuous_gain_vs_best_constant": c_res["gain_vs_best_constant"],
            "continuous_share_treated": c_res["share_treated"],
            "binary_policy_value": b_res["policy_value"],
            "binary_gain_vs_best_constant": b_res["gain_vs_best_constant"],
            "binary_share_treated": b_res["share_treated"],
            "value_diff_cont_minus_bin": _r(
                (c_res["policy_value"] or 0.0) - (b_res["policy_value"] or 0.0), 4
            ),
            "assignment_agreement_rate": _r(agree, 4),
        },
        "interpretation_note": (
            f"Continuous splits (value={c_res['policy_value']}) vs median-binarized splits "
            f"(value={b_res['policy_value']}); agreement={agree:.1%}."
        ),
    }


def _probe_itr_subgroup_value_decomposition(
    output_dir: str,
    research_spec: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    frame, treatment, outcome, covs, _cluster, _estimand = _load_causal_frame(output_dir, research_spec)
    rule_cols = _resolve_itr_rule_cols(frame, research_spec, covs)
    gamma0, gamma1, tau_dr = _compute_crossfit_dr_scores(frame, treatment, outcome, covs)
    X_rule = frame[rule_cols].to_numpy(dtype=float)
    tree_res = _eval_itr_tree(X_rule, gamma0, gamma1, max_depth=2)
    assign = tree_res["assignments"]
    val_vec = np.where(assign == 1, gamma1, gamma0)
    best_const_vec = gamma1 if gamma1.mean() >= gamma0.mean() else gamma0

    sub_col = str(params.get("subgroup_col") or "").strip()
    if not sub_col or sub_col not in frame.columns:
        sub_col = rule_cols[0]
    ser = pd.to_numeric(frame[sub_col], errors="coerce")
    uniq = sorted(set(ser.dropna().unique()))
    if len(uniq) == 2:
        buckets = {"group_0": ser == uniq[0], "group_1": ser == uniq[1]}
    else:
        q1, q2 = float(ser.quantile(1 / 3)), float(ser.quantile(2 / 3))
        buckets = {
            "low_tertile": ser <= q1,
            "mid_tertile": (ser > q1) & (ser <= q2),
            "high_tertile": ser > q2,
        }

    metrics: dict[str, Any] = {}
    cates: list[float] = []
    for bname, mask in buckets.items():
        m = mask.to_numpy(dtype=bool)
        cnt = int(m.sum())
        metrics[f"{bname}_n"] = cnt
        if cnt < 20:
            continue
        mean_cate = float(tau_dr[m].mean())
        se_cate = float(tau_dr[m].std(ddof=1) / math.sqrt(cnt))
        metrics[f"{bname}_mean_dr_cate"] = _r(mean_cate, 4)
        metrics[f"{bname}_cate_se"] = _r(se_cate, 4)
        metrics[f"{bname}_treat_share"] = _r(float(assign[m].mean()), 4)
        metrics[f"{bname}_value_gain"] = _r(float((val_vec[m] - best_const_vec[m]).mean()), 4)
        cates.append(mean_cate)
    if len(cates) >= 2:
        metrics["cate_range_across_subgroups"] = _r(max(cates) - min(cates), 4)

    return {
        "probe_id": "itr_subgroup_value_decomposition",
        "family": "causal_itr",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok" if cates else "skipped",
        "params": {"subgroup_col": sub_col},
        "metrics": metrics,
        "interpretation_note": (
            f"Subgroup DR CATE decomposition across '{sub_col}': "
            f"range={metrics.get('cate_range_across_subgroups')}."
        ),
    }


# ---------------------------------------------------------------------------
# Psychometrics Certified Probes
# ---------------------------------------------------------------------------


def _cronbach_alpha(arr: np.ndarray) -> float | None:
    """Exact standardized/raw Cronbach's alpha on complete cases."""
    mask = ~np.isnan(arr).any(axis=1)
    X = arr[mask]
    k = X.shape[1]
    if X.shape[0] < 10 or k < 2:
        return None
    item_vars = X.var(axis=0, ddof=1)
    total_var = X.sum(axis=1).var(ddof=1)
    if total_var <= 0:
        return None
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def _load_psy_items(
    output_dir: str,
    research_spec: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    path = os.path.join(output_dir, "items_analytic.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError("items_analytic.csv not found")
    df = pd.read_csv(path)
    items = [str(c) for c in (research_spec.get("item_columns") or []) if str(c) in df.columns]
    if len(items) < 3:
        raise ValueError(f"Need >=3 item columns in items_analytic.csv; found {len(items)}")
    return df, items


def _probe_psy_item_drop_reliability(
    output_dir: str,
    research_spec: Mapping[str, Any],
) -> dict[str, Any]:
    df, items = _load_psy_items(output_dir, research_spec)
    mat = df[items].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    mask = ~np.isnan(mat).any(axis=1)
    X = mat[mask]
    alpha_full = _cronbach_alpha(X)
    if alpha_full is None:
        return {
            "probe_id": "psy_item_drop_reliability",
            "family": "psychometrics",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {"n_complete": int(X.shape[0])},
            "interpretation_note": "Insufficient complete cases for item-drop reliability.",
        }

    total = X.sum(axis=1)
    per_item: dict[str, dict[str, float | None]] = {}
    best_drop = items[0]
    best_alpha = -1.0
    min_rit = 2.0
    weakest_item = items[0]

    for j, name in enumerate(items):
        rest = total - X[:, j]
        r_it = float(np.corrcoef(X[:, j], rest)[0, 1]) if np.std(X[:, j]) > 0 and np.std(rest) > 0 else 0.0
        sub_X = np.delete(X, j, axis=1)
        a_drop = _cronbach_alpha(sub_X)
        per_item[name] = {
            "item_rest_r": _r(r_it, 4),
            "alpha_if_deleted": _r(a_drop, 4),
            "alpha_delta": _r((a_drop - alpha_full) if a_drop is not None else None, 4),
        }
        if a_drop is not None and a_drop > best_alpha:
            best_alpha = a_drop
            best_drop = name
        if r_it < min_rit:
            min_rit = r_it
            weakest_item = name

    return {
        "probe_id": "psy_item_drop_reliability",
        "family": "psychometrics",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"n_items": len(items), "best_drop_item": best_drop, "weakest_item": weakest_item},
        "metrics": {
            "n_complete": int(X.shape[0]),
            "alpha_full": _r(alpha_full, 4),
            "alpha_best_drop": _r(best_alpha, 4),
            "max_alpha_gain": _r(best_alpha - alpha_full, 4),
            "min_item_rest_r": _r(min_rit, 4),
        },
        "detail": {"per_item": per_item},
        "interpretation_note": (
            f"Full-scale Cronbach's alpha={alpha_full:.3f} (n={X.shape[0]}); dropping '{best_drop}' "
            f"yields alpha={best_alpha:.3f} (delta={best_alpha - alpha_full:+.4f}); "
            f"lowest item-rest r={min_rit:.3f} ('{weakest_item}')."
        ),
    }


def _python_cfa_fit_approx(X: np.ndarray, factor_indices: list[list[int]]) -> dict[str, float]:
    """Deterministic Python correlation-matrix CFA fit proxy (CFI/SRMR/RMSEA).

    Used ONLY when R/lavaan sandbox is unavailable; explicitly tagged
    ``backend="python_pca_proxy"`` so papers never mislabel it as lavaan WLSMV.
    """
    mask = ~np.isnan(X).any(axis=1)
    Xc = X[mask]
    n, p = Xc.shape
    R = np.corrcoef(Xc, rowvar=False)
    # Build factor scores as standardized sums per factor, estimate loadings & factor corr
    k = len(factor_indices)
    Z = (Xc - Xc.mean(axis=0)) / np.where(Xc.std(axis=0, ddof=1) > 0, Xc.std(axis=0, ddof=1), 1.0)
    F = np.column_stack([Z[:, idxs].mean(axis=1) for idxs in factor_indices])
    F = (F - F.mean(axis=0)) / np.where(F.std(axis=0, ddof=1) > 0, F.std(axis=0, ddof=1), 1.0)
    Phi = np.corrcoef(F, rowvar=False) if k > 1 else np.ones((1, 1))
    Lambda = np.zeros((p, k), dtype=float)
    for fi, idxs in enumerate(factor_indices):
        for j in idxs:
            Lambda[j, fi] = float(np.corrcoef(Z[:, j], F[:, fi])[0, 1])
    R_hat = Lambda @ Phi @ Lambda.T
    np.fill_diagonal(R_hat, 1.0)
    diff = R - R_hat
    off_diag = diff[np.triu_indices(p, k=1)]
    srmr = float(math.sqrt(float(np.mean(off_diag ** 2)))) if len(off_diag) else 0.0

    # ML discrepancy F_ML = log|Sigma_hat| + tr(S Sigma_hat^-1) - log|S| - p
    R_reg = R + 1e-6 * np.eye(p)
    Rh_reg = R_hat + 1e-6 * np.eye(p)
    sign_s, logdet_s = np.linalg.slogdet(R_reg)
    sign_h, logdet_h = np.linalg.slogdet(Rh_reg)
    f_ml = max(0.0, float(logdet_h + np.trace(R_reg @ np.linalg.inv(Rh_reg)) - logdet_s - p)) if (sign_s > 0 and sign_h > 0) else 0.0
    chi2 = float(max(0.0, (n - 1) * f_ml))
    n_free = p + (k * (k - 1)) // 2
    df_model = max(1, (p * (p - 1)) // 2 - n_free + p)
    df_null = max(1, (p * (p - 1)) // 2)
    chi2_null = float(max(df_null, -(n - 1) * logdet_s)) if sign_s > 0 else float(df_null)
    cfi = float(max(0.0, min(1.0, 1.0 - max(chi2 - df_model, 0.0) / max(chi2_null - df_null, 1e-6))))
    rmsea = float(math.sqrt(max(chi2 - df_model, 0.0) / max(df_model * max(n - 1, 1), 1)))
    return {
        "cfi": round(cfi, 4),
        "rmsea": round(rmsea, 4),
        "srmr": round(srmr, 4),
        "n": int(n),
    }


def _probe_psy_two_factor_cfa(
    output_dir: str,
    research_spec: Mapping[str, Any],
    executor: Any = None,
) -> dict[str, Any]:
    df, items = _load_psy_items(output_dir, research_spec)
    if len(items) < 4:
        return {
            "probe_id": "psy_two_factor_cfa",
            "family": "psychometrics",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {"n_items": len(items)},
            "interpretation_note": "At least 4 items are required to identify a 2-factor CFA.",
        }

    rev = [str(x) for x in (research_spec.get("reverse_items") or []) if str(x) in items]
    pos = [x for x in items if x not in rev]
    if len(rev) >= 2 and len(pos) >= 2:
        split_rule = "positive_vs_reverse_wording"
        f1_items, f2_items = pos, rev
    else:
        split_rule = "even_half_split"
        mid = len(items) // 2
        f1_items, f2_items = items[:mid], items[mid:]

    model_1f = "F1 =~ " + " + ".join(items)
    model_2f = "F1 =~ " + " + ".join(f1_items) + "\nF2 =~ " + " + ".join(f2_items)
    ordered = bool((research_spec.get("estimator_plan") or {}).get("ordinal_items", False))

    # Try sandboxed R/lavaan via executor when available
    if executor is not None and os.path.isfile(os.path.join(output_dir, "analysis_helpers.py")):
        driver = (
            "import json, pandas as pd\n"
            "import analysis_helpers as ah\n"
            f"items = {json.dumps(items)}\n"
            "df = pd.read_csv('items_analytic.csv')[items].apply(pd.to_numeric, errors='coerce')\n"
            f"ord_arg = items if {ordered!r} else None\n"
            f"r1 = ah.psy_cfa(df, model={model_1f!r}, ordered=ord_arg)\n"
            f"r2 = ah.psy_cfa(df, model={model_2f!r}, ordered=ord_arg)\n"
            "open('_probe_2f_cfa.json', 'w').write(json.dumps({'f1': r1, 'f2': r2}, default=str))\n"
        )
        try:
            run = executor.run(code=driver, output_dir=output_dir, timeout_s=180)
            out_path = os.path.join(output_dir, "_probe_2f_cfa.json")
            if isinstance(run, dict) and run.get("success") and os.path.isfile(out_path):
                data = _read_json(out_path)
                f1 = data.get("f1") or {}
                f2 = data.get("f2") or {}
                fit1 = f1.get("fit") or {}
                fit2 = f2.get("fit") or {}
                fit1_r = f1.get("fit_robust") or {}
                fit2_r = f2.get("fit_robust") or {}
                cfi1 = _finite(fit1_r.get("cfi.robust")) or _finite(fit1.get("cfi"))
                cfi2 = _finite(fit2_r.get("cfi.robust")) or _finite(fit2.get("cfi"))
                rmsea1 = _finite(fit1_r.get("rmsea.robust")) or _finite(fit1.get("rmsea"))
                rmsea2 = _finite(fit2_r.get("rmsea.robust")) or _finite(fit2.get("rmsea"))
                if cfi1 is not None and cfi2 is not None:
                    return {
                        "probe_id": "psy_two_factor_cfa",
                        "family": "psychometrics",
                        "role": "adaptive_sensitivity",
                        "headline_eligible": False,
                        "status": "ok",
                        "params": {
                            "split_rule": split_rule,
                            "factor1_items": f1_items,
                            "factor2_items": f2_items,
                            "backend": "lavaan",
                            "estimator": str(f2.get("estimator") or ("WLSMV" if ordered else "MLR")),
                        },
                        "metrics": {
                            "one_factor_cfi": _r(cfi1, 4),
                            "one_factor_rmsea": _r(rmsea1, 4),
                            "one_factor_srmr": _r(fit1.get("srmr"), 4),
                            "two_factor_cfi": _r(cfi2, 4),
                            "two_factor_rmsea": _r(rmsea2, 4),
                            "two_factor_srmr": _r(fit2.get("srmr"), 4),
                            "delta_cfi_2f_minus_1f": _r(cfi2 - cfi1, 4),
                            "delta_rmsea_2f_minus_1f": _r((rmsea2 or 0.0) - (rmsea1 or 0.0), 4),
                        },
                        "interpretation_note": (
                            f"2-factor CFA ({split_rule}, lavaan) CFI={cfi2:.3f} vs 1-factor CFI={cfi1:.3f} "
                            f"(delta CFI={cfi2 - cfi1:+.4f}, RMSEA {rmsea1} -> {rmsea2})."
                        ),
                    }
        except Exception:  # noqa: BLE001 - fall through to deterministic Python proxy
            pass

    # Pure-Python deterministic proxy fallback (for offline unit tests or when R unavailable)
    X = df[items].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    idx_map = {name: i for i, name in enumerate(items)}
    fit1 = _python_cfa_fit_approx(X, [[idx_map[x] for x in items]])
    fit2 = _python_cfa_fit_approx(
        X, [[idx_map[x] for x in f1_items], [idx_map[x] for x in f2_items]]
    )
    return {
        "probe_id": "psy_two_factor_cfa",
        "family": "psychometrics",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {
            "split_rule": split_rule,
            "factor1_items": f1_items,
            "factor2_items": f2_items,
            "backend": "python_correlation_cfa_proxy",
            "estimator": "ML_correlation_proxy",
        },
        "metrics": {
            "one_factor_cfi": fit1["cfi"],
            "one_factor_rmsea": fit1["rmsea"],
            "one_factor_srmr": fit1["srmr"],
            "two_factor_cfi": fit2["cfi"],
            "two_factor_rmsea": fit2["rmsea"],
            "two_factor_srmr": fit2["srmr"],
            "delta_cfi_2f_minus_1f": _r(fit2["cfi"] - fit1["cfi"], 4),
            "delta_rmsea_2f_minus_1f": _r(fit2["rmsea"] - fit1["rmsea"], 4),
            "n_complete": fit1["n"],
        },
        "interpretation_note": (
            f"2-factor correlation-CFA proxy ({split_rule}) CFI={fit2['cfi']:.3f} vs "
            f"1-factor CFI={fit1['cfi']:.3f} (delta CFI={fit2['cfi'] - fit1['cfi']:+.4f})."
        ),
    }


def _probe_psy_partial_scalar_invariance(
    output_dir: str,
    research_spec: Mapping[str, Any],
    results_object: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Identify the highest-DIF / largest group-intercept-shift item and compute
    partial-scalar intercept invariance diagnostics deterministically."""
    df, items = _load_psy_items(output_dir, research_spec)
    gvars = [str(g) for g in (research_spec.get("grouping_vars") or []) if str(g) in df.columns]
    gvar = str(params.get("group_var") or (gvars[0] if gvars else "")).strip()
    if not gvar or gvar not in df.columns:
        return {
            "probe_id": "psy_partial_scalar_invariance",
            "family": "psychometrics",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "No valid grouping variable in items_analytic.csv.",
        }

    from src.analysis_engine import group_labels

    labels = group_labels(df[gvar])
    counts = labels.dropna().value_counts()
    if len(counts) < 2:
        return {
            "probe_id": "psy_partial_scalar_invariance",
            "family": "psychometrics",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {"group_var": gvar},
            "metrics": {},
            "interpretation_note": f"Grouping variable {gvar!r} has fewer than 2 populated levels.",
        }
    top2 = list(counts.index[:2])
    sub = df[labels.isin(top2)].copy()
    sub_g = labels[labels.isin(top2)].to_numpy()
    X = sub[items].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(X).any(axis=1)
    X = X[valid]
    sub_g = sub_g[valid]
    if X.shape[0] < 30:
        return {
            "probe_id": "psy_partial_scalar_invariance",
            "family": "psychometrics",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {"group_var": gvar},
            "metrics": {"n_complete": int(X.shape[0])},
            "interpretation_note": "Insufficient complete cases across top two groups.",
        }

    # Standardize items on pooled sample, compute residual group mean differences
    # after controlling for overall standardized scale score (uniform-DIF intercept proxy).
    Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0, ddof=1) > 0, X.std(axis=0, ddof=1), 1.0)
    theta = Z.mean(axis=1)
    g_bin = (sub_g == top2[1]).astype(float)

    intercept_shifts: dict[str, float] = {}
    for j, item in enumerate(items):
        D = np.column_stack([np.ones(len(theta)), theta, g_bin])
        coef, _, _, _ = np.linalg.lstsq(D, Z[:, j], rcond=None)
        intercept_shifts[item] = float(abs(coef[2]))

    requested_item = str(params.get("free_item") or "").strip()
    freed_item = requested_item if requested_item in items else max(
        intercept_shifts, key=lambda k: intercept_shifts[k]
    )
    all_shifts = list(intercept_shifts.values())
    rem_shifts = [v for k, v in intercept_shifts.items() if k != freed_item]
    rms_full = float(math.sqrt(np.mean(np.square(all_shifts))))
    rms_partial = float(math.sqrt(np.mean(np.square(rem_shifts)))) if rem_shifts else 0.0
    max_shift_full = float(max(all_shifts))
    max_shift_partial = float(max(rem_shifts)) if rem_shifts else 0.0

    # Also compute latent mean difference (group_1 - group_0) full vs partial (anchor items only)
    anchor_idx = [i for i, name in enumerate(items) if name != freed_item]
    lat_diff_full = float(Z[g_bin == 1].mean() - Z[g_bin == 0].mean())
    lat_diff_partial = float(Z[g_bin == 1][:, anchor_idx].mean() - Z[g_bin == 0][:, anchor_idx].mean())

    return {
        "probe_id": "psy_partial_scalar_invariance",
        "family": "psychometrics",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {
            "group_var": gvar,
            "compared_levels": top2,
            "freed_item": freed_item,
            "backend": "python_intercept_residual_partial_invariance",
        },
        "metrics": {
            "n_analyzed": int(X.shape[0]),
            "freed_item_intercept_shift_sd": _r(intercept_shifts[freed_item], 4),
            "full_rms_intercept_shift_sd": _r(rms_full, 4),
            "partial_rms_intercept_shift_sd": _r(rms_partial, 4),
            "max_remaining_intercept_shift_sd": _r(max_shift_partial, 4),
            "latent_mean_diff_full_sd": _r(lat_diff_full, 4),
            "latent_mean_diff_partial_sd": _r(lat_diff_partial, 4),
            "latent_diff_change_sd": _r(lat_diff_partial - lat_diff_full, 4),
        },
        "detail": {"item_intercept_shifts_sd": {k: round(v, 4) for k, v in intercept_shifts.items()}},
        "interpretation_note": (
            f"Freeing highest-shift item '{freed_item}' (|shift|={intercept_shifts[freed_item]:.3f} SD) "
            f"across {gvar} ({top2[0]} vs {top2[1]}) reduced RMS intercept non-invariance "
            f"from {rms_full:.3f} to {rms_partial:.3f} SD; standardized group mean difference "
            f"shifted from {lat_diff_full:+.3f} to {lat_diff_partial:+.3f} SD."
        ),
    }


# ---------------------------------------------------------------------------
# Prediction Certified Probes
# ---------------------------------------------------------------------------


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _probe_pred_feature_group_ablation(
    output_dir: str,
    results_object: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tx = os.path.join(output_dir, "train_X.csv")
    vx = os.path.join(output_dir, "test_X.csv")
    ty = os.path.join(output_dir, "train_y.csv")
    vy = os.path.join(output_dir, "test_y.csv")
    if not all(os.path.isfile(p) for p in (tx, vx, ty, vy)):
        return {
            "probe_id": "pred_feature_group_ablation",
            "family": "prediction",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "train_X/test_X/train_y/test_y CSV files not found.",
        }

    X_tr = pd.read_csv(tx)
    X_te = pd.read_csv(vx)
    y_tr = pd.read_csv(ty).iloc[:, 0].to_numpy(dtype=int)
    y_te = pd.read_csv(vy).iloc[:, 0].to_numpy(dtype=int)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2 or X_tr.shape[1] < 2:
        return {
            "probe_id": "pred_feature_group_ablation",
            "family": "prediction",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "Degenerate binary labels or <2 predictors.",
        }

    requested = str(params.get("feature_group") or "").strip()
    top_feats = results_object.get("top_features") if isinstance(results_object.get("top_features"), list) else []
    target_prefix = requested
    if not target_prefix and top_feats and isinstance(top_feats[0], Mapping):
        raw_top = str(top_feats[0].get("feature") or "").strip()
        target_prefix = raw_top.split("_")[0] if "_" in raw_top else raw_top
    if not target_prefix:
        target_prefix = str(X_tr.columns[0]).split("_")[0]

    drop_cols = [
        c for c in X_tr.columns if c == target_prefix or str(c).startswith(target_prefix + "_")
    ]
    if not drop_cols or len(drop_cols) >= X_tr.shape[1]:
        drop_cols = [str(X_tr.columns[0])]
        target_prefix = drop_cols[0]

    keep_cols = [c for c in X_tr.columns if c not in drop_cols]
    X_tr_full = X_tr.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    X_te_full = X_te[X_tr.columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    X_tr_sub = X_tr[keep_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    X_te_sub = X_te[keep_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    clf_full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    clf_full.fit(X_tr_full, y_tr)
    auc_full = float(roc_auc_score(y_te, clf_full.predict_proba(X_te_full)[:, 1]))

    clf_sub = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    clf_sub.fit(X_tr_sub, y_tr)
    auc_sub = float(roc_auc_score(y_te, clf_sub.predict_proba(X_te_sub)[:, 1]))

    return {
        "probe_id": "pred_feature_group_ablation",
        "family": "prediction",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {
            "ablated_feature_group": target_prefix,
            "dropped_columns": drop_cols,
            "surrogate_model": "LogisticRegression",
        },
        "metrics": {
            "full_surrogate_auc": _r(auc_full, 4),
            "ablated_surrogate_auc": _r(auc_sub, 4),
            "delta_auc": _r(auc_sub - auc_full, 4),
            "n_columns_dropped": int(len(drop_cols)),
            "n_columns_remaining": int(len(keep_cols)),
        },
        "interpretation_note": (
            f"Ablating top feature group '{target_prefix}' ({len(drop_cols)} col(s)) "
            f"changed surrogate LogisticRegression test AUC from {auc_full:.4f} to "
            f"{auc_sub:.4f} (delta={auc_sub - auc_full:+.4f})."
        ),
    }


def _extract_best_test_predictions(
    results_object: Mapping[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    tp = results_object.get("test_predictions")
    if not isinstance(tp, Mapping):
        return None, None, ""
    y_raw = tp.get("y_true")
    models = tp.get("models")
    if not isinstance(y_raw, list) or not isinstance(models, Mapping) or not models:
        return None, None, ""
    best_name = str(results_object.get("best_model") or "")
    if best_name not in models:
        best_name = next(iter(models.keys()))
    p_raw = models.get(best_name)
    if not isinstance(p_raw, list) or len(p_raw) != len(y_raw):
        return None, None, best_name
    y = np.asarray(y_raw, dtype=float)
    p = np.asarray(p_raw, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    return y[valid].astype(int), np.clip(p[valid], 1e-6, 1.0 - 1e-6), best_name


def _probe_pred_recalibration_brier(
    results_object: Mapping[str, Any],
) -> dict[str, Any]:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    y, p_raw, model_name = _extract_best_test_predictions(results_object)
    if y is None or p_raw is None or len(y) < 30 or len(np.unique(y)) < 2:
        return {
            "probe_id": "pred_recalibration_brier",
            "family": "prediction",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "Held-out test_predictions unavailable or too small.",
        }

    min_class = int(min((y == 0).sum(), (y == 1).sum()))
    n_splits = min(5, max(2, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    p_platt = np.zeros_like(p_raw)
    p_iso = np.zeros_like(p_raw)
    logits = np.log(p_raw / (1.0 - p_raw)).reshape(-1, 1)

    for tr, va in skf.split(logits, y):
        lr = LogisticRegression(C=1e4, max_iter=1000)
        lr.fit(logits[tr], y[tr])
        p_platt[va] = lr.predict_proba(logits[va])[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_raw[tr], y[tr])
        p_iso[va] = np.clip(iso.predict(p_raw[va]), 0.0, 1.0)

    raw_brier = float(brier_score_loss(y, p_raw))
    platt_brier = float(brier_score_loss(y, p_platt))
    iso_brier = float(brier_score_loss(y, p_iso))
    raw_ece = _compute_ece(y, p_raw)
    platt_ece = _compute_ece(y, p_platt)
    iso_ece = _compute_ece(y, p_iso)
    raw_auc = float(roc_auc_score(y, p_raw))
    iso_auc = float(roc_auc_score(y, p_iso))

    return {
        "probe_id": "pred_recalibration_brier",
        "family": "prediction",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"model": model_name, "cv_folds": n_splits},
        "metrics": {
            "n_evaluated": int(len(y)),
            "raw_brier": _r(raw_brier, 4),
            "platt_brier": _r(platt_brier, 4),
            "isotonic_brier": _r(iso_brier, 4),
            "raw_ece": _r(raw_ece, 4),
            "platt_ece": _r(platt_ece, 4),
            "isotonic_ece": _r(iso_ece, 4),
            "brier_change_platt": _r(platt_brier - raw_brier, 4),
            "brier_change_isotonic": _r(iso_brier - raw_brier, 4),
            "raw_auc": _r(raw_auc, 4),
            "isotonic_auc": _r(iso_auc, 4),
        },
        "interpretation_note": (
            f"OOF recalibration on {model_name} (n={len(y)}): raw Brier={raw_brier:.4f} "
            f"(ECE={raw_ece:.4f}) vs Platt={platt_brier:.4f} (ECE={platt_ece:.4f}) vs "
            f"Isotonic={iso_brier:.4f} (ECE={iso_ece:.4f})."
        ),
    }


def _probe_pred_threshold_sensitivity_sweep(
    results_object: Mapping[str, Any],
) -> dict[str, Any]:
    y, p, model_name = _extract_best_test_predictions(results_object)
    if y is None or p is None or len(y) < 20 or len(np.unique(y)) < 2:
        return {
            "probe_id": "pred_threshold_sensitivity_sweep",
            "family": "prediction",
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "skipped",
            "params": {},
            "metrics": {},
            "interpretation_note": "Held-out test_predictions unavailable or degenerate.",
        }

    prevalence = float(y.mean())
    dt_blk = results_object.get("decision_threshold") if isinstance(results_object.get("decision_threshold"), Mapping) else {}
    declared_th = _finite(dt_blk.get("threshold"))
    base_candidates = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, prevalence]
    if declared_th is not None and 0.0 < declared_th < 1.0:
        base_candidates.append(declared_th)
    grid = sorted({round(t, 4) for t in base_candidates if 0.0 < t < 1.0})

    def _stats_at(th: float) -> dict[str, float]:
        pred = (p >= th).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f2 = (5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
        return {
            "threshold": round(th, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1, 4),
            "f2": round(f2, 4),
            "flagged_rate": round(float(pred.mean()), 4),
            "youden_j": round(rec + spec - 1.0, 4),
        }

    sweep = [_stats_at(th) for th in grid]
    best_youden = max(sweep, key=lambda r: r["youden_j"])
    best_f2 = max(sweep, key=lambda r: r["f2"])
    at_prev = _stats_at(prevalence)
    metrics_out: dict[str, Any] = {
        "n_evaluated": int(len(y)),
        "prevalence": _r(prevalence, 4),
        "prevalence_cutoff_recall": at_prev["recall"],
        "prevalence_cutoff_precision": at_prev["precision"],
        "prevalence_cutoff_flagged_rate": at_prev["flagged_rate"],
        "best_youden_threshold": best_youden["threshold"],
        "best_youden_j": best_youden["youden_j"],
        "best_youden_recall": best_youden["recall"],
        "best_youden_specificity": best_youden["specificity"],
        "best_f2_threshold": best_f2["threshold"],
        "best_f2_score": best_f2["f2"],
    }
    if declared_th is not None and 0.0 < declared_th < 1.0:
        at_decl = _stats_at(declared_th)
        metrics_out["declared_decision_threshold"] = _r(declared_th, 4)
        metrics_out["declared_threshold_recall"] = at_decl["recall"]
        metrics_out["declared_threshold_precision"] = at_decl["precision"]
        metrics_out["declared_threshold_flagged_rate"] = at_decl["flagged_rate"]

    return {
        "probe_id": "pred_threshold_sensitivity_sweep",
        "family": "prediction",
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok",
        "params": {"model": model_name, "thresholds_evaluated": grid},
        "metrics": metrics_out,
        "detail": {"sweep": sweep},
        "interpretation_note": (
            f"Threshold sweep on {model_name} (outcome prevalence={prevalence:.3f}"
            + (f", declared operating threshold={declared_th:.3f}" if declared_th is not None else "")
            + f"): best Youden J={best_youden['youden_j']:.3f} at t={best_youden['threshold']:.3f} "
            f"(recall={best_youden['recall']:.3f}, spec={best_youden['specificity']:.3f}); "
            f"best F2={best_f2['f2']:.3f} at t={best_f2['threshold']:.3f}."
        ),
    }


# ---------------------------------------------------------------------------
# Public Dispatcher
# ---------------------------------------------------------------------------


def run_certified_probe(
    probe_id: str,
    *,
    output_dir: str,
    research_spec: Mapping[str, Any],
    results_object: Mapping[str, Any],
    data_report: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    executor: Any = None,
) -> dict[str, Any]:
    """Execute one pre-certified host probe by exact ``probe_id``."""
    pid = str(probe_id or "").strip()
    p_dict = dict(params) if isinstance(params, Mapping) else {}
    family = _normalize_family(research_spec.get("task_type"))

    allowed_ids = {k for fam in CERTIFIED_PROBE_MENU.values() for k in fam}
    if pid not in allowed_ids:
        return {
            "probe_id": pid,
            "family": family,
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "error",
            "params": p_dict,
            "metrics": {},
            "error": f"Unknown certified probe_id: {pid!r}",
        }

    try:
        if pid == "causal_tighter_caliper":
            return _probe_causal_tighter_caliper(output_dir, research_spec, p_dict)
        if pid == "causal_overlap_trim_comparison":
            return _probe_causal_overlap_trim_comparison(output_dir, research_spec, p_dict)
        if pid == "causal_covariate_subset_sensitivity":
            return _probe_causal_covariate_subset_sensitivity(
                output_dir, research_spec, results_object, p_dict
            )
        if pid == "causal_subgroup_att_stratification":
            return _probe_causal_subgroup_att_stratification(output_dir, research_spec, p_dict)
        if pid == "itr_alt_tree_depth":
            return _probe_itr_alt_tree_depth(output_dir, research_spec)
        if pid == "itr_continuous_vs_binary_split":
            return _probe_itr_continuous_vs_binary_split(output_dir, research_spec)
        if pid == "itr_subgroup_value_decomposition":
            return _probe_itr_subgroup_value_decomposition(output_dir, research_spec, p_dict)
        if pid == "psy_two_factor_cfa":
            return _probe_psy_two_factor_cfa(output_dir, research_spec, executor=executor)
        if pid == "psy_partial_scalar_invariance":
            return _probe_psy_partial_scalar_invariance(
                output_dir, research_spec, results_object, p_dict
            )
        if pid == "psy_item_drop_reliability":
            return _probe_psy_item_drop_reliability(output_dir, research_spec)
        if pid == "pred_feature_group_ablation":
            return _probe_pred_feature_group_ablation(output_dir, results_object, p_dict)
        if pid == "pred_recalibration_brier":
            return _probe_pred_recalibration_brier(results_object)
        if pid == "pred_threshold_sensitivity_sweep":
            return _probe_pred_threshold_sensitivity_sweep(results_object)
    except Exception as exc:  # noqa: BLE001 - probes are non-fatal by design
        return {
            "probe_id": pid,
            "family": family,
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "error",
            "params": p_dict,
            "metrics": {},
            "error": f"{type(exc).__name__}: {exc}",
            "interpretation_note": f"Probe {pid} failed cleanly: {type(exc).__name__}: {exc}",
        }

    return {
        "probe_id": pid,
        "family": family,
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "error",
        "params": p_dict,
        "metrics": {},
        "error": f"No handler registered for {pid!r}",
    }
