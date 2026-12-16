"""Offline ($0) unit and regression tests for V7 M2.2 Epistemic Compiler & M2.3 Lean Context.

Constructed directly from:
- All 6 Phase 1j false-release classes (overall vs treated rate, unprinted table
  columns, pre/post-trim N, overlapping subgroup CIs, flipped SHAP signs,
  4-category GRM = 3 thresholds),
- Both remaining M1 R5 post-hoc falsifier errors (Table 1 BRR SE hallucination,
  MLR max loading 0.87 vs 0.88),
- All 5 EDM-ARS study families (prediction, causal_soo, causal_itr, causal_did,
  psychometrics),
- M2.3 Lean Context Engineering (Writer prompt shrinkage, section-scoped Claim
  Cards, skill budget trimming, MicroFalsifier Claim Card integration, and
  legacy backward compatibility when v7.enabled is false).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.agents.micro_falsifier import MicroFalsifier, build_artifact_ground_truth
from src.agents.writer import Writer
from src.claim_ledger import (
    LEDGER_FILENAME,
    canonical_section_scope,
    claims_for_section,
    compile_claim_ledger,
    format_claim_cards_for_section,
    format_claim_ledger_overview,
    format_section_prohibitions_reminder,
    load_claim_ledger,
)
from src.context import PipelineContext
from src.display_subgraph import run_display_subgraph
from src.orchestrator import Orchestrator
from src.skills.composer import format_skills_for_prompt
from src.skills.registry import SkillRegistry


def _find_claim(ledger: dict[str, Any], claim_id: str) -> dict[str, Any]:
    for c in ledger["claims"]:
        if c["claim_id"] == claim_id:
            return c
    raise AssertionError(f"Claim {claim_id!r} not found in {[c['claim_id'] for c in ledger['claims']]}")


# ---------------------------------------------------------------------------
# Phase 1j False-Release Classes 1–6 & M1 R5 Error Classes across all 5 families
# ---------------------------------------------------------------------------


def test_class1_and_class3_causal_soo_train_balance_trim_n_balance_and_evalue(tmp_path: Path) -> None:
    """Class 1 (overall/train class_balance != treated arm), Class 3 (pre/post-trim N), SMD > 0.10, E-value, CATE."""
    spec = {
        "task_type": "causal_soo",
        "dataset": "hsls09_public",
        "primary_method": "M2",
        "target_estimand_hint": "ATT",
        "manipulable_treatment": False,
        "adjustment_set": ["X1SES", "X1TXMTSCOR", "X1SEX"],
        "required_displays": [
            {"id": "cau_tab1_balance", "kind": "table", "title": "Balance", "required": True},
            {"id": "cau_tab2_estimates", "kind": "table", "title": "Estimates", "required": True},
        ],
    }
    dr = {
        "original_n": 23503,
        "analytic_n": 14042,
        "n_train": 11229,
        "n_test": 2813,
        "n_predictors_raw": 4,
        "n_predictors_encoded": 10,
        "class_balance": {"class_0": 0.2234, "class_1": 0.7766, "n_0": 2509, "n_1": 8720},
        "positivity_guard": {
            "n_rows": 11229,
            "n_discarded_outside_control_support": 2,
            "tail_fraction_meaning": "fraction of treated discarded by the ATT common-support rule (informational; not an abort threshold)",
        },
        "school_reconstruction": {"n_clusters": 925},
    }
    res = {
        "estimand": "ATT",
        "analytic_n": 14042,
        "engine": {"population": {"n_input": 14042, "n": 14041, "n_dropped": 1}},
        "participant_flow": {
            "keys": {
                "participant_flow.extract.n": 23503,
                "participant_flow.outcome_observed.n": 17335,
                "participant_flow.treatment_observed.n": 14042,
                "participant_flow.trimmed.n": 14041,
                "participant_flow.trimmed.dropped": 1,
                "participant_flow.split.train": 11229,
                "participant_flow.split.test": 2813,
                "participant_flow.evaluated.n": 14041,
            }
        },
        "icc": {"icc": 0.095, "n_clusters": 185, "n_students": 2813, "validated": False},
        "balance_diagnostics": {
            "M2": {
                "pre_adjustment_smd": {"X1SES": 0.24, "X1TXMTSCOR": 0.53},
                "post_adjustment_smd": {"X1SES": 0.02, "X1TXMTSCOR": 0.14},
            }
        },
        "estimates": {
            "M2": {
                "point_estimate": 0.028,
                "se": 0.0066,
                "ci_lower": 0.014,
                "ci_upper": 0.041,
                "n_treated": 6648,
                "n_control": 4579,
                "n_matched": 11227,
                "caliper_used": 0.2,
            },
            "M3": {
                "point_estimate": 0.027,
                "se": 0.0071,
                "ci_lower": 0.013,
                "ci_upper": 0.041,
                "n_treated": 6648,
                "n_control": 4579,
            },
            "M5": {
                "point_estimate": 0.024,
                "se": 0.0060,
                "ci_lower": 0.012,
                "ci_upper": 0.036,
                "cate_percentiles": {"p10": -0.03, "p50": 0.02, "p90": 0.11},
            },
        },
        "sensitivity": {"e_value_point": 1.23, "e_value_ci": 1.15, "e_value_scale": "risk difference to risk ratio"},
    }
    ds = run_display_subgraph(
        output_dir=str(tmp_path), research_spec=spec, results_object=res, data_report=dr, compile_preview=False
    )
    ledger = compile_claim_ledger(
        research_spec=spec, data_report=dr, results_object=res, display_schemas=ds, output_dir=str(tmp_path)
    )
    assert ledger["study_family"] == "causal_soo"
    assert (tmp_path / LEDGER_FILENAME).is_file()

    # Class 1: train-split class_balance != treated arm & != full analytic sample
    cb = _find_claim(ledger, "CLM_CLASS_BALANCE")
    assert cb["population"] == "train"
    assert cb["sample_stage"] == "train_split"
    assert cb["computed_facts"]["is_train_split_only"] is True
    assert cb["computed_facts"]["is_treated_arm_rate"] is False
    assert any("treated arm" in p.lower() for p in cb["explicit_prohibitions"])
    assert any("training split only" in p.lower() for p in cb["explicit_prohibitions"])

    # Class 3: pre-trim 14,042 vs post-trim 14,041 & train positivity guard vs full estimation trim
    sf = _find_claim(ledger, "CLM_SAMPLE_FLOW")
    assert sf["computed_facts"]["analytic_pre_trim_n"] == 14042
    assert sf["computed_facts"]["analytic_post_trim_n"] == 14041
    assert sf["computed_facts"]["tail_fraction_is_abort_threshold"] is False
    assert any("14,042" in p and "14,041" in p for p in sf["explicit_prohibitions"])
    assert any("training split only" in p.lower() for p in sf["explicit_prohibitions"])
    assert any("abort threshold" in p.lower() for p in sf["explicit_prohibitions"])

    # Balance threshold violation (post_smd=0.14 > 0.10)
    bal = _find_claim(ledger, "CLM_CAUSAL_BALANCE")
    assert bal["computed_facts"]["max_post_smd_exceeds_threshold"] is True
    assert "M2:X1TXMTSCOR" in bal["computed_facts"]["violating_covariates"]
    assert any("0.10" in p and "X1TXMTSCOR" in p for p in bal["explicit_prohibitions"])

    # Primary causal constraints + unadjusted gap ban + caliper != SMD threshold
    prim = _find_claim(ledger, "CLM_CAUSAL_PRIMARY_ESTIMATE")
    assert prim["computed_facts"]["ci_overlaps_zero"] is False
    assert prim["computed_facts"]["direction"] == "positive"
    assert prim["computed_facts"]["unadjusted_outcome_gap_recorded"] is False
    assert any("manipulable_treatment=false" in p for p in prim["explicit_prohibitions"])
    assert any("raw gap" in p.lower() or "unadjusted" in p.lower() for p in prim["explicit_prohibitions"])
    assert any("caliper" in p.lower() for p in prim["explicit_prohibitions"])

    # E-value & CATE heterogeneity prohibitions
    sens = _find_claim(ledger, "CLM_CAUSAL_SENSITIVITY")
    assert any("1.5" in p for p in sens["explicit_prohibitions"])
    het = _find_claim(ledger, "CLM_CAUSAL_HETEROGENEITY")
    assert any("subgroup" in p.lower() for p in het["explicit_prohibitions"])

    # Clusters: test-split ICC (185) != total reconstructed clusters (925)
    dw = _find_claim(ledger, "CLM_DESIGN_WEIGHTS_CLUSTERS")
    assert any("185" in p and "925" in p for p in dw["explicit_prohibitions"])


def test_class4_and_class5_prediction_subgroups_shap_and_table1_brr(tmp_path: Path) -> None:
    """Class 4 (overlapping subgroup CIs + single-pair test), Class 5 (SHAP sign flip + baseline/full), M1 R5 Table 1 BRR SE."""
    spec = {
        "task_type": "prediction",
        "outcome": "X4EVERDROP",
        "required_displays": [
            {"id": "pred_tab1_sample", "kind": "table", "title": "Sample", "required": True},
            {"id": "pred_tab2_model_performance", "kind": "table", "title": "Models", "required": True},
            {"id": "pred_tab3_increment", "kind": "table", "title": "Increment", "required": True},
            {"id": "pred_tab4_subgroup", "kind": "table", "title": "Subgroups", "required": True},
        ],
    }
    dr = {
        "original_n": 23503,
        "analytic_n": 17335,
        "n_train": 13860,
        "n_test": 3475,
        "outcome_variable": "X4EVERDROP",
        "class_balance": {"class_0": 0.956, "class_1": 0.044, "n_0": 16573, "n_1": 762},
    }
    res = {
        "primary_metric": "auc",
        "best_model": "RandomForest",
        "best_single_model": "RandomForest",
        "ablation": None,
        "sensitivity_analysis": None,
        "all_models": {
            "LogisticRegression": {"auc": 0.787, "auc_ci_lower": 0.75, "auc_ci_upper": 0.82, "accuracy": 0.82, "brier": 0.155},
            "RandomForest": {"auc": 0.804, "auc_ci_lower": 0.77, "auc_ci_upper": 0.84, "accuracy": 0.84, "brier": 0.166},
            "XGBoost": {"auc": 0.795, "auc_ci_lower": 0.76, "auc_ci_upper": 0.83, "accuracy": 0.83, "brier": 0.172},
        },
        "model_comparison_test": {
            "model_a": "LogisticRegression(all)",
            "model_b": "LogisticRegression(base)",
            "auc_diff": 0.019,
            "ci_lower": 0.005,
            "ci_upper": 0.033,
        },
        "incremental_validity": {
            "auc_baseline": 0.768,
            "auc_full": 0.787,
            "delta_auc": 0.019,
            "delta_auc_ci_lower": 0.005,
            "delta_auc_ci_upper": 0.033,
            "n_test": 3475,
        },
        "calibration": {"brier": 0.039, "brier_base_rate": 0.042, "brier_skill_score": 0.067, "model": None},
        "subgroup_performance": {
            "X1SEX": {
                "Female": {"n": 1829, "n_positive": 64, "auc": 0.795, "auc_ci_lower": 0.742, "auc_ci_upper": 0.843},
                "Male": {"n": 1646, "n_positive": 87, "auc": 0.814, "auc_ci_lower": 0.772, "auc_ci_upper": 0.853},
            }
        },
        "subgroup_unscored_cells": [{"subgroup": "X1RACE", "level": "AI/AN", "n": 24}],
        "min_cell_n": 30,
        "shap_model": "XGBoost",
        "shap_sample_n": 1000,
        "top_features": [
            {"feature": "X1TXMTSCOR", "shap_mean_abs": 0.142, "direction": "negative"},
            {"feature": "X1SES", "shap_mean_abs": 0.087, "direction": "negative"},
        ],
    }
    ds = run_display_subgraph(
        output_dir=str(tmp_path), research_spec=spec, results_object=res, data_report=dr, compile_preview=False
    )
    ledger = compile_claim_ledger(
        research_spec=spec, data_report=dr, results_object=res, display_schemas=ds, output_dir=str(tmp_path)
    )
    assert ledger["study_family"] == "prediction"

    # Class 4: overlapping subgroup CIs & low-n exclusion
    sg = _find_claim(ledger, "CLM_PRED_SUBGROUPS")
    assert sg["computed_facts"]["ci_overlaps_reference"] is True
    assert sg["computed_facts"]["groups"]["X1SEX"]["all_cis_overlap"] is True
    assert any("overlap" in p.lower() for p in sg["explicit_prohibitions"])
    assert any("min_cell_n=30" in p for p in sg["explicit_prohibitions"])

    # Class 4b: single-pair model comparison + null calibration.model
    hl = _find_claim(ledger, "CLM_PRED_HEADLINE_MODELS")
    assert any("indistinguishable" in p.lower() for p in hl["explicit_prohibitions"])
    assert any("calibration.model is null" in p.lower() for p in hl["explicit_prohibitions"])

    # Class 5: SHAP direction locked ("negative (protective)") + baseline vs full
    fa = _find_claim(ledger, "CLM_PRED_FEATURE_ATTRIBUTION")
    assert fa["computed_facts"]["direction"] == "negative (protective)"
    assert any("X1TXMTSCOR" in p and "negative (protective)" in p for p in fa["explicit_prohibitions"])
    iv = _find_claim(ledger, "CLM_PRED_INCREMENTAL_VALIDITY")
    assert iv["computed_facts"]["full_exceeds_baseline"] is True
    assert any("swap baseline" in p.lower() for p in iv["explicit_prohibitions"])

    # M1 R5 prediction error: Table 1 BRR SE prohibition + consistent null ablation account
    dw = _find_claim(ledger, "CLM_DESIGN_WEIGHTS_CLUSTERS")
    assert dw["computed_facts"]["table1_brr_recorded"] is False
    assert any("table1_brr" in p.lower() or "standard errors" in p.lower() for p in dw["explicit_prohibitions"])
    unrec = _find_claim(ledger, "CLM_UNRECORDED_ANALYSES")
    assert "ablation" in unrec["computed_facts"]["unrecorded_or_null_blocks"]


def test_class2_and_class6_psychometrics_grm_thresholds_fit_robust_mlr_max_and_dif(tmp_path: Path) -> None:
    """Class 6 (4-cat GRM = 3 thresholds, WLSMV fit_robust, DIF p_overall vs delta_r2, theta_grid) + M1 R5 MLR max loading."""
    spec = {
        "task_type": "psychometrics",
        "required_displays": [
            {"id": "psy_tab1_items", "kind": "table", "title": "Items", "required": True},
            {"id": "psy_tab2_fit", "kind": "table", "title": "Fit", "required": True},
            {"id": "psy_tab3_loadings", "kind": "table", "title": "Loadings", "required": True},
            {"id": "psy_tab4_dif", "kind": "table", "title": "DIF", "required": True},
        ],
    }
    dr = {"original_n": 16197, "analytic_n": 11663}
    res = {
        "measurement_results": {
            "P1_ctt": {
                "n_persons": 11663,
                "n_complete": 10443,
                "n_items": 5,
                "cronbach_alpha": 0.931,
                "items": [
                    {
                        "item": "BYS89A",
                        "mean": 2.55,
                        "sd": 0.93,
                        "item_total_r": 0.80,
                        "response_distribution": {"1": 9.9, "2": 45.8, "3": 23.8, "4": 20.6},
                    }
                ],
            },
            "P2_omega": {"omega_total": 0.958, "from_loadings": "WLSMV"},
            "P3_cfa": {
                "estimator": "WLSMV",
                "n": 11663,
                "fit": {"chisq": 980.86, "df": 5, "cfi": 0.998, "tli": 0.997, "rmsea": 0.031, "srmr": 0.030},
                "fit_robust": {"cfi.robust": 0.9451, "tli.robust": 0.8902, "rmsea.robust": 0.0703},
                "fit_rule": {"thresholds": {"cfi": 0.95, "tli": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08}, "overall_pass": True},
                "loadings": [
                    {"factor": "EFF", "item": "BYS89A", "est_std": 0.888, "se": 0.002},
                    {"factor": "EFF", "item": "BYS89B", "est_std": 0.920, "se": 0.002},
                ],
            },
            "P3_cfa_numeric_sensitivity": {
                "estimator": "MLR",
                "n": 11663,
                "fit": {"chisq": 1780.8, "df": 5, "cfi": 0.960, "tli": 0.920, "rmsea": 0.175, "srmr": 0.026},
                "loadings": [
                    {"factor": "EFF", "item": "BYS89A", "est_std": 0.8294, "se": 0.0042},
                    {"factor": "EFF", "item": "BYS89B", "est_std": 0.8357, "se": 0.0044},
                    {"factor": "EFF", "item": "BYS89L", "est_std": 0.8762, "se": 0.0038},
                ],
            },
            "P4_grm": {
                "n": 11663,
                "marginal_reliability": 0.912,
                "params": [
                    {"item": "BYS89A", "a": 3.37, "b": [-1.40, 0.13, 0.91]},
                    {"item": "BYS89B", "a": 3.48, "b": [-1.00, 0.25, 1.20]},
                ],
                "theta_grid": [-2.0, -1.0, 0.0, 1.0, 2.0],
                "test_information": [1.5, 9.8, 22.4, 8.7, 1.2],
            },
            "P5_dif": {
                "X1SESQ5": {
                    "items": [
                        {"item": "BYS89A", "p_overall": 1e-10, "p_uniform": 1e-11, "p_nonuniform": 0.5, "delta_pseudo_r2": 0.01865, "flagged": False},
                        {"item": "BYS89B", "p_overall": 1e-05, "p_uniform": 1e-06, "p_nonuniform": 0.8, "delta_pseudo_r2": 0.01550, "flagged": False},
                    ]
                }
            },
        }
    }
    ds = run_display_subgraph(
        output_dir=str(tmp_path), research_spec=spec, results_object=res, data_report=dr, compile_preview=False
    )
    ledger = compile_claim_ledger(
        research_spec=spec, data_report=dr, results_object=res, display_schemas=ds, output_dir=str(tmp_path)
    )
    assert ledger["study_family"] == "psychometrics"

    # Class 6a: 4 categories -> 3 thresholds (k - 1), peak theta, theta_grid prohibition
    grm = _find_claim(ledger, "CLM_PSY_IRT_GRM")
    assert grm["computed_facts"]["n_categories"] == 4
    assert grm["computed_facts"]["n_thresholds"] == 3
    assert grm["computed_facts"]["test_information_peak"] == pytest.approx(22.4)
    assert grm["computed_facts"]["test_information_peak_theta"] == pytest.approx(0.0)
    assert any("3 (= 4 - 1)" in p for p in grm["explicit_prohibitions"])
    assert any("theta_grid" in p for p in grm["explicit_prohibitions"])

    # Class 6b: WLSMV fit_robust failures flagged even when naive fit passes
    cfa = _find_claim(ledger, "CLM_PSY_CFA_FIT")
    assert cfa["computed_facts"]["any_robust_index_fails"] is True
    failed_names = {x["index"] for x in cfa["computed_facts"]["failing_robust_indices"]}
    assert failed_names == {"cfi.robust", "tli.robust", "rmsea.robust"}
    assert any("fit_robust" in p for p in cfa["explicit_prohibitions"])
    assert any("fiml" in p.lower() for p in cfa["explicit_prohibitions"])

    # M1 R5 psy_els error: exact MLR max loading 0.876 (0.88), bound to exact \val{} key
    ld = _find_claim(ledger, "CLM_PSY_CFA_LOADINGS")
    mlr_rng = ld["computed_facts"]["mlr_loadings_range"]
    assert mlr_rng["max_3dp"] == "0.876"
    assert mlr_rng["max_2dp"] == "0.88"
    assert "mlr_max_loading" in ld["val_keys"]
    assert any("0.88" in p and "0.876" in p for p in ld["explicit_prohibitions"])

    # Class 6c: DIF all vs most, .019 rounding guard, p_uniform/p_nonuniform JSON-only
    dif = _find_claim(ledger, "CLM_PSY_DIF")
    assert dif["computed_facts"]["groups"]["X1SESQ5"]["all_items_p_overall_lt_01"] is True
    assert dif["computed_facts"]["groups"]["X1SESQ5"]["max_delta_pseudo_r2_3dp"] == "0.019"
    assert any("all 2 items" in p.lower() for p in dif["explicit_prohibitions"])
    assert any("0.019" in p for p in dif["explicit_prohibitions"])
    assert any("p_uniform" in p and "p_nonuniform" in p for p in dif["explicit_prohibitions"])

    # Reliability provenance: WLSMV only, NOT MLR
    rel = _find_claim(ledger, "CLM_PSY_CTT_RELIABILITY")
    assert rel["computed_facts"]["mlr_omega_recorded"] is False
    assert any("estimator-independent" in p.lower() for p in rel["explicit_prohibitions"])


def test_causal_itr_and_causal_did_claim_cards() -> None:
    """Verify ITR policy-tree split extraction + treat-all disambiguation, and DiD pre-trend checks."""
    itr_spec = {"task_type": "causal_itr", "manipulable_treatment": False}
    itr_res = {
        "estimates": {
            "M6": {
                "policy_rule_text": "|--- X1SES <= -0.37\n|   |--- class: 1\n|--- X1SES >  -0.37\n|   |--- X1SES <= -0.30\n|   |   |--- class: 0\n|   |--- X1SES >  -0.30\n|   |   |--- class: 1\n",
                "tree_depth": 2,
                "rule_covariates_used": ["X1SES"],
                "n_treated_by_rule": 13586,
                "share_treated_by_rule": 0.9675,
                "policy_value": 0.7866,
                "value_gain_treat_all": -0.0019,
                "value_gain_treat_none": 0.0270,
            },
            "M7": {
                "policy_value": 0.7866,
                "value_treat_all": 0.7885,
                "value_treat_none": 0.7596,
                "value_gain_vs_best_constant": -0.0019,
                "gain_ci_lower": -0.0046,
                "gain_ci_upper": 0.0008,
                "n": 14042,
            },
        }
    }
    itr_ledger = compile_claim_ledger(
        research_spec=itr_spec, data_report={"analytic_n": 14042}, results_object=itr_res
    )
    assert itr_ledger["study_family"] == "causal_itr"
    tree = _find_claim(itr_ledger, "CLM_ITR_POLICY_TREE")
    assert tree["computed_facts"]["is_near_constant"] is True
    assert any(s["covariate"] == "X1SES" and s["threshold"] == -0.37 for s in tree["computed_facts"]["parsed_splits"])
    pv = _find_claim(itr_ledger, "CLM_ITR_POLICY_VALUE")
    assert pv["computed_facts"]["ci_overlaps_zero"] is True
    assert pv["computed_facts"]["learned_beats_best_constant"] is False
    assert pv["computed_facts"]["best_constant_policy"] == "treat_all"
    assert any("does not outperform treat_all" in p.lower() for p in pv["explicit_prohibitions"])

    did_spec = {"task_type": "causal_did"}
    did_res = {
        "did": {"att": 0.045, "se": 0.025, "ci_lower": -0.004, "ci_upper": 0.094},
        "parallel_trends": {"p_value": 0.012},
        "event_study": [{"relative_time": -2, "ci_lower": 0.01, "ci_upper": 0.06}],
    }
    did_ledger = compile_claim_ledger(
        research_spec=did_spec, data_report={"analytic_n": 5000}, results_object=did_res
    )
    assert did_ledger["study_family"] == "causal_did"
    did_card = _find_claim(did_ledger, "CLM_DID_PRIMARY_ESTIMATE")
    assert did_card["computed_facts"]["ci_overlaps_zero"] is True
    assert did_card["computed_facts"]["parallel_trends_failed"] is True
    assert "t=-2" in did_card["computed_facts"]["pre_lead_violations"]
    assert any("parallel trends" in p.lower() for p in did_card["explicit_prohibitions"])


# ---------------------------------------------------------------------------
# M2.3 Lean Context Engineering, Section Scoping, Skills & Backward Compat
# ---------------------------------------------------------------------------


def test_section_scoping_and_writer_lean_context_vs_legacy(tmp_path: Path) -> None:
    """V7 M2.3 replaces giant raw JSON dumps with lean summary + display schemas + section Claim Cards; legacy unchanged."""
    spec = {
        "task_type": "prediction",
        "research_question": "Dropout prediction",
        "required_displays": [
            {"id": "pred_tab1_sample", "kind": "table", "title": "Sample", "required": True},
        ],
    }
    dr = {
        "original_n": 23503,
        "analytic_n": 17335,
        "n_train": 13860,
        "n_test": 3475,
        "class_balance": {"class_0": 0.956, "class_1": 0.044, "n_0": 16573, "n_1": 762},
        "missingness_summary": {f"VAR_{i}": 0.05 for i in range(120)},
    }
    res = {
        "primary_metric": "auc",
        "best_model": "RandomForest",
        "all_models": {
            "RandomForest": {
                "auc": 0.804,
                "auc_ci_lower": 0.77,
                "auc_ci_upper": 0.84,
                "accuracy": 0.84,
                "extra_metrics": {f"bin_{i}": 0.01 * i for i in range(100)},
            }
        },
        "top_features": [{"feature": "X1SES", "shap_mean_abs": 0.09, "direction": "negative"}],
    }
    ds = run_display_subgraph(
        output_dir=str(tmp_path), research_spec=spec, results_object=res, data_report=dr, compile_preview=False
    )
    ledger = compile_claim_ledger(
        research_spec=spec, data_report=dr, results_object=res, display_schemas=ds, output_dir=str(tmp_path)
    )
    assert canonical_section_scope("Limitations and Future Directions") == "Limitations"
    assert canonical_section_scope("Prior Literature") == "Introduction"
    assert len(claims_for_section(ledger, "Results")) >= len(claims_for_section(ledger, "Introduction"))
    res_block = format_claim_cards_for_section(ledger, "Results", include_display_cards=False)
    assert "SECTION CLAIM CARDS — Results" in res_block
    assert "CLM_PRED_HEADLINE_MODELS" in res_block
    assert "CLM_DISPLAY_" not in res_block

    # Compare Writer shared head with V7 lean context ON vs legacy OFF
    ctx = PipelineContext(raw_data_path="", output_dir=str(tmp_path), task_type="prediction", dataset_name="hsls09_public")
    ctx.display_schemas = ds
    ctx.claim_ledger = ledger

    legacy_writer = Writer(
        ctx, "writer", {"llm_provider": "deepseek", "paths": {"agent_prompts": "agent_prompts/"}, "v7": {"enabled": False}}
    )
    legacy_blocks = legacy_writer._writer_shared_blocks(
        research_spec=spec, literature_context={}, data_report=dr, results_object=res,
        review_report={}, outline=None, template_text="",
    )
    legacy_text = "\n".join(legacy_blocks)
    assert "## results.json" in legacy_text
    assert "## data_report.json" in legacy_text
    assert "FROZEN DISPLAY SCHEMAS" not in legacy_text

    v7_cfg = {
        "llm_provider": "anthropic",
        "paths": {"agent_prompts": "agent_prompts/"},
        "v7": {
            "enabled": True,
            "display_first": {"enabled": True},
            "claim_ledger": {"enabled": True, "lean_writer_context": True, "lean_skills": True},
        },
    }
    v7_writer = Writer(ctx, "writer", v7_cfg)
    v7_blocks = v7_writer._writer_shared_blocks(
        research_spec=spec, literature_context={}, data_report=dr, results_object=res,
        review_report={}, outline=None, template_text="",
    )
    v7_text = "\n".join(v7_blocks)
    # Default V7 M2 R3 cached-compact mode keeps compact results/data_report AND puts
    # FROZEN DISPLAY SCHEMAS + DETERMINISTIC CLAIM LEDGER once in the cached base_context.
    assert "FROZEN DISPLAY SCHEMAS" in v7_text
    assert "DETERMINISTIC CLAIM LEDGER" in v7_text
    assert "## results.json" in v7_text

    # Optional "minimal" mode strips raw results/data_report JSON for tiny-context providers
    v7_min_cfg = {
        "llm_provider": "anthropic",
        "paths": {"agent_prompts": "agent_prompts/"},
        "v7": {
            "enabled": True,
            "display_first": {"enabled": True},
            "claim_ledger": {"enabled": True, "lean_writer_context": "minimal", "lean_skills": True},
        },
    }
    v7_min_writer = Writer(ctx, "writer", v7_min_cfg)
    v7_min_text = "\n".join(
        v7_min_writer._writer_shared_blocks(
            research_spec=spec, literature_context={}, data_report=dr, results_object=res,
            review_report={}, outline=None, template_text="",
        )
    )
    assert "## Run Structural Summary" in v7_min_text
    assert "FROZEN DISPLAY SCHEMAS" in v7_min_text
    assert "DETERMINISTIC CLAIM LEDGER" in v7_min_text
    assert "## results.json" not in v7_min_text

    # Verify MicroFalsifier ground truth prioritizes Frozen Display Schemas + Claim Ledger
    # and strips stale "do not exist on disk" errors for figures confirmed graphic_exists=True
    res_with_stale_err = {
        **res,
        "errors": [
            "1 figure(s) reported by the analysis do not exist on disk and were removed from results.json: pred_fig2_calibration",
            "x" * 1000,
        ],
    }
    ds_with_fig2 = {
        **ds,
        "figures": [{"display_id": "pred_fig2_calibration", "figure_number": "Figure 2", "graphic_exists": True, "label": "fig:pred_fig2_calibration", "graphic": "pred_fig2_calibration.pdf"}],
    }
    (tmp_path / "display_schemas.json").write_text(json.dumps(ds_with_fig2), encoding="utf-8")
    gt = build_artifact_ground_truth(
        output_dir=str(tmp_path),
        research_spec=spec,
        data_report=dr,
        results_object=res_with_stale_err,
    )
    assert "FROZEN DISPLAY SCHEMAS" in gt
    assert "DETERMINISTIC CLAIM LEDGER" in gt
    assert gt.index("FROZEN DISPLAY SCHEMAS") < gt.index("### results.json")
    assert "do not exist on disk" not in gt
    assert "x" * 400 not in gt

    # Verify MicroFalsifier.audit_section includes section_claim_cards in dynamic prompt
    captured_prompts: list[str] = []

    class _StubMF(MicroFalsifier):
        def _call_with_cache(self, dynamic_prompt: str, **kwargs: Any) -> str:
            captured_prompts.append(dynamic_prompt)
            return '{"findings": []}'

    mf = _StubMF(ctx, v7_cfg)
    mf.audit_section(
        section_name="Results",
        section_tex="The Random Forest achieved AUC \\val{results.all_models.RandomForest.auc}.",
        artifact_context=gt,
        section_claim_cards=res_block,
    )
    assert captured_prompts and "SECTION CLAIM CARDS — Results" in captured_prompts[0]


def test_v7_lean_skill_budget_and_config_profiles() -> None:
    """V7 Writer skills stay <= 45,000 chars across families; V7 YAMLs enable M2 while config.yaml stays false."""
    base_cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    base_v7 = base_cfg.get("v7") or {}
    assert not base_v7.get("enabled", False)
    assert not (base_v7.get("display_first") or {}).get("enabled", False)
    assert not (base_v7.get("claim_ledger") or {}).get("enabled", False)

    for fname in ("runs/v7_claude_default.yaml", "runs/v7_sonnet_deepseek.yaml", "runs/v7_sonnet_gemini.yaml"):
        cfg = yaml.safe_load(Path(fname).read_text(encoding="utf-8"))
        assert cfg["v7"]["enabled"] is True
        assert cfg["v7"]["display_first"]["enabled"] is True
        assert cfg["v7"]["claim_ledger"]["enabled"] is True
        assert cfg["skills"]["max_chars_per_stage"]["Writer"] == 45000
        assert cfg["skills"]["max_chars_per_stage"]["Critic"] == 50000

    v7_cfg = yaml.safe_load(Path("runs/v7_claude_default.yaml").read_text(encoding="utf-8"))
    reg = SkillRegistry("skills")
    orch = object.__new__(Orchestrator)
    orch.config = v7_cfg
    for tt in ("prediction", "causal_soo", "causal_itr", "psychometrics"):
        raw = reg.match_and_compose(stage="Writer", task_type=tt, dataset="hsls09_public", context="journal manuscript APA")
        filtered = orch._v7_filter_skills("Writer", raw)
        rendered = format_skills_for_prompt(
            filtered, max_chars=45000, mandatory_chars_unlimited=False, max_total_chars=45000
        )
        assert len(rendered) <= 45000, f"{tt} Writer skills exceeded 45000: {len(rendered)}"
        names = [s.name for s in filtered]
        assert "acm-acmart-sigconf-template" not in names
        assert "journal-apa7-style" in names
        assert "bibtex-from-literature-context" in names
        assert "hsls09-variable-registry" in names


def test_orchestrator_prewrite_compilers_and_sectionwise_claim_card_forwarding(tmp_path: Path) -> None:
    """End-to-end M2 dry run: Orchestrator prewrite compilers -> display_schemas + claim_ledger -> Writer + MicroFalsifier."""
    spec = {
        "task_type": "causal_soo",
        "primary_method": "M2",
        "manipulable_treatment": False,
        "required_displays": [
            {"id": "cau_tab2_estimates", "kind": "table", "title": "Estimates", "required": True},
        ],
    }
    dr = {
        "original_n": 23503,
        "analytic_n": 14042,
        "n_train": 11229,
        "n_test": 2813,
        "class_balance": {"class_0": 0.223, "class_1": 0.777, "n_0": 2509, "n_1": 8720},
    }
    res = {
        "estimand": "ATT",
        "estimates": {
            "M2": {
                "point_estimate": 0.028,
                "se": 0.0066,
                "ci_lower": 0.014,
                "ci_upper": 0.041,
                "n_treated": 6648,
                "n_control": 4579,
            }
        },
        "sensitivity": {"e_value_point": 1.23, "e_value_ci": 1.15},
    }
    cfg = {
        "llm_provider": "anthropic",
        "paths": {"agent_prompts": "agent_prompts/"},
        "v7": {
            "enabled": True,
            "display_first": {"enabled": True, "compile_preview": False, "vision_audit": False},
            "claim_ledger": {"enabled": True, "lean_writer_context": True, "lean_skills": True},
            "micro_falsifier": {"enabled": True, "max_repair_turns": 1, "cross_section_sync": False},
        },
        "writer": {"venue": "AERA_OPEN", "venue_format": "journal"},
    }
    ctx = PipelineContext(raw_data_path="", output_dir=str(tmp_path), task_type="causal_soo", dataset_name="hsls09_public")
    ctx.research_spec = spec
    ctx.data_report = dr
    ctx.results_object = res

    orch = object.__new__(Orchestrator)
    orch.ctx = ctx
    orch.config = cfg
    orch._log = lambda _agent, _msg: None
    orch._run_v7_prewrite_compilers()

    assert (tmp_path / "display_schemas.json").is_file()
    assert (tmp_path / "claim_ledger.json").is_file()
    assert getattr(ctx, "display_schemas", None) is not None
    assert getattr(ctx, "claim_ledger", None) is not None
    assert load_claim_ledger(str(tmp_path))["study_family"] == "causal_soo"

    # Verify Writer._run_journal_sectionwise forwards section_claim_cards to both LLM and MicroFalsifier
    seen_writer_prompts: list[str] = []
    seen_mf_cards: list[tuple[str, str]] = []

    class _FakeMF:
        model = "fake-sonnet"
        _provider = "anthropic"

        def audit_and_repair_section(
            self,
            *,
            section_name: str,
            section_tex: str,
            section_claim_cards: str = "",
            **kwargs: Any,
        ) -> tuple[str, dict[str, Any], list[str]]:
            seen_mf_cards.append((section_name, section_claim_cards))
            return section_tex, {"section": section_name, "validated_findings": [], "repaired_count": 0, "unresolved_errors": 0}, []

    writer = Writer(ctx, "writer", cfg)
    writer._micro_falsifier_override = _FakeMF()
    writer._active_spec = spec
    writer._active_report = dr
    writer._active_results = res
    writer._journal_sections = lambda _profile=None: [("Method", 500), ("Results", 500)]  # type: ignore[method-assign]
    writer._revise_until_valid = lambda **kw: kw["body"]  # type: ignore[method-assign]

    def _fake_call_role(role_key: str, dynamic_blocks: Any, *, base_context: str, max_tokens: int) -> str:
        joined = "\n".join(dynamic_blocks)
        seen_writer_prompts.append(joined)
        if "front matter only" in joined:
            return "\\title{T}\n\\shorttitle{ST}\n\\begin{abstract}Primary ATT was positive.\\end{abstract}\n\\keywords{a, b}"
        if "bibliography only" in joined:
            return ""
        return "Some section body text.\nSUMMARY: Covered section."

    writer._call_role_recovering = _fake_call_role  # type: ignore[method-assign]
    writer._run_journal_sectionwise(base_context="SHARED_PREFIX", fallback_bibtex="", entries=[])

    # Front/Abstract, Method, Results should all carry compact SECTION CLAIM GUARDRAILS
    assert any("SECTION CLAIM GUARDRAILS — Abstract" in p for p in seen_writer_prompts)
    assert any("SECTION CLAIM GUARDRAILS — Method" in p for p in seen_writer_prompts)
    assert any("SECTION CLAIM GUARDRAILS — Results" in p for p in seen_writer_prompts)
    assert any("CLM_CAUSAL_PRIMARY_ESTIMATE" in cards for sec, cards in seen_mf_cards if sec == "Results")
    assert any("CLM_SAMPLE_FLOW" in cards for sec, cards in seen_mf_cards if sec == "Method")


def test_m2_r3_empirical_guards_and_citation_sanitization() -> None:
    """Regression tests for M2 R2 -> R3 fixes: confusion flag rate, causal unrecorded sensitivity, GRM tail CSEM, citation sanitize."""
    # 1. Citation command sanitization: unescape \_ and normalize \citeauthor -> \textcite
    raw_tex = r"Consistent with \citeauthor{seed\_bandura1997} and \parencite{seed\_eccles\_wigfield2002, foo\_bar}."
    sanitized = Writer._sanitize_citation_commands(raw_tex)
    assert r"\textcite{seed_bandura1997}" in sanitized
    assert r"\parencite{seed_eccles_wigfield2002, foo_bar}" in sanitized
    assert r"\_" not in sanitized

    # 2. Prediction confusion-matrix flag rate vs recall anti-conflation
    pred_ledger = compile_claim_ledger(
        research_spec={"task_type": "prediction", "outcome": "X4EVERDROP"},
        data_report={"original_n": 23503, "analytic_n": 17335, "n_train": 13947, "n_test": 3388},
        results_object={
            "primary_metric": "auc",
            "best_model": "LogisticRegression",
            "all_models": {
                "LogisticRegression": {
                    "auc": 0.801,
                    "recall_positive": 0.987,
                    "confusion": {"tn": 772, "fp": 2464, "fn": 2, "tp": 150},
                    "n_test": 3388,
                }
            },
        },
    )
    hl = _find_claim(pred_ledger, "CLM_PRED_HEADLINE_MODELS")
    assert hl["computed_facts"]["models"]["LogisticRegression"]["n_flagged"] == 2614
    assert hl["computed_facts"]["models"]["LogisticRegression"]["flagged_pct_of_test"] == pytest.approx(77.2, abs=0.1)
    assert any("flag" in p.lower() and "recall" in p.lower() for p in hl["explicit_prohibitions"])

    # 3. Causal missingness-weighting sensitivity flagged as unrecorded when absent
    soo_ledger = compile_claim_ledger(
        research_spec={"task_type": "causal_soo", "primary_method": "M2"},
        data_report={"original_n": 23503, "analytic_n": 11473},
        results_object={"estimates": {"M2": {"point_estimate": 0.03, "ci_lower": 0.01, "ci_upper": 0.05}}, "sensitivity": {"e_value_point": 1.2}},
    )
    unrec = _find_claim(soo_ledger, "CLM_UNRECORDED_ANALYSES")
    assert "missingness-weighting sensitivity" in unrec["computed_facts"]["unrecorded_or_null_blocks"]

    # 4. Compact guardrails formatter stays strictly under budget while keeping critical prohibitions
    rem = format_section_prohibitions_reminder(soo_ledger, "Results")
    assert "SECTION CLAIM GUARDRAILS — Results" in rem
    assert "missingness-weighting sensitivity" in rem
    assert len(rem) <= 4_550
    ov = format_claim_ledger_overview(soo_ledger)
    assert "DETERMINISTIC CLAIM LEDGER" in ov

    # 5. M2 R4 empirical guards: secondary_methods unrun (M5), balance unchanged/worsened, Rosenbaum applicable-but-uncomputed
    itr_unrun = compile_claim_ledger(
        research_spec={"task_type": "causal_itr", "secondary_methods": ["M5", "M7"]},
        data_report={"analytic_n": 14000},
        results_object={"estimates": {"M1": {"att": 0.03}, "M6": {"policy_value": 0.78}, "M7": {"policy_value": 0.78}}},
    )
    unrec_itr = _find_claim(itr_unrun, "CLM_UNRECORDED_ANALYSES")
    assert any("M5" in b for b in unrec_itr["computed_facts"]["unrecorded_or_null_blocks"])

    soo_bal_rosen = compile_claim_ledger(
        research_spec={"task_type": "causal_soo", "primary_method": "M2"},
        data_report={"original_n": 23503, "analytic_n": 11473},
        results_object={
            "estimates": {"M2": {"point_estimate": 0.03, "ci_lower": 0.01, "ci_upper": 0.05}},
            "balance_diagnostics": {
                "M2": {
                    "pre_adjustment_smd": {"X1SES": 0.25, "X1PAREDU_0": -0.014},
                    "post_adjustment_smd": {"X1SES": 0.02, "X1PAREDU_0": 0.042},
                }
            },
            "sensitivity": {
                "e_value_point": 1.17,
                "e_value_ci": 1.09,
                "rosenbaum_gamma_critical": None,
                "rosenbaum_applicable_methods": ["M2"],
            },
        },
    )
    bal_c = _find_claim(soo_bal_rosen, "CLM_CAUSAL_BALANCE")
    assert "X1PAREDU_0" in bal_c["computed_facts"]["by_estimator"]["M2"]["covariates_not_shrunk_after_adjustment"]
    assert any("every covariate" in p.lower() for p in bal_c["explicit_prohibitions"])
    sens_c = _find_claim(soo_bal_rosen, "CLM_CAUSAL_SENSITIVITY")
    assert any("rosenbaum" in p.lower() and "not computed" in p.lower() for p in sens_c["explicit_prohibitions"])

    # 6. Table 2 note omits PR-AUC definition when PR-AUC column is absent
    from src import tables as tables_mod

    t2 = tables_mod.build_apa_table(
        "pred_tab2_model_performance",
        {"task_type": "prediction"},
        {"best_model": "LogisticRegression", "all_models": {"LogisticRegression": {"auc": 0.80, "auc_ci_lower": 0.77, "auc_ci_upper": 0.83}}},
        data_report={"n_test": 3000},
    )
    assert t2 is not None
    assert not any("PR-AUC =" in n for n in (t2.get("notes") or []))
