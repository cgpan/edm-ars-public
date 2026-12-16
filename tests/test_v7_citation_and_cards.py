"""V7 Option 1 regression tests: citation_subject_missing guards & tightened Claim Cards."""
from __future__ import annotations

import json
from pathlib import Path

from src import rewrite_contract
from src.agents.micro_falsifier import validate_factual_repair
from src.claim_ledger import compile_claim_ledger, format_claim_ledger_overview
from src.finalize import _revert_lowercase_start_style_rewrites
from src.latex_sentence_checks import lowercase_sentence_starts


def _doc(body: str) -> str:
    return "\\documentclass{apa7}\n\\begin{document}\n" + body + "\n\\end{document}\n"


# ---------------------------------------------------------------------------
# 1. citation_subject_missing guards
# ---------------------------------------------------------------------------


def test_micro_falsifier_autocapitalizes_clean_sentence_repair() -> None:
    original = (
        "Three race cells carried too few positive cases to estimate; "
        "no comparative statement rests on them."
    )
    masked, mapping = rewrite_contract.protect(original)
    rewritten = (
        "one race cell carried too few positive cases to estimate and was unscored; "
        "no comparative statement rests on it."
    )
    ok, reasons, restored = validate_factual_repair(
        original, masked, rewritten, mapping, allowed_keys=[], mode="sentence"
    )
    assert ok, reasons
    assert restored.startswith("One race cell carried")
    assert lowercase_sentence_starts(_doc(restored)) == []


def test_micro_falsifier_rejects_broken_fragment_and_reporting_verb_lowercase() -> None:
    original = "The largest gain over treat-all is below zero."
    masked, mapping = rewrite_contract.protect(original)
    # Broken fragment prefix "three The ..." must be rejected, not silently capitalized.
    ok, reasons, _ = validate_factual_repair(
        original,
        masked,
        "three The largest gain over treat-all is below zero.",
        mapping,
        allowed_keys=[],
        mode="sentence",
    )
    assert not ok
    assert any("lowercase sentence start" in r for r in reasons)

    # Orphaned reporting verb "found ..." must also be rejected.
    ok2, reasons2, _ = validate_factual_repair(
        original,
        masked,
        "found that the largest gain over treat-all is below zero.",
        mapping,
        allowed_keys=[],
        mode="sentence",
    )
    assert not ok2
    assert any("lowercase sentence start" in r for r in reasons2)


def test_post_style_pass_guard_rolls_back_clause_truncation_lowercase_start(tmp_path: Path) -> None:
    pre_para = (
        "No covariate exceeds the balance threshold. "
        "The reduction is not uniform across covariates: two indicators, "
        "more than one race and Native Hawaiian, are slightly larger after matching."
    )
    post_para = (
        "No covariate exceeds the balance threshold. "
        "two indicators, more than one race and Native Hawaiian, are slightly larger after matching."
    )
    pre_tex = _doc(pre_para)
    post_tex = _doc(post_para)
    assert [f["word"] for f in lowercase_sentence_starts(post_tex)] == ["two"]

    paper_path = tmp_path / "paper.tex"
    paper_path.write_text(post_tex, encoding="utf-8")
    sp_path = tmp_path / "style_pass.json"
    record = {
        "ran": True,
        "paragraphs": [],
        "targeted_repair": {
            "n_sentences_applied": 1,
            "patterns": {"t_contrast_family": {"accepted": 1, "sentences": 1}},
            "sentences": [
                {
                    "element_index": 2,
                    "sentence_index": 1,
                    "mode": "sentence",
                    "accepted": True,
                    "patterns": ["t_contrast_family"],
                    "before": "The reduction is not uniform across covariates: two indicators, more than one race and Native Hawaiian, are slightly larger after matching.",
                    "after": "two indicators, more than one race and Native Hawaiian, are slightly larger after matching.",
                }
            ],
        },
    }
    sp_path.write_text(json.dumps(record), encoding="utf-8")
    logs: list[str] = []
    out_rec = _revert_lowercase_start_style_rewrites(str(tmp_path), pre_tex, record, logs.append)

    repaired = paper_path.read_text(encoding="utf-8")
    assert lowercase_sentence_starts(repaired) == []
    assert "The reduction is not uniform across covariates: two indicators" in repaired
    assert out_rec["finalize_lowercase_start_rollbacks"]
    assert out_rec["targeted_repair"]["n_sentences_applied"] == 0


def test_quoted_question_continuation_not_flagged_but_deleted_citation_still_is() -> None:
    ok_tex = _doc(
        "These models answer the question ``who will enroll?'' "
        "but they do not answer the question ``for whom is the association strongest?''"
    )
    assert lowercase_sentence_starts(ok_tex) == []

    # A reporting verb after a quoted question STILL flags a deleted citation subject.
    bad_tex = _doc(
        "Prior work asks ``who will enroll?'' found that non-cognitive factors add little."
    )
    assert [f["word"] for f in lowercase_sentence_starts(bad_tex)] == ["found"]

    # A lowercase conjunction after a normal period STILL flags a deleted first author.
    bad_and = _doc("Prior work is mixed. and \\textcite{b2019} report the same.")
    assert [f["word"] for f in lowercase_sentence_starts(bad_and)] == ["and"]


def test_escape_specials_escapes_inline_percent_after_val_macro() -> None:
    from src.latex_repair import escape_specials

    raw = (
        "\\abstract{The difference was not significant at the "
        "\\val{results.meta.confidence_level}% level, while the nested test held.}\n"
        "% genuine comment line\n"
    )
    escaped, rep = escape_specials(raw)
    assert rep.replacements.get("%") == 1
    assert "\\val{results.meta.confidence_level}\\% level" in escaped
    assert "\n% genuine comment line\n" in escaped


# ---------------------------------------------------------------------------
# 2. Tightened Claim Cards (Prediction, Psychometrics, Causal ITR)
# ---------------------------------------------------------------------------


def _card(ledger: dict, cid: str) -> dict:
    for c in ledger["claims"]:
        if c["claim_id"] == cid:
            return c
    raise AssertionError(f"Missing card {cid}")


def test_prediction_cards_bind_proportion_pct_thresholds_estimability_and_iv_model() -> None:
    spec = {"study_type": "prediction", "outcome": "dropout_derived"}
    dr = {
        "original_n": 23503,
        "analytic_n": 17335,
        "n_train": 13872,
        "n_test": 3463,
        "class_balance": {"class_0": 0.9538, "class_1": 0.0462, "n_0": 3303, "n_1": 160},
    }
    res = {
        "best_model": "StackingEnsemble",
        "primary_metric": "auc",
        "all_models": {
            "LogisticRegression": {"auc": 0.80634, "auc_ci_lower": 0.77, "auc_ci_upper": 0.84},
            "StackingEnsemble": {"auc": 0.81775, "auc_ci_lower": 0.78, "auc_ci_upper": 0.85},
        },
        "imbalance_handling": {
            "models": {
                "XGBoost": {"n_positive": 602, "n_negative": 13270, "minority_pct": 0.0434}
            }
        },
        "decision_threshold": {
            "threshold": 0.7465,
            "rule": "training_quantile_at_training_base_rate",
        },
        "probability_calibration": {
            "threshold": {
                "threshold": 0.0306,
                "criterion": "youden",
                "applies_to": "the calibrated test probabilities of StackingEnsemble only",
            }
        },
        "incremental_validity": {
            "baseline_auc": 0.7888,
            "full_auc": 0.80634,
            "delta_auc": 0.0175,
            "delta_auc_ci_lower": 0.0022,
            "delta_auc_ci_upper": 0.0331,
            "n_test": 3463,
        },
        "min_cell_n": 25,
        "subgroup_unscored_cells": [
            {"variable": "X1RACE", "level": "Native Hawaiian/PI", "n": 9, "n_positive": 2}
        ],
        "subgroup_performance": {
            "X1RACE": {
                "Asian": {"n": 298, "n_positive": 6, "estimable": False, "auc": 0.924},
                "AmerIndian": {"n": 24, "n_positive": 6, "estimable": False, "auc": 0.917},
                "HispanicNoRace": {"n": 48, "n_positive": 5, "estimable": False, "auc": 0.633},
                "White": {"n": 2000, "n_positive": 90, "estimable": True, "auc": 0.82, "auc_ci_lower": 0.77, "auc_ci_upper": 0.87},
                "Black": {"n": 400, "n_positive": 25, "estimable": True, "auc": 0.74, "auc_ci_lower": 0.65, "auc_ci_upper": 0.83},
            }
        },
    }
    ledger = compile_claim_ledger(research_spec=spec, data_report=dr, results_object=res)

    cb = _card(ledger, "CLM_CLASS_BALANCE")
    assert cb["population"] == "test"
    assert cb["computed_facts"]["imbalance_train_minority_pct"] == 4.34
    assert any("PROPORTION" in p and "4.34%" in p for p in cb["explicit_prohibitions"])

    hl = _card(ledger, "CLM_PRED_HEADLINE_MODELS")
    assert any("TWO DISTINCT DECISION THRESHOLDS" in p for p in hl["explicit_prohibitions"])

    iv = _card(ledger, "CLM_PRED_INCREMENTAL_VALIDITY")
    assert iv["computed_facts"]["incremental_validity_model"] == "LogisticRegression"
    assert any("LogisticRegression" in p and "StackingEnsemble" in p for p in iv["explicit_prohibitions"])

    sg = _card(ledger, "CLM_PRED_SUBGROUPS")
    assert sg["computed_facts"]["n_non_estimable_cells"] == 3
    assert sg["computed_facts"]["n_unscored_cells"] == 1
    assert any("4 total" in p for p in sg["explicit_prohibitions"])
    assert any("Asian" in p and "n_positive < 10" in p for p in sg["explicit_prohibitions"])


def test_psychometrics_cards_bind_item_labels_extrema_and_reverse_attenuation() -> None:
    spec = {"study_type": "psychometrics"}
    dr = {
        "analytic_n": 7600,
        "missingness_summary": {
            "BSBM22A": {"pct_missing": 0.67},
            "BSBM22D": {"pct_missing": 2.00},
            "BSBM22F": {"pct_missing": 1.46},
            "BSBM22G": {"pct_missing": 1.45},
        },
        "reverse_coding": {
            "items": {"BSBM22G": {"r_with_anchor": 0.4085, "state": "reversed"}}
        },
    }
    res = {
        "measurement_results": {
            "P1_ctt": {
                "n_persons": 7600,
                "n_complete": 7300,
                "n_items": 4,
                "cronbach_alpha": 0.87,
                "items": [
                    {"item": "BSBM22A", "item_label": "Usually do well in mathematics", "mean": 1.92, "sd": 0.92, "response_distribution": {"1": 38.5, "2": 39.0, "3": 14.2, "4": 8.3}},
                    {"item": "BSBM22D", "item_label": "Mathematics is easy", "mean": 2.39, "sd": 1.00, "response_distribution": {"1": 20.9, "2": 35.9, "3": 26.1, "4": 17.1}},
                    {"item": "BSBM22F", "item_label": "Good at explaining", "mean": 2.50, "sd": 0.95, "response_distribution": {"1": 15.0, "2": 30.0, "3": 35.0, "4": 20.0}},
                    {"item": "BSBM22G", "item_label": "Mathematics harder for me", "mean": 2.20, "sd": 0.98, "response_distribution": {"1": 18.0, "2": 32.0, "3": 30.0, "4": 20.0}},
                ],
            },
            "P3_cfa": {
                "loadings": [
                    {"item": "BSBM22A", "item_label": "Usually do well in mathematics", "est_std": 0.796},
                    {"item": "BSBM22D", "item_label": "Mathematics is easy", "est_std": 0.883},
                    {"item": "BSBM22F", "item_label": "Good at explaining", "est_std": 0.658},
                    {"item": "BSBM22G", "item_label": "Mathematics harder for me", "est_std": 0.796},
                ]
            },
            "P3_cfa_numeric_sensitivity": {
                "loadings": [
                    {"item": "BSBM22A", "item_label": "Usually do well in mathematics", "est_std": 0.753},
                    {"item": "BSBM22D", "item_label": "Mathematics is easy", "est_std": 0.857},
                    {"item": "BSBM22F", "item_label": "Good at explaining", "est_std": 0.620},
                    {"item": "BSBM22G", "item_label": "Mathematics harder for me", "est_std": 0.595},
                ]
            },
            "P5_dif": {
                "ITSEX": {
                    "rule": {"thresholds": {"p_overall": 0.01, "delta_pseudo_r2": 0.02, "delta_pseudo_r2_large": 0.05}},
                    "items": [
                        {"item": "BSBM22A", "item_label": "Usually do well in mathematics", "p_overall": 0.148, "delta_pseudo_r2": 0.0002, "flagged": False},
                        {"item": "BSBM22D", "item_label": "Mathematics is easy", "p_overall": 2.66e-5, "delta_pseudo_r2": 0.0011, "flagged": False},
                    ],
                }
            },
            "P6_invariance": {
                "ITSEX": {
                    "highest_level_held": "scalar",
                    "stopped_at": None,
                    "steps": [{"step": "configural", "holds": True, "delta_cfi": 0.0, "delta_rmsea": 0.0}],
                }
            },
            "P6_invariance_numeric_sensitivity": {
                "ITSEX": {"estimator": "ML", "missing": "fiml", "highest_level_held": "none"}
            },
        }
    }
    ledger = compile_claim_ledger(research_spec=spec, data_report=dr, results_object=res)

    lbl_card = _card(ledger, "CLM_PSY_ITEM_LABELS_AND_EXTREMA")
    assert any("2.00% on 'Mathematics is easy' (BSBM22D)" in p for p in lbl_card["explicit_prohibitions"])
    assert any("'Mathematics harder for me' (BSBM22G): r=0.41" in p for p in lbl_card["explicit_prohibitions"])

    ld_card = _card(ledger, "CLM_PSY_CFA_LOADINGS")
    assert ld_card["computed_facts"]["reverse_item_wlsmv_minus_mlr_range"] == [0.201, 0.201]
    assert any("'Good at explaining' (BSBM22F)" in p and "'Mathematics is easy' (BSBM22D)" in p for p in ld_card["explicit_prohibitions"])
    assert any("0.201" in p for p in ld_card["explicit_prohibitions"])

    dif_card = _card(ledger, "CLM_PSY_DIF")
    assert any("NOT the large-effect band >= 0.05" in p for p in dif_card["explicit_prohibitions"])
    assert any("'Mathematics is easy' (BSBM22D)" in p for p in dif_card["explicit_prohibitions"])

    ctt_card = _card(ledger, "CLM_PSY_CTT_RELIABILITY")
    assert ctt_card["computed_facts"]["lowest_category_least_chosen_on_every_item"] is False
    assert any("lowest response category is NOT the least-chosen" in p for p in ctt_card["explicit_prohibitions"])

    inv_card = _card(ledger, "CLM_PSY_INVARIANCE")
    assert any("missing=fiml" in p and "estimator=ML" in p for p in inv_card["explicit_prohibitions"])

    # Ensure overview doesn't drop the item label card.
    overview = format_claim_ledger_overview(ledger)
    assert "CLM_PSY_ITEM_LABELS_AND_EXTREMA" in overview


def test_causal_itr_cards_bind_n_train_vs_prioritized_splits_and_spread_ranking() -> None:
    spec = {"study_type": "causal_itr", "manipulable_treatment": False}
    dr = {
        "analytic_n": 14042,
        "n_train": 11208,
        "treatment_median": 0.10,
    }
    res = {
        "estimates": {
            "M6": {
                "n_treated_by_rule": 13586,
                "share_treated_by_rule": 0.9675,
                "tree_depth": 2,
                "policy_rule_text": (
                    "|--- X1SES <= -0.37\n"
                    "|   |--- X1SES <= -0.41\n"
                    "|   |   |--- class: 1\n"
                    "|--- X1SES >  -0.37\n"
                    "|   |--- X1SES <= -0.30\n"
                    "|   |   |--- class: 0\n"
                ),
            },
            "M7": {
                "policy_value": 0.78,
                "value_treat_all": 0.79,
                "value_treat_none": 0.70,
                "value_gain_vs_best_constant": -0.01,
                "gain_ci_lower": -0.02,
                "gain_ci_upper": 0.00,
                "subgroup_value_parity": {
                    "X1SEX": {
                        "Female": {"policy_value": 0.8180, "ci_lower": 0.80, "ci_upper": 0.83, "n": 7253},
                        "Male": {"policy_value": 0.7477, "ci_lower": 0.73, "ci_upper": 0.76, "n": 6789},
                    },
                    "X1RACE": {
                        "Asian": {"policy_value": 0.9113, "ci_lower": 0.88, "ci_upper": 0.94, "n": 1155},
                        "HispanicNoRace": {"policy_value": 0.6457, "ci_lower": 0.58, "ci_upper": 0.71, "n": 200},
                    },
                },
            },
        }
    }
    ledger = compile_claim_ledger(research_spec=spec, data_report=dr, results_object=res)

    tree = _card(ledger, "CLM_ITR_POLICY_TREE")
    assert any("11,208" in p and "13,586" in p for p in tree["explicit_prohibitions"])
    assert any("-0.37" in p and "treatment_median=0.1" in p for p in tree["explicit_prohibitions"])

    sg = _card(ledger, "CLM_ITR_SUBGROUPS")
    ranking = sg["computed_facts"]["ranked_groupings_by_spread"]
    assert ranking[0]["group"] == "X1RACE"
    assert ranking[1]["group"] == "X1SEX"
    assert any("WIDEST spread is X1RACE" in p and "X1SEX" in p for p in sg["explicit_prohibitions"])
