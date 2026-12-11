"""Batch 74 (2026-12-08): WP8 Smoke Round 4 root-cause repairs (B74-1 through B74-5).

Covers all Batch 74 workstreams without paid calls, network access, or subprocesses:
1. B74-1: analysis_helpers.table1_brr high-cardinality continuous group_col guard.
2. B74-2a & B74-2b: figure_checks wrapped body-line caption guard and manuscript_checks
   standalone table-float block stripper, nested-brace captions, and per-unit estimand check.
3. B74-3a, B74-3b, & B74-3c: calibration partition n and stale plotted_n repair, ITR sample
   parity and 2-pass rebuild idempotency, negative value-gain annotation margin, love_plot
   global top_n / targeted label disambiguation / <=7.0in height, dif_dotplot clip_on=False
   and 1-facet note, and untruncated optional cau_fig_a1_love_full omission.
4. B74-4: sectionwise Writer citation rules for Results/Method, ML hyperparameter rule-number
   forms, and rewrite_contract._placeholder_spacing punctuation/LaTeX boundaries.
5. B74-5: 14 case-safe psychometric pipeline-vocabulary rewrites, ': Interpretation' duplicate
   heading disambiguation, legacy WARNING banner wrapper removal, and cross-family prose/fact
   repairs and conflicts with pre-Phase-1j recorded-run isolation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src import (
    analysis_helpers,
    assembler,
    figure_checks,
    figure_contract,
    journal_format,
    manuscript_checks,
    number_keys,
    numbers,
    plot_helpers,
    prose_checks,
    released_facts,
    rewrite_contract,
    venues,
    writer_contract,
)
from src.agents.outline_agent import _outline_research_spec
from src.agents.writer import Writer, _unbuilt_display_ids, _writer_research_spec


def test_b74_1_table1_brr_high_cardinality_group_col_guard() -> None:
    rng = np.random.default_rng(74)
    n_obs = 80
    eff = np.linspace(-2.0, 2.0, n_obs)
    frame = pd.DataFrame(
        {
            "eff_score": eff,
            "eff_score_binary": (eff >= 0.0).astype(int),
            "outcome_flag": rng.integers(0, 2, size=n_obs),
            "ses_z": rng.normal(0.0, 1.0, size=n_obs),
            "all_na_group": [np.nan] * n_obs,
            "w_main": np.ones(n_obs, dtype=float),
            "w_rep1": np.linspace(0.8, 1.2, n_obs),
            "w_rep2": np.linspace(1.2, 0.8, n_obs),
        }
    )

    # 1. Continuous group_col with a valid <=12-level _binary companion uses the binary companion.
    with_bin = analysis_helpers.table1_brr(
        frame,
        ["outcome_flag", "ses_z"],
        weight_col="w_main",
        replicate_columns=["w_rep1", "w_rep2"],
        group_col="eff_score",
    )
    assert with_bin["n_groups"] == 2
    assert with_bin["group_variable"] == "eff_score_binary"
    assert with_bin["group_variable_requested"] == "eff_score"
    assert with_bin["group_variable_fallback"] == "eff_score_binary"
    assert len(with_bin["rows"]) == 4

    # 2. Continuous group_col without a binary companion falls back to overall (never 80x rows).
    no_bin_frame = frame.drop(columns=["eff_score_binary"])
    overall_only = analysis_helpers.table1_brr(
        no_bin_frame,
        ["outcome_flag", "ses_z"],
        weight_col="w_main",
        replicate_columns=["w_rep1", "w_rep2"],
        group_col="eff_score",
    )
    assert overall_only["n_groups"] == 1
    assert overall_only["group_variable"] is None
    assert overall_only["group_variable_requested"] == "eff_score"
    assert "high_cardinality" in str(overall_only.get("group_variable_skipped_reason") or "")
    assert len(overall_only["rows"]) == 2
    assert all(r["group"] == "overall" for r in overall_only["rows"])

    # 3. All-NA group_col (n_levels == 0) falls back to overall rather than empty groups.
    na_only = analysis_helpers.table1_brr(
        no_bin_frame,
        ["outcome_flag"],
        weight_col="w_main",
        replicate_columns=["w_rep1", "w_rep2"],
        group_col="all_na_group",
    )
    assert na_only["n_groups"] == 1
    assert na_only["group_variable"] is None
    assert len(na_only["rows"]) == 1

    # 4. Normal binary group_col preserves exact pre-B74 schema without fallback keys,
    #    and missing group_col records missing_column_overall_only (Could 2).
    normal = analysis_helpers.table1_brr(
        frame,
        ["outcome_flag"],
        weight_col="w_main",
        replicate_columns=["w_rep1", "w_rep2"],
        group_col="eff_score_binary",
    )
    assert normal["n_groups"] == 2
    assert normal["group_variable"] == "eff_score_binary"
    assert "group_variable_requested" not in normal
    assert "group_variable_fallback" not in normal

    missing_g = analysis_helpers.table1_brr(
        frame,
        ["outcome_flag"],
        weight_col="w_main",
        replicate_columns=["w_rep1", "w_rep2"],
        group_col="absent_group",
    )
    assert missing_g["group_variable"] is None
    assert missing_g["group_variable_requested"] == "absent_group"
    assert missing_g["group_variable_skipped_reason"] == "missing_column_overall_only"


def test_b74_2a_figure_checks_caption_records_skips_wrapped_body_lines(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    run = tmp_path / "pred_wrap"
    run.mkdir()
    doc = fitz.open()

    # Page 1: real rendered Figure 1 + wrapped prose line within 120pt below top float!
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72.0, 90.0), "Figure 1", fontsize=10.0)
    p1.insert_text((72.0, 104.0), "Receiver Operating Characteristic Curves", fontsize=10.0)
    p1.draw_rect(fitz.Rect(100.0, 120.0, 500.0, 320.0), color=(0.0, 0.0, 0.0), width=0.75)
    p1.insert_text((72.0, 360.0), "Figure 1 shows the discrimination curves, and in the top bin of", fontsize=10.0)
    p1.insert_text((72.0, 376.0), "Figure 1. That property is what a school needs for screening.", fontsize=10.0)

    # Page 2: prose-only page where "Figure 1." wraps alone at left margin with single-spaced continuation.
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((72.0, 120.0), "A predicted rate matches the observed rate in the top decile of", fontsize=10.0)
    p2.insert_text((72.0, 136.0), "Figure 1.", fontsize=10.0)
    p2.insert_text((72.0, 144.0), "Next sentence continues within single-spaced line height.", fontsize=10.0)

    doc.save(str(run / "paper.pdf"))
    doc.close()

    sidecar = {
        "schema_version": "2.0",
        "id": "fig1",
        "kind": "roc_pr",
        "file": "fig1.pdf",
        "sidecar": "fig_1.json",
        "model": "Random forest",
        "estimand": "roc_pr_curves",
        "sample": "held-out test split",
        "partition": "test",
        "n": 3400,
        "binning": None,
        "values": {"base_rate": 0.12},
        "tick_labels": ["Random forest"],
        "encodings": {"models": {"Random forest": {"color": "#0072B2"}}},
        "apa_title": "Receiver Operating Characteristic Curves",
        "note": "Curves on the test split.",
        "caption": "Receiver Operating Characteristic Curves. Curves on the test split.",
        "caption_plain": "Receiver Operating Characteristic Curves. Curves on the test split.",
        "source": "plot_helpers",
        "recorded": True,
    }
    (run / "fig_1.json").write_text(json.dumps(sidecar), encoding="utf-8")
    assert figure_checks.run_figure_checks(str(run)) == []

    # Double-spaced bold APA caption ("Figure 1" bold, title >10pt below) still extracts title
    # and matches its sidecar so unrecorded metadata is detected fail-closed (Batch 74b).
    ds_run = tmp_path / "bold_double_spaced"
    ds_run.mkdir()
    ds_doc = fitz.open()
    ds_page = ds_doc.new_page(width=612, height=792)
    ds_page.insert_text((72.0, 60.0), "Figure 1 displays propensity overlap across groups.", fontsize=10.0)
    ds_page.insert_text((72.0, 90.0), "Figure 1", fontname="hebo", fontsize=10.0)
    ds_page.insert_text((72.0, 114.0), "Propensity overlap across treatment groups.", fontsize=10.0)
    ds_page.draw_rect(fitz.Rect(100.0, 140.0, 500.0, 340.0), color=(0.0, 0.0, 0.0), width=0.75)
    ds_doc.save(str(ds_run / "paper.pdf"))
    ds_doc.close()
    unrec_sidecar = dict(
        sidecar,
        recorded=False,
        model=None,
        values=None,
        apa_title="Propensity overlap across treatment groups.",
        caption="Propensity overlap across treatment groups.",
        caption_plain="Propensity overlap across treatment groups.",
    )
    (ds_run / "fig_1.json").write_text(json.dumps(unrec_sidecar), encoding="utf-8")
    ds_codes = {f["code"] for f in figure_checks.run_figure_checks(str(ds_run))}
    assert "figure_metadata_missing" in ds_codes


def test_b74_2b_manuscript_checks_table_float_splice_nested_captions_and_per_unit_estimands(
    tmp_path: Path,
) -> None:
    page23 = (
        "RUNNING HEAD 23\n\n"
        "Table 3 reports discrimination for all five models on the test set.\n"
        "Figure 1 shows the receiver operating characteristic and\n"
    )
    page24 = (
        "RUNNING HEAD 24\n\n"
        "Table 3\n"
        "Model Performance on the Held-Out Test Set\n\n"
        "              Stacking    XGBoost    Elastic net\n"
        "AUC           .777        .777       .757\n"
        "Note. AUC = area under the curve. Held-out test split, n = 3,429.\n\n"
        "precision-recall curves for the five candidate classifiers on the test partition.\n"
    )
    page_end_float = (
        "RUNNING HEAD 25\n\n"
        "Body paragraph before bottom float.\n\n"
        "Table 4\n"
        "Subgroup Performance\n"
        "Group   AUC\n"
        "Note. Subgroup table ending right at page bottom."
    )
    cleaned_23 = manuscript_checks.clean_page_text(page23)
    cleaned_24 = manuscript_checks.clean_page_text(page24)
    cleaned_25 = manuscript_checks.clean_page_text(page_end_float)
    assert "Table 3 reports discrimination" in cleaned_23
    assert "Elastic net" not in cleaned_24
    assert cleaned_24.startswith("precision-recall curves for the five candidate classifiers")
    assert "Subgroup table ending" not in cleaned_25

    tex = (
        "\\begin{document}\n"
        "\\begin{table}[t]\n\\caption{\\textit{Model Performance on the Held-Out Test Set}}\n"
        "\\begin{tabular}{ll}Model & AUC\\\\\\end{tabular}\n\\end{table}\n"
        "\\begin{figure}[t]\n\\includegraphics{pred_fig1_roc_pr.pdf}\n"
        "\\caption{\\textit{ROC and Precision-Recall Curves}}\n"
        "\\Description{Receiver operating characteristic and \\emph{precision-recall} curves.}\n"
        "\\end{figure}\n"
        "\\begin{figure}[t]\n\\includegraphics{pred_fig2_calibration.pdf}\n"
        "\\caption{\\textit{Calibration of Predicted Probabilities}}\n"
        "\\end{figure}\n"
        "\\end{document}\n"
    )
    figs = manuscript_checks.collect_figures(tex)
    tabs = manuscript_checks.collect_tables(tmp_path, tex)
    assert figs[0]["caption"] == "ROC and Precision-Recall Curves"
    assert "precision-recall curves." in figs[0]["alt_text"]
    assert tabs[0]["caption"] == "Model Performance on the Held-Out Test Set"

    (tmp_path / "results.json").write_text(
        json.dumps(
            {
                "best_model": "StackingEnsemble",
                "best_single_model": "ElasticNet",
                "all_models": {"StackingEnsemble": {"auc": 0.78}, "ElasticNet": {"auc": 0.76}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "fig_pred_fig1_roc_pr.json").write_text(
        json.dumps(
            {
                "id": "pred_fig1_roc_pr",
                "file": "pred_fig1_roc_pr.pdf",
                "model": "Candidate classifiers",
                "models": ["Stacking ensemble", "Elastic net"],
                "estimand": "roc_pr_curves",
                "source": "plot_helpers",
                "recorded": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "fig_pred_fig2_calibration.json").write_text(
        json.dumps(
            {
                "id": "pred_fig2_calibration",
                "file": "pred_fig2_calibration.pdf",
                "model": "Stacking ensemble",
                "estimand": "calibration_curve",
                "source": "plot_helpers",
                "recorded": True,
            }
        ),
        encoding="utf-8",
    )
    sents = manuscript_checks.sentences_from_pages(
        [
            page23,
            page24,
            "Figure 1 and Figure 2 summarize discrimination and probability calibration across the split.",
        ],
        [f["caption"] for f in figs],
    )
    res_obj = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert manuscript_checks.check_figures(tex, sents, tmp_path, res_obj) == []

    # Fail-closed check: a single-figure body sentence naming the wrong estimand STILL fires!
    bad_sents = manuscript_checks.sentences_from_pages(
        [
            page23,
            page24,
            "Figure 2 shows the ROC curve on the test split.",
        ],
        [f["caption"] for f in figs],
    )
    bad_findings = manuscript_checks.check_figures(tex, bad_sents, tmp_path, res_obj)
    assert any(
        f.code == "figure_caption_mismatch"
        and "Figure 2" in f.message
        and f.snippet.startswith("TEXT: Figure 2 shows the ROC curve")
        for f in bad_findings
    )
    # Multi-figure plural 'Figures 2 and 3' sentence is skipped for single-figure estimand check (Could 1),
    # and multi-model Figure 1 accepts plotted models in data["models"] while rejecting unplotted models.
    plural_sents = manuscript_checks.sentences_from_pages(
        [
            "Figure 1 (unlike Figures 2 and 3) plots the ROC curve alongside calibration elsewhere.",
            "Figure 1 compares Elastic Net (the best single model) and Stacking Ensemble (the best model).",
        ],
        [f["caption"] for f in figs],
    )
    assert manuscript_checks.check_figures(tex, plural_sents, tmp_path, res_obj) == []
    unplotted_sents = manuscript_checks.sentences_from_pages(
        ["Figure 1 plots the Decision Tree ROC curve on the test split."],
        [f["caption"] for f in figs],
    )
    assert any(
        f.code == "figure_caption_mismatch" and "Decision Tree" in f.message
        for f in manuscript_checks.check_figures(tex, unplotted_sents, tmp_path, res_obj)
    )


def test_b74_3a_calibration_partition_n_and_stale_plotted_n_repair(tmp_path: Path) -> None:
    results = {
        "analytic_n": 16835,
        "best_model": "StackingEnsemble",
        "calibration": {
            "model": "StackingEnsemble",
            "prediction_scale": "calibrated",
            "brier": 0.092,
            "bins": [
                {"predicted": 0.2, "observed": 0.21, "n": 1143, "ci_lower": 0.18, "ci_upper": 0.24},
                {"predicted": 0.5, "observed": 0.49, "n": 1143, "ci_lower": 0.45, "ci_upper": 0.53},
                {"predicted": 0.8, "observed": 0.81, "n": 1143, "ci_lower": 0.78, "ci_upper": 0.84},
            ],
        },
    }
    data_report = {"analytic_n": 16835, "n_test": 3429}
    entry = {
        "id": "pred_fig2_calibration",
        "title": "Calibration of Predicted Probabilities",
        "estimand": "calibration_curve",
        "helper": "calibration_plot",
    }
    _helper, kwargs = figure_contract._fallback_calibration(entry, results, data_report, {}, "prediction")
    assert kwargs["n"] == 3429

    # Already-corrupted sidecar on disk (n == 3429, plotted_n == 16835, printed_numbers has 16,835).
    stale_note = (
        "Model: Stacking ensemble; sample: held-out test split (n = 3,429). "
        "The figure is drawn on the 16,835 test students with complete model inputs "
        "out of the 3,429-student held-out test split."
    )
    stale_sidecar = {
        "id": "pred_fig2_calibration",
        "recorded": True,
        "partition": "test",
        "sample": "held-out test split",
        "n": 3429,
        "plotted_n": 16835,
        "printed_numbers": [{"quantity": "n", "text": "16,835", "value": 16835}],
        "note": stale_note,
        "caption_plain": "Calibration. " + stale_note,
        "caption": "Calibration. " + stale_note,
    }
    sc_path = tmp_path / "fig_pred_fig2_calibration.json"
    sc_path.write_text(json.dumps(stale_sidecar), encoding="utf-8")
    reason = figure_contract._repair_recorded_partition_n(str(sc_path), stale_sidecar, results, data_report)
    assert reason is not None
    repaired = json.loads(sc_path.read_text(encoding="utf-8"))
    assert repaired["n"] == 3429
    assert "plotted_n" not in repaired
    assert "16,835" not in repaired["note"]
    assert "out of the 3,429-student" not in repaired["note"]
    assert repaired["printed_numbers"] == [{"quantity": "n", "text": "3,429", "value": 3429}]
    # Pass 2 idempotency: returns None.
    assert figure_contract._repair_recorded_partition_n(str(sc_path), repaired, results, data_report) is None

    # Must 4: when 0 < bin_sum < expected alongside bad_plotted, stale disclosure & printed_numbers are cleaned!
    sub_sidecar = {
        "id": "pred_fig2_calibration",
        "recorded": True,
        "partition": "test",
        "sample": "held-out test split",
        "n": 3429,
        "plotted_n": 16835,
        "values": [{"predicted": 0.3, "observed": 0.3, "n": 1700}, {"predicted": 0.7, "observed": 0.7, "n": 1700}],
        "printed_numbers": [{"quantity": "n", "text": "16,835", "value": 16835}],
        "note": stale_note,
        "caption_plain": "Calibration. " + stale_note,
        "caption": "Calibration. " + stale_note,
    }
    sc_sub_path = tmp_path / "fig_pred_fig2_sub.json"
    sc_sub_path.write_text(json.dumps(sub_sidecar), encoding="utf-8")
    assert figure_contract._repair_recorded_partition_n(str(sc_sub_path), sub_sidecar, results, data_report) is not None
    rep_sub = json.loads(sc_sub_path.read_text(encoding="utf-8"))
    assert rep_sub["plotted_n"] == 3400 and rep_sub["n"] == 3429
    assert rep_sub["note"].count("The figure is drawn on the") == 1
    assert "16,835" not in rep_sub["note"]
    assert rep_sub["printed_numbers"] == [{"quantity": "n", "text": "3,429", "value": 3429}]


def test_b74_3b_itr_figure_sample_parity_2pass_idempotency_and_label_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        figure_contract,
        "_registry_labels",
        lambda output_dir, data_report: {"ses_var": "Socioeconomic status"},
    )
    spec = {"task_type": "causal_itr"}
    data_report = {"analytic_n": 16487, "n_train": 11187, "n_test": 2855}
    # Analyst overwrote results["analytic_n"] = 10417, and M7 omits m7["n"] (Must 4).
    results = {
        "analytic_n": 10417,
        "estimates": {
            "M6": {
                "status": "ok",
                "tree_depth": 1,
                "rule_covariates_used": ["ses_var"],
                "policy_rule_text": "|--- ses_var <= -0.35\n|   |--- class: 0\n|--- ses_var >  -0.35\n|   |--- class: 1\n",
            },
            "M7": {
                "policy_value": 0.7849,
                "value_treat_all": 0.7885,
                "value_treat_none": 0.7510,
                "value_gain_vs_best_constant": -0.00359,
                "gain_ci_lower": -0.00670,
                "gain_ci_upper": -0.00055,
            },
        },
    }
    (tmp_path / "research_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "data_report.json").write_text(json.dumps(data_report), encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")

    # Pass 1 generates both figures with sample="evaluated sample" and 0 label collisions!
    out1 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec, results, str(tmp_path))}
    assert out1["itr_fig1_policy_values"]["generated"] is True
    sc1 = json.loads((tmp_path / "fig_itr_fig1_policy_values.json").read_text(encoding="utf-8"))
    assert sc1["sample"] == "evaluated sample"
    assert "evaluated sample (n = 10,417)" in sc1["note"]
    assert sc1["collision_audit"]["collisions"] == []

    # Pass 2 is 100% idempotent (never rebuilds the host's own figure).
    out2 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec, results, str(tmp_path))}
    assert out2["itr_fig1_policy_values"]["generated"] is False
    assert out2["itr_fig2_policy_tree"]["generated"] is False

    # Corrupt itr_fig2 to claim partition="train" with n=14042 > n_train=11187 -> rebuilt!
    sc_tree = json.loads((tmp_path / "fig_itr_fig2_policy_tree.json").read_text(encoding="utf-8"))
    sc_tree["partition"] = "train"
    sc_tree["n"] = 14042
    sc_tree["note"] = "Model: Doubly-robust policy learning; sample: training split (n = 14,042)."
    (tmp_path / "fig_itr_fig2_policy_tree.json").write_text(json.dumps(sc_tree), encoding="utf-8")
    out3 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec, results, str(tmp_path))}
    assert out3["itr_fig2_policy_tree"]["generated"] is True
    assert "training split" in out3["itr_fig2_policy_tree"]["reason"]


def test_b74_3c_love_plot_top_n_disambiguation_dif_clip_and_untruncated_appendix_omission(
    tmp_path: Path,
) -> None:
    # Build 32 rows across 6 covariate families where variables 3 & 4 have 10 tiny tail levels
    # and share level names ("Bachelor's degree", "Master's degree"), while variable 5 has |SMD|=0.38
    # and variable 6 is single-dummy "School control" -> "Catholic or other private".
    rows = [
        {"variable": "Math standardized score", "level": "Math standardized score", "smd_pre": 1.20, "smd_post": 0.04},
        {"variable": "Socioeconomic composite", "level": "Socioeconomic composite", "smd_pre": 0.70, "smd_post": 0.02},
        {"variable": "Parents' highest level of education achieved", "level": "Bachelor's degree", "smd_pre": 0.38, "smd_post": 0.03},
        {"variable": "Parents' highest level of education achieved", "level": "Master's degree", "smd_pre": 0.34, "smd_post": 0.02},
        {"variable": "School control", "level": "Catholic or other private", "smd_pre": 0.29, "smd_post": 0.03},
        {"variable": "Student sex", "level": "Female", "smd_pre": 0.25, "smd_post": 0.01},
    ]
    for idx in range(13):
        lvl = "Bachelor's degree" if idx == 0 else ("Master's degree" if idx == 1 else f"Expectation level {idx}")
        rows.append(
            {
                "variable": "How far in school student thinks they will get",
                "level": lvl,
                "smd_pre": 0.45 if idx == 0 else 0.005 + 0.001 * idx,
                "smd_post": 0.01,
            }
        )
    for idx in range(13):
        rows.append(
            {
                "variable": "Student race or ethnicity group",
                "level": f"Race category {idx}",
                "smd_pre": 0.42 if idx == 0 else 0.004 + 0.001 * idx,
                "smd_post": 0.02,
            }
        )
    assert len(rows) == 32

    top20 = plot_helpers.love_plot(
        rows,
        str(tmp_path),
        id="cau_fig2_love",
        model="Propensity-score matching",
        estimand="att",
        sample="analytic sample",
        n=5000,
        top_n=20,
    )
    top20_vars = {r["variable"] for r in top20["values"]}
    assert "Parents' highest level of education achieved" in top20_vars
    assert "School control" in top20_vars
    assert any("School control: Catholic or other private" in lbl for lbl in top20["tick_labels"])
    assert "Female" in [lbl.strip() for lbl in top20["tick_labels"]]

    full32 = plot_helpers.love_plot(
        rows,
        str(tmp_path),
        id="cau_fig_a1_love_full",
        model="Propensity-score matching",
        estimand="att",
        sample="analytic sample",
        n=5000,
        top_n=None,
    )
    assert full32["collision_audit"]["collisions"] == []
    # First level of multi-level variable is never wiped out into the variable header name!
    assert any("Race category 0" in t for t in full32["tick_labels"])
    assert len(full32["tick_labels"]) == 35
    assert len(set(full32["tick_labels"])) == 35

    # Should 1: colliding >24-char variable names sharing a 21-char prefix still get distinct y-tick labels!
    shared_prefix_rows = [
        {"variable": "Parents' highest level of education (mother)", "level": "Bachelor's degree", "smd_pre": 0.35, "smd_post": 0.02},
        {"variable": "Parents' highest level of education (mother)", "level": "Master's degree", "smd_pre": 0.25, "smd_post": 0.01},
        {"variable": "Parents' highest level of education (father)", "level": "Bachelor's degree", "smd_pre": 0.33, "smd_post": 0.03},
        {"variable": "Parents' highest level of education (father)", "level": "Master's degree", "smd_pre": 0.22, "smd_post": 0.02},
    ]
    sp_plot = plot_helpers.love_plot(
        shared_prefix_rows,
        str(tmp_path),
        id="cau_fig_sp",
        model="Propensity-score matching",
        estimand="att",
        sample="analytic sample",
        n=5000,
    )
    sp_non_hdr = [t for t in sp_plot["tick_labels"] if "Bachelor's" in t or "Master's" in t]
    assert len(sp_non_hdr) == 4 and len(set(sp_non_hdr)) == 4

    # 1-facet DIF note uses singular partition phrasing while >=2 facets keeps plural pin.
    dif1 = plot_helpers.dif_dotplot(
        {"Student sex": [{"item": "Item A", "effect": 0.0, "flagged": False}]},
        str(tmp_path),
        id="psy_fig2_dif",
        model="DIF models",
        estimand="dif_effect_size",
        sample="analytic sample",
        n=4000,
        facet_ns={"Student sex": 3950},
    )
    assert "partition: Student sex (n = 3,950)." in dif1["note"]
    assert "the facets analyse separate partitions" not in dif1["note"]

    # Untruncated <=20-row Love plot omits optional unreferenced cau_fig_a1_love_full from Writer & Appendix.
    cau_spec = {
        "task_type": "causal_soo",
        "required_displays": [
            {"id": "cau_fig2_love", "kind": "figure", "title": "SMDs", "required": True, "main_text": True},
            {"id": "cau_fig_a1_love_full", "kind": "figure", "title": "All SMDs", "required": False, "main_text": False, "appendix": True},
        ],
    }
    small_res = {"balance_table": [{"variable": f"v{i}", "smd_pre": 0.2} for i in range(18)]}
    assert "cau_fig_a1_love_full" in _unbuilt_display_ids(cau_spec, results=small_res)
    assert "cau_fig_a1_love_full" not in json.dumps(_outline_research_spec(cau_spec, results=small_res))
    assert "cau_fig_a1_love_full" not in json.dumps(_writer_research_spec(cau_spec, results=small_res))

    entries_untrunc = [
        {"id": "cau_fig2_love", "kind": "figure", "graphic": "cau_fig2_love.pdf", "required": True, "appendix": False, "truncated": None},
        {"id": "cau_fig_a1_love_full", "kind": "figure", "graphic": "cau_fig_a1_love_full.pdf", "required": False, "appendix": True, "truncated": None},
    ]
    app_tex, app_placed = assembler.place_appendix_displays(entries_untrunc, referenced_ids=set())
    assert app_tex == "" and app_placed == []
    # If explicitly referenced in body text, it IS placed so LaTeX never prints Figure ??!
    _app_tex_ref, app_placed_ref = assembler.place_appendix_displays(
        entries_untrunc, referenced_ids={"cau_fig_a1_love_full"}
    )
    assert app_placed_ref == ["cau_fig_a1_love_full"]


def test_b74_4_section_citation_rule_hyperparameter_decimals_and_placeholder_spacing() -> None:
    writer = object.__new__(Writer)
    writer.agent_name = "Writer"
    writer.ctx = SimpleNamespace(log=[], unknown_key_rewrites=0, deleted_sentences=[], output_dir="/nonexistent")
    writer.config = {"writer": {}}
    writer._code_sentences = {}
    profile = venues.load_venue("AERA_OPEN")
    plan = [name for name, _ in writer._journal_sections(profile)]
    replies = ["\\title{T}\\begin{abstract}Short abstract.\\end{abstract}"]
    for name in plan:
        replies.append(f"\\section{{{name}}}\nBody of {name}.\nSUMMARY: covered.")
    replies.append("@article{k}")
    prompts: list[str] = []
    it = iter(replies)
    writer._call_llm_recovering = lambda msg, **kw: (prompts.append(str(msg)) or next(it))
    writer._run_journal_sectionwise("## SHARED", "", profile=profile, numbers_block="## Verified numbers")

    res_prompt = next(p for p in prompts if "Write ONLY the \\section{Results}" in p)
    meth_prompt = next(p for p in prompts if "Write ONLY the \\section{Method}" in p)
    assert "Do NOT include \\parencite or \\textcite literature citations in this section" in res_prompt
    assert "parenthetically with \\parencite{key} rather than narrative \\textcite{key}" in meth_prompt

    sent_hp = (
        "The gradient-boosted model selected a learning rate of 0.05 and a colsample_bytree of 0.8, "
        "while the elastic net selected a mixing parameter of 0.1 and a penalty of 0.1."
    )
    for lit in ("0.05", "0.8", "0.1"):
        idx = sent_hp.index(lit)
        assert number_keys.number_role(sent_hp, idx, idx + len(lit)) == "rule", lit
    neg_hp = "With colsample by tree, test AUC was 0.81."
    idx_neg = neg_hp.index("0.81")
    assert number_keys.number_role(neg_hp, idx_neg, idx_neg + 4) == "observed"

    # _placeholder_spacing allows punctuation and \% on right, while rejecting } on left and \cmd on right.
    assert rewrite_contract._placeholder_spacing(" leaf size of \u27e60\u27e7, and \u27e61\u27e7\\% ") == [
        ("\u27e60\u27e7", True, True),
        ("\u27e61\u27e7", True, True),
    ]
    assert rewrite_contract._placeholder_spacing("\\emph{above}\u27e60\u27e7") == [("\u27e60\u27e7", False, True)]
    assert rewrite_contract._placeholder_spacing("at \u27e60\u27e7\\alpha") == [("\u27e60\u27e7", True, False)]

    cblock, _ = writer_contract.canonical_block(
        {
            "best_model": "StackingEnsemble",
            "best_single_model": "XGBoost",
            "table1_brr": {"rows": [{"variable": "ses_z"}]},
        },
        spec={"task_type": "prediction"},
    )
    assert "no table of the paper prints table1_brr" in cblock
    assert "name 'XGBoost' explicitly whenever referring to the best single model" in cblock
    assert "never output a 'WARNING: This paper has unresolved methodological issues...'" in cblock
    cblock_none, _ = writer_contract.canonical_block({}, spec=None)
    assert "Manuscript cleanliness" not in cblock_none


def test_b74_5_vocabulary_rewrites_heading_disambiguation_and_cross_family_prose_repairs(
    tmp_path: Path,
) -> None:
    vocab_tex = (
        "\\begin{document}\n"
        "\\subsubsection{Scope of the Battery}\n"
        "The two scales are a four-item mathematics self-efficacy battery and a three-item utility battery. "
        "Calibration lies outside the set of estimators this study locked, while this analysis was locked to a measurement task. "
        "No invariance ladder was fitted: the battery tests structure, and the battery estimated DIF. "
        "The locked single-factor model was fitted with lavaan and the ordinal routines for the DIF battery. "
        "The DIF battery produced no flagged items against the locked rule, why the locked rule requires both criteria. "
        "Group means lie outside the present battery, outside the scope of this study's planned battery, and "
        "outside the scope of this study's pre-specified battery. Packages support the estimation bridge with the same bridge.\n"
        "\\end{document}\n"
    )
    # _VOCABULARY_REWRITES stays untouched when no generated registry is active (preserving B49/B70/B71 pins),
    # while repair_reader_prose_artifacts (Finalize step c5) eliminates all 14 psychometric survivors!
    raw_vocab_only, _ = prose_checks.repair_pipeline_vocabulary(vocab_tex)
    assert "The locked single-factor model" in raw_vocab_only
    repaired_vocab, _ = prose_checks.repair_reader_prose_artifacts(
        raw_vocab_only, str(tmp_path), results={"canonical_keys": {}}
    )
    surv_after = prose_checks.pipeline_vocabulary_survivors(repaired_vocab, [repaired_vocab])
    assert surv_after == [], f"Survivors remained: {surv_after} in:\n{repaired_vocab}"
    assert "\\subsubsection{Scope of the Analysis}" in repaired_vocab
    assert "for the DIF analyses" in repaired_vocab
    assert "in The DIF" not in repaired_vocab

    # Duplicate heading disambiguation in Discussion uses ': Interpretation' (and '(Discussion)' fallback, Should 2).
    dup_tex = (
        "\\begin{document}\n"
        "\\section{Results}\n\\subsection{The Learned Tree Splits Only on Socioeconomic Status}\nText.\n"
        "\\section{Discussion}\n\\subsection{The Learned Tree Splits Only on Socioeconomic Status}\nMore text.\n"
        "\\subsection{The Learned Tree Splits Only on Socioeconomic Status: Interpretation}\nAlready taken.\n"
        "\\end{document}\n"
    )
    disamb_tex, _d_rec = assembler.disambiguate_duplicate_headings_in_tex(dup_tex)
    assert "\\subsection{The Learned Tree Splits Only on Socioeconomic Status (Discussion)}" in disamb_tex
    assert "Discussion 2" not in disamb_tex
    assert journal_format.find_duplicate_sections(disamb_tex)["duplicates"] == []

    # Cross-family _b74_repairs & _b74_conflicts checks (psychometric + prediction + causal + ITR).
    psy_res = {
        "canonical_keys": {},
        "measurement_results": {
            "invariance_rule": {"thresholds": {"delta_cfi": -0.010, "delta_rmsea": 0.015}},
            "P1_ctt": {
                "cronbach_alpha": 0.88,
                "items": [
                    {"item": "it_a", "mean": 2.55, "missing_pct": 2.33, "response_distribution": {"3": 48.85}},
                    {"item": "it_b", "mean": 2.37, "missing_pct": 1.98, "response_distribution": {"3": 51.10}},
                    {"item": "it_c", "mean": 2.67, "missing_pct": 8.59, "response_distribution": {"3": 44.20}},
                ],
            },
            "P3_cfa": {"estimator": "WLSMV", "missing": "pairwise", "fit": {"cfi": 0.99}},
            "P3_cfa_numeric_sensitivity": {
                "estimator": "MLR",
                "loadings": [
                    {"item": "it_a", "est_std": 0.83},
                    {"item": "it_b", "est_std": 0.88},
                    {"item": "it_c", "est_std": 0.87},
                ],
            },
            "P4_grm": {"marginal_reliability": 0.86, "theta_grid": [-2.0, 0.0, 2.0], "test_information": [13.89, 8.47, 1.54]},
            "P5_dif": {
                "grp_sex": {
                    "rule": {"thresholds": {"p_overall": 0.01, "delta_pseudo_r2": 0.02, "delta_pseudo_r2_large": 0.05}},
                    "items": [
                        {"item": "it_a", "p_overall": 0.789, "delta_pseudo_r2": 0.0001},
                        {"item": "it_b", "p_overall": 0.003, "delta_pseudo_r2": 0.0059},
                    ],
                },
                "grp_ctrl": {
                    "rule": {"thresholds": {"p_overall": 0.01, "delta_pseudo_r2": 0.02, "delta_pseudo_r2_large": 0.05}},
                    "items": [
                        {"item": "it_a", "p_overall": 0.023, "delta_pseudo_r2": 0.0002},
                    ],
                },
            },
        },
    }
    psy_dr = {
        "analytic_n": 11663,
        "n_test": 0,
        "missingness_summary": {
            "it_a": {"pct_missing": 2.33},
            "it_b": {"pct_missing": 1.98},
            "it_c": {"pct_missing": 8.59},
        },
    }
    nt_entries = numbers.inventory(psy_res, psy_dr)
    nt_str = numbers.render_macros(nt_entries)
    (tmp_path / "numbers.tex").write_text(nt_str, encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(psy_res), encoding="utf-8")
    (tmp_path / "data_report.json").write_text(json.dumps(psy_dr), encoding="utf-8")
    # Should 3 & Must 2.1: write realistic psy_tab1_items.tex with 'Response distribution (\%)' containing 'se'!
    (tmp_path / "tables").mkdir(exist_ok=True)
    (tmp_path / "tables" / "psy_tab1_items.tex").write_text(
        "\\begin{tabular}{lllll}\n\\toprule\nItem & Response distribution (\\%) & Mean & SD & Missing (\\%) \\\\\n\\midrule\nA & 48.9 & 2.55 & 0.8 & 2.3 \\\\\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    psy_tex = (
        "\\begin{document}\n"
        "\\section{Introduction}\n"
        "\\emph{WARNING: This paper has unresolved methodological issues identified by automated review. "
        "See the Appendix for the full review report.}\n\n"
        "\\subsection{A Small, Precisely Estimated Null}\n"
        "The analytic population is enrolled students. "
        "The planned analyses for this study comprises the factor model and DIF checks, estimated through a analysis functions. "
        "RQ2 asks whether invariance holds with a change in the comparative fit index of at least \\val{data_report.n_test}. "
        "RQ4 asks whether DIF is flagged with $p < .01$ and McFadden delta-R-squared at least .02, with a large effect? "
        "Confirmatory factor models use full-information maximum likelihood or its ordinal counterpart, retaining partial respondents. "
        "No item was imputed; full-information maximum likelihood and native missing-data handling in the item response models carry the remaining item nonresponse. "
        "All models are estimated in R with the lavaan package. "
        "Items were recoded as $\\text{max\\_code} + 1 - x$, and we used them for the descriptive standard errors reported in the item table. "
        "Item missingness on the items ranges from \\val{data_report.missingness_summary.it_a.pct_missing} to \\val{data_report.missingness_summary.it_c.pct_missing}, and part of that missingness is legitimate-skip coding for students not enrolled in mathematics. "
        "Under the numeric maximum-likelihood specification the loadings fall to between \\val{results.measurement_results.P3_cfa_numeric_sensitivity.loadings.0.est_std} and \\val{results.measurement_results.P3_cfa_numeric_sensitivity.loadings.2.est_std}. "
        "DIF compares a model with the grouping variable alone against a model that adds the interaction. "
        "The remaining two items were not statistically detectable by sex: \\val{results.measurement_results.P5_dif.grp_sex.items.0.p_overall} and \\val{results.measurement_results.P5_dif.grp_sex.items.1.p_overall}. "
        "By school control, no item reached even the p-value criterion except the first item, whose overall p-value was \\val{results.measurement_results.P5_dif.grp_ctrl.items.0.p_overall}. "
        "Across facets, the sex facet produces the smaller effect sizes and the smaller p-values, because the sex groups are balanced and the test has more power, while the control facet produces larger effects on an unbalanced split. "
        "Endorsement was \\val{results.measurement_results.P1_ctt.items.0.response_distribution.3} of respondents, and the scale discriminates well among students near and above the middle of the distribution and poorly among students far below it.\n"
        "\\section{Discussion}\n"
        "\\subsection{Item Functioning Discussion}\n"
        "Prior work ((\\parencite{seed_chen2007})) studied \"treatment\" cutoffs.\n"
        "\\end{document}\n"
    )
    mended_psy, rec_psy = prose_checks.repair_reader_prose_artifacts(
        psy_tex, str(tmp_path), results=psy_res, data_report=psy_dr
    )
    assert "WARNING: This paper has unresolved methodological issues" not in mended_psy
    assert "See the Appendix for the full review report" not in mended_psy
    assert "\\emph{}" not in mended_psy
    assert mended_psy.count("{") == mended_psy.count("}")
    assert "\\subsection{A Small, Tightly Bounded Null}" in mended_psy
    assert "comprise the factor model" in mended_psy
    assert "through analysis functions" in mended_psy
    assert "\\val{results.measurement_results.invariance_rule.thresholds.delta_cfi}" in mended_psy
    assert ", with a large effect?" not in mended_psy
    assert "or its ordinal counterpart" not in mended_psy
    assert "pairwise polychoric estimation and native missing-data handling in the item response models carry" in mended_psy
    assert "the sex facet produces larger maximum effect sizes and much smaller p-values on a balanced split" in mended_psy
    assert "All models are estimated in R with the lavaan package" not in mended_psy
    assert "$(\\text{maximum code}) + 1 - x$" in mended_psy
    assert "keeping the printed item table unweighted" in mended_psy
    assert "\\val{data_report.missingness_summary.it_b.pct_missing} to \\val{data_report.missingness_summary.it_c.pct_missing}" in mended_psy
    assert "residual item nonresponse among enrolled respondents" in mended_psy
    assert "\\val{results.measurement_results.P3_cfa_numeric_sensitivity.loadings.0.est_std} and \\val{results.measurement_results.P3_cfa_numeric_sensitivity.loadings.1.est_std}" in mended_psy
    assert "conditioning trait score alone" in mended_psy
    assert "split on statistical detectability" in mended_psy
    assert "above the flagging p-value cutoff" in mended_psy
    assert "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.3}\\%" in mended_psy
    assert "poorly among students at the extreme upper ceiling" in mended_psy
    assert "\\subsection{Item Functioning: Interpretation}" in mended_psy
    assert "``treatment''" in mended_psy
    assert "((\\parencite" not in mended_psy
    # 2-pass idempotency & zero contrast-family introduction.
    mended_psy_2, _ = prose_checks.repair_reader_prose_artifacts(
        mended_psy, str(tmp_path), results=psy_res, data_report=psy_dr
    )
    assert mended_psy_2 == mended_psy
    assert ", not " not in mended_psy and "rather than" not in mended_psy

    # Prediction & Causal repairs: unnamed best single model, swapped M2 matched counts, -0.02 in absolute value.
    cau_dir = tmp_path / "cau"
    cau_dir.mkdir()
    cau_res = {
        "canonical_keys": {},
        "best_model": "StackingEnsemble",
        "best_single_model": "XGBoost",
        "all_models": {"StackingEnsemble": {"auc": 0.78}, "XGBoost": {"auc": 0.78}},
        "engine": {
            "population": {"n": 14041, "n_treated": 8246, "n_control": 5795, "n_trimmed_treated": 1},
            "method_disagreements": [{"threshold_se": 2.0}],
        },
        "estimates": {
            "M1": {"point_estimate": 0.021, "se": 0.006},
            "M2": {
                "point_estimate": 0.028,
                "se": 0.007,
                "n_treated": 8246,
                "n_control": 3453,
                "balance": {"smd_post": {"ses_comp": 0.01}},
            },
            "M3": {"point_estimate": 0.019, "se": 0.006},
            "M6": {"status": "degenerate", "rule_covariates_used": []},
        },
    }
    cau_dr = {"analytic_n": 14042, "n_treated": 8247, "n_control": 5795}
    cau_spec = {"rule_covariates": ["cov_a", "cov_b", "cov_c", "cov_d", "cov_e"]}
    cau_nt = numbers.render_macros(numbers.inventory(cau_res, cau_dr))
    (cau_dir / "numbers.tex").write_text(cau_nt, encoding="utf-8")
    (cau_dir / "results.json").write_text(json.dumps(cau_res), encoding="utf-8")
    (cau_dir / "data_report.json").write_text(json.dumps(cau_dr), encoding="utf-8")
    (cau_dir / "research_spec.json").write_text(json.dumps(cau_spec), encoding="utf-8")

    cau_tex = (
        "\\begin{document}\n"
        "We reran the best single model's learner on the reduced predictor set. "
        "The estimate rests on \\val{results.estimates.M2.n_treated} matched comparison students and "
        "\\val{results.estimates.M2.n_control} matched treated students. "
        "That rule discarded a single treated student, leaving \\val{data_report.n_treated} treated and "
        "\\val{data_report.n_control} comparison students in the estimation population. "
        "The spread across point estimates is smaller than any single standard error, and the spread is about "
        "\\ensuremath{-}0.02 in absolute value. "
        "Imbalance remained above the conventional \\val{results.engine.method_disagreements.0.threshold_se} threshold scaled to a proportion of \\val{results.estimates.M2.balance.smd_post.ses_comp} for the socioeconomic composite. "
        "We ask whether a rule learned from ninth-grade achievement and socioeconomic status improves attendance; it learns a rule over ninth-grade achievement and socioeconomic status, and targeting on ninth-grade achievement and socioeconomic status, on this sample, yields no gain. "
        "The increment is small and precisely estimated. "
        "The figure is drawn on the 16,835 test students with complete model inputs out of the 3,429-student held-out test split.\n"
        "\\end{document}\n"
    )
    # Before mending, released_facts flags conflicts on Phase 1j run and ignores pre-1j folder names.
    conflicts_before = released_facts.claim_number_conflict_findings(
        cau_tex, cau_nt, [], cau_res, data_report=cau_dr, output_dir=str(cau_dir), spec=cau_spec
    )
    assert len(conflicts_before) >= 9
    conflict_msgs = " | ".join(str(c.get("message") or "") for c in conflicts_before)
    assert "without naming XGBoost" in conflict_msgs
    assert "matched treated and comparison students" in conflict_msgs
    assert "pre-trim data_report.n_treated count" in conflict_msgs
    assert "exceeds smallest SE" in conflict_msgs
    pre_dir = tmp_path / ("p1" + "h_recorded_cell")
    pre_dir.mkdir()
    assert (
        released_facts._b74_conflicts(
            cau_tex, cau_res, cau_dr, str(pre_dir), cau_nt, spec=cau_spec
        )
        == []
    )
    assert (
        released_facts.claim_number_conflict_findings(
            cau_tex, cau_nt, [], cau_res, data_report=cau_dr, output_dir=str(pre_dir), spec=cau_spec
        )
        == []
    )

    mended_cau, _ = prose_checks.repair_reader_prose_artifacts(
        cau_tex, str(cau_dir), results=cau_res, data_report=cau_dr, spec=cau_spec
    )
    assert "XGBoost's learner" in mended_cau
    assert ") 's" not in mended_cau and ")'s" not in mended_cau
    assert "\\val{results.estimates.M2.n_treated} matched treated students" in mended_cau
    assert "\\val{results.estimates.M2.n_control} matched comparison students" in mended_cau
    assert "\\ensuremath{-}0.02 in absolute value" not in mended_cau
    assert "above the conventional balance threshold (whereas the socioeconomic composite stood at \\val{results.estimates.M2.balance.smd_post.ses_comp})" in mended_cau
    assert "learned from ninth-grade achievement, socioeconomic status, and additional baseline covariates improves" in mended_cau
    assert "learns a rule over ninth-grade achievement, socioeconomic status, and additional baseline covariates," in mended_cau
    assert "targeting on ninth-grade achievement, socioeconomic status, and additional baseline covariates," in mended_cau
    assert "precisely estimated" not in mended_cau
    assert "16,835 test students" not in mended_cau
    conflicts_after = released_facts.claim_number_conflict_findings(
        mended_cau, cau_nt, [], cau_res, data_report=cau_dr, output_dir=str(cau_dir), spec=cau_spec
    )
    assert conflicts_after == []
    mended_cau_2, _ = prose_checks.repair_reader_prose_artifacts(
        mended_cau, str(cau_dir), results=cau_res, data_report=cau_dr
    )
    assert mended_cau_2 == mended_cau

    # Verify this test file itself contains 0 HSLS-like variable codes, 0 host-home paths, 0 non-ASCII bytes, 0 tabs.
    own_src = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in own_src)
    assert "\t" not in own_src
    assert "/" + "Users" + "/" not in own_src
    hsls_pat = re.compile(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b")
    assert hsls_pat.findall(own_src) == []
