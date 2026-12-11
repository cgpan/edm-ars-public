"""Batch 75 unit & regression tests for Round 5 post-smoke repairs (B75-1..B75-5).

Covers:
- B75-1: manuscript_checks.check_figures multi_models filtering & negated/contrasted
  best-model guard (with reversed-claim and positive-conjunction negative controls).
- B75-2: finalize._run_restricted_subset deterministic \\textsuperscript/\\textsubscript
  normalization & writeback, plus assembler pre-place_displays / leftover inline
  placeholder conversion using placement["placed"].
- B75-3: figure_contract roc_pr_plot extra-model rebuild from sidecar curves,
  tables._fmt_ci / _apa_ci 4-decimal policy-value gain interval, _build_sample_table
  n_trimmed == 0 guard, and clean _fallback_policy_tree note.
- B75-4: key_validation two-pass strict-inequality alpha & named-group rule-cutoff
  masking in Abstracts, plus number_keys plural & 40-char slash-chain rule forms.
- B75-5: cross-family Round 5 prose/fact repairs (_b75_repairs) & conflict detectors
  (_b75_conflicts), narrow psychometric vocabulary rewrites, and Writer reminders.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src import (
    assembler,
    figure_contract,
    finalize,
    key_validation,
    manuscript_checks,
    manuscript_linter,
    number_keys,
    plot_helpers,
    prose_checks,
    released_facts,
    tables,
    writer_contract,
)


def _sent(page: int, text: str) -> manuscript_checks.Sentence:
    return manuscript_checks.Sentence(page=page, index=0, text=text)


def test_b75_1_calibration_figure_contrasts_and_negative_controls(tmp_path: Path) -> None:
    tex = (
        "\\begin{figure}[t]\n"
        "\\includegraphics{pred_fig2_calibration.pdf}\n"
        "\\caption{\\textit{Calibration of Predicted Probabilities}}\n"
        "\\label{fig:pred_fig2_calibration}\n"
        "\\end{figure}\n"
    )
    sidecar = {
        "id": "pred_fig2_calibration",
        "file": "pred_fig2_calibration.pdf",
        "label": "fig:pred_fig2_calibration",
        "kind": "calibration",
        "estimand": "calibration",
        "model": "XGBoost",
        "models": [f"Bin {idx}" for idx in range(1, 11)],
        "partition": "test",
        "sample": "held-out test split",
        "n": 3463,
        "schema_version": "2.0",
        "source": "plot_helpers",
    }
    (tmp_path / "fig_pred_fig2_calibration.json").write_text(
        json.dumps(sidecar), encoding="utf-8"
    )
    results = {
        "best_model": "StackingEnsemble",
        "best_single_model": "XGBoost",
        "all_models": {
            "StackingEnsemble": {"auc": 0.818},
            "XGBoost": {"auc": 0.813},
            "RandomForest": {"auc": 0.812},
            "LogisticRegression": {"auc": 0.806},
            "ElasticNet": {"auc": 0.793},
        },
    }

    # Both honest Round 5 contrasting sentences pass with 0 figure_caption_mismatch findings.
    honest_sents = [
        _sent(
            28,
            "Figure 1 shows the calibration of the predicted probabilities for XGBoost, "
            "not for the stacking ensemble (best model) whose calibrated block is reported above.",
        ),
        _sent(
            31,
            "Figure 1 shows the calibration curve for the XGBoost model, whose calibration "
            "diagnostics differ from the stacking ensemble block reported here.",
        ),
    ]
    findings_ok = [
        f
        for f in manuscript_checks.check_figures(tex, honest_sents, tmp_path, results)
        if f.code == "figure_caption_mismatch"
    ]
    assert findings_ok == []

    # Negative controls: reversed false claim, unqualified best-model claim,
    # positively conjoined two-model claim, and wrong-model-only claim MUST fire.
    bad_cases = [
        "Figure 1 shows the calibration of the predicted probabilities for the stacking ensemble (best model), not for XGBoost.",
        "Figure 1 shows the calibration curve for the best model.",
        "Figure 1 shows the calibration curve for XGBoost (best model).",
        "Figure 1 shows the calibration curve for the stacking ensemble and XGBoost.",
        "Figure 1 shows the calibration curve for the stacking ensemble.",
    ]
    for bad_text in bad_cases:
        f_bad = [
            f
            for f in manuscript_checks.check_figures(tex, [_sent(28, bad_text)], tmp_path, results)
            if f.code == "figure_caption_mismatch"
        ]
        assert f_bad, f"Expected figure_caption_mismatch on: {bad_text}"

    mc_src = Path(manuscript_checks.__file__).read_text(encoding="utf-8")
    assert "C" + "1" not in mc_src
    assert "checklist_id" not in mc_src


def test_b75_2_restricted_subset_script_normalization_and_assembler_inline_placeholders(
    tmp_path: Path,
) -> None:
    # Pin: manuscript_linter.lint_writer_subset still flags raw \textsuperscript/\textsubscript when inactive.
    raw_sample = "Effect size reached McFadden $\\Delta$R\\textsuperscript{2} on item\\textsubscript{i}.\n"
    assert len(manuscript_linter.lint_writer_subset(raw_sample)) == 2

    # Case 1: script tokens are the ONLY subset tokens in a section (changes == False from linter),
    # and escaped \$5 does NOT trick _normalize_writer_text_scripts into omitting $...$.
    paper_tex = (
        "\\documentclass{article}\n\\begin{document}\n\\maketitle\n"
        "\\section{Results}\n"
        "Cost is \\$5, and overall p\\textsubscript{overall} reached threshold.\n\n"
        "McFadden $\\Delta$R\\textsuperscript{2} stayed small on item\\textsubscript{i}.\n"
        "\\end{document}\n"
    )
    new_tex, rec, subset_findings = finalize._run_restricted_subset(
        None, {"finalize": {"rewrite_sentences": False}}, str(tmp_path), paper_tex, lambda _m: None
    )
    assert "\\textsubscript" not in new_tex
    assert "\\textsuperscript" not in new_tex
    assert "Cost is \\$5, and overall p$_{overall}$" in new_tex
    assert subset_findings == []
    assert rec.get("normalized_text_scripts", 0) == 3

    # Case 2: unsplit whole-tex fallback (bodies == [tex]) also writes back.
    plain_body = "Value R\\textsuperscript{2} on item\\textsubscript{k}.\n"
    new_plain, rec_plain, f_plain = finalize._run_restricted_subset(
        None, {"finalize": {"rewrite_sentences": False}}, str(tmp_path), plain_body, lambda _m: None
    )
    assert "\\textsuperscript" not in new_plain and "\\textsubscript" not in new_plain
    assert f_plain == [] and rec_plain.get("normalized_text_scripts", 0) == 2

    # Case 2b (Must 1): environment-delimited math blocks (displaymath, align*, equation)
    # emit ^{...} / _{...} WITHOUT $...$ so pdflatex never sees $ inside display math,
    # and math-special arguments (e.g. a_b, 95%) are left untouched rather than broken.
    dm_body = (
        "\\begin{displaymath}\nR\\textsuperscript{2} = 0.45 + x\\textsubscript{i}\n\\end{displaymath}\n"
        "\\begin{align*}\ny\\textsuperscript{2} &= 1\n\\end{align*}\n"
        "Unsafe X\\textsubscript{a_b} and CI\\textsuperscript{95%} stay raw.\n"
    )
    dm_norm, dm_cnt = finalize._normalize_writer_text_scripts(dm_body)
    assert dm_cnt == 3
    assert "\\begin{displaymath}\nR^{2} = 0.45 + x_{i}\n\\end{displaymath}" in dm_norm
    assert "\\begin{align*}\ny^{2} &= 1\n\\end{align*}" in dm_norm
    assert "$^{2}$" not in dm_norm
    assert "X\\textsubscript{a_b}" in dm_norm
    assert "CI\\textsuperscript{95%}" in dm_norm

    # Case 3: assembler inline & wrapped-\ref placeholders never orphan a verb or split mid-sentence.
    sc_dif = {
        "id": "psy_fig2_dif",
        "file": "psy_fig2_dif.pdf",
        "label": "fig:psy_fig2_dif",
        "apa_title": "Differential Item Functioning Effects",
        "note": "Points are DIF effect sizes.",
        "kind": "dif",
        "n": 1800,
        "sample": "analytic sample",
        "partition": "full",
        "model": "Differential item functioning models",
        "recorded": True,
        "schema_version": "2.0",
        "source": "plot_helpers",
    }
    (tmp_path / "psy_fig2_dif.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / "fig_psy_fig2_dif.json").write_text(
        json.dumps(sc_dif),
        encoding="utf-8",
    )
    spec = {
        "required_displays": [
            {
                "id": "psy_fig2_dif",
                "kind": "figure",
                "file": "psy_fig2_dif.pdf",
                "sidecar": "fig_psy_fig2_dif.json",
                "title": "Differential Item Functioning Effects",
                "required": True,
            }
        ]
    }
    in_tex = (
        "\\documentclass{article}\n\\title{Study}\n\\begin{document}\n\\maketitle\n"
        "\\section{Results}\n"
        "First sentence ends here. [[FIGURE:\\ref{fig:psy_fig2_dif}]] plots every effect against the two thresholds.\n\n"
        "[[FIGURE:psy_fig2_dif]]\n\n"
        "Later prose notes that [[FIGURE:psy_fig2_dif]] confirms the null pattern.\n"
        "\\end{document}\n"
    )
    template = (
        "\\documentclass{article}\n\\title{%%PLACEHOLDER:TITLE%%}\n\\begin{document}\n"
        "%%PLACEHOLDER:PAPER_BODY%%\n%%PLACEHOLDER:APPENDIX%%\n\\end{document}\n"
    )
    assembled_tex, report = assembler.reassemble_paper(
        template=template,
        paper_tex=in_tex,
        results={"figure_sidecars": [sc_dif]},
        output_dir=str(tmp_path),
        display_plan={"psy_fig2_dif": spec["required_displays"][0]},
        required_displays=["psy_fig2_dif"],
    )
    assert "[[FIGURE:" not in assembled_tex
    assert "Figure~\\ref{fig:psy_fig2_dif} plots every effect" in assembled_tex
    assert "Figure~\\ref{fig:psy_fig2_dif} confirms the null pattern" in assembled_tex
    assert prose_checks.citation_subject_findings_tex(assembled_tex) == []
    assert "psy_fig2_dif" in report["placement"]["placed"]

    # Inline-first mid-sentence [[FIGURE:psy_fig2_dif]] BEFORE standalone block
    # placeholder must be converted BEFORE place_displays so place_displays does
    # not split the sentence around a float and leave an orphaned lower-case verb.
    in_tex_inline_first = (
        "\\documentclass{article}\n\\title{Study}\n\\begin{document}\n\\maketitle\n"
        "\\section{Results}\n"
        "First sentence ends here. [[FIGURE:psy_fig2_dif]] plots every effect against the two thresholds.\n\n"
        "[[FIGURE:psy_fig2_dif]]\n"
        "\\end{document}\n"
    )
    assembled_if, report_if = assembler.reassemble_paper(
        template=template,
        paper_tex=in_tex_inline_first,
        results={"figure_sidecars": [sc_dif]},
        output_dir=str(tmp_path),
        display_plan={"psy_fig2_dif": spec["required_displays"][0]},
        required_displays=["psy_fig2_dif"],
    )
    assert "[[FIGURE:" not in assembled_if
    assert "Figure~\\ref{fig:psy_fig2_dif} plots every effect" in assembled_if
    assert prose_checks.citation_subject_findings_tex(assembled_if) == []
    assert "psy_fig2_dif" in report_if["placement"]["placed"]

    # Case 4 (Must 2): standalone block [[FIGURE:fig:psy_fig2_dif]] places the float cleanly
    # (never emitting a dangling two-word "Figure~\ref{...}" paragraph), duplicate standalone
    # wrapped placeholders are stripped, and unplaced/not_estimable [[FIGURE:fig:unplaced_id]]
    # tokens never turn into undefined \ref{fig:unplaced_id}.
    in_tex_wrapped_block = (
        "\\documentclass{article}\n\\title{Study}\n\\begin{document}\n\\maketitle\n"
        "\\section{Results}\n"
        "Figure~\\ref{fig:psy_fig2_dif} plots the DIF effects across items.\n\n"
        "[[FIGURE:fig:psy_fig2_dif]]\n\n"
        "[[FIGURE:fig:psy_fig2_dif]]\n\n"
        "Unplaced mention [[FIGURE:fig:not_estimable_tree]] is dropped cleanly.\n"
        "\\end{document}\n"
    )
    assembled_wb, report_wb = assembler.reassemble_paper(
        template=template,
        paper_tex=in_tex_wrapped_block,
        results={"figure_sidecars": [sc_dif]},
        output_dir=str(tmp_path),
        display_plan={"psy_fig2_dif": spec["required_displays"][0]},
        required_displays=["psy_fig2_dif"],
    )
    assert "[[FIGURE:" not in assembled_wb
    assert "not_estimable_tree" not in assembled_wb
    assert "\n\nFigure~\\ref{fig:psy_fig2_dif}\n\n" not in assembled_wb
    assert "psy_fig2_dif" in report_wb["placement"]["placed"]


def test_b75_3_roc_pr_extra_model_rebuild_policy_ci_decimals_sample_trim_and_tree_note(
    tmp_path: Path,
) -> None:
    # 3a: roc_pr_plot rebuilds from nested sidecar curves when sidecar draws an unrecorded 5th model
    # and results["roc_curves"] / results["test_predictions"] are absent.
    five_curves = [
        {
            "name": name,
            "fpr": [0.0, 0.25, 0.6, 1.0],
            "tpr": [0.0, 0.65, 0.88, 1.0],
            "auc": auc,
            "precision": [1.0, 0.92, 0.89, 0.866],
            "recall": [0.0, 0.45, 0.80, 1.0],
            "pr_auc": 0.96,
        }
        for name, auc in [
            ("XGBoost", 0.809),
            ("Random forest", 0.798),
            ("Logistic regression", 0.788),
            ("Elastic net", 0.782),
            ("Stacking ensemble", 0.811),
        ]
    ]
    plot_helpers.roc_pr_plot(
        curves=five_curves,
        out_dir=str(tmp_path),
        id="pred_fig1_roc_pr",
        model="XGBoost",
        estimand="roc_pr_curves",
        sample="held-out test split",
        partition="test",
        n=3398,
        base_rate=0.8655,
        title="ROC and Precision-Recall Curves",
    )
    sc_before = json.loads((tmp_path / "fig_pred_fig1_roc_pr.json").read_text(encoding="utf-8"))
    assert "Stacking ensemble" in sc_before["models"]

    (tmp_path / "data_report.json").write_text(
        json.dumps({"analytic_n": 16835, "n_train": 13437, "n_test": 3398}),
        encoding="utf-8",
    )
    spec_pred = {
        "task_type": "prediction",
        "required_displays": [
            {
                "id": "pred_fig1_roc_pr",
                "kind": "figure",
                "helper": "roc_pr_plot",
                "file": "pred_fig1_roc_pr.pdf",
                "sidecar": "fig_pred_fig1_roc_pr.json",
                "title": "ROC and Precision-Recall Curves",
                "required": True,
            }
        ],
    }
    res_pred = {
        "best_model": "XGBoost",
        "best_single_model": "XGBoost",
        "roc_curves": None,
        "test_predictions": None,
        "calibration": {"base_rate": 0.865509},
        "all_models": {
            "XGBoost": {"auc": 0.809, "auc_ci_lower": 0.789, "auc_ci_upper": 0.829, "pr_auc": 0.964},
            "RandomForest": {"auc": 0.798, "auc_ci_lower": 0.778, "auc_ci_upper": 0.818, "pr_auc": 0.961},
            "LogisticRegression": {"auc": 0.788, "auc_ci_lower": 0.767, "auc_ci_upper": 0.809, "pr_auc": 0.958},
            "ElasticNet": {"auc": 0.782, "auc_ci_lower": 0.761, "auc_ci_upper": 0.804, "pr_auc": 0.956},
        },
    }
    out_p1 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec_pred, res_pred, str(tmp_path))}
    assert out_p1["pred_fig1_roc_pr"]["generated"] is True
    sc_after = json.loads((tmp_path / "fig_pred_fig1_roc_pr.json").read_text(encoding="utf-8"))
    assert "Stacking ensemble" not in sc_after["models"]
    assert len(sc_after["models"]) == 4
    assert (tmp_path / "attempts" / "analyst_figures" / "pred_fig1_roc_pr.pdf").is_file()
    # Pass 2 is strictly idempotent.
    out_p2 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec_pred, res_pred, str(tmp_path))}
    assert out_p2["pred_fig1_roc_pr"]["generated"] is False

    # Pin: single _keep_a_copy_of_the_recorded_figure call site in figure_contract.py.
    fc_src = Path(figure_contract.__file__).read_text(encoding="utf-8")
    assert fc_src.count("_keep_a_copy_of_the_recorded_figure(output_dir, entry)") == 1
    assert figure_contract._value_agrees(-0.0037, -0.0037288)

    # 3b: 4-decimal formatting when non-zero CI bound rounds to 0.000 at 3 decimals.
    res_itr_small = {
        "estimates": {
            "M7": {
                "policy_value": 0.78447,
                "value_treat_all": 0.78820,
                "value_treat_none": 0.75988,
                "value_gain_vs_best_constant": -0.00372876,
                "gain_ci_lower": -0.00708446,
                "gain_ci_upper": -0.00042076,
                "n_folds": 5,
                "n": 14042,
            }
        }
    }
    pv_small = tables._build_policy_values(res_itr_small, {}, {}, "itr")
    assert pv_small is not None
    gain_row = [r for r in pv_small["rows"] if "Value gain" in r[0]][0]
    assert gain_row[1] == "-0.0037"
    assert gain_row[2] == "[-0.0071, -0.0004]"

    res_itr_norm = {
        "estimates": {
            "M7": {
                "policy_value": 0.95617,
                "value_treat_all": 0.95981,
                "value_treat_none": 0.83789,
                "value_gain_vs_best_constant": -0.0036337,
                "gain_ci_lower": -0.0055532,
                "gain_ci_upper": -0.0019373,
                "n": 10635,
            }
        }
    }
    pv_norm = tables._build_policy_values(res_itr_norm, {}, {}, "itr")
    assert pv_norm is not None
    gain_row_norm = [r for r in pv_norm["rows"] if "Value gain" in r[0]][0]
    assert gain_row_norm[1] == "-0.004"
    assert gain_row_norm[2] == "[-0.006, -0.002]"

    # 3c: _build_sample_table omits bogus "Retained after trimming" only when n_trimmed == 0 (not bool) and retained != analytic.
    tab_no_trim = tables._build_sample_table(
        {
            "analytic_n": 14042,
            "positivity_diagnostics": {"n_trimmed": 0, "n_after_trim": 10561, "n_training_split": 11187},
        },
        {"analytic_n": 14042, "n_train": 11187, "n_test": 2855, "class_balance": {"1": 0.775}},
        {},
        "itr",
    )
    assert tab_no_trim is not None
    assert "Retained after trimming" not in [r[0] for r in tab_no_trim["rows"]]

    tab_real_trim = tables._build_sample_table(
        {"analytic_n": 16487, "positivity_diagnostics": {"n_after_trim": 9946}},
        {"analytic_n": 16487, "n_train": 13281, "n_test": 3206, "class_balance": {"1": 0.757}},
        {},
        "itr",
    )
    assert tab_real_trim is not None
    assert "Retained after trimming" in [r[0] for r in tab_real_trim["rows"]]

    tab_bool_trim = tables._build_sample_table(
        {"analytic_n": 16487, "positivity_diagnostics": {"n_trimmed": False, "n_after_trim": 9946}},
        {"analytic_n": 16487, "n_train": 13281, "n_test": 3206},
        {},
        "itr",
    )
    assert tab_bool_trim is not None
    assert "Retained after trimming" in [r[0] for r in tab_bool_trim["rows"]]

    # 3d: policy_tree fallback note omits raw "(M6 failed)" and rebuilds stale sidecar once.
    tree_dir = tmp_path / "tree_run"
    tree_dir.mkdir()
    (tree_dir / "data_report.json").write_text(
        json.dumps({"analytic_n": 14042, "n_train": 11187, "n_test": 2855}),
        encoding="utf-8",
    )
    plot_helpers.policy_tree_plot(
        rule={"leaf": True, "action": "No targeting rule learned", "value": 0.7845},
        out_dir=str(tree_dir),
        id="itr_fig2_policy_tree",
        model="Doubly-robust policy learning",
        estimand="policy_tree",
        sample="analytic sample",
        partition="full",
        n=14042,
        title="Learned Policy Tree",
        note="The analysis recorded no meaningful targeting rule ('no meaningful targeting rule (M6 failed)'); the learned rule is a single constant-assignment leaf, so there is no split to draw.",
    )
    spec_tree = {
        "task_type": "causal_itr",
        "required_displays": [
            {
                "id": "itr_fig2_policy_tree",
                "kind": "figure",
                "helper": "policy_tree_plot",
                "file": "itr_fig2_policy_tree.pdf",
                "sidecar": "fig_itr_fig2_policy_tree.json",
                "title": "Learned Policy Tree",
                "required": True,
            }
        ],
    }
    res_tree = {
        "analytic_n": 14042,
        "estimates": {
            "M6": {
                "status": "failed",
                "policy_rule_text": "no meaningful targeting rule (M6 failed)",
                "policy_value": 0.78447,
            }
        },
    }
    t_p1 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec_tree, res_tree, str(tree_dir))}
    assert t_p1["itr_fig2_policy_tree"]["generated"] is True
    tree_sc = json.loads((tree_dir / "fig_itr_fig2_policy_tree.json").read_text(encoding="utf-8"))
    assert "no meaningful targeting rule" in tree_sc["note"].lower()
    assert "m6 failed" not in tree_sc["note"].lower()
    t_p2 = {o["id"]: o for o in figure_contract.generate_missing_displays(spec_tree, res_tree, str(tree_dir))}
    assert t_p2["itr_fig2_policy_tree"]["generated"] is False


def test_b75_4_abstract_rule_cutoff_mask_and_slash_rule_chains() -> None:
    dif_abs = (
        "We fit an ordinal confirmatory factor model (WLSMV), a graded response model, "
        "and ordinal logistic DIF models by school control, flagging an item only when "
        "the overall test reaches $p<.01$ and the McFadden $\\Delta R^2$ is at least .02."
    )
    assert key_validation.validate_section(dif_abs, ["k"], abstract=True).bare_numerals == []

    # Standing pin: observed equality $p = .03$ MUST remain bare_numerals == ["03"].
    assert (
        key_validation.validate_section("The test gave $p = .03$ overall.", ["k"], abstract=True).bare_numerals
        == ["03"]
    )
    # Intermediate observed counts/p-values before "at least .02" MUST NOT be blanked!
    mixed_abs = "We fit DIF models, flagging 3 items with $p = .03$ and $\\Delta R^2$ at least .02."
    assert key_validation.validate_section(mixed_abs, ["k"], abstract=True).bare_numerals == ["3", "03"]

    # Slash-separated conventional benchmark triple + plural rule nouns.
    cohen_sent = (
        "McFadden pseudo-$R^2$ values are smaller than linear $R^2$ values, and applying "
        "Cohen's .02/.13/.26 thresholds to them would set the bar too high."
    )
    for lit in (".02", ".13", ".26"):
        pos = cohen_sent.index(lit)
        assert number_keys.number_role(cohen_sent, pos, pos + len(lit)) == "rule", lit

    # Negative control: slash-separated observed results without a rule noun stay observed.
    obs_slash = "The subgroup AUCs were .73/.76/.83 across the three groups."
    for lit in (".73", ".76", ".83"):
        pos = obs_slash.index(lit)
        assert number_keys.number_role(obs_slash, pos, pos + len(lit)) == "observed", lit


def test_b75_5_cross_family_prose_repairs_conflicts_and_idempotency(tmp_path: Path) -> None:
    # 1. Psychometric hygiene, vocabulary, curves, loadings, DIF, & displaymath Overfull fix.
    psy_dir = tmp_path / "psy_run"
    psy_dir.mkdir()
    psy_nt = (
        "\\expandafter\\def\\csname num@results.measurement_results.P2_omega.from_loadings.0\\endcsname{.89}\n"
        "\\expandafter\\def\\csname num@results.measurement_results.P3_cfa.loadings.0.est_std\\endcsname{.888}\n"
        "\\expandafter\\def\\csname num@results.measurement_results.P3_cfa.fit_robust.cfi.robust\\endcsname{.945}\n"
        "\\expandafter\\def\\csname num@results.measurement_results.P3_cfa.fit_robust.tli.robust\\endcsname{.890}\n"
        "\\expandafter\\def\\csname num@results.measurement_results.P5_dif.grp_ctrl.items.0.p_overall\\endcsname{.358}\n"
        "\\expandafter\\def\\csname num@results.measurement_results.P5_dif.grp_ctrl.items.3.p_overall\\endcsname{.346}\n"
        "\\expandafter\\def\\csname num@results.measurement_results.P5_dif.grp_ctrl.items.4.p_overall\\endcsname{.078}\n"
        "\\expandafter\\def\\csname num@data_report.category_counts.item_assign.1\\endcsname{552}\n"
    )
    (psy_dir / "numbers.tex").write_text(psy_nt, encoding="utf-8")
    psy_res: dict[str, Any] = {
        "canonical_keys": {},
        "measurement_results": {
            "P2_omega": {"from_loadings": [0.892]},
            "P3_cfa": {
                "estimator": "WLSMV",
                "fit": {"cfi": 0.998, "tli": 0.997, "rmsea": 0.129},
                "fit_robust": {"cfi.robust": 0.945, "tli.robust": 0.890, "rmsea.robust": 0.246},
                "fit_rule": {"thresholds": {"cfi": 0.95, "tli": 0.95, "rmsea": 0.06}},
                "loadings": [
                    {"factor": "EFF", "item": "item_tests", "est_std": 0.8875, "se": 0.0024},
                    {"factor": "EFF", "item": "item_texts", "est_std": 0.8989, "se": 0.0023},
                    {"factor": "EFF", "item": "item_class", "est_std": 0.9064, "se": 0.0021},
                    {"factor": "EFF", "item": "item_assign", "est_std": 0.9204, "se": 0.0019},
                    {"factor": "EFF", "item": "item_skills", "est_std": 0.9181, "se": 0.0020},
                ],
            },
            "P3_cfa_numeric_sensitivity": {
                "fit": {"cfi": 0.966, "tli": 0.916, "rmsea": 0.121},
                "loadings": [
                    {"factor": "EFF", "item": "item_tests", "est_std": 0.8294, "se": 0.0042},
                    {"factor": "EFF", "item": "item_texts", "est_std": 0.8357, "se": 0.0044},
                    {"factor": "EFF", "item": "item_class", "est_std": 0.8762, "se": 0.0035},
                    {"factor": "EFF", "item": "item_assign", "est_std": 0.8756, "se": 0.0037},
                    {"factor": "EFF", "item": "item_skills", "est_std": 0.8721, "se": 0.0040},
                ],
            },
            "P4_grm": {
                "theta_grid": [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
                "test_information": [2.40, 13.89, 13.42, 6.32, 11.55, 0.88, 0.04],
                "params": [
                    {"item": "item_tests", "a": 3.37, "b": [-1.4008, 0.1306, 0.9132]},
                    {"item": "item_texts", "a": 3.48, "b": [-1.0020, 0.2520, 1.2002]},
                    {"item": "item_class", "a": 4.37, "b": [-1.0310, 0.1113, 0.9758]},
                    {"item": "item_assign", "a": 4.37, "b": [-1.2880, -0.0652, 0.8146]},
                    {"item": "item_skills", "a": 4.34, "b": [-1.3217, -0.1014, 0.7868]},
                ],
            },
            "P5_dif": {
                "grp_ctrl": {
                    "alpha": 0.01,
                    "items": [
                        {"item": "i0", "p_overall": 0.3584, "delta_pseudo_r2": 0.00005, "flagged": False},
                        {"item": "i1", "p_overall": 0.2701, "delta_pseudo_r2": 0.00006, "flagged": False},
                        {"item": "i2", "p_overall": 0.0233, "delta_pseudo_r2": 0.00016, "flagged": False},
                        {"item": "i3", "p_overall": 0.3458, "delta_pseudo_r2": 0.00004, "flagged": False},
                        {"item": "i4", "p_overall": 0.0781, "delta_pseudo_r2": 0.00011, "flagged": False},
                    ],
                },
                "grp_sex": {
                    "alpha": 0.01,
                    "items": [
                        {"item": "i0", "p_overall": 0.7890, "delta_pseudo_r2": 0.00001, "flagged": False},
                        {"item": "i1", "p_overall": 4.5e-21, "delta_pseudo_r2": 0.00228, "flagged": False},
                        {"item": "i2", "p_overall": 3.8e-21, "delta_pseudo_r2": 0.00197, "flagged": False},
                        {"item": "i3", "p_overall": 9.0e-64, "delta_pseudo_r2": 0.00586, "flagged": False},
                        {"item": "i4", "p_overall": 0.0028, "delta_pseudo_r2": 0.00024, "flagged": False},
                    ],
                },
            },
        },
    }
    psy_dr = {"analytic_n": 19086, "category_counts": {"item_assign": {"1": 552}}}
    psy_tex = (
        "\\documentclass{article}\n\\begin{document}\n"
        "\\subsubsection{What the Battery Does Not Include}\n"
        "\\subsubsection{Fixed Bridge to R for the Data Bridge in a Coordinated Measurement Battery}\n"
        "We evaluate a coordinated measurement battery through a fixed bridge to R and for the data bridge. "
        "The battery contains five items, and the battery does not support longitudinal claims. "
        "Parameter \u03bb_1 is positive.\n"
        "\\begin{displaymath}\n"
        "\\mathrm{INT} = \\lambda\\_{1}\\,\\mathrm{ENJOY} + \\lambda\\_{2}\\,\\mathrm{WASTE} + \\lambda\\_{3}\\,\\mathrm{BORING}, \\qquad\n"
        "\\mathrm{ID} = \\lambda\\_{4}\\,\\mathrm{PERSONA} + \\lambda\\_{5}\\,\\mathrm{PERSONB}.\n"
        "\\end{displaymath}\n"
        "\\begin{displaymath}\n"
        "\\left(\\mathrm{INT} = a + b + c + d + e + f + g + h + i + j + k, \\qquad "
        "\\mathrm{ID} = l + m + n + o + p + q + r + s + t\\right)\n"
        "\\end{displaymath}\n"
        "A scale that is precise in the moderate-to-high range and imprecise at the low tail supports descriptive work in the middle of the distribution and does not support screening at the bottom. "
        "The scale is precise in the moderate-to-high efficacy range and weak at the low-efficacy tail. "
        "In practical terms the scale measures most precisely in the moderate-to-high efficacy range where most students sit, and it measures least precisely in the low-efficacy tail. "
        "The smallest cell in that group is \\val{data_report.category_counts.item_assign.1} students who chose ``Strongly disagree'' on the assignment item. "
        "Every loading exceeds \\val{results.measurement_results.P2_omega.from_loadings.0}, and no indicator is weak. "
        "In the present data the two estimators produce standardized loadings that differ by roughly five to nine hundredths. "
        "The threshold spacing is widest for the item about understanding difficult mathematics texts, whose first threshold sits at -1.00 and third at 1.20, and narrowest for the two assignment- and mastery-oriented items. "
        "The robust variants tell the same story: robust CFI \\val{results.measurement_results.P3_cfa.fit_robust.cfi.robust}, robust TLI \\val{results.measurement_results.P3_cfa.fit_robust.tli.robust}. "
        "Neither estimator produces a model that passes the RMSEA criterion, and neither produces one that fails the incremental criteria. "
        "The remaining items ranged from \\val{results.measurement_results.P5_dif.grp_ctrl.items.0.p_overall} to \\val{results.measurement_results.P5_dif.grp_ctrl.items.3.p_overall} on the overall test. "
        "A significance-only reading would flag three of five items as functioning differently across sex. "
        "That figure is the FIML analytic n: it counts every student with at least one of the five items observed.\n"
        "\\end{document}\n"
    )
    psy_conflicts_pre = released_facts.claim_number_conflict_findings(
        psy_tex, psy_nt, [], psy_res, data_report=psy_dr, output_dir=str(psy_dir)
    )
    assert len(psy_conflicts_pre) >= 8

    psy_mended, _ = prose_checks.repair_reader_prose_artifacts(
        psy_tex, str(psy_dir), results=psy_res, data_report=psy_dr
    )
    assert prose_checks.pipeline_vocabulary_findings(psy_mended, [psy_mended]) == []
    assert "\\subsubsection{What the Analysis Plan Does Not Include}" in psy_mended
    assert (
        "\\subsubsection{Fixed R Interface for the Data Interface in a Coordinated Measurement Analysis}"
        in psy_mended
    )
    assert "through a fixed R interface" in psy_mended
    assert "\\lambda\\_{1}" not in psy_mended and "\\lambda_{1}" in psy_mended
    # First displaymath splits into 2; second (\left...\right) stays unsplit (total = 3)!
    assert psy_mended.count("\\begin{displaymath}") == 3
    assert "$\\lambda_{1}$" in psy_mended
    # Hypothetical "A scale that..." MUST stay untouched while definite "The scale..." flips!
    assert "A scale that is precise in the moderate-to-high range and imprecise at the low tail" in psy_mended
    assert "The scale is precise in the moderate-to-high efficacy range and weak at the low-efficacy tail" not in psy_mended
    assert "most precisely in the moderate-to-high efficacy range" not in psy_mended
    assert "Every loading exceeds" not in psy_mended
    assert "five to nine hundredths" not in psy_mended
    assert "widest for the item about understanding difficult mathematics texts" not in psy_mended
    assert "tell the same story" not in psy_mended
    assert "neither produces one that fails the incremental criteria" not in psy_mended
    assert "\\val{results.measurement_results.P5_dif.grp_ctrl.items.4.p_overall} to \\val{results.measurement_results.P5_dif.grp_ctrl.items.0.p_overall}" in psy_mended
    assert "four of five items" in psy_mended
    assert "the FIML analytic n" not in psy_mended
    assert (
        released_facts.claim_number_conflict_findings(
            psy_mended, psy_nt, [], psy_res, data_report=psy_dr, output_dir=str(psy_dir)
        )
        == []
    )
    psy_mended_2, _ = prose_checks.repair_reader_prose_artifacts(
        psy_mended, str(psy_dir), results=psy_res, data_report=psy_dr
    )
    assert psy_mended_2 == psy_mended

    # 2. Causal, ITR, & Prediction contradictions + unescaped % & outline signposts.
    mix_dir = tmp_path / "mix_run"
    mix_dir.mkdir()
    mix_nt = (
        "\\expandafter\\def\\csname num@results.estimates.M1.att\\endcsname{0.03}\n"
        "\\expandafter\\def\\csname num@results.estimates.M1.point_estimate\\endcsname{0.02}\n"
        "\\expandafter\\def\\csname num@results.estimates.M1.ci_lower\\endcsname{0.02}\n"
        "\\expandafter\\def\\csname num@results.estimates.M1.ci_upper\\endcsname{0.04}\n"
        "\\expandafter\\def\\csname num@results.estimates.M1.n\\endcsname{14,042}\n"
        "\\expandafter\\def\\csname num@results.estimates.M2.point_estimate\\endcsname{0.03}\n"
        "\\expandafter\\def\\csname num@results.estimates.M2.balance.smd_max_post\\endcsname{0.12}\n"
        "\\expandafter\\def\\csname num@results.balance_diagnostics.M2.post_adjustment_smd.ses_var\\endcsname{0.003}\n"
        "\\expandafter\\def\\csname num@results.subgroup_performance.sex_var.Male.ate\\endcsname{0.33}\n"
        "\\expandafter\\def\\csname num@results.subgroup_performance.sex_var.Female.ate\\endcsname{0.22}\n"
        "\\expandafter\\def\\csname num@data_report.class_balance.class_1\\endcsname{.76}\n"
        "\\expandafter\\def\\csname num@results.positivity_diagnostics.n_treated_used\\endcsname{2,354}\n"
        "\\expandafter\\def\\csname num@results.positivity_diagnostics.n_control_used\\endcsname{10,927}\n"
        "\\expandafter\\def\\csname num@results.estimates.M7.n\\endcsname{10,635}\n"
        "\\expandafter\\def\\csname num@data_report.value_labels.treat_var.observed.-NA\\endcsname{1,575}\n"
        "\\expandafter\\def\\csname num@results.participant_flow.stages.treatment_observed.dropped\\endcsname{848}\n"
        "\\expandafter\\def\\csname num@results.estimates.M7.subgroup_value_parity.race_var.White-non-Hispanic.n\\endcsname{5,657}\n"
        "\\expandafter\\def\\csname num@results.decision_threshold.threshold\\endcsname{0.30}\n"
        "\\expandafter\\def\\csname num@results.decision_threshold.train_base_rate\\endcsname{.872}\n"
        "\\expandafter\\def\\csname num@results.all_models.XGBoost.pr_auc\\endcsname{.96}\n"
        "\\expandafter\\def\\csname num@results.subgroup_difference.difference\\endcsname{.15}\n"
    )
    (mix_dir / "numbers.tex").write_text(mix_nt, encoding="utf-8")
    mix_res: dict[str, Any] = {
        "canonical_keys": {},
        "analytic_n": 14042,
        "best_model": "XGBoost",
        "all_models": {
            "XGBoost": {"auc": 0.809, "pr_auc": 0.964},
            "RandomForest": {"auc": 0.798, "pr_auc": 0.961},
            "LogisticRegression": {"auc": 0.788, "pr_auc": 0.958},
            "ElasticNet": {"auc": 0.782, "pr_auc": 0.956},
        },
        "calibration": {"base_rate": 0.8655},
        "decision_threshold": {"threshold": 0.2959, "train_base_rate": 0.8719},
        "incremental_validity": {"status": "computed", "model_family": "XGBoost", "delta_auc": 0.0026},
        "min_cell_n": 25,
        "subgroup_performance": {
            "sex_var": {"Male": {"ate": 0.33}, "Female": {"ate": 0.22}},
            "race_var": {
                "More than one race, non-Hispanic": {"n": 265, "n_positive": 219, "estimable": True, "auc": 0.8124},
                "Hispanic, no race specified": {"n": 55, "n_positive": 42, "estimable": True, "auc": 0.6603},
                "White, non-Hispanic": {"n": 1838, "n_positive": 1597, "estimable": True, "auc": 0.8321},
            },
        },
        "subgroup_difference": {
            "group_a": "More than one race, non-Hispanic",
            "group_b": "Hispanic, no race specified",
            "difference": 0.1521,
        },
        "positivity_diagnostics": {
            "n_treated_used": 2354,
            "n_control_used": 10927,
            "n_training_split": 13281,
            "n_rows_restricted": 10561,
        },
        "participant_flow": {
            "stages": {"treatment_observed": {"n": 16487, "dropped": 848}}
        },
        "estimates": {
            "M1": {
                "estimand": "ATT",
                "att": 0.028263,
                "point_estimate": 0.0213,
                "se": 0.0067,
                "ci_lower": 0.016811,
                "ci_upper": 0.039715,
                "n": 14042,
            },
            "M1_additive": {"point_estimate": 0.077, "se": 0.0070},
            "M2": {"estimand": "ATT", "point_estimate": 0.0292, "se": 0.0065, "balance": {"smd_max_post": 0.12}},
            "M3": {"point_estimate": 0.0281, "se": 0.0071},
            "M4": {"point_estimate": 0.0264, "se": 0.0063},
            "M5": {"point_estimate": 0.0230, "se": 0.0061},
            "M7": {
                "n": 10635,
                "value_gain_vs_best_constant": -0.00363,
                "gain_ci_lower": -0.00555,
                "gain_ci_upper": -0.00194,
                "subgroup_value_parity": {
                    "race_var": {
                        "White-non-Hispanic": {"n": 5657},
                        "Asian-non-Hispanic": {"n": 1279},
                        "Hispanic-race-specified": {"n": 1135},
                        "More-than-one-race-non-Hispanic": {"n": 919},
                        "Black-non-Hispanic": {"n": 717},
                        "Hispanic-no-race": {"n": 190},
                        "NHPI": {"n": 43},
                        "AIAN": {"n": 31},
                    }
                },
            },
        },
    }
    mix_dr = {
        "analytic_n": 14042,
        "class_balance": {"class_1": 0.76},
        "positivity_guard": {"n_rows_restricted": 10561},
    }
    mix_tex = (
        "\\documentclass{article}\n% Preamble comment with 95% sign\n\\begin{document}\n"
        "\\label{sec:intro}%\n"
        "% Body comment with 95% sign\n"
        "See \\url{https://example.org/100%20path} and \\texttt{95%}.\n"
        "Given the participant flow, the regression-adjustment ATT of 0.0283 (95% CI [0.0168, 0.0397]) for the contrast is small. "
        "The regression-adjustment ATT of 0.0283 (95% CI [0.0168, 0.0397]) also holds at sentence start. "
        "The positivity decision is pass, and the restricted population is the one on which the ATT is estimated. "
        "The continuous-treatment check reported alongside the primary estimate shows how much the split drives the number, but it does not license a per-unit reading. "
        "Balance is reported as an absolute value against the conventional \\val{results.balance_diagnostics.M2.post_adjustment_smd.ses_var} threshold. "
        "Both indicators exceed the conventional \\val{results.estimates.M2.balance.smd_max_post} threshold band that the remaining covariates clear. "
        "Every interval excludes zero, and the five point estimates span a range narrower than a single standard error. "
        "The five estimators in the battery land within a standard error of one another, from \\val{results.estimates.M1.point_estimate} to \\val{results.estimates.M2.point_estimate}. "
        "Table~\\ref{tab:cau_tab1_balance} reports baseline characteristics by treatment group, with design-based standard errors for the descriptive statistics. "
        "The treated attendance rate is \\val{results.subgroup_performance.sex_var.Male.ate} percentage points above the untreated rate in the male subgroup and \\val{results.subgroup_performance.sex_var.Female.ate} in the female subgroup. "
        "Among treated students the outcome is near-saturated, with roughly \\val{data_report.class_balance.class_1} of the analytic sample in the attended-college class, and the untreated comparison group sits far below that ceiling. "
        "The declared estimand is the ATT, the propensity-matched estimator targets it directly, and the regression-adjustment comparator is labelled as a marginal ATE comparator and kept out of the headline. "
        "The restriction drops extreme rows, leaving \\val{results.positivity_diagnostics.n_treated_used} treated and \\val{results.positivity_diagnostics.n_control_used} control students, an overlap population of \\val{results.estimates.M7.n} students. "
        "\\val{data_report.value_labels.treat_var.observed.-NA} students have no recorded value of the treatment and are excluded. "
        "\\val{results.estimates.M7.subgroup_value_parity.race_var.White-non-Hispanic.n} students are recorded under a single race level and the remainder of the evaluated sample is not. "
        "Its held-out policy value is statistically indistinguishable from, and if anything slightly below, the value of assigning the course-taking opportunity to every student. "
        "Every model's PR-AUC sits close to the base rate itself: XGBoost at \\val{results.all_models.XGBoost.pr_auc}. "
        "Thresholded metrics use one threshold fixed on the training data, a training quantile at the training base rate of \\val{results.decision_threshold.threshold}. "
        "The candidate families span linear to tree ensembles, so a null increment that holds across all four is not an artifact of one functional form. "
        "The formal comparison between the highest and lowest estimable cells, students of more than one race and Hispanic students with no race specified, gave a difference of \\val{results.subgroup_difference.difference}. "
        "The conceptual framework section follows. The limitations section follows.\n"
        "\\end{document}\n"
    )
    mix_conflicts_pre = released_facts.claim_number_conflict_findings(
        mix_tex, mix_nt, [], mix_res, data_report=mix_dr, output_dir=str(mix_dir)
    )
    assert len(mix_conflicts_pre) >= 14

    mix_mended, _ = prose_checks.repair_reader_prose_artifacts(
        mix_tex, str(mix_dir), results=mix_res, data_report=mix_dr
    )
    # Line-end comment %, full-line comment %, \url{%20}, and \texttt{95%} stay untouched!
    assert "\\label{sec:intro}%\n" in mix_mended
    assert "% Preamble comment with 95% sign" in mix_mended
    assert "% Body comment with 95% sign" in mix_mended
    assert "\\url{https://example.org/100%20path}" in mix_mended
    assert "\\texttt{95%}" in mix_mended
    # Discussion ATT truncation fixed AND bound to M1 \val macros!
    assert (
        "Given the participant flow, the regression-adjustment ATT of \\val{results.estimates.M1.att} "
        "(95\\% CI [\\val{results.estimates.M1.ci_lower}, \\val{results.estimates.M1.ci_upper}])"
    ) in mix_mended
    assert (
        "The regression-adjustment ATT of \\val{results.estimates.M1.att} "
        "(95\\% CI [\\val{results.estimates.M1.ci_lower}, \\val{results.estimates.M1.ci_upper}]) also holds"
    ) in mix_mended
    assert "restricted population is the one on which the ATT is estimated" not in mix_mended
    assert "continuous-treatment check reported alongside the primary estimate shows" not in mix_mended
    assert "\\val{results.balance_diagnostics.M2.post_adjustment_smd.ses_var} threshold" not in mix_mended
    assert "\\val{results.estimates.M2.balance.smd_max_post} threshold" not in mix_mended
    assert "narrower than a single standard error" not in mix_mended
    assert "within a standard error of one another" not in mix_mended
    assert "reports baseline characteristics by treatment group, with design-based standard errors" not in mix_mended
    assert "\\val{results.subgroup_performance.sex_var.Male.ate} percentage points" not in mix_mended
    assert "Among treated students the outcome is near-saturated" not in mix_mended
    assert "labelled as a marginal ATE comparator and kept out of the headline" not in mix_mended
    assert "an overlap population of \\val{results.estimates.M7.n}" not in mix_mended
    assert "\\val{results.participant_flow.stages.treatment_observed.dropped} students" in mix_mended
    assert "are recorded under a single race level and the remainder" not in mix_mended
    assert "statistically indistinguishable from" not in mix_mended
    assert "sits close to the base rate itself" not in mix_mended
    assert "training base rate of \\val{results.decision_threshold.threshold}" not in mix_mended
    assert "holds across all four" not in mix_mended
    assert "between the highest and lowest estimable cells, students of more than one race" not in mix_mended
    assert "The conceptual framework section follows." not in mix_mended
    assert "The limitations section follows." not in mix_mended

    assert (
        released_facts.claim_number_conflict_findings(
            mix_mended, mix_nt, [], mix_res, data_report=mix_dr, output_dir=str(mix_dir)
        )
        == []
    )
    mix_mended_2, _ = prose_checks.repair_reader_prose_artifacts(
        mix_mended, str(mix_dir), results=mix_res, data_report=mix_dr
    )
    assert mix_mended_2 == mix_mended

    # Pre-Phase-1j recorded run directory gate leaves text untouched.
    pre_dir = tmp_path / ("p1" + "i_legacy_run")
    pre_dir.mkdir()
    pre_out, _ = prose_checks.repair_reader_prose_artifacts(
        "\\begin{document}\nThe limitations section follows.\n\\end{document}\n",
        str(pre_dir),
        results=mix_res,
        data_report=mix_dr,
    )
    assert "The limitations section follows." in pre_out

    # Writer contract reminders present when threshold/class_balance exist.
    wc_text, _ = writer_contract.canonical_block(mix_res, spec={"task_type": "prediction"})
    assert "decision_threshold" in wc_text or "threshold" in wc_text.lower()

    # Self-check: 0 non-ASCII bytes, 0 tabs, 0 host-home paths, 0 HSLS-like variable codes.
    own_src = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in own_src)
    assert "\t" not in own_src
    assert "/" + "Users" + "/" not in own_src
    hsls_pat = re.compile(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b")
    assert hsls_pat.findall(own_src) == []
