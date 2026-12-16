"""Regression tests for the four deterministic blockers surfaced by the M4.5
DeepSeek-V4.1-Flash-1214 benchmark (2026-12-14).

Covers:
1. figure_caption_mismatch precision:
   - negation/omission cues ("omitting", "excluding", "without", "except") on
     multi-model figures (paired_prediction_dropout_v1);
   - "decision tree" representation phrasing on ITR policy_tree figures
     (x1mtheff_itr), while preserving strict detection on non-tree figures and
     wrong ML model names.
2. Bibliography author normalization (timss2023_g8_usa_mathconf):
   - Crossref single-letter patronymic middle initials stored in ``suffix``
     (e.g. "R.", "M.", "V.") folded into given names instead of BibTeX suffix
     slot, while preserving genuine generational suffixes ("Jr.", "II", "V").
3. Unclosed citation-command brace repair (psy_hsls_matheff_invariance):
   - ``\\parencite{k1, k2)`` repaired deterministically before compile,
     respecting outer parentheses, comments, and verbatim environments.
4. Analyst V7 per-stage max_tokens resolution (x1mtheff_itr REVISING):
   - ``Analyst._analyst_max_tokens()`` respects ``per_stage_max_tokens.analyst``
     under V7 while preserving the legacy 16,000 cap when V7 is disabled, and
     ``runs/v7_deepseek_default.yaml`` raises the DeepSeek-Flash ceilings above
     16,000.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from src import bibliography, latex_repair, manuscript_checks
from src.agents.analyst import Analyst


REPO_ROOT = Path(__file__).resolve().parent.parent


def _sent(page: int, text: str) -> manuscript_checks.Sentence:
    return manuscript_checks.Sentence(page=page, index=0, text=text)


# ---------------------------------------------------------------------------
# Fix 1: figure_caption_mismatch precision
# ---------------------------------------------------------------------------


def test_multi_model_figure_honors_omission_and_exclusion_cues(tmp_path: Path) -> None:
    tex = (
        "\\begin{figure}[t]\n"
        "\\includegraphics{pred_fig1_roc_pr.pdf}\n"
        "\\caption{\\textit{ROC and Precision-Recall Curves}}\n"
        "\\label{fig:pred_fig1_roc_pr}\n"
        "\\end{figure}\n"
    )
    sidecar = {
        "id": "pred_fig1_roc_pr",
        "file": "pred_fig1_roc_pr.pdf",
        "label": "fig:pred_fig1_roc_pr",
        "kind": "roc_pr",
        "estimand": "roc_pr_curves",
        "model": "Candidate classifiers",
        "models": ["Stacking ensemble", "XGBoost", "Random forest", "Elastic net"],
        "recorded": True,
        "source": "plot_helpers",
    }
    (tmp_path / "fig_pred_fig1_roc_pr.json").write_text(
        json.dumps(sidecar), encoding="utf-8"
    )
    results = {
        "best_model": "StackingEnsemble",
        "all_models": {
            "StackingEnsemble": {"auc": 0.81},
            "XGBoost": {"auc": 0.80},
            "RandomForest": {"auc": 0.79},
            "ElasticNet": {"auc": 0.78},
            "LogisticRegression": {"auc": 0.77},
        },
    }

    honest_sentences = [
        (
            "Figure 1 shows receiver operating characteristic and precision-recall "
            "curves for the stacking ensemble, XGBoost, random forest, and elastic "
            "net, omitting logistic regression."
        ),
        (
            "Figure 1 plots the four candidate models, excluding logistic regression "
            "from the panel."
        ),
        (
            "Figure 1 displays all tuned tree and linear models without logistic "
            "regression."
        ),
    ]
    for text in honest_sentences:
        findings = [
            f
            for f in manuscript_checks.check_figures(tex, [_sent(18, text)], tmp_path, results)
            if f.code == "figure_caption_mismatch"
        ]
        assert findings == [], f"Unexpected mismatch on honest sentence: {text}"

    # Negative control: positively claiming an unplotted model MUST still fire.
    false_claim = (
        "Figure 1 shows receiver operating characteristic curves for the stacking "
        "ensemble, XGBoost, random forest, elastic net, and logistic regression."
    )
    bad_findings = [
        f
        for f in manuscript_checks.check_figures(tex, [_sent(18, false_claim)], tmp_path, results)
        if f.code == "figure_caption_mismatch"
    ]
    assert any("Logistic Regression" in f.message for f in bad_findings)


def test_policy_tree_figure_allows_decision_tree_phrasing_but_rejects_wrong_models(
    tmp_path: Path,
) -> None:
    tex = (
        "\\begin{figure}[t]\n"
        "\\includegraphics{itr_fig2_policy_tree.pdf}\n"
        "\\caption{\\textit{Learned Treatment Rule}}\n"
        "\\label{fig:itr_fig2_policy_tree}\n"
        "\\end{figure}\n"
    )
    sidecar = {
        "id": "itr_fig2_policy_tree",
        "file": "itr_fig2_policy_tree.pdf",
        "label": "fig:itr_fig2_policy_tree",
        "kind": "policy_tree",
        "estimand": "policy_rule",
        "model": "Doubly-robust policy learning",
        "models": ["Prioritize", "Do not prioritize"],
        "recorded": True,
        "source": "plot_helpers",
    }
    (tmp_path / "fig_itr_fig2_policy_tree.json").write_text(
        json.dumps(sidecar), encoding="utf-8"
    )
    results = {"estimand": "POLICY_VALUE", "best_model": None}

    honest = _sent(
        22,
        "Figure 1 shows the learned rule as a decision tree, with each internal "
        "node giving a split on socioeconomic status.",
    )
    ok_findings = [
        f
        for f in manuscript_checks.check_figures(tex, [honest], tmp_path, results)
        if f.code == "figure_caption_mismatch"
    ]
    assert ok_findings == []

    # Negative control: an unrelated ML model named for a policy_tree figure MUST fire.
    wrong_model = _sent(22, "Figure 1 shows the policy rule estimated by XGBoost.")
    bad_findings = [
        f
        for f in manuscript_checks.check_figures(tex, [wrong_model], tmp_path, results)
        if f.code == "figure_caption_mismatch"
    ]
    assert any("XGBoost" in f.message for f in bad_findings)


# ---------------------------------------------------------------------------
# Fix 2: Crossref patronymic middle-initial suffix & canonical author name
# ---------------------------------------------------------------------------


def test_crossref_patronymic_middle_initial_suffix_folded_into_given_name() -> None:
    record = {
        "author": [
            {"family": "Vulović", "given": "Nenad", "suffix": "R."},
            {"family": "Mihajlović", "given": "Aleksandra", "suffix": "M."},
            {"family": "Milinković", "given": "Jasmina", "suffix": "V."},
            {"family": "Engelhard", "given": "George,", "suffix": "Jr."},
            {"family": "Smith", "given": "John", "suffix": "V"},
        ]
    }
    assert bibliography._crossref_authors(record) == (
        "Vulović, Nenad R.",
        "Mihajlović, Aleksandra M.",
        "Milinković, Jasmina V.",
        "Engelhard, Jr., George",
        "Smith, V, John",
    )


def test_canonical_bibtex_author_name_and_bib_repair_handle_middle_initials() -> None:
    assert bibliography.canonical_bibtex_author_name("Vulović, Nenad, R.") == "Vulović, Nenad R."
    assert bibliography.canonical_bibtex_author_name("Vulović, R., Nenad") == "Vulović, Nenad R."
    assert bibliography.canonical_bibtex_author_name("Milinković, Jasmina, V.") == "Milinković, Jasmina V."
    assert bibliography.canonical_bibtex_author_name("Milinković, V., Jasmina") == "Milinković, Jasmina V."
    # Genuine generational suffixes remain in BibTeX's 3-part "Last, Jr, First" position.
    assert bibliography.canonical_bibtex_author_name("Smith, John, V") == "Smith, V, John"
    assert bibliography.canonical_bibtex_author_name("Engelhard, George,, Jr.") == "Engelhard, Jr., George"

    raw_bib = (
        "@article{vul2023,\n"
        "  author = {Vulović, R., Nenad and Mihajlović, M., Aleksandra and Milinković, V., Jasmina},\n"
        "  title = {Gender differences},\n"
        "  year = {2023},\n"
        "}\n"
    )
    repaired_bib, count = latex_repair.repair_author_field_commas(raw_bib)
    assert count == 1
    assert (
        "author = {Vulović, Nenad R. and Mihajlović, Aleksandra M. and Milinković, Jasmina V.}"
        in repaired_bib
    )


# ---------------------------------------------------------------------------
# Fix 3: Unclosed citation-command brace deterministic repair
# ---------------------------------------------------------------------------


def test_repair_unclosed_citation_braces_fixes_paren_and_preserves_context() -> None:
    # Exact failure mode from v7_m45_flash1214_psy_hsls_matheff_invariance L205.
    broken = (
        "The literature concentrates on predictive accuracy "
        "\\parencite{b0969bae54e0f20d, 9f7ab47118bcfd9e, b8ceb9a89ade1ef2). "
        "None of these reports invariance.\n"
    )
    fixed, count = latex_repair.repair_unclosed_citation_braces(broken)
    assert count == 1
    assert "\\parencite{b0969bae54e0f20d, 9f7ab47118bcfd9e, b8ceb9a89ade1ef2}. None" in fixed

    # Inside an outer parenthetical: preserve outer ')' while inserting missing '}'.
    in_parens = "Prior work (see \\parencite{seed_chen2007, seed_millsap2011). Next.\n"
    fixed_p, count_p = latex_repair.repair_unclosed_citation_braces(in_parens)
    assert count_p == 1
    assert "(see \\parencite{seed_chen2007, seed_millsap2011}). Next." in fixed_p

    # Bracket typo + optional note argument.
    bracket_typo = "As shown by \\textcite[p.~4]{seed_chen2007], fit declines.\n"
    fixed_b, count_b = latex_repair.repair_unclosed_citation_braces(bracket_typo)
    assert count_b == 1
    assert "\\textcite[p.~4]{seed_chen2007}, fit declines." in fixed_b

    # Valid citations, comments, and verbatim environments stay byte-identical.
    clean = (
        "Valid \\parencite{k1, k2} (with note).\n"
        "% Commented \\parencite{k1, k2).\n"
        "\\begin{verbatim}\n"
        "\\parencite{k1, k2)\n"
        "\\end{verbatim}\n"
    )
    fixed_c, count_c = latex_repair.repair_unclosed_citation_braces(clean)
    assert count_c == 0
    assert fixed_c == clean


# ---------------------------------------------------------------------------
# Fix 4: Analyst V7 max_tokens resolution & DeepSeek config ceilings
# ---------------------------------------------------------------------------


def test_analyst_max_tokens_respects_v7_config_and_preserves_legacy_cap() -> None:
    a_v7 = Analyst.__new__(Analyst)
    a_v7.config = {"v7": {"enabled": True}}
    a_v7.max_tokens = 32768
    assert a_v7._analyst_max_tokens() == 32768

    # Floor remains 16,000 when a V7 config sets a lower number or leaves it unset.
    a_v7_low = Analyst.__new__(Analyst)
    a_v7_low.config = {"v7": {"enabled": True}}
    a_v7_low.max_tokens = 8192
    assert a_v7_low._analyst_max_tokens() == 16000

    # Non-V7 runs keep the historical 16,000 ceiling.
    a_legacy = Analyst.__new__(Analyst)
    a_legacy.config = {"v7": {"enabled": False}}
    a_legacy.max_tokens = 32768
    assert a_legacy._analyst_max_tokens() == 16000

    cfg = yaml.safe_load((REPO_ROOT / "runs" / "v7_deepseek_default.yaml").read_text(encoding="utf-8"))
    assert int(cfg["per_stage_max_tokens"]["analyst"]) >= 32768
    assert int(cfg["review_gate"]["revision_max_tokens"]) >= 32768


# ---------------------------------------------------------------------------
# Canary hardening: deterministic raw dataset variable-code pre-scan & U+2606
# ---------------------------------------------------------------------------


def test_deterministic_raw_variable_code_findings_catches_bare_codes_and_skips_macros() -> None:
    from types import SimpleNamespace
    from src.agents.micro_falsifier import deterministic_raw_variable_code_findings

    ctx = SimpleNamespace(
        data_report={
            "value_labels": {
                "X1TXMTSCOR": {"label": "Mathematics standardized theta score"},
                "X1SCHOOLBEL": {"label": "Sense of school belonging"},
                "X1MTHID": {"label": "Mathematics identity"},
            }
        },
        research_spec={"adjustment_set": ["X1SES", "X1TXMTSCOR"]},
    )
    prose = (
        "All except X1TXMTSCOR were measured before the base year. "
        "Same-wave attitudes (X1SCHOOLBEL, X1MTHID) were excluded. "
        "Macros like \\val{data_report.missingness_summary.X1TXMTSCOR} and "
        "% comment X1TXMTSCOR must never fire."
    )
    findings = deterministic_raw_variable_code_findings(prose, ctx)
    assert len(findings) == 2
    assert all(f["severity"] == "error" for f in findings)
    assert "X1TXMTSCOR" in findings[0]["contradiction"]
    assert "Mathematics standardized theta score" in findings[0]["suggested_fix"]
    assert "X1SCHOOLBEL" in findings[1]["contradiction"]
    assert "X1MTHID" in findings[1]["contradiction"]

    # \\varname{X1SES} still renders visibly in the PDF, so it SHOULD be caught.
    varname_prose = "The control \\varname{X1SES} was included."
    assert len(deterministic_raw_variable_code_findings(varname_prose, ctx)) == 1

    # Clean prose with only protected macros yields 0 findings.
    clean = "The mathematics score (\\val{data_report.missingness_summary.X1TXMTSCOR}) had low missingness."
    assert deterministic_raw_variable_code_findings(clean, ctx) == []

    # Unicode star characters (U+2606 / U+2605) are escaped cleanly in text mode.
    escaped, rep = latex_repair.escape_specials("Title ☆ and ★ mark.")
    assert rep.total == 2
    assert "\\ensuremath{\\star}" in escaped


def test_jargon_rewrite_capitalises_sentence_start_after_heading_and_blank_line() -> None:
    from src.jargon import rewrite_jargon

    tex = "\\subsubsection{Missing data}\n\nSentinel codes were mapped to missing.\n"
    rewritten, changes = rewrite_jargon(tex)
    assert changes
    assert "\n\nThe check codes were mapped to missing.\n" in rewritten
    assert "\n\nthe check codes" not in rewritten


def test_display_math_double_dollar_subscripts_not_flagged_as_code_identifiers() -> None:
    tex = (
        "\\begin{document}\n"
        "For item $j$ the model is $$y_{ij}^{*} = \\lambda_j \\eta_i + \\varepsilon_{ij}$$ "
        "where each parameter is identified.\n"
        "\\end{document}\n"
    )
    findings = manuscript_checks.check_code_identifiers(tex, [])
    assert findings == []


def test_compact_results_view_collapses_continuous_unscored_cells_preserving_discrete() -> None:
    from src.results_view import compact_results_view

    rows = [
        {"variable": "X1RACE", "variable_label": "Race", "level": "NHPI", "n": 16, "n_positive": 0}
    ] + [
        {"variable": "X1SES", "variable_label": "SES", "level": f"{i * 0.01:.2f}", "n": 2, "n_positive": 0}
        for i in range(120)
    ]
    raw = {
        "subgroup_unscored_cells": rows,
        "subgroup_spread": {"X1SES": {"unscored_levels": list(rows)}},
    }
    cv = compact_results_view(raw)
    u = cv["subgroup_unscored_cells"]
    assert len(u) == 2
    assert u[0]["variable"] == "X1RACE" and u[0]["level"] == "NHPI"
    assert u[1]["variable"] == "X1SES" and u[1]["n_unscored_levels"] == 120
    assert len(cv["subgroup_spread"]["X1SES"]["unscored_levels"]) == 2




