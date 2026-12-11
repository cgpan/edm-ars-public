"""Batch 68: Round 121 root-cause repairs (fork-free, synthetic gen_* fixtures only)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from src import (
    citations,
    dataset_texts,
    manuscript_checks,
    manuscript_linter,
    numbers,
    prose_checks,
    registry_resolver,
    released_facts,
)

ROOT = Path(__file__).resolve().parents[1]
MR = "results.measurement_results"
ITEMS = ("ANX_Q01", "ANX_Q02", "ANX_Q03", "ANX_Q04", "ANX_Q05", "ANX_Q06")
STEMS = {
    "ANX_Q01": "I often worry that it will be difficult for me in mathematics classes",
    "ANX_Q02": "I get very tense when I have to do mathematics homework",
    "ANX_Q03": "I get very nervous doing mathematics problems",
    "ANX_Q04": "I feel helpless when doing a mathematics problem",
    "ANX_Q05": "I worry that I will get poor marks in mathematics",
    "ANX_Q06": "I feel anxious about failing in mathematics",
}
THETA = [round(-3.0 + 0.25 * i, 2) for i in range(25)]
INFO = [
    0.135, 0.303, 0.678, 1.486, 3.124, 6.024, 10.005, 13.635, 15.687, 16.427,
    16.499, 16.322, 15.704, 14.525, 13.681, 14.873, 16.834, 15.760, 11.278, 6.474,
    3.235, 1.501, 0.673, 0.297, 0.130,
]


@pytest.fixture(autouse=True)
def _clean_active_registry():
    assert registry_resolver.active() is None
    yield
    registry_resolver._ACTIVE = None


def _registry() -> dict:
    return {
        "name": "gen_mathanx_demo",
        "title": "Student Questionnaire Mathematics Anxiety Extract",
        "display_name": "Student Questionnaire Mathematics Anxiety",
        "data_file": "gen_mathanx_demo/extract.sav",
        "levels": {"student": 4190},
        "temporal_order": ["wave_one"],
        "survey_design": {
            "cluster": {"available": True, "id_variable": "SCH_CODE"},
            "weights": {"available": True, "primary_weight": "STU_WGT"},
            "replicate_weights": {"available": False, "reason": "none in extract"},
        },
        "missingness": {"sentinel_codes_or_labels": [99]},
        "item_banks": {
            "anx_bank": {
                "scale_name": "Mathematics Anxiety",
                "items": list(ITEMS),
                "item_labels": dict(STEMS),
                "response_labels": {
                    "Strongly agree": 1,
                    "Agree": 2,
                    "Disagree": 3,
                    "Strongly disagree": 4,
                },
            }
        },
        "variables": {
            "outcomes": [],
            "predictors": {
                "background": [
                    {
                        "name": "GRP_GENDER",
                        "label": "Student gender",
                        "type": "categorical",
                        "wave": "wave_one",
                        "protected_attribute": True,
                        "codebook": {"real_value_labels": {"1": "Female", "2": "Male"}},
                    }
                ]
                + [
                    {"name": code, "label": STEMS[code], "type": "ordinal", "wave": "wave_one"}
                    for code in ITEMS
                ]
            },
        },
    }


def _activate(tmp_path: Path):
    folder = tmp_path / "run_reg_dir"
    folder.mkdir(parents=True, exist_ok=True)
    reg_bytes = yaml.safe_dump(_registry(), sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(reg_bytes)
    rec = {
        "path": "registry.yaml",
        "sha256": registry_resolver.sha256_of(reg_bytes),
        "source": str(folder / "registry.yaml"),
    }
    return registry_resolver.activated(folder, rec)


def _results(
    *,
    n_dropped_missing_group: int = 5,
    n_analyzed: int = 4185,
    dif_dr2s: tuple[float, ...] = (0.00004, 0.0007, 0.0015, 0.0003, 0.0014, 0.003618),
    num_srmr: float = 0.043,
    step1_dcfi: float = -0.0002,
    step2_dcfi: float = 0.00001,
    step1_drmsea: float = -0.015,
    step2_drmsea: float = -0.024,
    estimator: str = "WLSMV",
) -> dict:
    step0 = {
        "step": "configural",
        "fit": {"cfi": 0.994, "tli": 0.990, "rmsea": 0.149, "srmr": 0.055},
        "converged": True,
        "holds": True,
    }
    step1 = {
        "step": "metric",
        "fit": {"cfi": 0.994, "tli": 0.992, "rmsea": 0.134, "srmr": 0.056},
        "delta_cfi": step1_dcfi,
        "delta_rmsea": step1_drmsea,
        "converged": True,
        "holds": True,
    }
    step2 = {
        "step": "scalar",
        "fit": {"cfi": 0.994, "tli": 0.995, "rmsea": 0.110, "srmr": 0.055},
        "delta_cfi": step2_dcfi,
        "delta_rmsea": step2_drmsea,
        "converged": True,
        "holds": True,
    }
    dif_items = [
        {
            "item": code,
            "delta_pseudo_r2": float(dif_dr2s[idx]),
            "p_overall": 0.0004 if idx == 5 else 0.25,
            "flagged": False,
        }
        for idx, code in enumerate(ITEMS)
    ]
    return {
        "measurement_results": {
            "invariance_rule": {
                "thresholds": {"configural_cfi": 0.90, "delta_cfi": -0.01, "delta_rmsea": 0.015}
            },
            "P1_ctt": {
                "cronbach_alpha": 0.921,
                "items": [
                    {
                        "item": code,
                        "item_label": STEMS[code],
                        "response_distribution": {"1": 20.0, "2": 35.0, "3": 30.0, "4": 15.0},
                    }
                    for code in ITEMS
                ],
            },
            "P2_omega": {"omega_total": 0.951},
            "P3_cfa": {
                "estimator": estimator,
                "missing": "pairwise",
                "fit": {"cfi": 0.995, "tli": 0.991, "rmsea": 0.146, "srmr": 0.053},
                "fit_rule": {
                    "overall_pass": False,
                    "rmsea_pass": False,
                    "thresholds": {"cfi": 0.95, "tli": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08},
                },
                "loadings": [
                    {"item": code, "est_std": 0.844 + 0.01 * idx, "se": 0.005}
                    for idx, code in enumerate(ITEMS)
                ],
            },
            "P3_cfa_numeric_sensitivity": {
                "estimator": "MLR",
                "missing": "fiml",
                "fit": {"cfi": 0.922, "tli": 0.870, "rmsea": 0.168, "srmr": num_srmr},
                "fit_rule": {
                    "overall_pass": False,
                    "thresholds": {"cfi": 0.95, "tli": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08},
                },
                "loadings": [
                    {"item": code, "est_std": 0.785 + 0.01 * idx, "se": 0.008}
                    for idx, code in enumerate(ITEMS)
                ],
            },
            "P4_grm": {
                "n_grid_points": 25,
                "theta_grid": list(THETA),
                "test_information": list(INFO),
                "params": [
                    {"item": code, "a": 2.1 + 0.1 * idx, "b": [-1.1, 0.0, 1.2]}
                    for idx, code in enumerate(ITEMS)
                ],
            },
            "P5_dif": {
                "GRP_GENDER": {
                    "method": "available_rest_mean",
                    "n": 4177,
                    "rule": {"thresholds": {"p_overall": 0.01, "delta_pseudo_r2": 0.02, "delta_pseudo_r2_large": 0.05}},
                    "effect_size_thresholds": {"negligible_max": 0.02},
                    "items": dif_items,
                }
            },
            "P6_invariance": {
                "GRP_GENDER": {
                    "estimator": estimator,
                    "n_analyzed": n_analyzed,
                    "n_dropped_missing_group": n_dropped_missing_group,
                    "steps": [step0, step1, step2],
                    "steps_by_name": {
                        "configural": dict(step0),
                        "metric": dict(step1),
                        "scalar": dict(step2),
                    },
                }
            },
        }
    }


def _setup_out_dir(tmp_path: Path, results: dict, *, spec_rq: str | None = None) -> tuple[Path, dict, str]:
    out = tmp_path / "run_out"
    out.mkdir(parents=True, exist_ok=True)
    dr = {"dataset": "gen_mathanx_demo", "analytic_n": 4190}
    spec = {
        "dataset": "gen_mathanx_demo",
        "scale_name": "Mathematics Anxiety",
        "factor_model": "MATHANX =~ " + " + ".join(ITEMS),
        "grouping_vars": ["GRP_GENDER"],
        "research_question": spec_rq
        or (
            "Among students administered the scale (ANX_Q01\u2013ANX_Q06), "
            "(1) what is the reliability, (2) does a one-factor model fit, "
            "(3) where is precision highest, and (4) does the scale function "
            "equivalently for female and male students \u2014 i.e., does the "
            "configural \u2192 metric \u2192 scalar invariance ladder hold, and "
            "are any items flagged for differential item functioning by gender "
            "under the pre-registered effect-size rule?"
        ),
    }
    (out / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (out / "data_report.json").write_text(json.dumps(dr), encoding="utf-8")
    (out / "research_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    inv = numbers.inventory(results, dr)
    ntex = numbers.render_macros(inv)
    (out / "numbers.tex").write_text(ntex, encoding="utf-8")
    tables_dir = out / "tables"
    tables_dir.mkdir(exist_ok=True)
    (tables_dir / "psy_tab2_fit.tex").write_text(
        "\\begin{table}\\caption{Fit}\\label{tab:psy_tab2_fit}\n"
        "\\begin{tabular}{lcccc}\\toprule\n"
        "Model & CFI & TLI & RMSEA & SRMR \\\\\\midrule\n"
        "Ordinal CFA (WLSMV) & .995 & .991 & .146 & .053 \\\\\n"
        "MLR numeric sensitivity & .922 & .870 & .168 & .043 \\\\\n"
        "\\bottomrule\\end{tabular}\\end{table}\n",
        encoding="utf-8",
    )
    (tables_dir / "psy_tab4_dif.tex").write_text(
        "\\begin{table}\\caption{DIF}\\label{tab:psy_tab4_dif}\n"
        "\\begin{tabular}{lccc}\\toprule\n"
        "Item & Delta R2 & p & Flag \\\\\\midrule\n"
        "Worry about difficulty & .0000 & .828 & No \\\\\n"
        "\\bottomrule\\end{tabular}\\end{table}\n",
        encoding="utf-8",
    )
    return out, dr, ntex


# ---------------------------------------------------------------------------
# Hygiene self-check
# ---------------------------------------------------------------------------


def test_b68_file_hygiene() -> None:
    raw_bytes = Path(__file__).read_bytes()
    text = raw_bytes.decode("ascii")
    assert "\t" not in text
    assert "/" + "Users/" not in text
    assert re.search(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b", text) is None


# ---------------------------------------------------------------------------
# B68-1 (+ M2, S1): RQ parenthetical citation trim & sanitized stub restore
# ---------------------------------------------------------------------------


def test_b68_1_citations_trims_rq_parenthetical_in_introduction_when_active(tmp_path: Path) -> None:
    tex = (
        "\\begin{document}\n"
        "\\section{Introduction and Rationale}\n"
        "\\subsection{Research Questions}\\label{sec:rqs}\n"
        "RQ1. Does the scale hold across gender \\parencite{seed_chen2007}?\n\n"
        "RQ4.\nDoes the scale function equivalently across student gender under the "
        "fit-change cutoffs \\parencite{seed_chen2007}, and is any item flagged?\n\n"
        "\\textbf{RQ5 (invariance).} Does strict invariance hold across groups "
        "\\parencite{seed_chen2007}?\n\n"
        "\\subsection{Hypotheses (\\emph{Confirmatory})}\n"
        "H1. Does scalar invariance hold across student groups \\parencite{seed_chen2007}?\n\n"
        "RQ4 (cf. Section 2.1) motivates the subgroup comparison \\parencite{seed_chen2007}.\n"
        "\\end{document}\n"
    )
    # Without active registry: Introduction sentence is deleted as before (pins_68 parity).
    hw_out, hw_rec = citations.remove_citations_by_sentence(
        tex, ["seed_chen2007"], reason="unsupported", method_section="Method"
    )
    assert len(hw_rec["deleted"]) == 5
    assert hw_rec["trimmed_method_sentence"] == []
    assert "Does the scale function equivalently" not in hw_out

    # With active generated registry: \subsection\label\nRQ1., soft-wrapped RQ4.\nDoes...,
    # \textbf{RQ5 (invariance).}, and nested-brace heading \nH1. keep their words,
    # whereas narrative "RQ4 (cf. Section 2.1) motivates..." (no label ./:) is deleted as prose!
    with _activate(tmp_path):
        gen_out, gen_rec = citations.remove_citations_by_sentence(
            tex, ["seed_chen2007"], reason="unsupported", method_section="Method"
        )
    assert len(gen_rec["deleted"]) == 1
    assert len(gen_rec["trimmed_method_sentence"]) == 4
    assert "seed_chen2007" not in gen_out
    assert "\\subsection{Research Questions}\\label{sec:rqs}\nRQ1. Does the scale hold across gender?" in gen_out
    assert "RQ4.\nDoes the scale function equivalently across student gender under the fit-change cutoffs, and is any item flagged?" in gen_out
    assert "\\textbf{RQ5 (invariance).} Does strict invariance hold across groups?" in gen_out
    assert "\\subsection{Hypotheses (\\emph{Confirmatory})}\nH1. Does scalar invariance hold across student groups?" in gen_out
    assert "motivates the subgroup comparison" not in gen_out


def test_b68_1_orphan_rq_stub_sanitizes_jargon_unicode_codes_and_nonfinite(tmp_path: Path) -> None:
    res = _results()
    spec_lettered = (
        "Among students, (a) what is reliability, (b) does CFA hold, "
        "(c) non-finite fragment about registry thresholds (P4), and "
        "(d) does invariance hold across gender (GRP_GENDER, Female/Male) "
        "(P5, P6) with p_overall < .01 and \u0394R\u00b2 \u2265 .02 under the "
        "pre-registered registry rule?"
    )
    out, dr, ntex = _setup_out_dir(tmp_path, res, spec_rq=spec_lettered)
    stub_tex = (
        "\\begin{document}\n"
        "\\section{Introduction}\n"
        "Prior paragraph ends cleanly.\n\n"
        "RQ3 (calibration).\n\n"
        "\\textbf{RQ4.}\n\n"
        "The study proceeds in order.\n"
        "\\end{document}\n"
    )
    # Twin check: inactive registry leaves stub untouched and emits 0 B68 conflicts.
    hw_rep, hw_rec = prose_checks.repair_reader_prose_artifacts(stub_tex, output_dir=str(out), results=res)
    assert hw_rep == stub_tex
    assert hw_rec["by_kind"].get("orphaned_rq_stub", 0) == 0
    assert released_facts.claim_number_conflict_findings(stub_tex, ntex, (), res, data_report=dr, output_dir=str(out)) == []

    with _activate(tmp_path):
        pre_c = released_facts.claim_number_conflict_findings(
            stub_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre_c) == 2
        assert pre_c[0]["where"] == "paper.tex L5"
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            stub_tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["orphaned_rq_stub"] == 2
        # Paragraph break \n\n before unbraced RQ3 is strictly preserved!
        assert "Prior paragraph ends cleanly.\n\nRQ3 (calibration). How do the items" in rep_tex
        assert "\n\n\\textbf{RQ4.} Does invariance hold" in rep_tex
        assert "pre-registered" not in rep_tex
        assert "registry" not in rep_tex.lower()
        assert "GRP_GENDER" not in rep_tex
        assert "p_overall" not in rep_tex
        assert "(P5" not in rep_tex
        assert "$\\Delta R^2$" in rep_tex
        assert "$\\geq$" in rep_tex
        assert prose_checks.pipeline_vocabulary_findings(rep_tex, [rep_tex]) == []
        assert manuscript_checks.check_jargon(rep_tex, [rep_tex]) == []
        assert manuscript_checks.check_variable_names(rep_tex, [], out) == []
        post_c = released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert post_c == []


# ---------------------------------------------------------------------------
# B68-2 (+ M1): Display and inline lavaan math raw-code check and repair
# ---------------------------------------------------------------------------


def test_b68_2_display_and_inline_lavaan_math_raw_codes_checked_and_repaired(tmp_path: Path) -> None:
    res = _results(estimator="WLSMV")
    out, _dr, _ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\begin{document}\n"
        "\\section{Method}\n"
        "\\subsection{Confirmatory Factor Analysis}\n"
        "The hypothesized model is:\n"
        "\\begin{displaymath}\n"
        "\\text{MATHANX} =~ \\text{ANX\\_Q01} + \\text{ANX\\_Q02} + \\text{ANX\\_Q03} "
        "+ \\text{ANX\\_Q04} + \\text{ANX\\_Q05} + \\text{ANX\\_Q06}.\n"
        "\\end{displaymath}\n"
        "In compact form, for latent $\\theta$, we specify $\\mathrm{MATHANX} = \\sim \\text{Q01} + \\text{Q02} + \\text{Q03}$, "
        "with standard fit indices ($\\Delta \\text{CFI}$, $\\chi^2$, $\\Phi$).\n"
        "\\end{document}\n"
    )
    # Inactive registry: math spans stay blanked for hand-written parity.
    assert manuscript_checks.check_variable_names(tex, [], out) == []

    with _activate(tmp_path):
        pre_vn = manuscript_checks.check_variable_names(tex, [], out)
        # 7 raw codes in displaymath (MATHANX + 6 ANX_Q01..06) + 1 MATHANX in inline math = 8 hits;
        # standard TeX commands (\theta, \Delta, \chi, \Phi, CFI) produce 0 false positives.
        assert len(pre_vn) == 8
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["lavaan_displaymath_raw_codes"] == 2
        assert "MATHANX" not in rep_tex
        assert "ANX_Q01" not in rep_tex and "ANX\\_Q01" not in rep_tex
        assert "y_{ij}^{*} = \\lambda_j \\eta_i + \\varepsilon_{ij}." in rep_tex
        assert "for latent $\\theta$, we specify $y_{ij}^{*} = \\lambda_j \\eta_i + \\varepsilon_{ij}$, with standard" in rep_tex
        assert manuscript_checks.check_variable_names(rep_tex, [], out) == []
        rep_body = rep_tex.split("\\begin{document}\n", 1)[1].rsplit("\n\\end{document}", 1)[0]
        assert manuscript_linter.lint_writer_subset(rep_body) == []

    # Numeric MLR estimator uses observed-indicator intercept form y_{ij} = \nu_j + ...
    res_mlr = _results(estimator="MLR")
    out_mlr, _, _ = _setup_out_dir(tmp_path / "mlr", res_mlr)
    with _activate(tmp_path):
        rep_mlr, _ = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out_mlr), results=res_mlr
        )
        assert "y_{ij} = \\nu_j + \\lambda_j \\eta_i + \\varepsilon_{ij}." in rep_mlr


# ---------------------------------------------------------------------------
# B68-3a & B68-3b (+ M4, C1): psy_tab4_dif uniform p & psy_tab2_fit ladder
# ---------------------------------------------------------------------------


def test_b68_3a_dif_uniform_p_claims_and_contrastive_denial_guard(tmp_path: Path) -> None:
    res = _results()
    out, dr, ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\begin{document}\n"
        "All six items are reported with their overall p-value, their uniform and non-uniform p-values, "
        "and their pseudo-$R^2$ change, flagged or not.\n\n"
        "All six items list their overall p-value, their uniform and non-uniform p-values, "
        "their pseudo-$R^2$ change, and their flag status.\n\n"
        "Flagged or not, Table~\\ref{tab:psy_tab4_dif} reports the overall, uniform, and non-uniform p-values "
        "and the McFadden change in pseudo-$R^2$ for every item.\n\n"
        "With no item flagged, Table~\\ref{tab:psy_tab4_dif} prints the uniform or non-uniform p-values for every item.\n\n"
        "For every item, the uniform/non-uniform p-values are reported in Table~\\ref{tab:psy_tab4_dif}.\n\n"
        "Each row in Table~\\ref{tab:psy_tab4_dif} reports the item's uniform and non-uniform p-values.\n\n"
        "For every item, item-level uniform and non-uniform p-values are reported in Table~\\ref{tab:psy_tab4_dif}.\n\n"
        "For every item, both the uniform and non-uniform p-values are reported in Table~\\ref{tab:psy_tab4_dif}.\n\n"
        "Table~\\ref{tab:psy_tab4_dif} reports separate overall, uniform, and non-uniform p-values.\n\n"
        "Table~\\ref{tab:psy_tab4_dif} prints the overall p-value and flag rather than separate "
        "uniform and non-uniform p-values.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre) == 9
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["dif_unreported_uniform_p"] == 9
        assert "reported with their overall p-value and their pseudo-$R^2$ change, flagged or not." in rep_tex
        assert "list their overall p-value, their pseudo-$R^2$ change, and their flag status." in rep_tex
        assert "Flagged or not, Table~\\ref{tab:psy_tab4_dif} reports the overall p-values and the McFadden change in pseudo-$R^2$" in rep_tex
        assert "With no item flagged, Table~\\ref{tab:psy_tab4_dif} prints the overall DIF p-values for every item." in rep_tex
        assert "For every item, the overall p-values are reported in Table~\\ref{tab:psy_tab4_dif}." in rep_tex
        assert "Each row in Table~\\ref{tab:psy_tab4_dif} reports the item's overall p-values." in rep_tex
        assert "For every item, item-level overall p-values are reported in Table~\\ref{tab:psy_tab4_dif}." in rep_tex
        assert "the item's the overall" not in rep_tex
        assert "item-level the overall" not in rep_tex
        assert "both the overall" not in rep_tex
        assert "Table~\\ref{tab:psy_tab4_dif} reports overall p-values." in rep_tex
        # Contrastive denial sentence untouched!
        assert "rather than separate uniform and non-uniform p-values." in rep_tex
        post = released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert post == []


def test_b68_3b_tab2_invariance_ladder_three_item_and_two_item_shapes(tmp_path: Path) -> None:
    res = _results()
    out, dr, ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\begin{document}\n"
        "Table~\\ref{tab:psy_tab2_fit} reports the fit statistics for the ordinal model, "
        "the numeric-scored sensitivity model, and each step of the invariance ladder.\n\n"
        "Table~\\ref{tab:psy_tab2_fit} summarizes the single-group fit statistics and "
        "the configural, metric, and scalar steps of the measurement invariance ladder.\n\n"
        "In Table~\\ref{tab:psy_tab2_fit}, we summarize the single-group fit statistics, "
        "and each step of the invariance ladder.\n\n"
        "Table~\\ref{tab:psy_tab2_fit} reports fit statistics for the ordinal model, "
        "for the numeric model, and for each step of the invariance ladder.\n\n"
        "Table~\\ref{tab:psy_tab2_fit} reports the fit statistics for each step of the invariance ladder.\n\n"
        "Table~\\ref{tab:psy_tab2_fit} reports the single-group CFA fit statistics, "
        "whereas a separate table evaluates each step of the invariance ladder.\n\n"
        "Table~\\ref{tab:psy_tab2_fit} reports the single-group CFA models; "
        "the multi-group analysis tests each step of the invariance ladder.\n\n"
        "Table~\\ref{tab:psy_tab0_invariance} reports each step of the invariance ladder.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre) == 5
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["tab2_invariance_ladder_claim"] == 5
        assert (
            "Table~\\ref{tab:psy_tab2_fit} reports the fit statistics for the ordinal model "
            "and the numeric-scored sensitivity model."
        ) in rep_tex
        assert "Table~\\ref{tab:psy_tab2_fit} summarizes the single-group fit statistics." in rep_tex
        assert "In Table~\\ref{tab:psy_tab2_fit}, we summarize the single-group fit statistics." in rep_tex
        assert "Table~\\ref{tab:psy_tab2_fit} reports fit statistics for the ordinal model and for the numeric model." in rep_tex
        assert "Table~\\ref{tab:psy_tab2_fit} reports the fit statistics for the single-group CFA models." in rep_tex
        assert "whereas a separate table evaluates each step of the invariance ladder." in rep_tex
        assert "the multi-group analysis tests each step of the invariance ladder." in rep_tex
        assert "Table~\\ref{tab:psy_tab0_invariance} reports each step of the invariance ladder." in rep_tex
        assert released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        ) == []


# ---------------------------------------------------------------------------
# B68-4 (+ M4): GRM "for each item" promise vs full per-item citation control
# ---------------------------------------------------------------------------


def test_b68_4_grm_per_item_promise_and_full_citation_negative_control(tmp_path: Path) -> None:
    res = _results()
    out, dr, ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\begin{document}\n"
        "We report the discrimination and threshold parameters for each item, "
        "and discriminations run from \\val{" + MR + ".P4_grm.params.3.a} to "
        "\\val{" + MR + ".P4_grm.params.2.a}.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre) == 1
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["grm_per_item_promise"] == 1
        assert "We report the range of discrimination and threshold parameters across the items," in rep_tex
        assert released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        ) == []

        # Negative control: all 6 items' .a parameters cited -> promise is fulfilled!
        all_cited = tex.replace(
            "\\end{document}",
            " ".join(f"\\val{{{MR}.P4_grm.params.{i}.a}}" for i in range(6)) + "\n\\end{document}",
        )
        assert released_facts.claim_number_conflict_findings(
            all_cited, ntex, (), res, data_report=dr, output_dir=str(out)
        ) == []


# ---------------------------------------------------------------------------
# B68-5 (+ M3): analytic_n non-missing gender claim & clean comma spacing
# ---------------------------------------------------------------------------


def test_b68_5_analytic_n_nonmissing_gender_and_comma_spacing(tmp_path: Path) -> None:
    res = _results(n_dropped_missing_group=5, n_analyzed=4185)
    out, dr, ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\begin{document}\n"
        "The analytic sample for the measurement models is the \\val{data_report.analytic_n} "
        "students who have at least one observed response to the six mathematics anxiety items "
        "and a non-missing value on the gender variable used for the invariance and "
        "differential item functioning (DIF) analyses.\n\n"
        "The analytic sample is the \\val{data_report.analytic_n} students with item responses "
        "and a non-missing gender code.\n\n"
        "The analytic sample is the \\val{data_report.analytic_n} students with item responses "
        "and a non-missing gender variable for the invariance and DIF analyses.\n\n"
        "The analytic sample is the \\val{data_report.analytic_n} students with item responses "
        "and a non-missing gender indicator required for the multi-group models.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre) == 4
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["analytic_n_nonmissing_group"] == 4
        assert "items , whereas" not in rep_tex
        assert ",, whereas" not in rep_tex
        assert "value on gender code" not in rep_tex
        assert "subgroup analyses for the" not in rep_tex
        assert "subgroup analyses required for" not in rep_tex
        assert (
            "six mathematics anxiety items, whereas a non-missing value on the gender variable "
            "is required only for the invariance and differential item functioning (DIF) analyses."
        ) in rep_tex
        assert (
            "students with item responses, whereas a non-missing gender code "
            "is required only for the subgroup analyses."
        ) in rep_tex
        assert (
            "students with item responses, whereas a non-missing gender variable "
            "is required only for the invariance and DIF analyses."
        ) in rep_tex
        assert (
            "students with item responses, whereas a non-missing gender indicator "
            "is required only for the multi-group models."
        ) in rep_tex
        assert released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        ) == []

    # Negative control: 0 missing group records dropped -> claim holds!
    res_zero = _results(n_dropped_missing_group=0, n_analyzed=4190)
    out_zero, dr_z, ntex_z = _setup_out_dir(tmp_path / "zero", res_zero)
    with _activate(tmp_path):
        assert released_facts.claim_number_conflict_findings(
            tex, ntex_z, (), res_zero, data_report=dr_z, output_dir=str(out_zero)
        ) == []


# ---------------------------------------------------------------------------
# B68-6 (+ S3): "largest CFI/RMSEA change" step binding & steps_by_name alias
# ---------------------------------------------------------------------------


def test_b68_6_largest_delta_step_binding_and_steps_by_name(tmp_path: Path) -> None:
    res = _results(step1_dcfi=-0.0002, step2_dcfi=0.00001, step1_drmsea=-0.015, step2_drmsea=-0.024)
    out, dr, ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\abstract{Scalar invariance held: the largest CFI change was "
        f"\\val{{{MR}.P6_invariance.GRP_GENDER.steps.2.delta_cfi}} and the largest RMSEA change "
        f"\\val{{{MR}.P6_invariance.GRP_GENDER.steps.1.delta_rmsea}}, both inside the rule.}}\n"
        "\\begin{document}\n"
        "Across steps, the largest change in CFI was "
        f"\\val{{{MR}.P6_invariance.GRP_GENDER.steps_by_name.scalar.delta_cfi}}. "
        "At the scalar step, the largest CFI change at scalar was "
        f"\\val{{{MR}.P6_invariance.GRP_GENDER.steps.2.delta_cfi}}.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre) == 3
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["invariance_largest_delta_step"] == 3
        assert f"the largest CFI change was \\val{{{MR}.P6_invariance.GRP_GENDER.steps.1.delta_cfi}}" in rep_tex
        assert f"and the largest RMSEA change \\val{{{MR}.P6_invariance.GRP_GENDER.steps.2.delta_rmsea}}" in rep_tex
        assert f"the largest change in CFI was \\val{{{MR}.P6_invariance.GRP_GENDER.steps_by_name.metric.delta_cfi}}" in rep_tex
        # Explicit step name ("at scalar") is untouched!
        assert f"at scalar was \\val{{{MR}.P6_invariance.GRP_GENDER.steps.2.delta_cfi}}" in rep_tex
        assert numbers.abstract_bare_numeral_findings(rep_tex) == []
        assert released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        ) == []

    # Should 1: exact |delta| tie across two steps is skipped cleanly by both detector and repair.
    res_tie = _results(step1_dcfi=-0.0020, step2_dcfi=0.0020)
    res_tie["measurement_results"]["P6_invariance"]["GRP_GENDER"]["steps"].append(
        {"step": "strict", "fit": {"cfi": 0.994, "tli": 0.995, "rmsea": 0.110, "srmr": 0.055}, "delta_cfi": -0.0005, "delta_rmsea": -0.001, "converged": True, "holds": True}
    )
    out_t, dr_t, ntex_t = _setup_out_dir(tmp_path / "tie", res_tie)
    tie_tex = f"\\begin{{document}}\nThe largest CFI change was \\val{{{MR}.P6_invariance.GRP_GENDER.steps.3.delta_cfi}}.\n\\end{{document}}\n"
    with _activate(tmp_path):
        assert released_facts.claim_number_conflict_findings(
            tie_tex, ntex_t, (), res_tie, data_report=dr_t, output_dir=str(out_t)
        ) == []


# ---------------------------------------------------------------------------
# B68-7a..d (+ M5, S2): numeric every index, DIF OOM, shrink from, reverse theta
# ---------------------------------------------------------------------------


def test_b68_7_sensitivity_dif_and_grm_polarity_repairs(tmp_path: Path) -> None:
    res = _results()
    out, dr, ntex = _setup_out_dir(tmp_path, res)
    tex = (
        "\\begin{document}\n"
        # Indefinite general statement (r121 L195) -- MUST NOT fire!
        "A study that reports only the continuous-scored fit may conclude that a scale "
        "fits poorly on every index, while ordinal fit passes most.\n\n"
        # Counterfactual supposition & ordinal second-clause -- MUST NOT fire!
        "Even if the numeric MLR model showed that the scale fits poorly on every index, "
        "invariance answers a separate question.\n\n"
        "Under continuous MLR scoring the model fails three indices, whereas under ordinal "
        "scoring the model fits poorly on every index.\n\n"
        # Definite claim about this study's numeric fit (r121 L525 + direct NP) -- MUST mend!
        "A study reporting only the numeric fit would conclude that the scale fits poorly "
        "on every index, whereas one reporting only the ordinal fit would conclude that "
        "it fits well on three of four.\n\n"
        "The numeric model fits poorly on every index.\n\n"
        # DIF OOM: item 0 is 500x below .02 (valid!), whereas max item 5 is 5.53x (false!) + sentence-initial!
        f"The difficulty item has a pseudo-$R^2$ change of \\val{{{MR}.P5_dif.GRP_GENDER.items.0.delta_pseudo_r2}}, "
        "more than an order of magnitude below the flagging threshold.\n\n"
        f"The largest change in pseudo-$R^2$ is \\val{{{MR}.P5_dif.GRP_GENDER.items.5.delta_pseudo_r2}}, "
        "more than an order of magnitude below the flagging threshold.\n\n"
        "Nearly an order of magnitude below the flagging threshold, the largest DIF pseudo-$R^2$ is negligible.\n\n"
        # Shrink from numeric range (r121 L523 + comma-less Could 1)
        "The loadings shrink uniformly, from a range of "
        f"\\val{{{MR}.P3_cfa_numeric_sensitivity.loadings.0.est_std}} to "
        f"\\val{{{MR}.P3_cfa_numeric_sensitivity.loadings.5.est_std}}.\n\n"
        "The loadings shrink uniformly from a range of "
        f"\\val{{{MR}.P3_cfa_numeric_sensitivity.loadings.0.est_std}} to "
        f"\\val{{{MR}.P3_cfa_numeric_sensitivity.loadings.5.est_std}}.\n\n"
        # Reverse-theta polarity stated in Measures + ambiguous continuum tail + valid distribution control!
        "Higher values correspond to greater disagreement, that is, lower mathematics anxiety.\n\n"
        "A counselor who uses the six items to screen for severe mathematics anxiety at the "
        "high end of the continuum will misclassify more students. The same asymmetry applies "
        "to the low end: students who report almost no anxiety are measured with less precision.\n\n"
        "Screen for severe mathematics anxiety at the high end of the $\\theta$ continuum.\n\n"
        "Screen for severe mathematics anxiety at the high end of the anxiety distribution.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, (), res, data_report=dr, output_dir=str(out)
        )
        assert len(pre) == 8
        rep_tex, rep_rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out), results=res
        )
        assert rep_rec["by_kind"]["cfa_numeric_every_index"] == 2
        assert rep_rec["by_kind"]["dif_order_of_magnitude"] == 2
        assert rep_rec["by_kind"]["cfa_shrink_from_range"] == 2
        assert rep_rec["by_kind"]["grm_reverse_theta_polarity"] == 2
        # Indefinite L195, counterfactual "Even if", and ordinal second clause untouched:
        assert "may conclude that a scale fits poorly on every index" in rep_tex
        assert "Even if the numeric MLR model showed that the scale fits poorly on every index" in rep_tex
        assert "whereas under ordinal scoring the model fits poorly on every index." in rep_tex
        # Definite L525 and direct modified NP mended:
        assert "would conclude that the scale fits poorly on three of the four indices" in rep_tex
        assert "The numeric model fits poorly on three of the four indices." in rep_tex
        # Item 0 (>10x) untouched; max item 5 (5.53x) and sentence-initial mended cleanly:
        assert f"\\val{{{MR}.P5_dif.GRP_GENDER.items.0.delta_pseudo_r2}}, more than an order of magnitude below" in rep_tex
        assert "more than well below" not in rep_tex
        assert f"\\val{{{MR}.P5_dif.GRP_GENDER.items.5.delta_pseudo_r2}}, well below the flagging threshold." in rep_tex
        assert "Well below the flagging threshold, the largest DIF pseudo-$R^2$ is negligible." in rep_tex
        # Shrink from range (with and without comma) mended:
        assert rep_tex.count(
            "The loadings shrink uniformly to a range of "
            f"\\val{{{MR}.P3_cfa_numeric_sensitivity.loadings.0.est_std}} to "
            f"\\val{{{MR}.P3_cfa_numeric_sensitivity.loadings.5.est_std}}."
        ) == 2
        # Reverse-theta polarity mended without double-of, and valid distribution sentence untouched:
        assert "severe mathematics anxiety in the upper tail of the anxiety distribution will" in rep_tex
        assert "applies to the low-anxiety end: students who report almost no anxiety" in rep_tex
        assert "Screen for severe mathematics anxiety in the upper tail of the anxiety distribution.\n\n" in rep_tex
        assert "of the anxiety distribution of the" not in rep_tex
        assert "Screen for severe mathematics anxiety at the high end of the anxiety distribution." in rep_tex
        assert released_facts.claim_number_conflict_findings(
            rep_tex, ntex, (), res, data_report=dr, output_dir=str(out)
        ) == []

    # Also check 1.0 < ratio <= 1.5 DIF OOM detection & repair (M5 blind-spot guard):
    res_close = _results(dif_dr2s=(0.001, 0.001, 0.001, 0.001, 0.001, 0.015))
    out_c, dr_c, ntex_c = _setup_out_dir(tmp_path / "close", res_close)
    close_tex = (
        "\\begin{document}\n"
        "The largest McFadden $\\Delta R^2$ sits an order of magnitude below the flagging threshold.\n"
        "\\end{document}\n"
    )
    with _activate(tmp_path):
        pre_close = released_facts.claim_number_conflict_findings(
            close_tex, ntex_c, (), res_close, data_report=dr_c, output_dir=str(out_c)
        )
        assert len(pre_close) == 1
        rep_close, _ = prose_checks.repair_reader_prose_artifacts(
            close_tex, output_dir=str(out_c), results=res_close
        )
        assert "sits below the flagging threshold." in rep_close


# ---------------------------------------------------------------------------
# Commit 3 (+ C2): Writer psychometrics prompt guidance
# ---------------------------------------------------------------------------


def test_b68_commit3_writer_psychometrics_guidance(tmp_path: Path) -> None:
    raw = yaml.safe_load(
        (ROOT / "agent_prompts" / "writer_psychometrics.yaml").read_text(encoding="utf-8")
    )["system_prompt"]
    assert len(dataset_texts.GENERATED_RUN_SUBSTITUTIONS["prompt:writer_psychometrics.yaml"]) == 4
    with _activate(tmp_path):
        sub = dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw, "gen_mathanx_demo")
    sub_norm = re.sub(r"\s+", " ", sub)
    assert "=~" in sub_norm
    assert "n_dropped_missing_group" in sub_norm
    assert "psy_tab2_fit" in sub_norm
    assert "absolute magnitude" in sub_norm
    assert "order of magnitude" in sub_norm
    assert not re.search(r"4-point", sub, re.IGNORECASE)
    assert re.search(r"\bp1[ij]\b", sub, re.IGNORECASE) is None
    assert dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw, "hsls09_public") == raw
