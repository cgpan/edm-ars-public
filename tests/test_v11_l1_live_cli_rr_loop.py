"""QMARS v11.1.0 Milestone L1 Tests: Live Subscription CLI (`CLAUDE_BACKEND=cli`) 3-Referee
Adversarial `R&R` Engine, AST-Protected Surgical LaTeX Section Rewriter, `--text-mode` Falsifier,
and `RESPONSE_TO_REVIEWERS.pdf` Compiler (`0` raw hardcoded result numerals, `billed_cost_usd == 0.0`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from qmars.kernel.llm import UnifiedLLMRouter
from qmars.provenance_dag import verify_pipeline_bundle
from qmars.rr_loop import (
    run_adversarial_rr_revision,
    sanitize_and_validate_surgical_section,
    split_latex_top_sections,
)
from src.research.llm_router import Phase2BudgetTracker
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.venue_parity import find_math_escaping_corruptions

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_l1_split_latex_top_sections_exact_roundtrip_and_slugs() -> None:
    sample_tex = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\begin{abstract}\nAbstract text.\n\\end{abstract}\n\n"
        "\\section{Introduction and Motivating Problem}\\label{sec:intro}\n"
        "Intro body.\n\n"
        "\\section{Statistical Model and Estimands}\\label{sec:theory}\n"
        "Theory body with $Y_{ij} = a_j + \\tau_j T_{ij}$.\n\n"
        "\\section{Simulation Design}\\label{sec:methods}\n"
        "Methods body.\n\n"
        "\\section{Simulation Results}\\label{sec:results}\n"
        "Results body.\n\\input{tables/sim_tab1_performance.tex}\n\n"
        "\\section{Discussion and Practical Guidance}\\label{sec:discussion}\n"
        "Discussion body.\n\n"
        "\\appendix\n\\section{Full Grid}\nAppendix body.\n\\end{document}\n"
    )
    head, sections, tail = split_latex_top_sections(sample_tex)
    assert [s.slug for s in sections] == [
        "introduction",
        "theory",
        "methods",
        "results",
        "discussion",
    ]
    reassembled = head + "".join(s.full_text() for s in sections) + tail
    assert reassembled == sample_tex


def test_l1_surgical_rewriter_enforces_zero_raw_numerals_macro_validity_and_ast_math() -> None:
    orig_body = (
        "The model sets $Y_{ij} = a_j + 0.5 X_{ij} + \\varepsilon_{ij}$ across $\\rho \\in \\{0, 0.5, 0.9\\}$.\n"
        "Arm B covered at \\val{results.simulation_cells.null_baseline.arm_b_reml_eb.coverage} "
        "\\citep{bates2015fitting}.\n"
        "\\input{tables/sim_tab1_performance.tex}\n"
        "\\begin{figure}[t]\n\\includegraphics[width=0.88\\textwidth]{figures/sim_fig1_performance.pdf}\n"
        "\\caption{Coverage plot.}\\label{fig:sim_fig1_performance}\n\\end{figure}\n"
    )
    valid_macros = {
        "results.simulation_cells.null_baseline.arm_b_reml_eb.coverage": "0.952",
        "results.simulation_cells.null_baseline.arm_b_reml_eb.coverage_mcse": "0.005",
    }
    valid_bibs = {"bates2015fitting", "pustejovsky2018small"}

    # 1. Raw hardcoded result decimal (0.952) -> REJECTED!
    ok_raw, _, errs_raw = sanitize_and_validate_surgical_section(
        orig_body=orig_body,
        candidate_body=(
            "The model sets $Y_{ij} = a_j + 0.5 X_{ij} + \\varepsilon_{ij}$.\n"
            "Arm B covered at 0.952 with MCSE 0.005 \\citep{bates2015fitting}.\n"
            "\\input{tables/sim_tab1_performance.tex}\n"
            "\\begin{figure}[t]\n\\includegraphics[width=0.88\\textwidth]{figures/sim_fig1_performance.pdf}\n"
            "\\caption{Coverage plot.}\\label{fig:sim_fig1_performance}\n\\end{figure}\n"
        ),
        section_title="Simulation Results",
        valid_macros=valid_macros,
        valid_bib_keys=valid_bibs,
    )
    assert ok_raw is False
    assert any("RAW_HARDCODED_NUMERALS_FORBIDDEN" in e for e in errs_raw)

    # 2. Unknown \val{} macro -> REJECTED!
    ok_unk, _, errs_unk = sanitize_and_validate_surgical_section(
        orig_body=orig_body,
        candidate_body=(
            "Arm B covered at \\val{results.invented_key} \\citep{bates2015fitting}.\n"
            "\\input{tables/sim_tab1_performance.tex}\n"
            "\\begin{figure}[t]\n\\includegraphics[width=0.88\\textwidth]{figures/sim_fig1_performance.pdf}\n"
            "\\caption{Coverage plot.}\\label{fig:sim_fig1_performance}\n\\end{figure}\n"
        ),
        section_title="Simulation Results",
        valid_macros=valid_macros,
        valid_bib_keys=valid_bibs,
    )
    assert ok_unk is False
    assert any("UNKNOWN_VAL_MACROS" in e for e in errs_unk)

    # 3. Missing display \input -> REJECTED!
    ok_disp, _, errs_disp = sanitize_and_validate_surgical_section(
        orig_body=orig_body,
        candidate_body=(
            "Arm B covered at \\val{results.simulation_cells.null_baseline.arm_b_reml_eb.coverage}.\n"
            "\\begin{figure}[t]\n\\includegraphics[width=0.88\\textwidth]{figures/sim_fig1_performance.pdf}\n"
            "\\caption{Coverage plot.}\\label{fig:sim_fig1_performance}\n\\end{figure}\n"
        ),
        section_title="Simulation Results",
        valid_macros=valid_macros,
        valid_bib_keys=valid_bibs,
    )
    assert ok_disp is False
    assert any("MISSING_TABLE_INPUTS" in e for e in errs_disp)

    # 4. Valid \val{} rewrite with accidental \_ in math AND unescaped _ in prose -> AST-healed & ACCEPTED!
    ok_good, sanitized, errs_good = sanitize_and_validate_surgical_section(
        orig_body=orig_body,
        candidate_body=(
            "The model sets $Y\\_ij = a\\_j + 0.5 X_{ij} + \\varepsilon_{ij}$ in cran_batch mode.\n"
            "Arm B covered at \\val{results.simulation_cells.null_baseline.arm_b_reml_eb.coverage} "
            "(MCSE \\val{results.simulation_cells.null_baseline.arm_b_reml_eb.coverage_mcse}) "
            "\\citep{bates2015fitting,pustejovsky2018small,hallucinated2099}.\n"
            "\\input{tables/sim_tab1_performance.tex}\n"
            "\\begin{figure}[t]\n\\includegraphics[width=0.88\\textwidth]{figures/sim_fig1_performance.pdf}\n"
            "\\caption{Coverage plot.}\\label{fig:sim_fig1_performance}\n\\end{figure}\n"
        ),
        section_title="Simulation Results",
        valid_macros=valid_macros,
        valid_bib_keys=valid_bibs,
    )
    assert ok_good is True, errs_good
    assert find_math_escaping_corruptions(sanitized) == []
    assert "$Y_ij = a_j + 0.5 X_{ij} + \\varepsilon_{ij}$" in sanitized
    assert r"cran\_batch" in sanitized
    assert "hallucinated2099" not in sanitized
    assert "pustejovsky2018small" in sanitized


def test_l1_live_cli_3_referee_rr_loop_rewrites_sections_at_zero_billed_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("CLAUDE_ALLOW_PAID_FALLBACK", "false")

    cdir = tmp_path / "jebs_live_rr_study"
    cdir.mkdir()
    (cdir / "tables").mkdir()
    (cdir / "figures").mkdir()

    dgp_cells = [f"ics{rho}_j{j}_s{s}" for rho in (0, 50) for j in (10, 20) for s in (0, 60)]
    proto = SimulationProtocol(
        title="Estimand-Matched Blocked Trial Comparison with CRAN lme4 REML and CR2",
        gap_type="neutral_comparison",
        aims="Compare Site FE CR2 and CRAN lme4 REML under informative cluster size.",
        data_generating_mechanism="8-cell crossed factorial grid over ICS, J, and small-site share.",
        estimands="Individual-weighted iATE and cluster-weighted cATE.",
        methods="arm_a_fe_cr2 vs arm_b_reml_eb (CRAN lme4::lmer REML + clubSandwich CR2)",
        performance_measures=(PerformanceTarget(measure="coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261218,),
        software="Python 3.12 + R lme4 + clubSandwich + SymPy",
        gap_memo_sha256="c" * 64,
        extra={"arms": ["arm_a_fe_cr2", "arm_b_reml_eb"], "dgp_cells": dgp_cells},
    )
    p_sha = proto.digest()
    (cdir / "frozen_protocol.json").write_text(
        json.dumps({"protocol": proto.to_dict(), "protocol_sha256": p_sha}, indent=2),
        encoding="utf-8",
    )
    (cdir / "generated_sim.py").write_text(
        "from src.research.protocol_fidelity import run_cran_monte_carlo_batch\n"
        "def run_sim():\n    return run_cran_monte_carlo_batch\n",
        encoding="utf-8",
    )
    sim_cells = {
        sk: {
            "arm_a_fe_cr2": {"bias": 0.001, "rmse": 0.061, "rmse_mcse": 0.002, "coverage": 0.949, "coverage_mcse": 0.005},
            "arm_b_reml_eb": {"bias": -0.008, "rmse": 0.054, "rmse_mcse": 0.002, "coverage": 0.953, "coverage_mcse": 0.005},
        }
        for sk in dgp_cells
    }
    (cdir / "results.json").write_text(
        json.dumps(
            {
                "venue": "JEBS",
                "protocol_sha256": p_sha,
                "replications_executed": 1900,
                "target_replications": 1900,
                "methods": ["arm_a_fe_cr2", "arm_b_reml_eb"],
                "cran_batch_metadata": {"arm_b_reml_eb": "CRAN_BATCH:lme4_cr2"},
                "arm_display_labels": {
                    "arm_a_fe_cr2": "Site FE (CR2)",
                    "arm_b_reml_eb": "REML Mixed Model (lme4 + CR2)",
                },
                "simulation_cells": sim_cells,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (cdir / "data_report.json").write_text(
        json.dumps({"n_dgps": 8, "n_methods": 2}, indent=2),
        encoding="utf-8",
    )
    (cdir / "references.bib").write_text(
        "@article{bates2015fitting,\n  author={Bates, Douglas},\n  title={Fitting Linear Mixed-Effects Models Using lme4},\n  journal={Journal of Statistical Software},\n  year={2015}\n}\n"
        "@article{pustejovsky2018small,\n  author={Pustejovsky, James E. and Tipton, Elizabeth},\n  title={Small-Sample Methods for Cluster-Robust Variance Estimation},\n  journal={Journal of Business \\& Economic Statistics},\n  year={2018}\n}\n",
        encoding="utf-8",
    )
    (cdir / "numbers.tex").write_text(
        "\\newcommand{\\defineval}[2]{\\expandafter\\def\\csname val@#1\\endcsname{#2}}\n"
        "\\newcommand{\\val}[1]{\\csname val@#1\\endcsname}\n"
        "\\defineval{results.replications_executed}{1,900}\n"
        "\\defineval{data_report.n_dgps}{8}\n"
        "\\defineval{results.simulation_cells.ics0_j10_s0.arm_b_reml_eb.coverage}{0.953}\n"
        "\\defineval{results.simulation_cells.ics0_j10_s0.arm_b_reml_eb.coverage_mcse}{0.005}\n",
        encoding="utf-8",
    )
    (cdir / "tables" / "sim_tab1_performance.tex").write_text(
        "\\begin{table}[h]\\caption{Focal results}\\label{tab:sim_tab1}\\begin{tabular}{lc}Arm B & \\val{results.simulation_cells.ics0_j10_s0.arm_b_reml_eb.coverage}\\end{tabular}\\end{table}\n",
        encoding="utf-8",
    )
    (cdir / "paper.tex").write_text(
        "\\documentclass{article}\n"
        "\\usepackage{amsmath,booktabs,graphicx,natbib}\n"
        "\\input{numbers.tex}\n"
        "\\begin{document}\n"
        "\\section{Statistical Model and Estimands}\\label{sec:theory}\n"
        "Under informative cluster size, $\\text{iATE} - \\text{cATE} = \\operatorname{Cov}(n_j, \\tau_j)/\\bar{n}$ \\citep{bates2015fitting}.\n\n"
        "\\section{Simulation Design}\\label{sec:methods}\n"
        "Arm B uses a closed-form DerSimonian-Laird substitute over $R = \\val{results.replications_executed}$ replications across \\val{data_report.n_dgps} cells.\n\n"
        "\\section{Simulation Results}\\label{sec:results}\n"
        "In the baseline cell, Arm B achieves coverage \\val{results.simulation_cells.ics0_j10_s0.arm_b_reml_eb.coverage}.\n"
        "\\input{tables/sim_tab1_performance.tex}\n\n"
        "\\section{Discussion and Practical Guidance}\\label{sec:discussion}\n"
        "I recommend regime-specific guidance.\n"
        "\\bibliographystyle{apalike}\n"
        "\\bibliography{references}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    stages_called: list[str] = []
    rewrite_attempts_by_sec: dict[str, int] = {}

    def _mock_cli_caller(stage: str, sys_p: str, usr_p: str, route: Any) -> str:
        stages_called.append(stage)
        if stage == "pdf_falsifier_loop":
            return json.dumps({"findings": []})
        if stage == "rr_referee_1":
            return json.dumps(
                {
                    "referee": "Referee 1 (Mathematical Statistician)",
                    "overall_assessment": "Strong theory, but Methods prose still mentions DerSimonian-Laird instead of executed CRAN lme4 REML.",
                    "items": [
                        {
                            "code": "ALIGN_PROSE_WITH_CRAN_LME4_REML",
                            "severity": "major",
                            "target_section": "methods",
                            "critique": "Methods text describes a DerSimonian-Laird substitute whereas executed code ran CRAN lme4::lmer REML + clubSandwich CR2.",
                            "required_action": "Update Arm B description in Simulation Design to accurately document CRAN lme4::lmer REML with clubSandwich CR2 Satterthwaite inference.",
                        }
                    ],
                }
            )
        if stage == "rr_referee_2":
            return json.dumps(
                {
                    "referee": "Referee 2 (Domain & Identification Scholar)",
                    "overall_assessment": "Discussion uses first-person singular 'I' and omits Pustejovsky & Tipton (2018) CR2 context.",
                    "items": [
                        {
                            "code": "DISCUSSION_VOICE_AND_CR2_GUIDANCE",
                            "severity": "minor",
                            "target_section": "discussion",
                            "critique": "Discussion uses 'I recommend' and under-cites small-sample CR2 degrees-of-freedom guidance.",
                            "required_action": "Use scholarly 'we' voice and cite pustejovsky2018small alongside locked coverage macros.",
                        }
                    ],
                }
            )
        if stage == "rr_referee_3":
            return json.dumps(
                {
                    "referee": "Referee 3 (Graphics & Reproducibility Editor)",
                    "overall_assessment": "Figures pass PyMuPDF visual geometry with 0 overlaps.",
                    "items": [],
                }
            )
        if stage == "rr_associate_editor":
            return json.dumps(
                {
                    "editorial_synthesis": "Revise Methods to match executed CRAN lme4::lmer REML + clubSandwich CR2 and polish Discussion voice and citations.",
                    "section_directives": {
                        "methods": [
                            "Replace stale DerSimonian-Laird wording with CRAN lme4::lmer REML + clubSandwich CR2 Satterthwaite degrees of freedom."
                        ],
                        "discussion": [
                            "Replace first-person singular 'I' with 'we' and weave pustejovsky2018small with locked \\val{} coverage macros."
                        ],
                    },
                }
            )
        if stage == "rr_surgical_rewriter":
            if "slug: `methods`" in usr_p:
                return (
                    "Arm B fits a genuine restricted maximum likelihood random-intercept mixed model via CRAN "
                    "\\texttt{lme4::lmer} paired with \\texttt{clubSandwich} CR2 bias-reduced linearization and "
                    "Satterthwaite degrees of freedom \\citep{bates2015fitting,pustejovsky2018small} over "
                    "$R = \\val{results.replications_executed}$ replications across \\val{data_report.n_dgps} cells."
                )
            # For discussion, test self-healing: attempt 1 deliberately emits raw decimal 0.953 -> rejected -> attempt 2 uses \val{}!
            cnt = rewrite_attempts_by_sec.get("discussion", 0) + 1
            rewrite_attempts_by_sec["discussion"] = cnt
            if cnt == 1:
                return "We recommend regime-specific guidance where Arm B covers at 0.953 \\citep{pustejovsky2018small}."
            return (
                "We recommend regime-specific guidance where Arm B achieves coverage "
                "\\val{results.simulation_cells.ics0_j10_s0.arm_b_reml_eb.coverage} "
                "(MCSE \\val{results.simulation_cells.ics0_j10_s0.arm_b_reml_eb.coverage_mcse}) "
                "under bias-reduced CR2 inference \\citep{pustejovsky2018small}."
            )
        raise AssertionError(f"Unexpected stage: {stage}")

    budget = Phase2BudgetTracker.load_or_create(
        cdir / "budget_ledger.json",
        total_cap_usd=7.0,
        anthropic_cap_usd=7.0,
        deepseek_cap_usd=0.0,
    )
    router = UnifiedLLMRouter(
        profile_path=REPO_ROOT / "runs" / "v11_qmars_claude_cli_sonnet_haiku.yaml",
        budget=budget,
        mock_caller=_mock_cli_caller,
        token_usage_jsonl_path=cdir / "token_usage.jsonl",
    )

    has_pdflatex = shutil.which("pdflatex") is not None or Path("/Library/TeX/texbin/pdflatex").is_file()
    rep = run_adversarial_rr_revision(
        cdir,
        venue="JEBS",
        track="methodology",
        offline=False,
        router=router,
        compile_pdf=has_pdflatex,
    )

    assert rep["offline_zero_cost"] is False
    assert rep["billed_cost_usd"] == 0.0
    assert rep["api_spend_usd"] == 0.0
    assert rep["n_items_resolved"] == rep["n_items_total"]
    assert set(rep["rewritten_sections"]) == {"methods", "discussion"}
    assert rewrite_attempts_by_sec["discussion"] == 2  # Verified raw-numeral rejection & self-healing!
    assert {"rr_referee_1", "rr_referee_2", "rr_referee_3", "rr_associate_editor", "rr_surgical_rewriter"}.issubset(
        set(stages_called)
    )

    revised_tex = (cdir / "paper.tex").read_text(encoding="utf-8")
    assert "DerSimonian-Laird" not in revised_tex
    assert "lme4::lmer" in revised_tex
    assert "I recommend" not in revised_tex
    assert "We recommend" in revised_tex
    assert "pustejovsky2018small" in revised_tex
    assert "0.953" not in revised_tex  # Strictly \val{}, zero raw hardcoded result numerals!

    assert (cdir / "referee_reports_v11.json").is_file()
    assert (cdir / "visual_geometry_report.json").is_file()
    assert (cdir / "v7_posthoc_falsifier_sonnet_text.json").is_file()
    assert (cdir / "RESPONSE_TO_REVIEWERS.md").is_file()
    if has_pdflatex:
        assert (cdir / "paper.pdf").is_file()
        assert (cdir / "RESPONSE_TO_REVIEWERS.pdf").is_file()

    vb = verify_pipeline_bundle(cdir)
    assert vb["verified"], vb["errors"]
