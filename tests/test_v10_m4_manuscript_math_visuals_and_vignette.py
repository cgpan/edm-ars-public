"""Milestone M4 tests: Math-AST Shield, 6-Section Venue Manuscript Architecture, Zoomed Visuals, Precision Numbers & Replication Package (`L2`, `L3`, `L7`, `L8`, `L9`, `L10`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qmars.estimators.registry import CertifiedEstimatorRegistry
from qmars.replication_export import export_replication_package
from qmars.research_loop import transfer_certified_estimator_to_empirical
from src.latex_repair import escape_specials, repair_corrupted_math_underscores
from src.numbers import inventory
from src.research.gap_discovery import (
    SIGNOFF_APPROVED,
    GapMemo,
    NearestNeighbour,
)
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)
from src.research.phase2_orchestrator import (
    _format_numbers_tex,
    draft_and_compile_candidate_manuscript,
    execute_frozen_candidate,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.sim_primitives import compute_cell_metrics_with_mcse
from src.research.v7_bridge import SimulationResultsContract, gap_memo_digest
from src.research.venue_parity import find_math_escaping_corruptions


def test_math_ast_shield_prevents_and_repairs_escaped_underscores() -> None:
    raw_tex = (
        "In prose F1SCH_ID is escaped, while equations stay pristine:\n"
        r"\begin{equation}" "\n"
        r"\hat{\theta}_{\mathrm{CW}} = \frac{1}{N_{\mathrm{pop}}} \sum_{i=1}^{N} w_{ig} Y_{ig}" "\n"
        r"\end{equation}" "\n"
        r"\begin{align*}" "\n"
        r"V_{CR2} &= (X^\top X)^{-1} \left(\sum_{g=1}^{G} X_g^\top \tilde{e}_g \tilde{e}_g^\top X_g\right) (X^\top X)^{-1}" "\n"
        r"\end{align*}" "\n"
        r"Display $$a_{ij} + b_{kl}$$ and bracket \[c_{mn}\] and paren \(d_{pq}\) and inline $x_{it}$."
    )
    escaped, _ = escape_specials(raw_tex)
    assert r"F1SCH\_ID" in escaped
    assert find_math_escaping_corruptions(escaped) == []

    # Even pre-corrupted LLM output (`M3` pattern `\sum\_i = 1^{N\_pop}`) is repaired cleanly
    corrupted = (
        r"\begin{equation}\theta = \frac{1}{N\_pop} \sum\_i^{n\_g} X\_{ig} + \text{raw\_score}\end{equation}"
    )
    assert len(find_math_escaping_corruptions(corrupted)) >= 1
    repaired = repair_corrupted_math_underscores(corrupted)
    assert r"N_{\mathrm{pop}}" in repaired
    assert r"\sum_i^{n_{\mathrm{g}}}" in repaired or r"\sum_i^{n_g}" in repaired
    assert r"\text{raw\_score}" in repaired
    assert find_math_escaping_corruptions(repaired) == []


def test_precision_numbers_integer_counts_and_unsigned_zero() -> None:
    inv = inventory(
        {
            "total_non_converged": 0.0,
            "m_imputations": 5.0,
            "tiny_neg_zero": -1e-15,
            "small_neg_rounding_zero": -0.00001,
        },
        {},
    )
    by_k = {e.key: e for e in inv}
    assert by_k["results.total_non_converged"].rendered == "0"
    assert by_k["results.m_imputations"].rendered == "5"

    tex_str, rmap = _format_numbers_tex(inv)
    assert rmap["results.total_non_converged"] == "0"
    assert rmap["results.m_imputations"] == "5"
    assert rmap["results.tiny_neg_zero"] == "0.000"
    assert r"\ensuremath{-}0.000" not in tex_str
    assert "-0.0000" not in tex_str


def test_m4_six_section_manuscript_appendix_wiring_and_replication_package(tmp_path: Path) -> None:
    cdir = tmp_path / "cand_12cell"
    cdir.mkdir(parents=True)
    memo = GapMemo(
        candidate_contribution="Crossed 12-cell evaluation of CR1 vs Bell-McCaffrey CR2 in small-cluster trials.",
        gap_type="neutral_comparison",
        estimand="Cluster-randomized treatment effect tau = 0.25",
        assumptions=("Randomization within blocks",),
        failure_evidence="CR1 under-covers for G <= 20 with unbalanced cluster sizes.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Bell & McCaffrey (2002)",
                contribution="Bias-reduced linearization CR2.",
                leaves_open="Crossed G x ICC x CV boundary.",
                resolves="doi:10.1080/07350015.2016.1247004",
            ),
        ),
        what_simulation_would_show="CR2 maintains 95% coverage across small G and high CV.",
        what_real_data_would_show="Application to Project STAR.",
        success_criteria=("CR2 coverage within 2xMCSE of 0.95",),
        kill_criteria=("CR1 and CR2 tie everywhere",),
        when_the_new_method_should_not_win=("Balanced G = 100 clusters",),
        sign_off=SIGNOFF_APPROVED,
        sign_off_note="Approved for M4 test",
    )
    memo_sha = gap_memo_digest(memo)
    (cdir / "gap_memo.json").write_text(memo.to_json() + "\n", encoding="utf-8")

    dgp_ids = ["null_baseline"] + [f"cell_g{g}_cv{cv}" for g in (12, 24, 48) for cv in ("0p0", "0p4", "0p8", "1p1")][:11]
    proto = SimulationProtocol(
        title="Small-Sample Cluster-Robust Variance Estimation Across Crossed Cluster Designs",
        gap_type="neutral_comparison",
        aims="Compare CR1 and CR2 across 12 crossed cells.",
        data_generating_mechanism="12 crossed G x CV cells.",
        estimands="tau = 0.25",
        methods="arm_a_ols_cr1 vs arm_b_ols_cr2",
        performance_measures=(PerformanceTarget(measure="95% coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(11, 12),
        software="Python 3.12",
        gap_memo_sha256=memo_sha,
        extra={"arms": ["arm_a_ols_cr1", "arm_b_ols_cr2"], "dgp_cells": dgp_ids},
    )
    (cdir / "frozen_protocol.json").write_text(json.dumps(proto.frozen_record(), indent=2), encoding="utf-8")

    def _runner_12(p: SimulationProtocol, sha: str, _out: Path) -> SimulationResultsContract:
        rng = np.random.default_rng(2026)
        cells = []
        for idx, did in enumerate(dgp_ids):
            est = rng.normal(0.25, 0.06, 80)
            se_cr1 = np.full(80, 0.06 if idx == 0 else 0.042)
            se_cr2 = np.full(80, 0.06 if idx == 0 else 0.059)
            cells.append(compute_cell_metrics_with_mcse(est, se_cr1, 0.25, dgp_id=did, dgp_label=did, method="arm_a_ols_cr1"))
            cells.append(compute_cell_metrics_with_mcse(est, se_cr2, 0.25, dgp_id=did, dgp_label=did, method="arm_b_ols_cr2"))
        return SimulationResultsContract(
            protocol_sha256=sha,
            gap_memo_sha256=p.gap_memo_sha256,
            title=p.title,
            gap_type=p.gap_type,
            estimand=p.estimands,
            replications_executed=80,
            cells=tuple(cells),
            exploratory_deviation=True,
            deviations=("80 vs 1900",),
        )

    def _mock_writer(stage: str, _sys_p: str, usr_p: str, _rt: StageRoute) -> str:
        if stage == "micro_falsifier":
            return json.dumps({"findings": []})
        if "SECTION 'abstract'" in usr_p:
            # Intentionally > 190 words to test abstract word-cap governor for BRM / Statistics in Medicine
            filler = " ".join(["empirical methodological variance calibration"] * 55)
            return rf"We evaluate CR1 and CR2 over $R = \val{{results.replications_executed}}$ replications \citep{{bell2002bias}}. {filler}."
        if "SECTION 'introduction'" in usr_p:
            return r"\section{Introduction}\label{sec:intro} Cluster-robust inference requires small-sample corrections \citep{bell2002bias,pustejovsky2018small}."
        if "SECTION 'theory'" in usr_p:
            return (
                r"\section{Mathematical Formulation and Variance Estimators}\label{sec:theory}" "\n"
                r"\begin{assumption}Clusters are independent.\end{assumption}" "\n"
                r"\begin{equation}\hat{\beta} = (X^\top X)^{-1} X^\top y\end{equation}" "\n"
                r"\begin{equation}V_{\mathrm{CR2}} = (X^\top X)^{-1} \left(\sum_{g=1}^{G} X_g^\top A_g e_g e_g^\top A_g^\top X_g\right) (X^\top X)^{-1}\end{equation}"
            )
        if "SECTION 'methods'" in usr_p:
            return r"\section{Simulation Study Design}\label{sec:methods} Following \citet{morris2019ademp}, we run $R = \val{results.replications_executed}$ replications."
        if "SECTION 'results'" in usr_p:
            return r"\section{Monte Carlo Simulation Results}\label{sec:results} See Table~\ref{tab:sim_tab1_performance}, Figure~\ref{fig:sim_fig1_performance}, Figure~\ref{fig:sim_fig3_archetype}, and Appendix Table~\ref{tab:sim_tab_a1_full_grid}."
        return r"\section{Discussion, Practical Guidance, and Limitations}\label{sec:discussion} Adopt CR2 for small cluster counts \citep{pustejovsky2018small}."

    router = Phase2LLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, budget=Phase2BudgetTracker(), mock_caller=_mock_writer)
    execute_frozen_candidate(candidate_dir=cdir, router=router, custom_runner=_runner_12, run_empirical=False, compile_display_preview=False, vision_audit=False)
    ms = draft_and_compile_candidate_manuscript(candidate_dir=cdir, router=router, compile_pdf=False, venue="STATISTICS_IN_MEDICINE")

    paper_tex = Path(ms["paper_tex"]).read_text(encoding="utf-8")
    assert r"\label{sec:theory}" in paper_tex
    assert r"\keywords{" in paper_tex
    assert "QMARS (Quantitative Methods Automated Research System)" in paper_tex
    assert "Target Venue:" not in paper_tex
    assert "EDM-ARS, an automated educational data mining research system" not in paper_tex
    assert r"\appendix" in paper_tex
    assert r"\input{tables/sim_tab_a1_full_grid.tex}" in paper_tex
    assert r"figures/sim_fig3_archetype.pdf" in paper_tex
    assert find_math_escaping_corruptions(paper_tex) == []

    # Abstract word cap for STATISTICS_IN_MEDICINE (250 max) enforced
    abs_m = paper_tex.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0].strip()
    assert len(abs_m.split()) <= 250

    # Open-science replication_package/ exported and practitioner_vignette.py runs cleanly
    vignette_p = cdir / "replication_package" / "practitioner_vignette.py"
    assert vignette_p.is_file()
    assert (cdir / "replication_package" / "README.md").is_file()
    proc = subprocess.run([sys.executable, str(vignette_p)], capture_output=True, text=True, check=True, timeout=20)
    assert "estimate" in proc.stdout


def test_e3_transfer_certified_estimator_emits_full_research_note(tmp_path: Path) -> None:
    # Minimal certified estimator setup
    meth_dir = tmp_path / "meth_src"
    meth_dir.mkdir()
    proto = SimulationProtocol(
        title="CW-AIPW Source Study",
        gap_type="neutral_comparison",
        aims="Test CW-AIPW",
        data_generating_mechanism="ICS DGP",
        estimands="iATE = 0.30",
        methods="ols vs cw_aipw",
        performance_measures=(PerformanceTarget(measure="95% coverage", target_mcse=0.05, assumed_value=0.95),),
        seeds=(1,),
        software="Python",
        gap_memo_sha256="b" * 64,
    )
    p_sha = proto.digest()
    (meth_dir / "frozen_protocol.json").write_text(json.dumps(proto.frozen_record()), encoding="utf-8")
    (meth_dir / "results.json").write_text(
        json.dumps(
            {
                "protocol_sha256": p_sha,
                "replications_executed": proto.replications,
                "simulation_cells": {
                    "null_baseline": {
                        "arm_a_ols": {"bias": 0.0, "rmse": 0.05, "empirical_se": 0.05, "model_se_mean": 0.05, "coverage": 0.95},
                        "arm_b_cw_aipw": {"bias": 0.0, "rmse": 0.051, "empirical_se": 0.051, "model_se_mean": 0.051, "coverage": 0.95},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    plug = tmp_path / "cw_plug.py"
    plug.write_text(
        "def estimate_on_dataframe(df, spec):\n    return {'att': 0.284, 'se': 0.041}\n",
        encoding="utf-8",
    )
    reg = CertifiedEstimatorRegistry(tmp_path / "reg")
    reg.register_from_methodological_study(meth_dir, arm_id="arm_b_cw_aipw", estimator_id="cw_aipw", plugin_script_path=plug)

    emp_dir = tmp_path / "emp_base"
    emp_dir.mkdir()
    (emp_dir / "research_spec.json").write_text(json.dumps({"dataset_name": "Project_STAR", "outcome_variable": "y", "treatment_variable": "d"}), encoding="utf-8")
    (emp_dir / "data_report.json").write_text(json.dumps({"dataset_name": "Project_STAR", "analytic_n": 100}), encoding="utf-8")
    (emp_dir / "results.json").write_text(json.dumps({"estimates": {"ols_base": {"att": 0.210, "se": 0.038}}}), encoding="utf-8")
    csv_p = tmp_path / "star.csv"
    pd.DataFrame({"y": [1.0, 2.0, 1.5, 2.3], "d": [0, 1, 0, 1]}).to_csv(csv_p, index=False)

    follow_dir = tmp_path / "e3_note"
    transfer_certified_estimator_to_empirical(reg, "cw_aipw", empirical_run_dir=emp_dir, follow_up_dir=follow_dir, data_csv_path=csv_p)

    note_tex = (follow_dir / "paper.tex").read_text(encoding="utf-8")
    assert len(note_tex.split()) >= 180, "E3 transfer output must be a full Brief Research Note, not a 10-word stub"
    assert r"\begin{abstract}" in note_tex
    assert r"\keywords{" in note_tex
    assert r"\begin{equation}" in note_tex
    assert r"\input{tables/emp_transfer_comparison.tex}" in note_tex
    assert (follow_dir / "references.bib").is_file()
    assert (follow_dir / "replication_package" / "README.md").is_file()
    pkg = export_replication_package(follow_dir, track="empirical")
    assert "practitioner_vignette.py" in pkg["files"]
