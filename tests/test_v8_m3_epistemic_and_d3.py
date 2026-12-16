"""Milestone M3 unit & integration tests: Methodology Claim Cards, Display-First, Step `d3` PDF Repair & Release Gate."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.claim_ledger import compile_claim_ledger
from src.research.gap_discovery import GapMemo, NearestNeighbour
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)
from src.research.methodology_claims import (
    MANDATORY_METHODOLOGY_CLAIM_IDS,
    audit_methodology_prose_deterministically,
)
from src.research.methodology_display_first import (
    run_methodology_display_first,
    run_methodology_step_d3_and_release,
)
from src.research.phase2_orchestrator import (
    compile_candidate_latex_pdf,
    draft_and_compile_candidate_manuscript,
    execute_frozen_candidate,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.sim_primitives import (
    compute_cell_metrics_with_mcse,
    compute_pairwise_contrasts,
)
from src.research.v7_bridge import (
    SimulationResultsContract,
    gap_memo_digest,
    red_team_and_freeze_protocol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_PDFLATEX = bool(shutil.which("pdflatex") or Path("/Library/TeX/texbin/pdflatex").is_file())


def _build_fixture_candidate(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(2026)
    csv_p = tmp_path / "fixture_emp.csv"
    n = 240
    sch = np.repeat(np.arange(1, 25), 10)
    x1 = rng.normal(0.0, 1.0, size=n)
    tr = (rng.uniform(size=n) < 0.5).astype(int)
    score = 50.0 + 3.5 * tr + 2.0 * x1 + rng.normal(0.0, 4.0, size=n)
    pd.DataFrame(
        {
            "school_id": sch,
            "stu_wgt": rng.uniform(0.8, 1.3, size=n),
            "math_score": score,
            "treat_arm": tr,
            "ses_cov": x1,
        }
    ).to_csv(csv_p, index=False)

    memo = GapMemo(
        candidate_contribution="Neutral ADEMP comparison of OLS, AIPW, and Oracle benchmark.",
        gap_type="neutral_comparison",
        estimand="Population ATE theta = 0.50.",
        assumptions=("Cluster independence", "Conditional ignorability"),
        failure_evidence="Misspecified linear models bias ATE under nonlinearity.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Morris et al. (2019)",
                contribution="ADEMP framework.",
                leaves_open="Empirical coupled claim cards.",
                resolves="doi:10.1002/sim.8086",
            ),
        ),
        what_simulation_would_show="Null tie and nonlinear separation.",
        what_real_data_would_show="Estimator sensitivity on clustered data.",
        success_criteria=("Nominal 95% coverage in baseline",),
        kill_criteria=("Abort if OLS unbiased under quadratic confounding",),
        when_the_new_method_should_not_win=("Null homoskedastic linear regime where OLS is efficient",),
        sign_off="approved",
        sign_off_note="M3 test approval",
    )
    memo_sha = gap_memo_digest(memo)
    proto = SimulationProtocol(
        title="OLS versus Doubly Robust Estimation Under Nonlinear Confounding",
        gap_type="neutral_comparison",
        aims="Neutrally compare arm_a_ols, arm_b_aipw, and arm_o_oracle.",
        data_generating_mechanism="Null linear baseline and nonlinear confounded stress regime.",
        estimands="Population ATE = 0.50.",
        methods="arm_a_ols vs arm_b_aipw vs arm_o_oracle.",
        performance_measures=(PerformanceTarget(measure="95% CI coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261216,),
        software="Python 3.12, NumPy, SciPy",
        gap_memo_sha256=memo_sha,
        neutral_comparison=True,
        confounding_or_bias_scenarios=("Null linear baseline", "Nonlinear confounding"),
        extra={
            "arms": ["arm_a_ols", "arm_b_aipw", "arm_o_oracle"],
            "dgp_cells": ["null_baseline", "nonlinear_stress"],
            "recommended_dataset": "fixture_emp",
            "target_venue": "PSYCHOLOGICAL_METHODS",
            "nominal_coverage": 0.95,
        },
    )
    cdir = tmp_path / "cand_m3"
    red_team_and_freeze_protocol(proto, memo, output_dir=cdir)
    return cdir, csv_p


def _custom_runner_with_oracle(proto: SimulationProtocol, proto_sha: str, out_dir: Path) -> SimulationResultsContract:
    rng = np.random.default_rng(101)
    r = 40  # exploratory dry run vs frozen R = 1,900
    theta = 0.50

    # Cell 1: null_baseline (OLS and AIPW tie within 2xMCSE)
    base_noise = rng.normal(0.0, 0.10, size=r)
    est_ols_1 = theta + base_noise
    est_dr_1 = theta + base_noise + rng.normal(0.0, 0.004, size=r)
    est_ora_1 = theta + 0.85 * base_noise
    se_1 = np.full(r, 0.10)

    # Cell 2: nonlinear_stress (OLS biased, AIPW unbiased)
    noise2 = rng.normal(0.0, 0.11, size=r)
    est_ols_2 = theta + 0.28 + noise2
    est_dr_2 = theta + noise2
    est_ora_2 = theta + 0.85 * noise2
    se_2 = np.full(r, 0.11)

    cells = (
        compute_cell_metrics_with_mcse(est_ols_1, se_1, theta, dgp_id="null_baseline", dgp_label="Null Linear", method="arm_a_ols"),
        compute_cell_metrics_with_mcse(est_dr_1, se_1, theta, dgp_id="null_baseline", dgp_label="Null Linear", method="arm_b_aipw"),
        compute_cell_metrics_with_mcse(est_ora_1, np.full(r, 0.085), theta, dgp_id="null_baseline", dgp_label="Null Linear", method="arm_o_oracle"),
        compute_cell_metrics_with_mcse(est_ols_2, se_2, theta, dgp_id="nonlinear_stress", dgp_label="Nonlinear Stress", method="arm_a_ols"),
        compute_cell_metrics_with_mcse(est_dr_2, se_2, theta, dgp_id="nonlinear_stress", dgp_label="Nonlinear Stress", method="arm_b_aipw"),
        compute_cell_metrics_with_mcse(est_ora_2, np.full(r, 0.0935), theta, dgp_id="nonlinear_stress", dgp_label="Nonlinear Stress", method="arm_o_oracle"),
    )
    return SimulationResultsContract(
        protocol_sha256=proto_sha,
        gap_memo_sha256=proto.gap_memo_sha256,
        title=proto.title,
        gap_type=proto.gap_type,
        estimand=proto.estimands,
        replications_executed=r,
        cells=cells,
        exploratory_deviation=True,
        deviations=("Executed 40 exploratory replications vs frozen target 1,900.",),
    )


def test_five_mandatory_methodology_claim_cards_and_display_first(tmp_path: Path) -> None:
    cdir, csv_p = _build_fixture_candidate(tmp_path)

    def _mock_vision(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        if stage == "display_vision_audit":
            return json.dumps({"clean": True, "findings": []})
        return "{}"

    router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        budget=Phase2BudgetTracker(),
        mock_caller=_mock_vision,
    )
    ex = execute_frozen_candidate(
        candidate_dir=cdir,
        router=router,
        custom_runner=_custom_runner_with_oracle,
        empirical_data_path=csv_p,
        compile_display_preview=HAS_PDFLATEX,
        vision_audit=True,
    )
    assert ex["all_tables_fit"] is True
    if HAS_PDFLATEX:
        assert ex["display_preview_compiled"] is True
        assert (cdir / "_display_preview" / "display_preview.pdf").is_file()

    # Verify display_schemas.json locked before writing
    ds = json.loads((cdir / "display_schemas.json").read_text(encoding="utf-8"))
    assert ds["summary"]["n_tables"] == 2
    assert ds["summary"]["n_figures"] == 2
    assert ds["summary"]["vision_audit"]["ran"] is True
    assert ds["summary"]["vision_audit"]["n_audited"] == 2

    # Verify all 5 mandatory CLM_METH_* Claim Cards exist in claim_ledger.json
    ledger = json.loads((cdir / "claim_ledger.json").read_text(encoding="utf-8"))
    by_id = {c["claim_id"]: c for c in ledger["claims"]}
    for req_id in MANDATORY_METHODOLOGY_CLAIM_IDS:
        assert req_id in by_id, f"Missing mandatory card {req_id}"

    prov_card = by_id["CLM_METH_PROVENANCE_AND_DEVIATIONS"]
    assert prov_card["computed_facts"]["frozen_replications"] == 1900
    assert prov_card["computed_facts"]["executed_replications"] == 40
    assert prov_card["computed_facts"]["has_replication_deviation"] is True
    assert any("1,900" in p for p in prov_card["explicit_prohibitions"])
    assert any("exploratory_deviation" in p for p in prov_card["explicit_prohibitions"])

    inv_card = by_id["CLM_METH_METRIC_AND_ORACLE_INVENTORY"]
    assert inv_card["computed_facts"]["oracle_arms_in_table1_and_figure1"] == ["arm_o_oracle"]
    assert any("Spearman" in p for p in inv_card["explicit_prohibitions"])
    assert any("NEVER claim that the Oracle arm was excluded" in p for p in inv_card["explicit_prohibitions"])

    emp_card = by_id["CLM_METH_EMPIRICAL_SCOPE"]
    assert emp_card["computed_facts"]["executed"] is True
    assert emp_card["computed_facts"]["raw_n"] == 240
    assert emp_card["computed_facts"]["excluded_oracle_arms"] == ["arm_o_oracle"]


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex required for Step (d3) PDF falsifier replay test")
def test_replay_three_smoke_falsifier_errors_and_step_d3_reduces_to_zero_errors_clean(tmp_path: Path) -> None:
    """Replay the 3 exact pre-V8 smoke-run post-hoc errors and verify Step (d3) repairs to 0E CLEAN + released=True."""
    cdir, csv_p = _build_fixture_candidate(tmp_path)

    def _mock_router_fn(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        if stage == "display_vision_audit":
            return json.dumps({"clean": True, "findings": []})
        if stage == "micro_falsifier":
            return json.dumps({"findings": []})
        if stage == "manuscript_writer":
            # Deliberately plant ALL THREE pre-V8 smoke-run errors in initial section drafts:
            # Error 1: Omitting frozen R=1,900 target when reporting R=40 exploratory replications.
            # Error 2: Claiming the Oracle arm was excluded from Table 1 and coverage evaluation.
            # Error 3: Claiming all columns in Table 1 include MCSEs and mentioning uncomputed Spearman rank correlation.
            if "SECTION 'abstract'" in usr_p:
                return (
                    r"We evaluate OLS and doubly robust estimators over \val{results.replications_executed} "
                    r"Monte Carlo replications under a frozen ADEMP protocol \citep{morris2019ademp}."
                )
            if "SECTION 'introduction'" in usr_p:
                return (
                    r"\section{Introduction} Methodological simulation comparisons require strict neutrality "
                    r"\citep{boulesteix2013neutral} and avoidance of questionable research practices \citep{pawel2024qrp}."
                )
            if "SECTION 'methods'" in usr_p:
                return (
                    r"\section{Preregistered ADEMP Simulation Design} Following \citet{siepe2024prereg}, we executed "
                    r"an exploratory dry-run of \val{results.replications_executed} replications. "
                    r"The Oracle benchmark arm was excluded from Table 1 and omitted from coverage evaluation. "
                    r"Secondary performance was assessed using Spearman rank correlation across replicates."
                )
            if "SECTION 'results'" in usr_p:
                return (
                    r"\section{Monte Carlo Simulation Results} Table~\ref{tab:sim_tab1_performance} and "
                    r"Figure~\ref{fig:sim_fig1_performance} summarize estimator performance across scenarios. "
                    r"All columns in Table~\ref{tab:sim_tab1_performance} report MCSEs in parentheses. "
                    r"In the null linear baseline, OLS achieved RMSE \val{results.simulation_cells.null_baseline.arm_a_ols.rmse} "
                    r"compared with AIPW RMSE \val{results.simulation_cells.null_baseline.arm_b_aipw.rmse}."
                )
            if "SECTION 'empirical'" in usr_p:
                return (
                    r"\section{Empirical Illustration} Table~\ref{tab:emp_tab2_illustration} and "
                    r"Figure~\ref{fig:emp_fig2_illustration} illustrate real-data method sensitivity on "
                    r"$N = \val{results.empirical_illustration.raw_n}$ observations "
                    r"($n = \val{results.empirical_illustration.analytic_n}$ analytic records)."
                )
            return (
                r"\section{Discussion and Practical Recommendations} Simpler OLS estimators tie with AIPW in the "
                r"well-specified linear baseline while AIPW reduces bias under nonlinear confounding \citep{boulesteix2013neutral}."
            )

        if stage == "pdf_falsifier_loop":
            # 1. Citation fidelity judge calls
            if "CITED WORK" in usr_p and "Label rules:" in usr_p:
                return json.dumps({"label": "supported", "reason": "Directly supported by cited methodological abstract."})
            # 2. Step (d3) audit call (deterministic methodology auditor runs alongside this)
            if "independent falsifier" in usr_p or "=== PAGE 1 ===" in usr_p:
                return json.dumps({"findings": []})
            # 3. Step (d3) locked-token surgical span repair call!
            # Extract the masked span after `ORIGINAL (..., with locked placeholders):`
            m_span = re.search(r"ORIGINAL \([^)]+\):\n(.*)$", usr_p, re.DOTALL)
            span = m_span.group(1).strip() if m_span else ""

            if "results.target_replications" in usr_p and r"\val{results.target_replications}" not in span:
                # Disclose frozen target using verified \val{results.target_replications} (zero bare digits!)
                if "Monte Carlo replications" in span:
                    span = span.replace(
                        "Monte Carlo replications",
                        r"exploratory Monte Carlo replications (compared against the frozen target of \val{results.target_replications} replications)",
                    )
                elif "replications." in span:
                    span = span.replace(
                        "replications.",
                        r"replications compared against the frozen preregistered target of \val{results.target_replications} replications.",
                    )
            if "Oracle benchmark arm was excluded" in span:
                # Preserve masked display token (e.g. `⟦0⟧` = `Table 1`) while correcting the exclusion claim!
                span = re.sub(
                    r"The Oracle benchmark arm was excluded from (?:Table\s+)?(\S+) and omitted from coverage evaluation\.",
                    r"The finite-sample Oracle benchmark arm is reported alongside competing estimators in \1.",
                    span,
                )
            if "Spearman rank correlation" in span:
                span = re.sub(
                    r"Secondary performance was assessed using Spearman rank correlation across replicates\.",
                    "Estimator performance was evaluated on bias, root mean squared error, standard errors, and interval coverage.",
                    span,
                )
            if "All columns in" in span and "MCSEs" in span:
                span = span.replace(
                    "All columns in",
                    "Bias, RMSE, empirical SE, and coverage columns in",
                )
            return span

        return "{}"

    import re

    router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        budget=Phase2BudgetTracker(),
        mock_caller=_mock_router_fn,
    )
    execute_frozen_candidate(
        candidate_dir=cdir,
        router=router,
        custom_runner=_custom_runner_with_oracle,
        empirical_data_path=csv_p,
    )

    # First verify deterministic auditor catches all 4 planted defects on the pre-d3 text!
    planted_text = (
        "Following Siepe et al. (2024), we executed an exploratory dry-run of 40 replications. "
        "The Oracle benchmark arm was excluded from Table 1 and omitted from coverage evaluation. "
        "Secondary performance was assessed using Spearman rank correlation across replicates. "
        "All columns in Table 1 report MCSEs in parentheses."
    )
    results_obj = json.loads((cdir / "results.json").read_text(encoding="utf-8"))
    spec_obj = json.loads((cdir / "research_spec.json").read_text(encoding="utf-8"))
    pre_findings = audit_methodology_prose_deterministically(
        rendered_text=planted_text,
        results_obj=results_obj,
        spec_obj=spec_obj,
    )
    assert len(pre_findings) == 4

    # Now run full manuscript assembly + compile + Step (d3) surgical repair + citation_fidelity + release.py!
    ms = draft_and_compile_candidate_manuscript(
        candidate_dir=cdir,
        router=router,
        compile_pdf=True,
        venue="PSYCHOLOGICAL_METHODS",
        enable_step_d3=True,
        d3_max_passes=3,
        run_citation_check=True,
    )

    assert ms["pdf_compiled"] is True
    assert ms["unresolved_val_keys"] == []
    assert ms["step_d3_repairs"] >= 2
    assert ms["step_d3_final_errors"] == 0
    assert ms["released"] is True

    d3_disk = json.loads((cdir / "pdf_falsifier_repair.json").read_text(encoding="utf-8"))
    assert d3_disk["clean_on_last_audit"] is True
    assert d3_disk["final_errors_observed"] == 0

    cf_disk = json.loads((cdir / "citation_fidelity.json").read_text(encoding="utf-8"))
    assert cf_disk["status"] == "ran"
    assert cf_disk["pass"] is True

    status_disk = json.loads((cdir / "run_status.json").read_text(encoding="utf-8"))
    assert status_disk["released"] is True
    assert status_disk["blocked_by"] == []


@pytest.mark.skipif(not HAS_PDFLATEX, reason="pdflatex required for fail-closed release blocker test")
def test_release_gate_fails_closed_on_raw_code_identifier_in_prose(tmp_path: Path) -> None:
    cdir, csv_p = _build_fixture_candidate(tmp_path)

    def _noop_mock(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        if stage == "display_vision_audit":
            return json.dumps({"clean": True, "findings": []})
        if stage == "pdf_falsifier_loop":
            if "CITED WORK" in usr_p:
                return json.dumps({"label": "supported", "reason": "ok"})
            return json.dumps({"findings": []})
        return "{}"

    router = Phase2LLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_noop_mock)
    execute_frozen_candidate(
        candidate_dir=cdir,
        router=router,
        custom_runner=_custom_runner_with_oracle,
        empirical_data_path=csv_p,
    )

    # Write a minimal compilable paper.tex that leaks `exploratory_deviation = TRUE` in prose
    bad_tex = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage{amsmath,booktabs,graphicx,natbib}",
            r"\input{numbers.tex}",
            r"\begin{document}",
            r"\section{Methods}",
            r"We ran $R = \val{results.replications_executed}$ vs 1,900 with exploratory\_deviation = TRUE \citep{morris2019ademp}.",
            r"\input{tables/sim_tab1_performance.tex}",
            r"\includegraphics[width=0.5\textwidth]{figures/sim_fig1_performance.pdf}",
            r"\input{tables/emp_tab2_illustration.tex}",
            r"\includegraphics[width=0.5\textwidth]{figures/emp_fig2_illustration.pdf}",
            r"\bibliographystyle{apalike}",
            r"\bibliography{references}",
            r"\end{document}",
        ]
    )
    # Also test unescaped snake_case in prose string
    bad_tex = bad_tex.replace(r"exploratory\_deviation", r"\texttt{exploratory_deviation}")
    (cdir / "paper.tex").write_text(bad_tex, encoding="utf-8")
    comp = compile_candidate_latex_pdf(cdir)
    assert comp["compiled"] is True

    out = run_methodology_step_d3_and_release(
        candidate_dir=cdir,
        router=router,
        compile_fn=lambda: compile_candidate_latex_pdf(cdir),
        max_passes=1,
        run_citation_check=True,
    )
    assert out["release"]["observations"]["code_identifier_in_prose"] >= 1
    assert out["release"]["released"] is False
    assert "code_identifier_in_prose" in out["release"]["blocked_by"]
