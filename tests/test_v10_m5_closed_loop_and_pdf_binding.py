"""Milestone M5 tests: Non-Compensatory Review Vetoes, Cryptographic `paper_pdf_sha256` Binding & Closed-Loop CLI (`L11`, `L12`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from qmars.cli import main as qmars_main
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from src.numbers import inventory, render_macros
from src.research.empirical_review_gate import (
    EMPIRICAL_DIMENSIONS,
    score_empirical_study,
)
from src.research.llm_router import Phase2BudgetTracker, Phase2LLMRouter, StageRoute
from src.research.methods_review_gate import (
    METHODS_DIMENSIONS,
    score_methodological_study,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.sim_primitives import compute_cell_metrics_with_mcse
from src.research.v7_bridge import SimulationResultsContract

REPO_ROOT = Path(__file__).resolve().parents[1]
V10_PROFILE_PATH = REPO_ROOT / "runs" / "v10_qmars_sonnet_haiku.yaml"


def test_v10_routing_profile_is_pure_ascii_and_widens_scan_years() -> None:
    raw = V10_PROFILE_PATH.read_bytes()
    raw.decode("ascii")
    cfg = yaml.safe_load(raw.decode("utf-8"))
    assert cfg["qmars"]["profile_name"] == "v10_qmars_sonnet_haiku"
    assert cfg["qmars"]["default_scan_years"] == [1975, 2026]
    assert cfg["qmars"]["max_venue_loop_cycles"] == 2
    assert cfg["anthropic"]["prompt_caching"] is True

    router = Phase2LLMRouter(profile_path=V10_PROFILE_PATH, mock_caller=lambda *_: "{}")
    assert router.resolve_route("manuscript_writer").model == "claude-sonnet-5-5"
    assert router.resolve_route("micro_falsifier").model == "claude-haiku-5-5"


def test_empirical_review_gate_non_compensatory_veto_and_e1_release_blocking(tmp_path: Path) -> None:
    # 1. Off-domain dataset + 1e13 figure desync + single-imputation MI -> hard veto <= 4.0 even with 9.0 LLM scores!
    rdir = tmp_path / "emp_veto"
    rdir.mkdir()
    (rdir / "research_spec.json").write_text(
        json.dumps({"target_venue": "STATISTICS_IN_MEDICINE", "dataset_name": "hsls09_public", "task_type": "causal_soo"}),
        encoding="utf-8",
    )
    (rdir / "data_report.json").write_text(json.dumps({"analytic_n": 1000}), encoding="utf-8")
    (rdir / "results.json").write_text(json.dumps({"primary_estimate": 0.22}), encoding="utf-8")
    (rdir / "fig_1_broken.json").write_text(json.dumps({"series": [0.22, 1.9e13]}), encoding="utf-8")
    (rdir / "sensitivity_results.json").write_text(
        json.dumps(
            {
                "unexecuted_declared_checks": ["Oster delta bound"],
                "multiple_imputation_rubin": {"m_imputations": 1, "n_missing_cells_imputed": 150, "between_imputation_var": 0.0},
            }
        ),
        encoding="utf-8",
    )
    (rdir / "paper.tex").write_text(r"\documentclass{article}\begin{document} Clean text \end{document}", encoding="utf-8")
    pdf_bytes = b"%PDF-1.4\n%test-empirical-pdf\n"
    (rdir / "paper.pdf").write_bytes(pdf_bytes)
    (rdir / "run_status.json").write_text(json.dumps({"released": True, "status": "clean"}), encoding="utf-8")

    generous_emp_router = Phase2LLMRouter(
        profile_path=V10_PROFILE_PATH,
        mock_caller=lambda *_: json.dumps({"scores": {d: 9.2 for d in EMPIRICAL_DIMENSIONS}}),
    )
    res = score_empirical_study(rdir, router=generous_emp_router, n_reviews=3)
    assert res.passed is False
    assert res.overall_median <= 4.0
    assert res.paper_pdf_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
    assert "OFF_DOMAIN_DATASET_FOR_VENUE" in res.deterministic_flags
    assert "DISPLAY_METADATA_TABLE_DESYNC" in res.deterministic_flags
    assert "UNEXECUTED_DECLARED_SENSITIVITIES" in res.deterministic_flags
    assert "DETERMINISTIC_SINGLE_IMPUTATION_MASQUERADING_AS_MI" in res.deterministic_flags

    rs_after = json.loads((rdir / "run_status.json").read_text(encoding="utf-8"))
    assert rs_after["released"] is False
    assert "empirical_review_gate_failed" in rs_after["blocked_by"]

    # 2. Exact E1 sub-threshold case (6.000 < 6.20 without hard vetoes) MUST also flip run_status.json released -> False!
    e1_dir = tmp_path / "emp_e1_subthreshold"
    e1_dir.mkdir()
    (e1_dir / "research_spec.json").write_text(
        json.dumps({"target_venue": "AERA_OPEN", "dataset_name": "hsls09_public", "task_type": "causal_soo"}),
        encoding="utf-8",
    )
    (e1_dir / "results.json").write_text(json.dumps({"primary_estimate": 0.15}), encoding="utf-8")
    (e1_dir / "run_status.json").write_text(json.dumps({"released": True, "status": "clean"}), encoding="utf-8")
    sub_router = Phase2LLMRouter(
        profile_path=V10_PROFILE_PATH,
        mock_caller=lambda *_: json.dumps({"scores": {d: 6.0 for d in EMPIRICAL_DIMENSIONS}}),
    )
    res_e1 = score_empirical_study(e1_dir, router=sub_router, n_reviews=3)
    assert res_e1.overall_median == pytest.approx(6.0)
    assert res_e1.passed is False
    assert json.loads((e1_dir / "run_status.json").read_text(encoding="utf-8"))["released"] is False


def test_methods_gate_hard_veto_and_verify_pipeline_stale_pdf_detection(tmp_path: Path) -> None:
    sdir = tmp_path / "meth_m3_stale"
    sdir.mkdir()
    proto = SimulationProtocol(
        title="Stale PDF & Underpowered M3 Veto Test",
        gap_type="neutral_comparison",
        aims="Compare OLS and CW-AIPW",
        data_generating_mechanism="Clustered DGP",
        estimands="iATE = 0.25",
        methods="arm_a_ols vs arm_b_cw_aipw",
        performance_measures=(PerformanceTarget(measure="95% coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(1, 2),
        software="Python 3.12",
        gap_memo_sha256="c" * 64,
    )
    p_sha = proto.digest()
    (sdir / "frozen_protocol.json").write_text(json.dumps(proto.frozen_record()), encoding="utf-8")
    res_payload = {
        "protocol_sha256": p_sha,
        "replications_executed": 250,  # Underpowered 250 < 1900!
        "simulation_cells": {
            "null_baseline": {
                "arm_a_ols": {"bias": 0.0, "rmse": 0.05, "empirical_se": 0.05, "model_se_mean": 0.05, "coverage": 0.95},
                "arm_b_cw_aipw": {"bias": 0.0, "rmse": 0.052, "empirical_se": 0.052, "model_se_mean": 0.052, "coverage": 0.95},
            }
        },
    }
    (sdir / "results.json").write_text(json.dumps(res_payload), encoding="utf-8")
    (sdir / "data_report.json").write_text(json.dumps({"n_cells": 1}), encoding="utf-8")
    entries = inventory(res_payload, {"n_cells": 1})
    (sdir / "numbers.tex").write_text(render_macros(entries), encoding="utf-8")
    (sdir / "claim_ledger.json").write_text(json.dumps({"cards": []}), encoding="utf-8")
    (sdir / "references.bib").write_text("@article{morris2019ademp,\n  author={Tim P. Morris},\n  title={{Using Simulation Studies}},\n  journal={Statistics in Medicine},\n  year={2019}\n}\n", encoding="utf-8")
    # Corrupted math mode `\_` inside equation!
    (sdir / "paper.tex").write_text(
        r"\documentclass{article}\input{numbers.tex}\begin{document}"
        r"Executed \val{results.replications_executed}. \begin{equation}\sum\_i^{N\_pop} X_i\end{equation}"
        r"\end{document}",
        encoding="utf-8",
    )
    pdf_v1 = b"%PDF-1.4\n%version-1\n"
    (sdir / "paper.pdf").write_bytes(pdf_v1)
    pdf_v1_sha = hashlib.sha256(pdf_v1).hexdigest()
    (sdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")

    generous_meth_router = Phase2LLMRouter(
        profile_path=V10_PROFILE_PATH,
        mock_caller=lambda *_: json.dumps({"scores": {d: 9.0 for d in METHODS_DIMENSIONS}, "summary": "Generous mock"}),
    )
    mres = score_methodological_study(sdir, router=generous_meth_router, n_reviews=3)
    assert mres.passed is False
    assert mres.overall_median <= 4.0
    assert len(mres.hard_veto_reasons) >= 2
    assert mres.paper_pdf_sha256 == pdf_v1_sha
    assert json.loads((sdir / "run_status.json").read_text(encoding="utf-8"))["released"] is False

    # Stamp falsifier bound to pdf_v1 and seal provenance -> verify-pipeline PASSES
    (sdir / "v7_posthoc_falsifier.json").write_text(
        json.dumps({"clean": True, "n_errors": 0, "paper_pdf_sha256": pdf_v1_sha}),
        encoding="utf-8",
    )
    emit_provenance_bundle(sdir, track="methodology")
    assert verify_pipeline_bundle(sdir)["verified"] is True

    # Simulate M2 loophole: recompile paper.pdf to pdf_v2 and re-emit provenance WITHOUT re-running falsifier!
    pdf_v2 = b"%PDF-1.4\n%version-2-post-audit-recompile\n"
    (sdir / "paper.pdf").write_bytes(pdf_v2)
    emit_provenance_bundle(sdir, track="methodology")
    v_stale = verify_pipeline_bundle(sdir)
    assert v_stale["verified"] is False
    assert any("Stale audit artifact" in e for e in v_stale["errors"])
    assert qmars_main(["verify-pipeline", "--run-dir", str(sdir)]) == 1


def test_closed_loop_run_loop_and_compare_venues_two_cycle_convergence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    work_dir = tmp_path / "v10_closed_loop_session"

    def _fake_tx(url: str, _params: dict[str, Any]) -> tuple[str, int]:
        if "semanticscholar.org" in url:
            return (
                json.dumps(
                    {
                        "data": [
                            {
                                "paperId": "s2_1",
                                "title": "Small-Sample Cluster-Robust CR2 Variance in Randomized Trials",
                                "year": 2023,
                                "authors": [{"name": "James Pustejovsky"}, {"name": "Elizabeth Tipton"}],
                                "venue": "Journal of Educational and Behavioral Statistics",
                                "abstract": "Evaluates CR2 variance under unbalanced clusters.",
                                "citationCount": 42,
                                "externalIds": {"DOI": "10.3102/1076998623000777"},
                            }
                        ]
                    }
                ),
                200,
            )
        return ("", 200)

    def _loop_mock_llm(stage: str, _sys_p: str, usr_p: str, _rt: StageRoute) -> str:
        if stage == "query_planner":
            return json.dumps({"semantic_scholar": ["cluster robust CR2"], "arxiv": [], "crossref": []})
        if stage == "gap_synthesizer":
            return json.dumps(
                {
                    "candidates": [
                        {
                            "short_title": "CR1 versus Bell-McCaffrey CR2 Across Crossed Small-Cluster Trials",
                            "slug": "cr1_vs_cr2_crossed",
                            "gap_type": "neutral_comparison",
                            "target_journal": "Journal of Educational and Behavioral Statistics",
                            "recommended_dataset": "Project_STAR",
                            "estimated_cpu_minutes": 4,
                            "candidate_contribution": "Crossed G x CV x ICC comparison of CR1 and Bell-McCaffrey CR2.",
                            "estimand": "Cluster treatment effect tau = 0.25",
                            "assumptions": ["Within-school randomization"],
                            "failure_evidence": "CR1 under-covers for G <= 20.",
                            "proposed_arms": ["arm_a_ols_cr1", "arm_b_ols_cr2"],
                            "nearest_neighbours": [{"paper_id": "P1", "contribution": "CR2 fixed effects", "leaves_open": "Crossed CV x ICC boundary"}],
                            "what_simulation_would_show": "CR2 maintains 95% coverage.",
                            "what_real_data_would_show": "Application to Project STAR.",
                            "success_criteria": ["Nominal 95% coverage"],
                            "kill_criteria": ["CR1 and CR2 tie everywhere"],
                            "when_the_new_method_should_not_win": ["Balanced G = 120"],
                        }
                    ]
                }
            )
        if stage == "gap_critic":
            return json.dumps({"evaluations": [{"candidate_id": 1, "novelty_score": 8.4, "feasibility_score": 9.0, "rigor_score": 8.8}]})
        if stage == "protocol_drafter":
            return json.dumps(
                {
                    "title": "Bell-McCaffrey CR2 Versus CR1 Across Crossed Small-Cluster Experimental Designs",
                    "aims": "Evaluate CR1 and Bell-McCaffrey CR2 across a 12-cell crossed factorial grid.",
                    "data_generating_mechanism": "12 crossed cells varying cluster count G and cluster-size CV.",
                    "estimands": "Cluster treatment contrast tau = 0.25.",
                    "methods": "arm_a_ols_cr1 vs arm_b_ols_cr2.",
                    "confounding_or_bias_scenarios": ["Small G with high cluster-size CV"],
                    "arms": ["arm_a_ols_cr1", "arm_b_ols_cr2"],
                    "factorial_factors": {"clusters": [12, 24, 60], "cv": [0.0, 0.4, 0.8, 1.2]},
                }
            )
        if stage == "ademp_red_teamer":
            return json.dumps({"verdict": "PASS", "critiques": []})
        if stage == "micro_falsifier":
            return json.dumps({"findings": []})
        if stage in ("methods_reviewer_dev", "methods_reviewer", "final_sonnet_cert"):
            return json.dumps({"scores": {d: 8.1 for d in METHODS_DIMENSIONS}, "summary": "Strong venue-aligned study."})

        if stage == "manuscript_writer":
            has_loop_remediation = "MANDATORY VENUE-PARITY & EDITORIAL LOOP REMEDIATION DIRECTIVES" in usr_p
            if not has_loop_remediation:
                # Cycle 1: intentionally under-length & zero display equations in theory so VenueParityComparator triggers!
                if "SECTION 'abstract'" in usr_p:
                    return r"Short abstract over $R = \val{results.replications_executed}$ replications \citep{bell2002bias}."
                if "SECTION 'theory'" in usr_p:
                    return r"\section{Theoretical Framework}\label{sec:theory} Brief prose without display equations \citep{bell2002bias}."
                if "SECTION 'introduction'" in usr_p:
                    return r"\section{Introduction}\label{sec:intro} Short intro \citep{pustejovsky2018small}."
                if "SECTION 'methods'" in usr_p:
                    return r"\section{Simulation Study Design}\label{sec:methods} Design over \val{results.replications_executed} replications \citep{morris2019ademp}."
                if "SECTION 'results'" in usr_p:
                    return r"\section{Monte Carlo Simulation Results}\label{sec:results} Table~\ref{tab:sim_tab1_performance} and Figure~\ref{fig:sim_fig1_performance}."
                return r"\section{Discussion}\label{sec:discussion} Short discussion \citep{boulesteix2013neutral}."

            # Cycle 2: responds to loop remediation directives with full word count, >=25 citations, and >=8 equations!
            cite_keys = [
                "morris2019ademp", "boulesteix2013neutral", "siepe2024prereg", "pawel2024qrp",
                "bell2002bias", "pustejovsky2018small", "imbens2016robust", "cameron2008bootstrap",
                "liang1986longitudinal", "mackinnon1985some", "white1980heteroskedasticity", "huber1967behavior",
                "satterthwaite1946approximate", "kenward1997small", "bates2015fitting", "raudenbush2002hierarchical",
                "hedges2007intraclass", "krueger1999experimental", "mosteller1995tennessee", "imbens2015causal",
                "efron1979bootstrap", "rubin1987multiple", "little2019statistical", "lumley2004analysis",
                "binder1983variances", "pustejovsky2023small",
            ]
            # Filter to keys actually in ALLOWED BIBTEX KEYS line
            allowed_m = [line for line in usr_p.splitlines() if line.startswith("ALLOWED BIBTEX KEYS:")]
            allowed_set = {
                k.strip()
                for k in (allowed_m[0].split(":", 1)[1].split(",") if allowed_m else cite_keys)
                if k.strip()
            }
            valid_cites = [k for k in cite_keys if k in allowed_set]
            for extra_k in sorted(allowed_set):
                if len(valid_cites) >= 34:
                    break
                if extra_k not in valid_cites:
                    valid_cites.append(extra_k)
            cite_cmd = r"\citep{" + ",".join(valid_cites[:17]) + "}"
            cite_cmd2 = r"\citep{" + ",".join(valid_cites[17:34]) + "}"
            prose_pad = " ".join(
                ["Finite-sample cluster-robust variance estimation under unbalanced experimental cluster sizes requires bias-reduced linearization and Satterthwaite degrees-of-freedom calibration to preserve nominal confidence interval coverage."]
                * 56
            )
            if "SECTION 'abstract'" in usr_p:
                return (
                    r"Cluster-randomized educational experiments frequently involve few clusters and substantial cluster-size imbalance, causing conventional asymptotic sandwich standard errors to under-estimate sampling variability and inflate false-positive rates. "
                    r"Across $R = \val{results.replications_executed}$ Monte Carlo replications spanning a twelve-cell crossed factorial grid of cluster counts and cluster-size variation, "
                    r"we evaluate standard cluster-robust variance estimation against Bell-McCaffrey bias-reduced linearization "
                    + cite_cmd
                    + r". Bias-reduced linearization with Satterthwaite degrees of freedom preserves nominal ninety-five percent confidence interval coverage under small unbalanced cluster counts while matching asymptotic efficiency in large balanced designs, providing actionable guidance for multi-site educational trials."
                )
            if "SECTION 'introduction'" in usr_p:
                return rf"\section{{Introduction}}\label{{sec:intro}} {prose_pad} {cite_cmd} {cite_cmd2}"
            if "SECTION 'theory'" in usr_p:
                eqs = "\n".join(
                    [
                        rf"\begin{{equation}}\hat{{\theta}}_{{g}} = (X_g^\top X_g)^{{-1}} X_g^\top y_g + \Delta_{{{idx}}}\end{{equation}}"
                        for idx in range(1, 8)
                    ]
                )
                return rf"\section{{Mathematical Formulation and Variance Estimators}}\label{{sec:theory}} {prose_pad} {cite_cmd}\n{eqs}\nThese equations define the sandwich estimators."
            if "SECTION 'methods'" in usr_p:
                return rf"\section{{Simulation Study Design}}\label{{sec:methods}} Executed $R = \val{{results.replications_executed}}$ confirmatory replications. {prose_pad} {cite_cmd}"
            if "SECTION 'results'" in usr_p:
                return (
                    r"\section{Monte Carlo Simulation Results}\label{sec:results} "
                    r"Table~\ref{tab:sim_tab1_performance}, Figure~\ref{fig:sim_fig1_performance}, "
                    r"Figure~\ref{fig:sim_fig3_archetype}, and Appendix Table~\ref{tab:sim_tab_a1_full_grid} "
                    rf"report results across scenarios. {prose_pad} {cite_cmd2}"
                )
            return rf"\section{{Discussion, Practical Guidance, and Limitations}}\label{{sec:discussion}} {prose_pad} {cite_cmd} {cite_cmd2}"

        return "{}"

    def _confirmatory_12cell_runner(proto: SimulationProtocol, p_sha: str, _out: Path) -> SimulationResultsContract:
        rng = np.random.default_rng(202610)
        r_full = proto.replications  # Full confirmatory 1,900 replications!
        dgp_ids = list(proto.extra.get("dgp_cells") or [])
        cells = []
        for idx, did in enumerate(dgp_ids):
            est = rng.normal(0.25, 0.06, r_full)
            se_cr1 = np.full(r_full, 0.06 if idx == 0 else 0.043)
            se_cr2 = np.full(r_full, 0.06 if idx == 0 else 0.059)
            cells.append(compute_cell_metrics_with_mcse(est, se_cr1, 0.25, dgp_id=did, dgp_label=did, method="arm_a_ols_cr1"))
            cells.append(compute_cell_metrics_with_mcse(est, se_cr2, 0.25, dgp_id=did, dgp_label=did, method="arm_b_ols_cr2"))
        return SimulationResultsContract(
            protocol_sha256=p_sha,
            gap_memo_sha256=proto.gap_memo_sha256,
            title=proto.title,
            gap_type=proto.gap_type,
            estimand=proto.estimands,
            replications_executed=r_full,
            cells=tuple(cells),
            exploratory_deviation=False,
            deviations=(),
        )

    router = Phase2LLMRouter(
        profile_path=V10_PROFILE_PATH,
        budget=Phase2BudgetTracker(auto_save_path=work_dir / "budget_ledger.json"),
        mock_caller=_loop_mock_llm,
    )
    assert (
        qmars_main(
            [
                "discover",
                "--prompt",
                "Compare CR1 and Bell-McCaffrey CR2 in cluster-randomized educational trials",
                "--work-dir",
                str(work_dir),
                "--domain",
                "education",
                "--venue",
                "JEBS",
                "--n-candidates",
                "1",
            ],
            router=router,
            transport=_fake_tx,
        )
        == 0
    )
    capsys.readouterr()

    rc_loop = qmars_main(
        [
            "run-loop",
            "--work-dir",
            str(work_dir),
            "--max-cycles",
            "2",
            "--venue",
            "JEBS",
            "--hands-off",
            "--no-pdf",
            "--strict",
        ],
        router=router,
        custom_runner=_confirmatory_12cell_runner,
    )
    capsys.readouterr()
    loop_out = json.loads((work_dir / "venue_loop_history.json").read_text(encoding="utf-8"))
    assert rc_loop == 0
    assert loop_out["cycles_executed"] == 2
    assert loop_out["cycles"][0]["all_converged"] is False
    assert loop_out["cycles"][1]["all_converged"] is True
    assert loop_out["converged"] is True
    assert (work_dir / "VENUE_LOOP_REPORT.md").is_file()

    # Verify CLI `compare-venues --strict` and `verify-pipeline` both pass on the converged session!
    md_out = tmp_path / "venue_comparison.md"
    assert (
        qmars_main(
            ["compare-venues", "--run-dir", str(work_dir), "--venue", "JEBS", "--output-md", str(md_out), "--strict"]
        )
        == 0
    )
    assert md_out.is_file()
    assert "PASS" in md_out.read_text(encoding="utf-8")
    assert qmars_main(["verify-pipeline", "--run-dir", str(work_dir)]) == 0
