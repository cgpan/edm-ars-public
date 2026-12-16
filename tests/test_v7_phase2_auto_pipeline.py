"""Offline unit & integration tests for the automated prompt-driven Phase 2 pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.research.auto_gap_discovery import (
    confirm_gap_candidates,
    discover_methodological_gaps,
)
from src.research.live_scan import (
    build_multi_source_plan,
    collect_multi_source,
    discover_local_datasets,
    parse_arxiv_enriched,
    parse_crossref_enriched,
    parse_semantic_scholar_enriched,
)
from src.research.llm_router import (
    DEFAULT_PROFILE_PATH,
    BudgetExceededError,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
    parse_json_payload,
)
from src.research.phase2_orchestrator import (
    load_session_state,
    run_downstream_for_confirmed,
    validate_generated_sim_ast,
)
from src.research.protocol import SimulationProtocol
from src.research.v7_bridge import (
    HumanSignOffRequiredError,
    SimulationResultsContract,
    run_neutral_comparison_monte_carlo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_SAMPLE_S2_JSON = json.dumps(
    {
        "data": [
            {
                "paperId": "s2_001",
                "title": "Multilevel Multiple Imputation Under Informative Missingness in Longitudinal Panels",
                "year": 2024,
                "authors": [{"name": "Jane Doe"}, {"name": "John Smith"}],
                "venue": "Journal of Educational and Behavioral Statistics",
                "citationCount": 42,
                "abstract": "Evaluates multilevel imputation under MAR but does not compare doubly robust estimators under MNAR.",
                "externalIds": {"DOI": "10.3102/1076998624000001"},
            },
            {
                "paperId": "s2_002",
                "title": "Doubly Robust Estimation for Longitudinal Growth Models With Dropout",
                "year": 2025,
                "authors": [{"name": "Alice Chen"}, {"name": "Bob Lee"}],
                "venue": "Psychological Methods",
                "citationCount": 19,
                "abstract": "Studies AIPW for single-level growth curves; leaves multilevel school clustering unexamined.",
                "externalIds": {"DOI": "10.1037/met0000999", "ArXiv": "2501.01234"},
            },
        ]
    }
)

_SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2503.05678v1</id>
    <published>2025-03-10T00:00:00Z</published>
    <title>Cross-Fitted Doubly Robust Longitudinal Imputation Under Clustering</title>
    <summary>Proposes cross-fitted estimators for clustered missing outcomes without empirical school panel comparison.</summary>
    <author><name>Maria Garcia</name></author>
    <author><name>David Kim</name></author>
  </entry>
</feed>
"""

_SAMPLE_CROSSREF_JSON = json.dumps(
    {
        "message": {
            "items": [
                {
                    "DOI": "10.1007/s11336-023-09999-1",
                    "title": ["Joint Modeling Versus Chained Equations in Three-Level Educational Data"],
                    "author": [{"given": "Simon", "family": "Grund"}, {"given": "Oliver", "family": "Ludtke"}],
                    "container-title": ["Psychometrika"],
                    "issued": {"date-parts": [[2023, 6, 1]]},
                    "is-referenced-by-count": 65,
                }
            ]
        }
    }
)


def _fake_transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
    if "semanticscholar.org" in url:
        return _SAMPLE_S2_JSON, 200
    if "arxiv.org" in url:
        return _SAMPLE_ARXIV_XML, 200
    if "crossref.org" in url:
        return _SAMPLE_CROSSREF_JSON, 200
    return "{}", 404


def _mock_llm(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
    if stage == "query_planner":
        return json.dumps(
            {
                "topic_summary": "Multilevel missing-data methods for longitudinal growth models",
                "semantic_scholar": ["multilevel imputation longitudinal dropout"],
                "arxiv": ["multilevel missing longitudinal"],
                "crossref": ["multilevel multiple imputation educational"],
                "desired_dataset_capabilities": ["multilevel", "longitudinal"],
                "preferred_gap_types": ["neutral_comparison"],
            }
        )
    if stage == "gap_synthesizer":
        return json.dumps(
            {
                "candidates": [
                    {
                        "short_title": "Multilevel MI vs Cross-Fitted DR Under Longitudinal Attrition",
                        "slug": "multilevel_mi_vs_dr_attrition",
                        "gap_type": "neutral_comparison",
                        "target_journal": "Journal of Educational and Behavioral Statistics",
                        "recommended_dataset": "hsls09_public",
                        "estimated_cpu_minutes": 6,
                        "candidate_contribution": "Neutral ADEMP comparison extending P1 and P2 to clustered longitudinal dropout across multilevel MI, IPCW, and cross-fitted DR.",
                        "estimand": "Population average longitudinal slope theta_1 under MAR and MNAR attrition.",
                        "assumptions": ["Conditional MAR in MAR scenarios", "Cluster exchangeability across schools"],
                        "failure_evidence": "Complete-case and single-level MI undercover when school-level dropout correlates with slope heterogeneity.",
                        "proposed_arms": ["Arm_A_CC", "Arm_B_ML_MI", "Arm_C_DR_AIPW"],
                        "nearest_neighbours": [
                            {"paper_id": "P1", "contribution": "Evaluates multilevel MI under MAR.", "leaves_open": "Does not compare against cross-fitted DR or MNAR stress regimes."},
                            {"paper_id": "P2", "contribution": "Derives AIPW for single-level growth models.", "leaves_open": "Ignores multilevel school clustering and informative cluster size."},
                            {"paper_id": "P999", "contribution": "Hallucinated paper that must be dropped!", "leaves_open": "Should never survive grounding!"},
                        ],
                        "what_simulation_would_show": "Bias, RMSE, and 95% CI coverage across MCAR, MAR, and MNAR multilevel dropout.",
                        "what_real_data_would_show": "Divergence of growth estimates across methods on HSLS:09.",
                        "success_criteria": ["Nominal 95% coverage in each method's validity regime"],
                        "kill_criteria": ["Abort if Complete-Case achieves >= 0.92 coverage under strong MAR"],
                        "when_the_new_method_should_not_win": ["MCAR null regime where Complete-Case is simplest and efficient"],
                    },
                    {
                        "short_title": "Chained Equations vs Joint Multilevel Imputation Under Small J",
                        "slug": "fcs_vs_jm_small_j",
                        "gap_type": "neutral_comparison",
                        "target_journal": "Psychometrika",
                        "recommended_dataset": "els_2002",
                        "estimated_cpu_minutes": 8,
                        "candidate_contribution": "Small-cluster comparison of FCS and joint multilevel imputation.",
                        "estimand": "Fixed-effect regression slope under small number of schools J.",
                        "assumptions": ["MAR missingness given school and student covariates"],
                        "failure_evidence": "Asymptotic MI variance underestimates finite-cluster uncertainty at J=20.",
                        "proposed_arms": ["Arm_A_CC", "Arm_B_JM", "Arm_C_FCS"],
                        "nearest_neighbours": [
                            {"paper_id": "P3", "contribution": "Compares JM vs FCS in three-level data.", "leaves_open": "Does not evaluate small-J Barnard-Rubin coverage under informative cluster size."},
                        ],
                        "what_simulation_would_show": "Small-J coverage vs bias across JM and FCS.",
                        "what_real_data_would_show": "Empirical stress test on ELS:2002.",
                        "success_criteria": ["Clear finite-J coverage separation (>2xMCSE)"],
                        "kill_criteria": ["Abort if all arms stay within 0.01 of nominal 0.95 at J=20"],
                        "when_the_new_method_should_not_win": ["Large-J homoskedastic MCAR baseline"],
                    },
                ]
            }
        )
    if stage == "gap_critic":
        return json.dumps(
            {
                "evaluations": [
                    {
                        "candidate_id": 1,
                        "novelty_score": 8.8,
                        "feasibility_score": 9.2,
                        "rigor_score": 8.9,
                        "critic_summary": "Strong neutral comparison with clear non-win MCAR baseline.",
                        "critic_warnings": ["Check HSLS:09 suppressed school IDs before specifying multilevel empirical arm."],
                    },
                    {
                        "candidate_id": 2,
                        "novelty_score": 7.6,
                        "feasibility_score": 8.5,
                        "rigor_score": 8.0,
                        "critic_summary": "Solid finite-J stress test on ELS:2002.",
                        "critic_warnings": [],
                    },
                ]
            }
        )
    if stage == "protocol_drafter":
        return json.dumps(
            {
                "title": "Multilevel MI vs Cross-Fitted DR Under Longitudinal Attrition: A Neutral Comparison",
                "aims": "Neutrally compare Unadjusted, OLS_linear, and AIPW_quadratic across null and confounded regimes.",
                "data_generating_mechanism": "Covariate X ~ N(0,1), propensity expit(0.8*X), quadratic outcome under linear and nonlinear cells.",
                "estimands": "Population average effect theta = 0.50.",
                "methods": "Unadjusted difference in means, OLS_linear regression, and AIPW_quadratic doubly robust estimator.",
                "confounding_or_bias_scenarios": ["Null MCAR baseline", "Nonlinear confounding stress regime"],
                "arms": ["Unadjusted", "OLS_linear", "AIPW_quadratic"],
                "dgp_cells": ["dgp1_linear_confounding", "dgp2_nonlinear_confounding"],
                "empirical_plan": "Descriptive empirical check on local educational panel.",
            }
        )
    if stage == "ademp_red_teamer":
        return json.dumps(
            {
                "verdict": "PASS",
                "critiques": [],
                "overall_assessment": "Clean ADEMP protocol with zero critical or major flaws.",
            }
        )
    if stage == "manuscript_writer":
        if "SECTION 'abstract'" in usr_p:
            return r"We evaluate competing estimators under frozen ADEMP protocol over \val{results.replications_executed} replications \citep{morris2019ademp}."
        if "SECTION 'introduction'" in usr_p:
            return r"\section{Introduction} Methodological comparisons require strict neutrality \citep{boulesteix2013neutral,morris2019ademp}."
        if "SECTION 'methods'" in usr_p:
            return r"\section{Preregistered ADEMP Simulation Design} We follow \citet{siepe2024prereg} and \citet{pawel2024qrp} with $R=\val{results.replications_executed}$."
        if "SECTION 'results'" in usr_p:
            return r"\section{Monte Carlo Simulation Results} Table~\ref{tab:sim_tab1_performance} and Figure~\ref{fig:sim_fig1_performance} report exact results."
        return r"\section{Discussion, Practical Guidance, and Limitations} No single method uniformly dominates \citep{boulesteix2013neutral}."
    if stage == "micro_falsifier":
        return json.dumps({"findings": []})
    return "{}"


def test_parsers_dedupe_and_local_dataset_catalog() -> None:
    s2 = parse_semantic_scholar_enriched(_SAMPLE_S2_JSON)
    ax = parse_arxiv_enriched(_SAMPLE_ARXIV_XML)
    cr = parse_crossref_enriched(_SAMPLE_CROSSREF_JSON)
    assert len(s2) == 2 and s2[0].doi == "10.3102/1076998624000001"
    assert len(ax) == 1 and ax[0].arxiv_id == "2503.05678v1"
    assert len(cr) == 1 and cr[0].venue == "Psychometrika"

    plan = build_multi_source_plan(
        {"semantic_scholar": ["q1", "q2"], "arxiv": ["q1"], "crossref": ["q1"]}
    )
    res = collect_multi_source(plan, _fake_transport)
    # s2 returned twice -> 2 duplicates merged cleanly, leaving 4 unique records
    assert len(res.records) == 4
    assert res.n_duplicates == 2

    datasets = discover_local_datasets(REPO_ROOT)
    ds_ids = {d.dataset_id for d in datasets}
    assert "hsls09_public" in ds_ids
    assert "els_2002" in ds_ids
    # Ensure ZERO sealed directories are ever surfaced
    for d in datasets:
        assert "heldout" not in d.local_path.lower()
        assert "lsar-public" not in d.local_path.lower()


def test_router_deepseek_haiku_profile_and_budget_guard() -> None:
    router = Phase2LLMRouter(profile_path=DEFAULT_PROFILE_PATH, mock_caller=_mock_llm)
    assert router.resolve_route("gap_synthesizer").provider == "deepseek"
    assert router.resolve_route("gap_synthesizer").model == "deepseek-flash"
    assert router.resolve_route("gap_critic").provider == "anthropic"
    assert router.resolve_route("gap_critic").model == "claude-haiku-5-5"
    assert router.resolve_route("ademp_red_teamer").model == "claude-haiku-5-5"
    assert router.resolve_route("final_sonnet_cert").model == "claude-sonnet-5-5"

    # deepseek_only flag forces all anthropic stages onto deepseek-flash
    ds_router = Phase2LLMRouter(
        profile_path=DEFAULT_PROFILE_PATH, mock_caller=_mock_llm, deepseek_only=True
    )
    assert ds_router.resolve_route("gap_critic").provider == "deepseek"
    assert ds_router.resolve_route("ademp_red_teamer").model == "deepseek-flash"

    # Fail-closed BudgetExceededError when cap is reached
    tight_budget = Phase2BudgetTracker(total_cap_usd=0.000001, anthropic_cap_usd=0.000001, deepseek_cap_usd=0.000001)
    tight_router = Phase2LLMRouter(
        profile_path=DEFAULT_PROFILE_PATH, budget=tight_budget, mock_caller=_mock_llm
    )
    tight_router.call("query_planner", "sys", "usr" * 200)
    with pytest.raises(BudgetExceededError):
        tight_router.call("query_planner", "sys", "usr" * 200)


def test_ast_safety_guard_blocks_network_and_sealed_files() -> None:
    bad_net = "import requests\nfrom src.research.protocol import verify_frozen\ndef run_study(): pass\n"
    assert any("Forbidden import" in e for e in validate_generated_sim_ast(bad_net))

    bad_sealed = "p = 'runs/heldout/secret.json'\nverify_frozen()\ndef run_study(): pass\n"
    assert any("Forbidden code token" in e for e in validate_generated_sim_ast(bad_sealed))

    bad_missing_freeze = "import numpy as np\ndef run_study(): return {}\n"
    assert any("verify_frozen" in e for e in validate_generated_sim_ast(bad_missing_freeze))

    good_code = (
        "import numpy as np\n"
        "from src.research.protocol import verify_frozen\n"
        "def run_study(frozen_protocol_path, output_dir, replications=None):\n"
        "    verify_frozen(None, '')\n"
        "    return {}\n"
    )
    assert validate_generated_sim_ast(good_code) == []


def test_end_to_end_discover_gate_confirm_freeze_execute_manuscript(tmp_path: Path) -> None:
    router = Phase2LLMRouter(profile_path=DEFAULT_PROFILE_PATH, mock_caller=_mock_llm)
    work_dir = tmp_path / "auto_session"

    # Phase A: Discover gaps from natural-language prompt
    session = discover_methodological_gaps(
        researcher_prompt="Compare multilevel missing-data imputation vs doubly robust estimation for longitudinal growth curves",
        work_dir=work_dir,
        repo_root=REPO_ROOT,
        router=router,
        transport=_fake_transport,
        n_candidates=2,
    )
    assert session.n_papers_retrieved == 4
    assert len(session.candidates) == 2
    assert Path(session.report_md_path).is_file()

    # Verify hallucinated paper P999 was dropped by deterministic citation grounding!
    c1 = session.candidates[0]
    assert c1.gap_memo.sign_off == "pending"
    assert not c1.gap_memo.may_proceed
    assert all("Hallucinated" not in nn.contribution for nn in c1.gap_memo.nearest_neighbours)
    assert len(c1.gap_memo.nearest_neighbours) == 2
    assert c1.overall_score > session.candidates[1].overall_score
    # Verify raw paper index tokens (P1, P2) were resolved to real short citations in prose
    assert "P1" not in c1.gap_memo.candidate_contribution
    assert "P2" not in c1.gap_memo.candidate_contribution
    assert "Chen & Lee (2025" in c1.gap_memo.candidate_contribution
    assert "Doe & Smith (2024" in c1.gap_memo.candidate_contribution

    # HARD GATE: Downstream MUST refuse to run before human confirmation!
    with pytest.raises(HumanSignOffRequiredError):
        run_downstream_for_confirmed(work_dir=work_dir, router=router, stages=("freeze",))

    # Human explicitly confirms Candidate 1
    conf = confirm_gap_candidates(
        work_dir=work_dir,
        selected_ids=[1],
        sign_off_note="Owner verified neighbours and approved Candidate 1.",
    )
    assert conf["confirmed_candidate_ids"] == [1]

    # Attempting to run unconfirmed Candidate 2 MUST STILL FAIL CLOSED
    with pytest.raises(HumanSignOffRequiredError):
        run_downstream_for_confirmed(
            work_dir=work_dir, router=router, stages=("freeze",), candidate_ids=[2]
        )

    # Phase B: Run freeze -> execute -> manuscript for confirmed Candidate 1
    def _fast_custom_runner(proto: SimulationProtocol, sha: str, cdir: Path) -> SimulationResultsContract:
        return run_neutral_comparison_monte_carlo(protocol=proto, n_obs=120, replications=40)

    out = run_downstream_for_confirmed(
        work_dir=work_dir,
        router=router,
        stages=("freeze", "execute", "manuscript"),
        custom_runner=_fast_custom_runner,
        compile_pdf=False,
    )
    c1_out = out["candidates"]["1"]
    assert c1_out["freeze"]["audit_passed"] is True
    assert c1_out["freeze"]["verdict"] == "PASS"
    assert c1_out["execute"]["n_cells"] == 6
    assert c1_out["execute"]["numbers_tex_keys"] > 20
    assert Path(c1_out["manuscript"]["paper_tex"]).is_file()

    state = load_session_state(work_dir)
    assert state["candidate_stages"]["1"]["confirmed"] is True
    assert state["candidate_stages"]["1"]["frozen"] is True
    assert state["candidate_stages"]["1"]["executed"] is True
    assert (work_dir / "budget_ledger.json").is_file()


def test_parse_json_payload_recovery_and_call_json_retry() -> None:
    # Markdown fence + trailing comma + unescaped LaTeX backslash + raw newline
    messy = '```json\n{"verdict": "PASS", "note": "Check \\sigma and \\alpha\nin model",}\n```'
    parsed = parse_json_payload(messy)
    assert parsed["verdict"] == "PASS"
    assert "\\sigma" in parsed["note"]

    # call_json should retry once when attempt 1 returns malformed JSON
    attempts = {"n": 0}

    def _flaky_mock(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return '{"verdict": "PASS", "broken": "unescaped "quote" here"}'
        return '{"verdict": "PASS", "critiques": []}'

    router = Phase2LLMRouter(profile_path=DEFAULT_PROFILE_PATH, mock_caller=_flaky_mock)
    obj, _res = router.call_json("ademp_red_teamer", "sys", "usr", max_parse_retries=2)
    assert attempts["n"] == 2
    assert obj["verdict"] == "PASS"
