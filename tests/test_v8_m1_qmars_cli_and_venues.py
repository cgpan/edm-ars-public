"""Milestone M1 unit & integration tests: `qmars` CLI, env fallback, V8 routing, 7 venues & 3 skills."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import qmars
from qmars.cli import main as qmars_main
from qmars.env import ENV_FALLBACK_MAP, get_env, sync_legacy_env
from src.research.live_scan import DOMAIN_METHODS_ISSNS, build_multi_source_plan
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)
from src.research.protocol import SimulationProtocol
from src.research.v7_bridge import (
    HumanSignOffRequiredError,
    SimulationResultsContract,
    run_neutral_comparison_monte_carlo,
)
from src.skills import SkillRegistry
from src.venues import available_venues, load_venue, structure_block

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_METHODS_VENUES = (
    "PSYCHOLOGICAL_METHODS",
    "PSYCHOMETRIKA",
    "JEBS",
    "MBR",
    "BRM",
    "BIOMETRICAL_JOURNAL",
    "STATISTICS_IN_MEDICINE",
)

LEGACY_VENUES = ("AERA_OPEN", "EDM", "JEDM", "JLA")


def test_qmars_package_identity() -> None:
    assert qmars.__version__ == "11.0.0"
    assert qmars.SYSTEM_NAME == "QMARS"
    assert qmars.SYSTEM_FULL_NAME == "Quantitative Methods Automated Research System"


def test_env_fallback_and_bidirectional_sync() -> None:
    env: dict[str, str] = {
        "QMARS_CACHE_DIR": "/tmp/qmars_cache",
        "EDM_ARS_FINDINGS_MEMORY": "/tmp/legacy_kg.json",
        "QMARS_LSAR_HOME": "/tmp/qmars_lsar",
        "LSAR_HOME": "/tmp/old_lsar",
    }
    assert get_env("QMARS_CACHE_DIR", environ=env) == "/tmp/qmars_cache"
    assert get_env("QMARS_FINDINGS_MEMORY", environ=env) == "/tmp/legacy_kg.json"
    assert get_env("QMARS_CONFIG", default="config.yaml", environ=env) == "config.yaml"
    assert get_env("QMARS_LSAR_HOME", environ=env) == "/tmp/qmars_lsar"

    synced = sync_legacy_env(env)
    # QMARS_* overrides legacy keys so internal V7 modules see QMARS_* transparently
    assert env["EDM_ARS_CACHE_DIR"] == "/tmp/qmars_cache"
    assert env["LSAR_HOME"] == "/tmp/qmars_lsar"
    # Legacy-only variable populates QMARS_*
    assert env["QMARS_FINDINGS_MEMORY"] == "/tmp/legacy_kg.json"
    assert "EDM_ARS_CACHE_DIR" in synced
    assert set(ENV_FALLBACK_MAP) >= {
        "QMARS_CACHE_DIR",
        "QMARS_FINDINGS_MEMORY",
        "QMARS_CONFIG",
        "QMARS_LSAR_HOME",
    }


def test_v8_routing_profile_and_deepseek_v4_pro_ban() -> None:
    assert V8_DEFAULT_PROFILE_PATH.is_file()
    router = Phase2LLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH)
    routine_stages = (
        "query_planner",
        "gap_synthesizer",
        "gap_critic",
        "protocol_drafter",
        "ademp_red_teamer",
        "sim_codegen",
        "empirical_codegen",
        "display_vision_audit",
        "manuscript_writer",
        "micro_falsifier",
        "pdf_falsifier_loop",
        "methods_reviewer_dev",
    )
    for stage in routine_stages:
        rt = router.resolve_route(stage)
        assert rt.model in {"deepseek-flash", "claude-haiku-5-5"}, f"{stage} routed to {rt.model}"
        assert rt.model != "deepseek-v4-pro"

    cert_rt = router.resolve_route("final_sonnet_cert")
    assert cert_rt.provider == "anthropic"
    assert cert_rt.model == "claude-sonnet-5-5"

    # Fail-closed guard against deepseek-v4-pro in config or route_override
    with pytest.raises(ValueError, match="deepseek-v4-pro"):
        Phase2LLMRouter(
            config={"qmars": {"stages": {"manuscript_writer": {"provider": "deepseek", "model": "deepseek-v4-pro"}}}}
        )

    with pytest.raises(ValueError, match="deepseek-v4-pro"):
        router.call(
            "manuscript_writer",
            "sys",
            "usr",
            route_override=StageRoute(stage="manuscript_writer", provider="deepseek", model="deepseek-v4-pro"),
        )


@pytest.mark.parametrize("venue_name", NEW_METHODS_VENUES)
def test_seven_quantitative_methods_venues_load_and_are_ascii(venue_name: str) -> None:
    yaml_path = REPO_ROOT / "data_registry" / "venues" / f"{venue_name.lower()}.yaml"
    assert yaml_path.is_file()
    raw_text = yaml_path.read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in raw_text), f"Non-ASCII char in {yaml_path}"

    prof = load_venue(venue_name, REPO_ROOT / "data_registry" / "venues")
    assert prof.name == venue_name
    assert prof.lsar_venue == venue_name
    assert prof.style == "journal"
    assert prof.required_class == "apa7"
    assert prof.template == "templates/paper_template_journal.tex"
    assert len(prof.structure) >= 5
    assert prof.body_words_target and prof.body_words_target >= 8000
    assert prof.abstract_words_max and prof.abstract_words_max <= 300
    block = structure_block(prof)
    assert prof.full_name in block


def test_all_eleven_venues_available() -> None:
    venues = set(available_venues(REPO_ROOT / "data_registry" / "venues"))
    assert set(LEGACY_VENUES) | set(NEW_METHODS_VENUES) <= venues
    assert len(venues) >= 11


def test_three_new_methodology_skills_load_and_compose() -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    for sk_name in ("ademp-preregistration", "boulesteix-neutrality", "mcse-two-sigma-reporting"):
        sk = reg.get(sk_name)
        assert sk is not None, f"Missing skill {sk_name}"
        assert sk.layer == "methodology"
        assert sk.rule_severity == "mandatory"
        assert "simulation" in sk.applicable_task_types

    matched = reg.match_and_compose(
        stage="Writer",
        task_type="simulation",
        dataset="els_2002",
        context="ADEMP neutral comparison with Morris MCSE",
    )
    matched_names = {s.name for s in matched}
    assert {
        "ademp-preregistration",
        "boulesteix-neutrality",
        "mcse-two-sigma-reporting",
    } <= matched_names


def test_domain_aware_crossref_issn_filtering() -> None:
    for dom in ("general", "psychology", "biostatistics", "education", "econometrics", "social_science"):
        plan = build_multi_source_plan(
            {"crossref": ["neutral comparison simulation", "missing data longitudinal"]},
            domain=dom,
        )
        assert len(plan) == 2
        first_filter = plan[0].params["filter"]
        assert "issn:" in first_filter
        for issn in DOMAIN_METHODS_ISSNS[dom][:2]:
            assert f"issn:{issn}" in first_filter
        # Second query stays broad for interdisciplinary recall
        assert "issn:" not in plan[1].params["filter"]


def _fake_transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
    if "semanticscholar.org" in url:
        return (
            json.dumps(
                {
                    "data": [
                        {
                            "paperId": "s2_b1",
                            "title": "Neutral Comparison of Complex Survey Variance Estimators",
                            "year": 2024,
                            "authors": [{"name": "Samuel Pawel"}, {"name": "Anne-Laure Boulesteix"}],
                            "venue": "Biometrical Journal",
                            "citationCount": 31,
                            "abstract": "Evaluates QRP risks in biostatistical simulations without multi-country survey weights.",
                            "externalIds": {"DOI": "10.1002/bimj.20240001"},
                        },
                        {
                            "paperId": "s2_b2",
                            "title": "Jackknife versus Bootstrap Variance Under Informative Sampling",
                            "year": 2025,
                            "authors": [{"name": "Tim Morris"}],
                            "venue": "Statistics in Medicine",
                            "citationCount": 18,
                            "abstract": "Studies single-country replicate weights; leaves cross-national heterogeneity open.",
                            "externalIds": {"DOI": "10.1002/sim.20250002"},
                        },
                    ]
                }
            ),
            200,
        )
    if "arxiv.org" in url:
        return (
            """<?xml version="1.0" encoding="UTF-8"?>
            <feed xmlns="http://www.w3.org/2005/Atom">
              <entry>
                <id>http://arxiv.org/abs/2504.09999v1</id>
                <published>2025-04-01T00:00:00Z</published>
                <title>Design-Based Conformal Inference for Complex Surveys</title>
                <summary>Asymptotic survey theory without finite-cluster ADEMP comparison.</summary>
                <author><name>Elena Rossi</name></author>
              </entry>
            </feed>""",
            200,
        )
    if "crossref.org" in url:
        return (
            json.dumps(
                {
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1037/met0000777",
                                "title": ["Finite-Sample Survey Replication in Cross-National Panels"],
                                "author": [{"given": "Daniel", "family": "Heck"}],
                                "container-title": ["Psychological Methods"],
                                "issued": {"date-parts": [[2024, 5, 1]]},
                                "is-referenced-by-count": 22,
                            }
                        ]
                    }
                }
            ),
            200,
        )
    return "{}", 404


def _mock_qmars_llm(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
    if stage == "query_planner":
        assert "biostatistics" in usr_p.lower() or "biometrical" in sys_p.lower()
        return json.dumps(
            {
                "topic_summary": "Survey variance estimation neutral comparison",
                "semantic_scholar": ["survey variance neutral comparison"],
                "arxiv": ["survey variance bootstrap"],
                "crossref": ["replicate variance complex survey"],
                "desired_dataset_capabilities": ["multi_country", "survey_weights"],
                "preferred_gap_types": ["neutral_comparison"],
            }
        )
    if stage == "gap_synthesizer":
        return json.dumps(
            {
                "candidates": [
                    {
                        "short_title": "Linearization vs Replicate Variance in Cross-National Surveys",
                        "slug": "linearization_vs_replicate_survey",
                        "gap_type": "neutral_comparison",
                        "target_journal": "Biometrical Journal",
                        "recommended_dataset": "ESS_Round_6_2012",
                        "estimated_cpu_minutes": 4,
                        "candidate_contribution": "Neutral ADEMP comparison extending P1 and P2 to cross-national survey designs.",
                        "estimand": "Population weighted mean difference theta = 0.50.",
                        "assumptions": ["Probability sampling with bounded design weights"],
                        "failure_evidence": "Naive i.i.d. SEs undercover under clustering and unequal weights.",
                        "proposed_arms": ["Unadjusted", "OLS_linear", "AIPW_quadratic"],
                        "nearest_neighbours": [
                            {"paper_id": "P1", "contribution": "Studies QRP risks.", "leaves_open": "No cross-national survey weights."},
                            {"paper_id": "P2", "contribution": "Single-country replicate weights.", "leaves_open": "No multi-country unequal-weight stress test."},
                        ],
                        "what_simulation_would_show": "Coverage and RMSE across weight skewness regimes.",
                        "what_real_data_would_show": "Empirical illustration on ESS_Round_6_2012.",
                        "success_criteria": ["Nominal 95% coverage in validity zone"],
                        "kill_criteria": ["Abort if naive SEs achieve >= 0.94 coverage under cluster design"],
                        "when_the_new_method_should_not_win": ["Equal-weight i.i.d. baseline where classical SE is exact"],
                    }
                ]
            }
        )
    if stage == "gap_critic":
        return json.dumps(
            {
                "evaluations": [
                    {
                        "candidate_id": 1,
                        "novelty_score": 8.7,
                        "feasibility_score": 9.1,
                        "rigor_score": 8.9,
                        "critic_summary": "Clean non-education cross-national survey neutral comparison.",
                        "critic_warnings": [],
                    }
                ]
            }
        )
    if stage == "protocol_drafter":
        return json.dumps(
            {
                "title": "Linearization vs Replicate Variance in Cross-National Surveys",
                "aims": "Compare Unadjusted, OLS_linear, and AIPW_quadratic neutrally.",
                "data_generating_mechanism": "Null equal-weight baseline and confounded stress regime.",
                "estimands": "Population effect theta = 0.50.",
                "methods": "Unadjusted, OLS_linear, and AIPW_quadratic.",
                "confounding_or_bias_scenarios": ["Equal-weight null", "Nonlinear confounding"],
                "arms": ["Unadjusted", "OLS_linear", "AIPW_quadratic"],
                "dgp_cells": ["dgp1_linear_confounding", "dgp2_nonlinear_confounding"],
                "empirical_plan": "Illustration on ESS_Round_6_2012.",
            }
        )
    if stage == "ademp_red_teamer":
        return json.dumps({"verdict": "PASS", "critiques": [], "overall_assessment": "Clean ADEMP protocol."})
    if stage == "manuscript_writer":
        if "SECTION 'abstract'" in usr_p:
            return r"Neutral ADEMP simulation over \val{results.replications_executed} replications \citep{morris2019ademp}."
        if "SECTION 'introduction'" in usr_p:
            return r"\section{Introduction} Following \citet{boulesteix2013neutral} and \citet{pawel2024qrp}."
        if "SECTION 'methods'" in usr_p:
            return r"\section{Preregistered ADEMP Simulation Design} $R = \val{results.replications_executed}$ \citep{siepe2024prereg}."
        if "SECTION 'results'" in usr_p:
            return r"\section{Monte Carlo Simulation Results} See Table~\ref{tab:sim_tab1_performance} and Figure~\ref{fig:sim_fig1_performance}."
        return r"\section{Discussion, Practical Guidance, and Limitations} Equal-weight baseline favors simple estimators."
    if stage == "micro_falsifier":
        return json.dumps({"findings": []})
    return "{}"


def _fast_sim_runner(proto: SimulationProtocol, proto_sha: str, out_dir: Path) -> SimulationResultsContract:
    return run_neutral_comparison_monte_carlo(
        protocol=proto,
        replications=30,
        n_obs=120,
    )


def test_qmars_cli_methodology_flow_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work_dir = tmp_path / "qmars_m1_session"
    router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        budget=Phase2BudgetTracker(auto_save_path=work_dir / "budget_ledger.json"),
        mock_caller=_mock_qmars_llm,
    )

    rc = qmars_main(
        [
            "discover",
            "--prompt",
            "Compare complex survey variance estimators in cross-national panels",
            "--work-dir",
            str(work_dir),
            "--domain",
            "biostatistics",
            "--venue",
            "BIOMETRICAL_JOURNAL",
            "--n-candidates",
            "1",
        ],
        router=router,
        transport=_fake_transport,
    )
    assert rc == 0
    capsys.readouterr()

    # Fail-closed gate: running before `confirm` MUST raise HumanSignOffRequiredError
    with pytest.raises(HumanSignOffRequiredError):
        qmars_main(["run", "--work-dir", str(work_dir), "--stages", "freeze"], router=router)

    # Confirm candidate 1
    rc_conf = qmars_main(["confirm", "--work-dir", str(work_dir), "--select", "1", "--note", "M1 test sign-off"])
    assert rc_conf == 0
    capsys.readouterr()

    # Run freeze + execute + manuscript (without pdflatex for fast unit test)
    rc_run = qmars_main(
        [
            "run",
            "--work-dir",
            str(work_dir),
            "--stages",
            "freeze,execute,manuscript",
            "--venue",
            "BIOMETRICAL_JOURNAL",
            "--no-pdf",
        ],
        router=router,
        custom_runner=_fast_sim_runner,
    )
    assert rc_run == 0
    capsys.readouterr()

    # Check JSON status output
    rc_st = qmars_main(["status", "--work-dir", str(work_dir), "--json"])
    assert rc_st == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["state"]["domain"] == "biostatistics"
    assert st_out["state"]["target_venue"] == "BIOMETRICAL_JOURNAL"
    assert st_out["state"]["confirmed_candidate_ids"] == [1]
    assert st_out["state"]["candidate_stages"]["1"]["frozen"] is True
    assert st_out["state"]["candidate_stages"]["1"]["executed"] is True


def test_qmars_cli_subcommands_and_delegation_via_subprocess(tmp_path: Path) -> None:
    # 1. `python -m qmars --help` and `scripts/qmars.py --version`
    help_proc = subprocess.run(
        [sys.executable, "-m", "qmars", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    for subcmd in ("discover", "confirm", "run", "status", "empirical", "onboard"):
        assert subcmd in help_proc.stdout

    ver_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "qmars.py"), "--version"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert f"QMARS {qmars.__version__}" in ver_proc.stdout

    # 2. `python -m qmars onboard --help` delegates to src.dataset_stage
    onb_proc = subprocess.run(
        [sys.executable, "-m", "qmars", "onboard", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "--files" in onb_proc.stdout and "--docs" in onb_proc.stdout

    # 3. `python -m qmars empirical --dry-run` delegates cleanly to src.main ($0 spend)
    emp_out = tmp_path / "emp_dry_run"
    emp_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "qmars",
            "empirical",
            "--dry-run",
            "--research-spec",
            str(REPO_ROOT / "runs" / "fixtures" / "spec_x1mtheff_x4college.json"),
            "--output-dir",
            str(emp_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "DRY RUN" in emp_proc.stdout
    assert "causal_soo" in emp_proc.stdout
