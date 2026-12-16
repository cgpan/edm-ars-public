"""Milestone M4 offline tests: 7-D Quantitative-Methods Review Gate & Scientific KG v2 Memory."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.v8_calibrate_methods_gate import (
    prepare_anchor_suite,
    run_methods_gate_calibration,
)
from src.findings_memory import FindingsMemory, admit_methodological_finding
from src.research.auto_gap_discovery import discover_methodological_gaps
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2LLMRouter,
    StageRoute,
)
from src.research.methods_review_gate import (
    DEFAULT_ANCHOR_MANIFEST,
    METHODS_DIMENSIONS,
    aggregate_methods_reviews,
    load_methods_anchor_manifest,
    score_methodological_study,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol


def test_methods_anchor_manifest_is_pure_ascii_and_schema_complete() -> None:
    raw = DEFAULT_ANCHOR_MANIFEST.read_text(encoding="utf-8")
    non_ascii = [ch for ch in raw if ord(ch) >= 128]
    assert not non_ascii, f"Non-ASCII characters found in anchors_methods_v8.yaml: {non_ascii[:5]}"

    manifest = load_methods_anchor_manifest()
    assert manifest["pass_threshold"] == pytest.approx(6.2)
    assert manifest["dimension_floor"] == pytest.approx(4.5)
    assert manifest["review_samples"] == 3

    dim_ids = tuple(d["id"] for d in manifest["dimensions"])
    assert dim_ids == METHODS_DIMENSIONS
    assert len(manifest["positive_anchors"]) == 4
    assert len(manifest["negative_anchors"]) == 4


def test_aggregate_methods_reviews_median_of_3_and_dimension_floor_blocking() -> None:
    # Passing median-of-3 study
    revs_pass = [
        {d: 7.4 for d in METHODS_DIMENSIONS},
        {d: 7.8 for d in METHODS_DIMENSIONS},
        {d: 7.0 for d in METHODS_DIMENSIONS},
    ]
    res_ok = aggregate_methods_reviews(revs_pass)
    assert res_ok.passed is True
    assert res_ok.overall_median == pytest.approx(7.4)
    assert res_ok.failed_dimensions == ()

    # High overall average (~8.3) but ONE dimension below 4.5 floor -> MUST FAIL CLOSED
    revs_floor_fail = []
    for jitter in (-0.2, 0.0, 0.2):
        sample = {d: 9.0 + jitter for d in METHODS_DIMENSIONS}
        sample["boulesteix_neutrality_and_parity"] = 4.1 + jitter
        revs_floor_fail.append({"scores": sample, "summary": "Strawman baseline flaw."})

    res_blocked = aggregate_methods_reviews(revs_floor_fail)
    assert res_blocked.overall_median > 8.0
    assert res_blocked.passed is False
    assert res_blocked.failed_dimensions == ("boulesteix_neutrality_and_parity",)


def test_eight_anchor_calibration_suite_achieves_100_percent_separation(tmp_path: Path) -> None:
    cal_dir = tmp_path / "m4_calibration"
    report = run_methods_gate_calibration(cal_dir, mode="offline", n_reviews=3)

    assert report["calibration_passed"] is True
    assert report["summary"]["positive_passed"] == "4/4"
    assert report["summary"]["negative_rejected"] == "4/4"
    assert report["summary"]["all_targeted_dimensions_blocked"] is True
    assert report["summary"]["strict_score_separation"] is True
    assert report["summary"]["min_positive_overall"] > report["summary"]["max_negative_overall"]
    assert (cal_dir / "calibration_report.json").is_file()
    assert (cal_dir / "calibration_report.md").is_file()

    # Even if an uncalibrated generous LLM returned 9.0 on all 7 dimensions, deterministic QRP
    # caps alone MUST block all 4 negative anchors on their targeted dimension floor (< 4.5)!
    generous_router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        mock_caller=lambda st, sp, up, rt: json.dumps(
            {"scores": {d: 9.0 for d in METHODS_DIMENSIONS}, "summary": "Overly generous mock."}
        ),
    )
    staged = prepare_anchor_suite(tmp_path / "generous_check")
    manifest = load_methods_anchor_manifest()
    for n_spec in manifest["negative_anchors"]:
        nid = n_spec["anchor_id"]
        tdim = n_spec["targeted_dimension"]
        res = score_methodological_study(staged["negative"][nid], router=generous_router, n_reviews=3)
        assert res.passed is False, f"Deterministic cap failed to reject {nid}"
        assert tdim in res.failed_dimensions, f"{nid} did not fail targeted dimension {tdim}"
        assert res.dimension_medians[tdim] < 4.5


def _create_verified_methodological_study_dir(study_dir: Path) -> tuple[SimulationProtocol, str]:
    study_dir.mkdir(parents=True, exist_ok=True)
    proto = SimulationProtocol(
        title="Multilevel Fair CATE Estimators Under Informative Cluster Size",
        gap_type="neutral_comparison",
        aims="Evaluate multilevel CATE estimators under cluster confounding and informative cluster size.",
        data_generating_mechanism="Two-level hierarchical DGP with J=60 clusters and ICS gamma=0.7.",
        estimands="Population subgroup conditional average treatment effect disparity.",
        methods="Arm_A_Linear_CR1 vs Arm_B_Multilevel_AIPW vs Arm_C_Cluster_Weighted_DR.",
        performance_measures=(
            PerformanceTarget(measure="95% CI coverage", target_mcse=0.005, assumed_value=0.95),
        ),
        seeds=(20261216, 20261217, 20261218),
        software="Python 3.12, NumPy, SciPy",
        gap_memo_sha256="a" * 64,
        neutral_comparison=True,
        confounding_or_bias_scenarios=("Null homoskedastic zero-ICS regime where Arm_A_Linear_CR1 ties.",),
        extra={
            "arms": ["Arm_A_Linear_CR1", "Arm_B_Multilevel_AIPW", "Arm_C_Cluster_Weighted_DR"],
            "dgp_cells": ["null_baseline", "stress_ics"],
            "recommended_dataset": "els_2002",
        },
    )
    proto_sha = proto.digest()
    (study_dir / "frozen_protocol.json").write_text(
        json.dumps(proto.frozen_record(), indent=2) + "\n", encoding="utf-8"
    )
    results_obj: dict[str, Any] = {
        "schema_version": "v7-phase2-sim-results/1",
        "protocol_sha256": proto_sha,
        "gap_memo_sha256": "a" * 64,
        "estimand": proto.estimands,
        "replications_executed": proto.replications,
        "methods": ["Arm_A_Linear_CR1", "Arm_B_Multilevel_AIPW", "Arm_C_Cluster_Weighted_DR"],
        "dgp_labels": {"null_baseline": "Null Baseline", "stress_ics": "Informative Cluster Size"},
        "simulation_summary": {
            "primary_method": "Arm_C_Cluster_Weighted_DR",
            "primary_measure": "rmse",
            "primary_value": 0.031,
            "primary_mcse": 0.001,
            "replications": proto.replications,
        },
        "pairwise_comparisons": [
            {
                "dgp_id": "null_baseline",
                "metric": "rmse",
                "method_a": "Arm_A_Linear_CR1",
                "method_b": "Arm_C_Cluster_Weighted_DR",
                "exceeds_2mcse": False,
                "winner": "tie_within_2mcse",
            },
            {
                "dgp_id": "stress_ics",
                "metric": "rmse",
                "method_a": "Arm_A_Linear_CR1",
                "method_b": "Arm_C_Cluster_Weighted_DR",
                "exceeds_2mcse": True,
                "winner": "Arm_C_Cluster_Weighted_DR",
            },
        ],
        "empirical_illustration": {
            "dataset_id": "els_2002",
            "raw_n": 15244,
            "analytic_n": 12400,
        },
    }
    (study_dir / "results.json").write_text(json.dumps(results_obj, indent=2) + "\n", encoding="utf-8")
    (study_dir / "research_spec.json").write_text(
        json.dumps({"title": proto.title, "gap_type": proto.gap_type, "estimand": proto.estimands}, indent=2) + "\n",
        encoding="utf-8",
    )
    (study_dir / "run_status.json").write_text(
        json.dumps({"released": True, "study_type": "methodology", "protocol_sha256": proto_sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    (study_dir / "v7_posthoc_falsifier_deepseek.json").write_text(
        json.dumps({"clean": True, "n_errors": 0, "n_warnings": 0}, indent=2) + "\n",
        encoding="utf-8",
    )
    (study_dir / "v8_methods_review_gate.json").write_text(
        json.dumps({"passed": True, "overall_median": 7.85}, indent=2) + "\n",
        encoding="utf-8",
    )
    return proto, proto_sha


def test_fail_closed_admit_methodological_finding_invariants(tmp_path: Path) -> None:
    kg_path = tmp_path / "memory.yaml"
    sdir = tmp_path / "study_fair_cate"
    _, proto_sha = _create_verified_methodological_study_dir(sdir)

    # 1. Fail closed when released == False
    (sdir / "run_status.json").write_text(json.dumps({"released": False}), encoding="utf-8")
    ok1, reasons1, mem1 = admit_methodological_finding(kg_path, sdir)
    assert ok1 is False
    assert any("not released" in r for r in reasons1)
    assert len(mem1.get_methodological_studies()) == 0

    # Restore released == True, but plant falsifier_errors > 0 -> Fail closed
    (sdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")
    (sdir / "v7_posthoc_falsifier_deepseek.json").write_text(
        json.dumps({"clean": False, "n_errors": 2}), encoding="utf-8"
    )
    ok2, reasons2, _ = admit_methodological_finding(kg_path, sdir)
    assert ok2 is False
    assert any("not clean" in r for r in reasons2)

    # Restore falsifier clean, but tamper with frozen_protocol.json post-freeze -> Fail closed
    (sdir / "v7_posthoc_falsifier_deepseek.json").write_text(
        json.dumps({"clean": True, "n_errors": 0}), encoding="utf-8"
    )
    frozen_orig = json.loads((sdir / "frozen_protocol.json").read_text(encoding="utf-8"))
    tampered = json.loads(json.dumps(frozen_orig))
    tampered["protocol"]["ademp"]["aims"] = "Tampered post-freeze aims!"
    (sdir / "frozen_protocol.json").write_text(json.dumps(tampered), encoding="utf-8")
    ok3, reasons3, _ = admit_methodological_finding(kg_path, sdir)
    assert ok3 is False
    assert any("verify_frozen FAILED" in r for r in reasons3)

    # Restore intact frozen_protocol.json -> ALL 3 invariants hold -> Admitted!
    (sdir / "frozen_protocol.json").write_text(json.dumps(frozen_orig, indent=2) + "\n", encoding="utf-8")
    ok4, reasons4, _ = admit_methodological_finding(kg_path, sdir, study_id="study_fair_cate")
    assert ok4 is True
    assert reasons4 == []

    reloaded = FindingsMemory.load(str(kg_path))
    mnodes = reloaded.get_methodological_studies()
    assert len(mnodes) == 1
    mm = mnodes[0].methodological_metadata
    assert mm["study_id"] == "study_fair_cate"
    assert mm["gap_type"] == "neutral_comparison"
    assert mm["protocol_sha256"] == proto_sha
    assert mm["dataset_illustrated"] == "els_2002"
    assert "Arm_C_Cluster_Weighted_DR" in mm["competing_arms"]
    assert "stress_ics:Arm_C_Cluster_Weighted_DR" in mm["winning_regime"]
    assert "null_baseline" in mm["non_win_regime"]
    assert mm["methods_gate_median"] == pytest.approx(7.85)


def test_discover_methodological_gaps_queries_kg_and_demotes_duplicates(tmp_path: Path) -> None:
    kg_path = tmp_path / "memory.yaml"
    sdir = tmp_path / "study_fair_cate"
    _create_verified_methodological_study_dir(sdir)
    ok, _, _ = admit_methodological_finding(kg_path, sdir, study_id="multilevel_fair_cate_ics")
    assert ok is True

    captured_prompts: dict[str, str] = {}

    def _mock_transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
        if "semanticscholar.org" in url:
            return (
                json.dumps(
                    {
                        "data": [
                            {
                                "title": "Cluster-Robust Double Machine Learning Under Informative Cluster Size",
                                "year": 2024,
                                "venue": "Journal of Educational and Behavioral Statistics",
                                "authors": [{"name": "Elena Rostova"}],
                                "externalIds": {"DOI": "10.3102/10769986241001"},
                                "citationCount": 24,
                                "abstract": "Analyzes cluster-weighted doubly robust estimators under informative cluster sizes.",
                            },
                            {
                                "title": "Longitudinal Network Interference in Multi-Site Behavioral Trials",
                                "year": 2025,
                                "venue": "Psychological Methods",
                                "authors": [{"name": "Marcus Vance"}],
                                "externalIds": {"DOI": "10.1037/met0000777"},
                                "citationCount": 18,
                                "abstract": "Studies spillover interference across dynamic longitudinal clusters.",
                            },
                        ]
                    }
                ),
                200,
            )
        if "arxiv.org" in url:
            return (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom"></feed>',
                200,
            )
        return (json.dumps({"message": {"items": []}}), 200)

    def _mock_caller(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        captured_prompts[stage] = usr_p
        if stage == "query_planner":
            return json.dumps(
                {
                    "topic_summary": "Multilevel fair CATE and network spillover extensions",
                    "semantic_scholar": ["multilevel CATE informative cluster size"],
                    "arxiv": ["informative cluster size"],
                    "crossref": ["multilevel causal inference"],
                    "desired_dataset_capabilities": ["multilevel"],
                    "preferred_gap_types": ["neutral_comparison", "assumption_relaxation"],
                }
            )
        if stage == "gap_synthesizer":
            return json.dumps(
                {
                    "candidates": [
                        {
                            "short_title": "Multilevel Fair CATE Estimators Under Informative Cluster Size",
                            "slug": "multilevel_fair_cate_ics",
                            "gap_type": "neutral_comparison",
                            "target_journal": "JEBS",
                            "recommended_dataset": "els_2002",
                            "estimated_cpu_minutes": 8,
                            "candidate_contribution": "Evaluate multilevel CATE estimators under cluster confounding and informative cluster size.",
                            "estimand": "Population subgroup conditional average treatment effect disparity.",
                            "assumptions": ["Cluster unconfoundedness"],
                            "failure_evidence": "Standard IID learners fail under ICS.",
                            "proposed_arms": ["Arm_A_Linear_CR1", "Arm_B_Multilevel_AIPW"],
                            "nearest_neighbours": [{"paper_id": "P1", "contribution": "CR-DML", "leaves_open": "Subgroup CATE"}],
                            "what_simulation_would_show": "Two-level ICS comparison.",
                            "what_real_data_would_show": "ELS:2002 illustration.",
                            "success_criteria": [">2xMCSE gain"],
                            "kill_criteria": ["Null tie everywhere"],
                            "when_the_new_method_should_not_win": ["Zero ICS homoskedastic baseline"],
                        },
                        {
                            "short_title": "Dynamic Spillover-Robust Multilevel CATE Under Network Interference",
                            "slug": "dynamic_spillover_multilevel_cate",
                            "gap_type": "assumption_relaxation",
                            "target_journal": "Psychological Methods",
                            "recommended_dataset": "Project_STAR",
                            "estimated_cpu_minutes": 9,
                            "candidate_contribution": "Relax SUTVA to peer-spillover interference in multi-site clustered trials.",
                            "estimand": "Direct and peer-exposure conditional treatment effects.",
                            "assumptions": ["Stratified interference"],
                            "failure_evidence": "No-interference AIPW biases direct effects under classroom spillover.",
                            "proposed_arms": ["Arm_A_NoSpillover_AIPW", "Arm_B_ExposureMapping_DR", "Arm_C_Hierarchical_TMLE"],
                            "nearest_neighbours": [{"paper_id": "P2", "contribution": "Spillover trials", "leaves_open": "Finite-sample CATE"}],
                            "what_simulation_would_show": "Spillover vs zero-spillover ADEMP grid.",
                            "what_real_data_would_show": "Project STAR classroom exposure contrast.",
                            "success_criteria": [">2xMCSE bias reduction under spillover"],
                            "kill_criteria": ["Negligible bias at realistic spillover"],
                            "when_the_new_method_should_not_win": ["Zero peer spillover baseline where standard AIPW is more efficient"],
                        },
                    ]
                }
            )
        if stage == "gap_critic":
            # Deliberately give the duplicate a high raw novelty score (9.0) so we prove
            # deterministic KG overlap detection penalizes & demotes it below the novel extension!
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "candidate_id": 1,
                            "novelty_score": 9.0,
                            "feasibility_score": 8.5,
                            "rigor_score": 8.5,
                            "critic_summary": "Looks strong without KG check.",
                            "critic_warnings": [],
                        },
                        {
                            "candidate_id": 2,
                            "novelty_score": 8.4,
                            "feasibility_score": 8.5,
                            "rigor_score": 8.6,
                            "critic_summary": "Genuine spillover extension beyond prior KG study.",
                            "critic_warnings": [],
                        },
                    ]
                }
            )
        raise AssertionError(f"Unexpected stage {stage}")

    router = Phase2LLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_mock_caller)
    repo_root = Path(__file__).resolve().parents[1]
    session = discover_methodological_gaps(
        researcher_prompt="Extend multilevel CATE estimation to classroom spillover interference",
        work_dir=tmp_path / "disc_out",
        repo_root=repo_root,
        router=router,
        transport=_mock_transport,
        n_candidates=2,
        domain="psychology",
        venue="PSYCHOLOGICAL_METHODS",
        findings_memory_path=kg_path,
    )

    # Verify Scientific KG v2 block was injected into BOTH gap_synthesizer and gap_critic prompts
    assert "PRIOR VERIFIED QMARS METHODOLOGICAL STUDIES IN SCIENTIFIC KG V2" in captured_prompts["gap_synthesizer"]
    assert "multilevel_fair_cate_ics" in captured_prompts["gap_synthesizer"]
    assert "PRIOR VERIFIED QMARS METHODOLOGICAL STUDIES IN SCIENTIFIC KG V2" in captured_prompts["gap_critic"]

    # Verify the novel extension ranked #1 and the duplicate was demoted to #2 with SCIENTIFIC_KG_DUPLICATE_WARNING
    assert session.candidates[0].slug == "dynamic_spillover_multilevel_cate"
    assert session.candidates[1].slug == "multilevel_fair_cate_ics"
    assert session.candidates[1].novelty_score <= 2.5
    assert any("SCIENTIFIC_KG_DUPLICATE_WARNING" in w for w in session.candidates[1].critic_warnings)
