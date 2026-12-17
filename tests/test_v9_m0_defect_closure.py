"""Milestone M0 (V9) offline tests: optional preregistration/ADEMP framing, paired 2xMCSE unification,
multimodal Display-First rebuild loop, SanityOracle semantic/cross-arm guards, Cross-Section Sync,
and empirical Figure 3 'on y' fix ($0 API calls).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qmars.cli import main as qmars_main
from src import figure_contract
from src.claim_ledger import compile_claim_ledger
from src.numbers import inventory
from src.research.empirical_illustration import _humanize_arm_label, build_empirical_displays
from src.research.gap_discovery import GapMemo, NearestNeighbour
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)
from src.research.methodology_claims import compile_methodology_claim_cards
from src.research.methodology_display_first import run_methodology_display_first
from src.research.phase2_orchestrator import (
    _format_numbers_tex,
    _humanize_display_label,
    _populate_named_contrasts_and_reconcile,
    _resolve_venue_section_headings,
    _sync_sections_deterministically,
    draft_and_compile_candidate_manuscript,
    execute_frozen_candidate,
    validate_generated_sim_ast,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.sanity_oracle import (
    evaluate_sanity_on_results,
    validate_estimator_semantics_ast,
)
from src.research.sim_primitives import (
    compute_cell_metrics_with_mcse,
    compute_pairwise_contrasts,
)
from src.research.v7_bridge import (
    HumanSignOffRequiredError,
    SimulationResultsContract,
    gap_memo_digest,
    red_team_and_freeze_protocol,
)
from src.venues import load_venue

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_preregistration_and_ademp_are_optional_off_by_default(tmp_path: Path) -> None:
    pm_venue = load_venue("PSYCHOLOGICAL_METHODS", REPO_ROOT / "data_registry" / "venues")

    # 1. Default mode (preregister=False, ademp_framing=False): clean social-science headings
    h_std = _resolve_venue_section_headings(pm_venue, preregister=False, ademp_framing=False)
    assert "Preregistered" not in h_std["methods"]
    assert "ADEMP" not in h_std["methods"]
    assert "Simulation" in h_std["methods"]

    # 2. Opt-in mode (preregister=True): preserves explicit ADEMP preregistration heading
    h_pre = _resolve_venue_section_headings(pm_venue, preregister=True, ademp_framing=True)
    assert "ADEMP" in h_pre["methods"] or "Preregistered" in h_pre["methods"]

    # 3. End-to-end display & manuscript framing check in default non-preregistered mode
    memo = GapMemo(
        candidate_contribution="Compare OLS and AIPW estimators across clustered social-science panels.",
        gap_type="neutral_comparison",
        estimand="Population ATE = 0.40.",
        assumptions=("Conditional ignorability",),
        failure_evidence="Linear misspecification biases OLS.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Boulesteix et al. (2013)",
                contribution="Neutral comparison principles.",
                leaves_open="Clustered social survey transfer.",
                resolves="doi:10.1371/journal.pone.0061562",
            ),
        ),
        what_simulation_would_show="Regime-specific trade-offs.",
        what_real_data_would_show="Estimator comparison on real survey data.",
        success_criteria=("Nominal 95% coverage in baseline",),
        kill_criteria=("Tie everywhere",),
        when_the_new_method_should_not_win=("Linear homoskedastic baseline",),
        sign_off="approved",
        sign_off_note="M0 test",
    )
    memo_sha = gap_memo_digest(memo)
    proto = SimulationProtocol(
        title="OLS versus AIPW in Clustered Social Panels",
        gap_type="neutral_comparison",
        aims="Compare arm_a_ols and arm_b_aipw.",
        data_generating_mechanism="Null linear and nonlinear stress DGP.",
        estimands="Population ATE = 0.40.",
        methods="arm_a_ols vs arm_b_aipw.",
        performance_measures=(PerformanceTarget(measure="95% CI coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261217,),
        software="Python 3.12, NumPy",
        gap_memo_sha256=memo_sha,
        neutral_comparison=True,
        confounding_or_bias_scenarios=("Null linear baseline",),
        extra={"arms": ["arm_a_ols", "arm_b_aipw"], "dgp_cells": ["null_baseline"], "preregister": False, "ademp_framing": False},
    )
    cdir = tmp_path / "std_mode_study"
    red_team_and_freeze_protocol(proto, memo, output_dir=cdir)

    def _runner(p: SimulationProtocol, p_sha: str, _out: Path) -> SimulationResultsContract:
        rng = np.random.default_rng(7)
        c1 = compute_cell_metrics_with_mcse(rng.normal(0.4, 0.1, 50), np.full(50, 0.1), 0.4, dgp_id="null_baseline", dgp_label="Null Baseline", method="arm_a_ols")
        c2 = compute_cell_metrics_with_mcse(rng.normal(0.4, 0.11, 50), np.full(50, 0.11), 0.4, dgp_id="null_baseline", dgp_label="Null Baseline", method="arm_b_aipw")
        return SimulationResultsContract(
            protocol_sha256=p_sha,
            gap_memo_sha256=p.gap_memo_sha256,
            title=p.title,
            gap_type=p.gap_type,
            estimand=p.estimands,
            replications_executed=50,
            cells=(c1, c2),
            exploratory_deviation=True,
            deviations=("Executed 50 vs planned 1,900",),
        )

    def _mock_llm(stage: str, sys_p: str, usr_p: str, _rt: StageRoute) -> str:
        if stage == "manuscript_writer":
            # Verify writer system prompt enforces standard non-preregistered framing!
            assert "STANDARD SOCIAL-SCIENCE FRAMING" in sys_p
            if "SECTION 'abstract'" in usr_p:
                return r"We compare estimators over \val{results.replications_executed} replications."
            if "SECTION 'introduction'" in usr_p:
                return r"\section{Introduction} See \ref{sec:estimands} for model details."
            if "SECTION 'methods'" in usr_p:
                return r"\section{Simulation Study Design} Planned \val{results.target_replications} vs \val{results.replications_executed} replications."
            if "SECTION 'results'" in usr_p:
                return r"\section{Monte Carlo Simulation Results} Table~\ref{tab:sim_tab1_performance}."
            return r"\section{Discussion} Practical takeaways."
        return json.dumps({"findings": []})

    router = Phase2LLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_mock_llm)
    execute_frozen_candidate(candidate_dir=cdir, router=router, custom_runner=_runner, run_empirical=False, compile_display_preview=False, vision_audit=False)

    # Table 1 note and caption must NOT print "Preregistered" or "Frozen ADEMP protocol digest" in default mode!
    tab1_tex = (cdir / "tables" / "sim_tab1_performance.tex").read_text(encoding="utf-8")
    assert "Evaluated Scenarios" in tab1_tex
    assert "Preregistered Scenarios" not in tab1_tex
    assert "Frozen ADEMP protocol digest" not in tab1_tex

    ms = draft_and_compile_candidate_manuscript(candidate_dir=cdir, router=router, compile_pdf=False)
    paper_tex = Path(ms["paper_tex"]).read_text(encoding="utf-8")
    assert "Frozen ADEMP Digest" not in paper_tex
    # Also verify undefined \ref{sec:estimands} resolved to Section~\ref{sec:methods}, NEVER "the relevant section"!
    assert "the relevant section" not in paper_tex
    assert r"\ref{sec:methods}" in paper_tex
    assert (cdir / "section_contract.json").is_file()


def test_paired_2xmcse_unification_eliminates_b2_paired_vs_unpaired_contradiction() -> None:
    rng = np.random.default_rng(20261217)
    r = 1900
    theta = 0.50
    base_err = rng.normal(0.0, 0.12, size=r)
    # Arm A has slightly larger error than Arm B on the EXACT same replicate draws (common random numbers)
    est_a = theta + 1.025 * base_err
    est_b = theta + 1.000 * base_err
    se = np.full(r, 0.12)

    c_a = compute_cell_metrics_with_mcse(est_a, se, theta, dgp_id="stress_2", dgp_label="Stress 2", method="arm_a")
    c_b = compute_cell_metrics_with_mcse(est_b, se, theta, dgp_id="stress_2", dgp_label="Stress 2", method="arm_b")
    contract = SimulationResultsContract(
        protocol_sha256="a" * 64,
        gap_memo_sha256="b" * 64,
        title="Paired Contrast Unification Test",
        gap_type="neutral_comparison",
        estimand="iATE",
        replications_executed=r,
        cells=(c_a, c_b),
    )
    results_obj = contract.to_v7_results_object()
    # Before adding paired_contrasts, marginal unpaired 2xMCSE falsely calls A vs B a tie!
    unpaired_rmse = next(
        c for c in results_obj["pairwise_comparisons"] if c["metric"] == "rmse"
    )
    assert unpaired_rmse["exceeds_2mcse"] is False

    # Now attach replicate-paired contrasts (just as generated_sim.py does) and reconcile
    results_obj["paired_contrasts"] = {
        "stress_2": compute_pairwise_contrasts(
            {"arm_a": est_a, "arm_b": est_b},
            theta,
            model_ses_by_method={"arm_a": se, "arm_b": se},
            dgp_id="stress_2",
        )
    }
    _populate_named_contrasts_and_reconcile(results_obj)

    nc_rmse = results_obj["named_contrasts"]["stress_2"]["arm_a_vs_arm_b"]["rmse"]
    assert nc_rmse["contrast_mode"] == "paired"
    assert nc_rmse["exceeds_2mcse"] is True
    assert nc_rmse["winner"] == "arm_b"

    # Both pairwise_comparisons AND Claim Card CLM_METH_PAIRWISE_2XMCSE_MATRIX now agree 100%!
    synced_pw = next(c for c in results_obj["pairwise_comparisons"] if c["metric"] == "rmse")
    assert synced_pw["exceeds_2mcse"] is True
    assert synced_pw["threshold_2mcse"] == pytest.approx(nc_rmse["threshold_2mcse"])

    cards = compile_methodology_claim_cards(spec={}, dr={}, res=results_obj, val_index={})
    mcse_card = next(c for c in cards if c["claim_id"] == "CLM_METH_PAIRWISE_2XMCSE_MATRIX")
    assert mcse_card["computed_facts"]["contrast_mode"] == "paired"
    assert any("arm_b" in s for s in mcse_card["computed_facts"]["separable_contrasts_preview"])


def test_b2_label_humanization_figure2_disambiguation_and_closed_loop_vision_rebuild(tmp_path: Path) -> None:
    # 1. Mixed-case acronyms & sample-size tokens normalized even when input already has spaces
    assert _humanize_display_label("Arm A FE Crve Iate") == "Arm A FE CRVE iATE"
    assert _humanize_display_label("Arm C Clusterweighted Crosstted AIPW Cate") == "Arm C Cluster-Weighted Cross-Fitted AIPW cATE"
    assert _humanize_display_label("Stress 2 Strong ICS High Cv J20") == "Stress 2 Strong ICS High CV J=20"
    assert _humanize_arm_label("arm_b_eb_lmm__iate") == "Arm B EB LMM iATE"

    # 2. Figure 2 disambiguates long arm labels sharing a >38-char prefix (B2 Warning 3)
    emp_res = {
        "dataset_id": "Project_STAR",
        "dataset_full_name": "Tennessee Project STAR Randomized Class-Size Experiment",
        "raw_n": 24262,
        "analytic_n": 11598,
        "n_clusters": 80,
        "causal_or_descriptive_scope": "experimental_rct_contrast",
        "outcome_scale": "standardized_z_score",
        "max_arm_divergence": 0.0085,
        "arm_order": [
            "arm_c_clusterweighted_crossfitted_aipw__iate",
            "arm_c_clusterweighted_crossfitted_aipw__cate",
        ],
        "arms": {
            "arm_c_clusterweighted_crossfitted_aipw__iate": {
                "arm_label": "arm_c_clusterweighted_crossfitted_aipw__iate",
                "estimate": 0.185,
                "se": 0.042,
                "ci_low": 0.103,
                "ci_high": 0.267,
                "runtime_ms": 14.2,
            },
            "arm_c_clusterweighted_crossfitted_aipw__cate": {
                "arm_label": "arm_c_clusterweighted_crossfitted_aipw__cate",
                "estimate": 0.191,
                "se": 0.045,
                "ci_low": 0.103,
                "ci_high": 0.279,
                "runtime_ms": 14.5,
            },
        },
    }
    t2_p, f2_p = build_empirical_displays(emp_res, "c" * 64, tmp_path, preregister=False)
    t2_txt = t2_p.read_text(encoding="utf-8")
    assert "iATE" in t2_txt and "cATE" in t2_txt
    assert "Frozen ADEMP protocol digest" not in t2_txt
    assert f2_p.is_file()

    # Extract rendered PDF text from Figure 2 to confirm BOTH iATE and cATE appear without "..." truncation!
    import fitz

    doc = fitz.open(str(f2_p))
    fig2_text = doc[0].get_text("text")
    doc.close()
    assert "iATE" in fig2_text
    assert "cATE" in fig2_text
    assert "..." not in fig2_text

    # 3. Closed-loop Display-First vision audit rebuilds figure when Pass 1 reports an issue
    (tmp_path / "results.json").write_text(
        json.dumps({"protocol_sha256": "c" * 64, "preregister": False, "empirical_illustration": emp_res}),
        encoding="utf-8",
    )
    vis_calls = {"emp_fig2_illustration": 0}

    def _fake_vision(fig_id: str, _png_b64: str) -> dict[str, Any]:
        vis_calls[fig_id] = vis_calls.get(fig_id, 0) + 1
        if fig_id == "emp_fig2_illustration" and vis_calls[fig_id] == 1:
            return {"ran": True, "clean": False, "findings": [{"severity": "warning", "issue": "tick spacing tight"}]}
        return {"ran": True, "clean": True, "findings": []}

    ds = run_methodology_display_first(
        tmp_path,
        compile_preview=False,
        vision_audit=True,
        vision_caller=_fake_vision,
        max_repair_loops=2,
    )
    assert vis_calls["emp_fig2_illustration"] == 2
    assert ds["summary"]["vision_audit"]["n_figures_repaired"] == 1
    assert ds["figures"][0]["repairs_applied"] == ["rebuilt_figure_layout_pass_1"]


def test_empirical_figure_contract_never_draws_raw_y_placeholder_on_forest_axis() -> None:
    labels = {"X4EVRATNDCLG": "ever attended college"}
    assert figure_contract._readable_feature("y", labels) is None
    assert figure_contract._readable_feature("X4EVRATNDCLG", labels) == "ever attended college"

    results = {
        "estimand": "ATT",
        "engine": {"status": "ok", "plan": {"outcome": "y"}, "population": {"n": 11470}},
        "estimates": {
            "M2": {"method_name": "Propensity-score matching", "point_estimate": 0.0305, "ci_lower": 0.011, "ci_upper": 0.050}
        },
    }
    data_report = {"outcome_variable": "X4EVRATNDCLG", "outcome_type": "binary", "analytic_n": 11470}
    entry = dict(figure_contract.DISPLAY_PRODUCER_REGISTRY["cau_fig1_forest"], id="cau_fig1_forest")
    _fn, kwargs = figure_contract._fallback_forest(entry, results, data_report, labels, "causal")
    assert kwargs["x_label"] == "Estimated ATT on ever attended college (probability points)"
    assert " on y " not in kwargs["x_label"]


def test_sanity_oracle_catches_b2_fe_semantic_drift_and_8x_cross_arm_se_explosion() -> None:
    # 1. Protocol or code claiming FE-CRVE without fixed-effects demeaning/projection fails AST guard
    pooled_ols_only = (
        "import numpy as np\n"
        "from src.research.protocol import verify_frozen\n"
        "def run_study(frozen_protocol_path, output_dir, replications=None):\n"
        "    verify_frozen(None, '')\n"
        "    beta = np.linalg.lstsq(X, y, rcond=None)[0]\n"
        "    return {}\n"
    )
    errs = validate_generated_sim_ast(
        pooled_ols_only,
        arms=["arm_a_fe_crve", "arm_b_eb_lmm"],
        methods_description="Arm A fits OLS with CR2 variance and no cluster fixed effects.",
    )
    assert any("ARM_LABEL_SEMANTIC_MISMATCH" in e for e in errs)
    assert any("ARM_CODE_SEMANTIC_MISMATCH" in e for e in errs)

    # True within-cluster demeaned FE implementation passes semantic check
    true_fe_code = pooled_ols_only.replace("beta =", "y_dm = y - cluster_mean\n    beta =")
    assert (
        validate_estimator_semantics_ast(
            true_fe_code,
            arms=["arm_a_fe_crve"],
            methods_description="Arm A fits within-cluster fixed-effects OLS with CR2 SEs.",
        )
        == []
    )

    # 2. Replay B2's exact 8x cross-arm SE explosion (0.547 vs 4.352 on iATE in stress_3)
    b2_like_results = {
        "replications_executed": 30,
        "simulation_cells": {
            "null_baseline": {
                "arm_a_ols_crve__iate": {"bias": 0.002, "rmse": 0.18, "empirical_se": 0.18, "model_se_mean": 0.178, "coverage": 0.95, "convergence_rate": 1.0},
                "arm_c_cw_aipw__iate": {"bias": 0.001, "rmse": 0.19, "empirical_se": 0.19, "model_se_mean": 0.186, "coverage": 0.95, "convergence_rate": 1.0},
            },
            "stress_3_strong_ics_small_j20": {
                "arm_a_ols_crve__iate": {"bias": 0.12, "rmse": 0.56, "empirical_se": 0.5474, "model_se_mean": 0.2598, "coverage": 0.74, "convergence_rate": 1.0},
                "arm_c_cw_aipw__iate": {"bias": 0.03, "rmse": 4.359, "empirical_se": 4.3516, "model_se_mean": 2.0574, "coverage": 0.89, "convergence_rate": 1.0},
            },
        },
    }
    rep = evaluate_sanity_on_results(b2_like_results, strict_baseline_validity=True)
    assert rep.passed is False
    assert any(v.code == "CROSS_ARM_SE_EXPLOSION" for v in rep.violations)

    # And if a custom study has >5x variance dispersion, Claim Cards mandate explicit prose explanation
    cards = compile_methodology_claim_cards(spec={}, dr={}, res=b2_like_results, val_index={})
    mcse_card = next(c for c in cards if c["claim_id"] == "CLM_METH_PAIRWISE_2XMCSE_MATRIX")
    assert mcse_card["computed_facts"]["extreme_variance_cells"]
    assert any("EXTREME VARIANCE DISCLOSURE" in p for p in mcse_card["explicit_prohibitions"])


def test_cross_section_sync_and_cli_hands_off_vs_default_gate(tmp_path: Path) -> None:
    # 1. Cross-section sync strips `(stress_2)` in abstract & reconciles uncomputed empirical threshold promise
    sec_map = {
        "abstract": "Under the strong-ICS scenario (stress_2), coverage dropped.",
        "introduction": "Aim 3 illustrates all three arms on Project STAR with honest ICS diagnostics and a numeric ICS threshold.",
        "empirical": "No numeric ICS threshold is evaluated for Project STAR.",
    }
    sync_rep = _sync_sections_deterministically(
        sec_map,
        {"empirical_illustration": {"dataset_id": "Project_STAR", "raw_n": 24262, "analytic_n": 11598}},
    )
    assert sync_rep["n_repairs"] == 2
    assert "(stress_2)" not in sec_map["abstract"]
    assert "numeric ICS threshold" not in sec_map["introduction"]

    # 2. CLI default requires `confirm`, while `--hands-off` auto-confirms Candidate #1
    from tests.test_v8_m1_qmars_cli_and_venues import _fake_transport, _fast_sim_runner, _mock_qmars_llm

    w_default = tmp_path / "cli_default_gated"
    router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        budget=Phase2BudgetTracker(auto_save_path=w_default / "budget_ledger.json"),
        mock_caller=_mock_qmars_llm,
    )
    qmars_main(
        ["discover", "--prompt", "Compare survey variance estimators", "--work-dir", str(w_default), "--n-candidates", "1"],
        router=router,
        transport=_fake_transport,
    )
    with pytest.raises(HumanSignOffRequiredError):
        qmars_main(["run", "--work-dir", str(w_default), "--stages", "freeze"], router=router)

    # Passing `--hands-off` auto-confirms Candidate #1 and completes cleanly
    rc_ho = qmars_main(
        ["run", "--work-dir", str(w_default), "--stages", "freeze,execute", "--no-pdf", "--hands-off"],
        router=router,
        custom_runner=_fast_sim_runner,
    )
    assert rc_ho == 0
