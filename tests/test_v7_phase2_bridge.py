"""Offline unit & end-to-end dry-run tests for V7 M4.3 Phase 2 Methodological Track Unification."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src.claim_ledger import compile_claim_ledger
from src.research.gap_discovery import (
    SIGNOFF_APPROVED,
    SIGNOFF_PENDING,
    GapMemo,
    NearestNeighbour,
)
from src.research.protocol import PerformanceTarget, ProtocolError, SimulationProtocol
from src.research.v7_bridge import (
    HumanSignOffRequiredError,
    SimulationCellResult,
    SimulationContractError,
    SimulationResultsContract,
    audit_ademp_protocol,
    gap_memo_digest,
    red_team_and_freeze_protocol,
    run_neutral_comparison_monte_carlo,
    run_phase2_stage0,
    run_phase2_v7_dry_run,
)


def _offline_transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
    if "arxiv" in url:
        body = (
            "<feed><entry>"
            "<title>Doubly Robust Estimators Under Nonlinear Confounding</title>"
            "<id>http://arxiv.org/abs/2501.00001</id>"
            "<published>2025-01-10</published>"
            "<summary>Compares linear OLS and AIPW estimators under misspecification.</summary>"
            "</entry></feed>"
        )
        return body, 200
    body = json.dumps(
        {
            "results": [
                {
                    "title": "Neutral Comparison of Propensity and Doubly Robust Estimators in Education",
                    "doi": "10.1000/jebs.2025.001",
                    "publication_year": 2025,
                }
            ]
        }
    )
    return body, 200


def _sample_gap_memo(*, sign_off: str = SIGNOFF_APPROVED) -> GapMemo:
    return GapMemo(
        candidate_contribution="Neutral comparison of Unadjusted, OLS, and quadratic AIPW under nonlinear confounding.",
        gap_type="neutral_comparison",
        estimand="Average treatment effect (ATE)",
        assumptions=("Conditional exchangeability given X", "Positivity on [0.05, 0.95]", "SUTVA"),
        failure_evidence="Linear OLS can show bias or inflated RMSE when outcome response is nonlinear in X.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Kang & Schafer (2007)",
                contribution="Evaluated DR estimators under dual misspecification.",
                leaves_open="Does not report 2xMCSE separability across quadratic educational outcome DGPs.",
                resolves="10.1214/07-STS227",
            ),
        ),
        what_simulation_would_show="Bias, RMSE, empirical SE, and 95% CI coverage with MCSEs across linear and nonlinear DGPs.",
        what_real_data_would_show="Sensitivity of HSLS:09 college enrollment ATE estimates across functional forms.",
        success_criteria=("All cells run to preregistered replication count with MCSEs reported",),
        kill_criteria=("Estimator fails to converge in >10% of replicates",),
        when_the_new_method_should_not_win=("Under correctly specified linear outcome, OLS should match or beat quadratic AIPW in RMSE",),
        sign_off=sign_off,
        sign_off_note="Owner approved for neutral comparison dry run" if sign_off == SIGNOFF_APPROVED else "",
    )


def _sample_protocol(memo: GapMemo, *, target_mcse: float = 0.025) -> SimulationProtocol:
    # target_mcse=0.025 at coverage=0.95 -> R = ceil(0.95*0.05/0.025^2) = 76 -> min 100 replications
    return SimulationProtocol(
        title="Neutral Comparison of Linear OLS and Quadratic AIPW Under Nonlinear Confounding",
        gap_type="neutral_comparison",
        aims="Neutrally compare bias, RMSE, empirical SE, and 95% coverage of Unadjusted, OLS_linear, and AIPW_quadratic.",
        data_generating_mechanism="Two DGPs (linear vs. quadratic outcome in X ~ N(0,1)) with logistic treatment propensity.",
        estimands="Population ATE = 0.50",
        methods="Unadjusted, OLS_linear, AIPW_quadratic",
        performance_measures=(PerformanceTarget(measure="95% CI coverage", target_mcse=target_mcse, assumed_value=0.95),),
        seeds=(20261212,),
        software="Python 3.12 / NumPy",
        gap_memo_sha256=gap_memo_digest(memo),
        neutral_comparison=True,
        confounding_or_bias_scenarios=("DGP1_linear_good_overlap (OLS oracle)", "DGP2_nonlinear_misspecified (linear bias)"),
    )


class TestStage0HumanSignOffAndStage1Freeze:
    def test_stage0_blocks_unapproved_gap_memo_fail_closed(self, tmp_path: Path) -> None:
        pending_memo = _sample_gap_memo(sign_off=SIGNOFF_PENDING)
        with pytest.raises(HumanSignOffRequiredError):
            run_phase2_stage0(
                topic="doubly robust educational evaluation",
                transport=_offline_transport,
                gap_memo=pending_memo,
                output_dir=tmp_path / "stage0_pending",
            )
        # Memo & trend scan are persisted for human review before raising
        assert (tmp_path / "stage0_pending" / "gap_memo.md").is_file()
        assert (tmp_path / "stage0_pending" / "trend_scan.json").is_file()

    def test_stage1_red_teamer_patches_protocol_before_sha256_freeze(self, tmp_path: Path) -> None:
        memo = _sample_gap_memo(sign_off=SIGNOFF_APPROVED)
        # Deliberately omit adversarial scenarios initially so Red-Teamer flags it
        weak_proto = SimulationProtocol(
            title="Neutral Comparison Study",
            gap_type="neutral_comparison",
            aims="Compare Unadjusted, OLS_linear, and AIPW_quadratic.",
            data_generating_mechanism="Linear and nonlinear DGPs.",
            estimands="ATE = 0.50",
            methods="Unadjusted, OLS_linear, AIPW_quadratic",
            performance_measures=(PerformanceTarget(measure="coverage", target_mcse=0.025, assumed_value=0.95),),
            seeds=(42,),
            software="Python / NumPy",
            gap_memo_sha256=gap_memo_digest(memo),
            neutral_comparison=True,
            confounding_or_bias_scenarios=(),
        )
        assert audit_ademp_protocol(weak_proto, memo)["n_major"] == 1

        def _fake_rt(proto: SimulationProtocol, _memo: GapMemo) -> dict[str, Any]:
            return {
                "verdict": "PATCH_REQUIRED",
                "critiques": [{"severity": "major", "issue": "Missing adversarial scenario where OLS wins"}],
            }

        def _fake_patch(proto: SimulationProtocol, _crit: dict[str, Any]) -> SimulationProtocol:
            return _sample_protocol(memo)

        frozen = red_team_and_freeze_protocol(
            weak_proto,
            memo,
            output_dir=tmp_path / "stage1",
            red_teamer_fn=_fake_rt,
            patch_protocol_fn=_fake_patch,
        )
        assert frozen.patched_pre_freeze is True
        assert frozen.protocol_sha256 == frozen.protocol.digest()
        assert frozen.protocol_sha256 != weak_proto.digest()
        assert frozen.audit["n_major"] == 0
        assert Path(frozen.frozen_json_path).is_file()
        assert (tmp_path / "stage1" / "ademp_red_team_report.json").is_file()

    def test_stage1_refuses_to_freeze_mismatched_gap_memo_sha(self, tmp_path: Path) -> None:
        memo = _sample_gap_memo(sign_off=SIGNOFF_APPROVED)
        bad_proto = SimulationProtocol(
            title="Bad Digest",
            gap_type="neutral_comparison",
            aims="Compare A and B.",
            data_generating_mechanism="DGP",
            estimands="ATE",
            methods="A, B",
            performance_measures=(PerformanceTarget(measure="coverage", target_mcse=0.025),),
            seeds=(1,),
            software="Python",
            gap_memo_sha256="deadbeef",
        )
        with pytest.raises(ProtocolError):
            red_team_and_freeze_protocol(bad_proto, memo, output_dir=tmp_path / "bad_freeze")


class TestSimulationResultsContractAndClaimCards:
    def test_contract_rejects_tampered_protocol_digest_and_computes_2mcse_bounds(self) -> None:
        memo = _sample_gap_memo(sign_off=SIGNOFF_APPROVED)
        proto = _sample_protocol(memo)

        c1 = SimulationCellResult(
            dgp_id="DGP1",
            dgp_label="Linear DGP",
            method="MethodA",
            replications=100,
            true_estimand=0.50,
            bias=0.002,
            bias_mcse=0.005,
            rmse=0.100,
            rmse_mcse=0.008,
            empirical_se=0.100,
            empirical_se_mcse=0.007,
            coverage=0.95,
            coverage_mcse=0.022,
        )
        c2 = SimulationCellResult(
            dgp_id="DGP1",
            dgp_label="Linear DGP",
            method="MethodB",
            replications=100,
            true_estimand=0.50,
            bias=0.004,
            bias_mcse=0.005,
            rmse=0.105,  # diff=0.005 <= 2*sqrt(0.008^2+0.008^2)=0.0226 -> indistinguishable!
            rmse_mcse=0.008,
            empirical_se=0.105,
            empirical_se_mcse=0.007,
            coverage=0.80,  # deviates from 0.95 by 0.15 > 2*0.04=0.08!
            coverage_mcse=0.04,
            non_converged_count=3,
        )
        contract = SimulationResultsContract(
            protocol_sha256="wrong_digest",
            gap_memo_sha256=proto.gap_memo_sha256,
            title=proto.title,
            gap_type=proto.gap_type,
            estimand=proto.estimands,
            replications_executed=100,
            cells=(c1, c2),
        )
        with pytest.raises(SimulationContractError):
            contract.validate_against_protocol(proto)

        # Verify 2×MCSE pairwise comparison caught RMSE tie within Monte Carlo error
        rmse_cmp = [p for p in contract.pairwise_comparisons if p["metric"] == "rmse"][0]
        assert rmse_cmp["exceeds_2mcse"] is False
        assert rmse_cmp["winner"] == "indistinguishable_within_2mcse"
        assert c2.coverage_deviates_2mcse is True

        # Compile simulation Claim Cards and verify 2×MCSE & non-convergence prohibitions
        ledger = compile_claim_ledger(
            research_spec=contract.to_v7_research_spec(proto),
            data_report=contract.to_v7_data_report(),
            results_object=contract.to_v7_results_object(),
        )
        assert ledger["study_family"] == "simulation"
        claim_ids = {c["claim_id"] for c in ledger["claims"]}
        assert "CLM_SIM_PROTOCOL_FREEZE" in claim_ids
        assert "CLM_SIM_DGP_DGP1" in claim_ids
        assert "CLM_SIM_MCSE_SEPARATION" in claim_ids
        assert "CLM_SIM_CONVERGENCE_AND_COVERAGE" in claim_ids
        all_prohibs = " ".join(p for c in ledger["claims"] for p in c["explicit_prohibitions"])
        assert "2×MCSE" in all_prohibs
        assert "DGP1/MethodB: 3" in all_prohibs


class TestEndToEndPhase2DryRun:
    def test_scripted_end_to_end_neutral_comparison_frozen_protocol_to_claim_cards_and_pdf(
        self, tmp_path: Path
    ) -> None:
        memo = _sample_gap_memo(sign_off=SIGNOFF_APPROVED)
        proto = _sample_protocol(memo, target_mcse=0.025)
        out_dir = tmp_path / "phase2_dry_run"

        summary = run_phase2_v7_dry_run(
            output_dir=out_dir,
            transport=_offline_transport,
            gap_memo=memo,
            protocol=proto,
            compile_pdf=True,
            n_obs=180,
        )
        assert summary["study_family"] == "simulation"
        assert summary["protocol_sha256"] == proto.digest()
        assert summary["replications_executed"] == 100
        assert summary["n_cells"] == 6  # 2 DGPs x 3 competing methods
        assert summary["n_claim_cards"] >= 5
        assert summary["numbers_tex_keys"] > 40
        assert (out_dir / "frozen_protocol.json").is_file()
        assert (out_dir / "claim_ledger.json").is_file()
        assert (out_dir / "numbers.tex").is_file()
        assert (out_dir / "tables" / "sim_tab1_performance.tex").is_file()
        assert (out_dir / "paper.tex").is_file()
        # Verify PDF compiles cleanly whenever pdflatex is actually executable
        if summary["pdf_compiled"]:
            assert (out_dir / "paper.pdf").is_file()
            assert (out_dir / "paper.pdf").stat().st_size > 1000
