r"""Milestone M5 (V9) offline tests ($0 API calls):
- Scientific KG v3 (`src/findings_memory.py`):
  - `sanitize_findings_memory` backup + purge of legacy `test_*` / `tmp*` dummy run IDs while
    preserving 100% of real historical runs and `verified_studies` nodes.
  - Coverage-adequate methodological winner rule: disqualifies under-covering (`coverage < 0.90`)
    arms from entering `winning_regime` on raw RMSE, and emits `BENCHMARKS_ESTIMATOR` KG v3 edges.
- Bidirectional Empirical <-> Methodological Research Loop (`qmars/research_loop.py` +
  `qmars/estimators/registry.py`):
  - Empirical run -> `qmars spawn-methods --from-empirical` -> human `confirm` -> Methodological
    simulation study -> `CertifiedEstimatorRegistry` (rejecting under-covering arms, pinning
    certified estimator `code_sha256`, detecting 1-byte plugin tampering) -> Follow-Up Empirical
    Sensitivity Run with full W3C PROV lineage (`qmars verify-pipeline` exit 0) and all 4 typed
    KG v3 relational edges (`IDENTIFIES_METHODOLOGICAL_THREAT`, `CALIBRATED_FROM_DATASET`,
    `BENCHMARKS_ESTIMATOR`, `SUPERSEDES_OR_EXTENDS`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmars.cli import main as qmars_main
from qmars.estimators import CertifiedEstimatorRegistry
from qmars.kernel import UnifiedLLMRouter
from qmars.provenance_dag import emit_provenance_bundle
from qmars.research_loop import transfer_certified_estimator_to_empirical
from src.findings_memory import (
    FindingsMemory,
    RunEntry,
    VerifiedStudyNode,
    admit_methodological_finding,
    is_unit_test_dummy_run_id,
    sanitize_findings_memory,
)
from src.numbers import inventory, render_macros
from src.research.gap_discovery import GapMemo, NearestNeighbour
from src.research.llm_router import V8_DEFAULT_PROFILE_PATH, StageRoute
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.sim_primitives import compute_cell_metrics_with_mcse
from src.research.v7_bridge import (
    SimulationResultsContract,
    gap_memo_digest,
    red_team_and_freeze_protocol,
)


def test_kg_v3_sanitization_and_coverage_adequate_winner_admission(tmp_path: Path) -> None:
    assert is_unit_test_dummy_run_id("test_happy_path_completes0") is True
    assert is_unit_test_dummy_run_id("tmpejbibqlz") is True
    assert is_unit_test_dummy_run_id("v7_claude_gate_r3_x1mtheff_x4college") is False
    assert is_unit_test_dummy_run_id("run_20261031_162507") is False

    # 1. Build a polluted memory.yaml and verify `sanitize_findings_memory` backs up & purges dummy runs
    mem_p = tmp_path / "polluted_memory.yaml"
    mem = FindingsMemory(str(mem_p))
    mem.add_run(
        RunEntry(
            run_id="test_happy_path_completes0",
            dataset="hsls09_public",
            task_type="prediction",
            outcome_variable="X3TGPAMAT",
            predictor_set=["X1TXMTSC"],
            best_model="XGBoost",
            best_metric_value=0.614,
            primary_metric="RMSE",
            verdict="PASS",
            quality_score=8,
            top_features=["X1TXMTSC"],
            open_questions=[],
            research_question="Dummy test",
            timestamp="2026-10-31T00:00:00Z",
        )
    )
    mem.add_run(
        RunEntry(
            run_id="tmpejbibqlz",
            dataset="hsls09_public",
            task_type="prediction",
            outcome_variable="X3TGPAMAT",
            predictor_set=["X1TXMTSC"],
            best_model="XGBoost",
            best_metric_value=0.614,
            primary_metric="RMSE",
            verdict="PASS",
            quality_score=8,
            top_features=["X1TXMTSC"],
            open_questions=[],
            research_question="Dummy tmp",
            timestamp="2026-10-31T00:00:00Z",
        )
    )
    mem.add_run(
        RunEntry(
            run_id="v7_claude_gate_r3_x1mtheff_x4college",
            dataset="hsls09_public",
            task_type="causal_soo",
            outcome_variable="X4EVRATNDCLG",
            predictor_set=["X1SES"],
            best_model="AIPW",
            best_metric_value=0.024,
            primary_metric="ATT",
            verdict="PASS",
            quality_score=8,
            top_features=["X1SES"],
            open_questions=["Check ICS sensitivity"],
            research_question="Real verified causal study",
            timestamp="2026-12-15T00:00:00Z",
        )
    )
    mem.add_verified_study(
        VerifiedStudyNode(
            study_id="v7_claude_gate_r3_x1mtheff_x4college",
            dataset="hsls09_public",
            track="empirical",
            task_type="causal_soo",
            estimand="ATT",
            population="HSLS analytic sample",
            released=True,
            falsifier_clean=True,
        ),
        released=True,
        falsifier_clean=True,
    )
    mem.save()

    bak_p = tmp_path / "memory_backup.yaml"
    san = sanitize_findings_memory(mem_p, backup_path=bak_p)
    assert san["sanitized"] is True
    assert bak_p.is_file()
    assert san["purged_run_ids"] == ["test_happy_path_completes0", "tmpejbibqlz"]
    assert san["remaining_runs_count"] == 1
    assert san["verified_studies_preserved"] == 1

    reloaded = FindingsMemory.load(str(mem_p))
    assert [r.run_id for r in reloaded.runs] == ["v7_claude_gate_r3_x1mtheff_x4college"]
    assert "X3TGPAMAT" not in reloaded.knowledge_graph.studied_outcomes
    assert reloaded.knowledge_graph.studied_outcomes["X4EVRATNDCLG"] == ["v7_claude_gate_r3_x1mtheff_x4college"]

    # 2. Coverage-adequate winner rule in `admit_methodological_finding`
    cdir = tmp_path / "meth_cand"
    memo = GapMemo(
        candidate_contribution="Evaluate shrinkage vs unbiased AIPW.",
        gap_type="neutral_comparison",
        estimand="ATE = 0.50.",
        assumptions=("Ignorability",),
        failure_evidence="Heavy shrinkage under-covers.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Boulesteix et al. (2013)",
                contribution="Neutral comparison.",
                leaves_open="Coverage adequacy check.",
                resolves="doi:10.1371/journal.pone.0061562",
            ),
        ),
        what_simulation_would_show="Shrinkage has lower RMSE but 0.48 coverage.",
        what_real_data_would_show="Real survey divergence.",
        success_criteria=("Nominal 95% coverage",),
        kill_criteria=("Tie everywhere",),
        when_the_new_method_should_not_win=("Null baseline",),
        sign_off="approved",
        sign_off_note="M5 test",
    )
    proto = SimulationProtocol(
        title="Coverage Adequacy Winner Filter Study",
        gap_type="neutral_comparison",
        aims="Compare arm_a_shrunk_biased vs arm_b_valid_aipw.",
        data_generating_mechanism="Stress DGP.",
        estimands="ATE = 0.50.",
        methods="arm_a_shrunk_biased vs arm_b_valid_aipw.",
        performance_measures=(PerformanceTarget(measure="95% CI coverage", target_mcse=0.005, assumed_value=0.95),),
        seeds=(20261217,),
        software="Python 3.12",
        gap_memo_sha256=gap_memo_digest(memo),
        neutral_comparison=True,
    )
    frozen = red_team_and_freeze_protocol(proto, memo, output_dir=cdir)
    p_sha = frozen.protocol_sha256

    # Arm A has lower RMSE (0.09 vs 0.12, exceeds 2xMCSE) ONLY because of tight under-covering SEs (coverage = 0.48 < 0.90!)
    (cdir / "results.json").write_text(
        json.dumps(
            {
                "protocol_sha256": p_sha,
                "gap_memo_sha256": proto.gap_memo_sha256,
                "estimand": "ATE = 0.50",
                "replications_executed": 200,
                "methods": ["arm_a_shrunk_biased", "arm_b_valid_aipw"],
                "simulation_cells": {
                    "stress_dgp": {
                        "arm_a_shrunk_biased": {"bias": -0.08, "emp_se": 0.04, "rmse": 0.09, "coverage": 0.48},
                        "arm_b_valid_aipw": {"bias": 0.002, "emp_se": 0.12, "rmse": 0.12, "coverage": 0.95},
                    }
                },
                "pairwise_comparisons": [
                    {
                        "dgp_id": "stress_dgp",
                        "metric": "rmse",
                        "method_a": "arm_a_shrunk_biased",
                        "method_b": "arm_b_valid_aipw",
                        "winner": "arm_a_shrunk_biased",
                        "exceeds_2mcse": True,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (cdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")
    (cdir / "v7_posthoc_falsifier_deepseek.json").write_text(json.dumps({"clean": True, "n_errors": 0}), encoding="utf-8")

    ok, reasons, adm_mem = admit_methodological_finding(mem_p, cdir, study_id="meth_cov_study")
    assert ok is True, reasons
    node = next(s for s in adm_mem.verified_studies if s.study_id == "meth_cov_study")
    assert "arm_a_shrunk_biased" not in node.methodological_metadata["winning_regime"]
    assert any("arm_a_shrunk_biased" in x for x in node.methodological_metadata["excluded_undercovering_winners"])
    assert any(e.edge_type == "BENCHMARKS_ESTIMATOR" and e.source_id == "meth_cov_study" for e in adm_mem.relational_edges)


def test_bidirectional_empirical_to_methodology_to_certified_estimator_roundtrip(tmp_path: Path) -> None:
    kg_path = tmp_path / "loop_kg.yaml"

    # Step 1: Upstream Empirical Study with diagnosed cluster-size dispersion & estimator divergence
    emp_dir = tmp_path / "emp_round1_ics"
    emp_dir.mkdir(parents=True)
    emp_spec = {
        "title": "Clustered Tutoring Effects Across Unequal School Sizes",
        "task_type": "causal_soo",
        "dataset_name": "hsls09_public",
        "outcome_variable": "y",
        "treatment_variable": "d",
    }
    emp_dr = {
        "dataset_name": "hsls09_public",
        "analytic_n": 600,
        "n_clusters": 30,
        "cluster_size_cv": 0.62,
        "icc": 0.18,
        "missing_rate": 0.05,
        "treatment_prevalence": 0.40,
    }
    emp_res = {
        "estimates": {
            "Unweighted_OLS": {"att": 0.14, "se": 0.04},
            "Naive_IPW": {"att": 0.28, "se": 0.06},
        }
    }
    (emp_dir / "research_spec.json").write_text(json.dumps(emp_spec, indent=2), encoding="utf-8")
    (emp_dir / "data_report.json").write_text(json.dumps(emp_dr, indent=2), encoding="utf-8")
    (emp_dir / "results.json").write_text(json.dumps(emp_res, indent=2), encoding="utf-8")
    (emp_dir / "numbers.tex").write_text(render_macros(inventory(emp_res, emp_dr)), encoding="utf-8")
    (emp_dir / "claim_ledger.json").write_text(json.dumps({"cards": []}), encoding="utf-8")
    (emp_dir / "paper.tex").write_text(
        r"Across \val{data_report.analytic_n} students, OLS gives \val{results.estimates.Unweighted_OLS.att}." + "\n",
        encoding="utf-8",
    )
    (emp_dir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")
    emit_provenance_bundle(emp_dir, track="empirical")

    # Step 2: `qmars spawn-methods --from-empirical` -> human `confirm` -> `qmars run --stages freeze,execute`
    spawn_dir = tmp_path / "meth_spawned_session"
    rc_sp = qmars_main(
        [
            "spawn-methods",
            "--from-empirical",
            str(emp_dir),
            "--work-dir",
            str(spawn_dir),
            "--findings-memory",
            str(kg_path),
        ]
    )
    assert rc_sp == 0
    moments_obj = json.loads((spawn_dir / "calibrated_dgp_moments.json").read_text(encoding="utf-8"))
    assert moments_obj["moments"]["cluster_size_cv"] == 0.62
    assert len(moments_obj["diagnosed_threats"]) >= 1

    assert qmars_main(["confirm", "--work-dir", str(spawn_dir), "--select", "1"]) == 0

    def _mock_meth_llm(stage: str, _sys: str, _usr: str, _rt: StageRoute) -> str:
        if stage == "protocol_drafter" or stage == "protocol_draft":
            return json.dumps(
                {
                    "title": "Cluster-Weighted AIPW versus Unweighted OLS Under Informative Cluster Size",
                    "aims": "Compare arm_a_unweighted_ols and arm_b_cw_aipw at calibrated CV=0.62.",
                    "data_generating_mechanism": "Equal baseline and calibrated CV=0.62 ICS stress DGP.",
                    "estimands": "Individual iATE = 0.30.",
                    "methods": "arm_a_unweighted_ols vs arm_b_cw_aipw.",
                    "confounding_or_bias_scenarios": ["Equal cluster baseline", "Calibrated CV=0.62 ICS stress"],
                    "arms": ["arm_a_unweighted_ols", "arm_b_cw_aipw"],
                    "dgp_cells": ["null_baseline", "ics_stress"],
                }
            )
        if stage in ("ademp_red_teamer", "protocol_red_team"):
            return json.dumps({"verdict": "PASS", "critiques": [], "issues": []})
        return json.dumps({"findings": []})

    def _meth_runner(p: SimulationProtocol, p_sha: str, _out: Path) -> SimulationResultsContract:
        rng = np.random.default_rng(31)
        b_ols = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.05, 60), np.full(60, 0.05), 0.30, dgp_id="null_baseline", dgp_label="Null Baseline", method="arm_a_unweighted_ols"
        )
        b_cw = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.052, 60), np.full(60, 0.052), 0.30, dgp_id="null_baseline", dgp_label="Null Baseline", method="arm_b_cw_aipw"
        )
        # Under ICS stress, unweighted OLS is biased & under-covers, while CW-AIPW stays unbiased with ~95% coverage!
        s_ols = compute_cell_metrics_with_mcse(
            rng.normal(0.16, 0.05, 60), np.full(60, 0.05), 0.30, dgp_id="ics_stress", dgp_label="ICS Stress", method="arm_a_unweighted_ols"
        )
        s_cw = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.055, 60), np.full(60, 0.055), 0.30, dgp_id="ics_stress", dgp_label="ICS Stress", method="arm_b_cw_aipw"
        )
        return SimulationResultsContract(
            protocol_sha256=p_sha,
            gap_memo_sha256=p.gap_memo_sha256,
            title=p.title,
            gap_type=p.gap_type,
            estimand=p.estimands,
            replications_executed=60,
            cells=(b_ols, b_cw, s_ols, s_cw),
            exploratory_deviation=True,
            deviations=("60 vs 1,900 replications",),
        )

    router = UnifiedLLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_mock_meth_llm)
    assert (
        qmars_main(
            ["run", "--work-dir", str(spawn_dir), "--stages", "freeze,execute", "--no-pdf"],
            router=router,
            custom_runner=_meth_runner,
        )
        == 0
    )
    meth_cdir = spawn_dir / "candidates" / "candidate_01_spawned"
    (meth_cdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")
    (meth_cdir / "v7_posthoc_falsifier_deepseek.json").write_text(json.dumps({"clean": True, "n_errors": 0}), encoding="utf-8")
    ok_adm, _, _ = admit_methodological_finding(kg_path, meth_cdir, study_id="meth_spawned_ics_01")
    assert ok_adm is True

    # Step 3: Register `arm_b_cw_aipw` into `CertifiedEstimatorRegistry`
    plugin_src = tmp_path / "cw_aipw_plugin.py"
    plugin_src.write_text(
        "import numpy as np\n"
        "def estimate_on_dataframe(df, spec):\n"
        "    y_col = spec.get('outcome_variable', 'y')\n"
        "    d_col = spec.get('treatment_variable', 'd')\n"
        "    g_col = spec.get('cluster_variable', 'cluster_id')\n"
        "    g_sizes = df.groupby(g_col)[y_col].transform('count').to_numpy(dtype=float)\n"
        "    w = 1.0 / np.maximum(g_sizes, 1.0)\n"
        "    d = df[d_col].to_numpy(dtype=float)\n"
        "    y = df[y_col].to_numpy(dtype=float)\n"
        "    mu1 = float(np.sum(w * d * y) / np.maximum(np.sum(w * d), 1e-8))\n"
        "    mu0 = float(np.sum(w * (1.0 - d) * y) / np.maximum(np.sum(w * (1.0 - d)), 1e-8))\n"
        "    att = mu1 - mu0\n"
        "    se = float(np.std(y, ddof=1) / np.sqrt(len(y)))\n"
        "    return {'att': round(att, 6), 'se': round(se, 6)}\n",
        encoding="utf-8",
    )
    reg = CertifiedEstimatorRegistry(tmp_path / "estimator_registry")
    cert_rec = reg.register_from_methodological_study(
        meth_cdir,
        arm_id="arm_b_cw_aipw",
        estimator_id="cw_aipw_v1",
        plugin_script_path=plugin_src,
        applicable_task_types=("causal_soo",),
        study_id="meth_spawned_ics_01",
    )
    assert len(cert_rec.code_sha256) == 64
    assert cert_rec.baseline_coverage >= 0.90

    # Step 4: Transfer `cw_aipw_v1` back to a Follow-Up Empirical Sensitivity Run!
    rng = np.random.default_rng(99)
    n_emp = 300
    cl_ids = np.repeat(np.arange(15), 20)
    d_vec = rng.binomial(1, 0.4, n_emp)
    y_vec = 1.0 + 0.30 * d_vec + rng.normal(0.0, 0.3, n_emp)
    csv_path = tmp_path / "empirical_panel.csv"
    pd.DataFrame({"cluster_id": cl_ids, "d": d_vec, "y": y_vec}).to_csv(csv_path, index=False)

    follow_dir = tmp_path / "emp_round2_cw_sensitivity"
    xfer = transfer_certified_estimator_to_empirical(
        reg,
        "cw_aipw_v1",
        empirical_run_dir=emp_dir,
        follow_up_dir=follow_dir,
        data_csv_path=csv_path,
        spec_override={"cluster_variable": "cluster_id"},
        findings_memory_path=kg_path,
    )
    assert abs(xfer["estimate_result"]["att"] - 0.30) < 0.12
    assert qmars_main(["verify-pipeline", "--run-dir", str(follow_dir)]) == 0

    # Verify all 4 typed KG v3 edge types exist in `loop_kg.yaml`!
    final_kg = FindingsMemory.load(str(kg_path))
    edge_types = {e.edge_type for e in final_kg.relational_edges}
    assert edge_types == {
        "IDENTIFIES_METHODOLOGICAL_THREAT",
        "CALIBRATED_FROM_DATASET",
        "BENCHMARKS_ESTIMATOR",
        "SUPERSEDES_OR_EXTENDS",
    }

    # Step 5: 1-byte tampering to the pinned plugin script inside registry MUST fail closed!
    pinned_plug = tmp_path / "estimator_registry" / cert_rec.plugin_rel_path
    pinned_plug.write_text(pinned_plug.read_text(encoding="utf-8") + "\n# unauthorized edit\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Tamper detected"):
        reg.execute_on_empirical_csv(
            "cw_aipw_v1",
            data_csv_path=csv_path,
            spec_payload=emp_spec,
            work_dir=tmp_path / "tamper_exec",
        )
