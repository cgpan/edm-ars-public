"""QMARS v11.1.0 Milestone L2 Tests: End-to-End Integration of Pre-Freeze Micro-Benchmarking,
CRAN Batch Execution, Fail-Closed AST Protocol Fidelity, LLM-Authored `SymPy` Proofs, 2D Faceted
`PyMuPDF` Gate, and Empirical Cluster Reconstruction + Table 3 + `M = 20` MICE.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qmars.kernel.llm import UnifiedLLMRouter
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from src.research.auto_gap_discovery import confirm_gap_candidates, discover_methodological_gaps
from src.research.phase2_orchestrator import (
    draft_and_compile_candidate_manuscript,
    execute_frozen_candidate,
    freeze_confirmed_candidate,
    load_session_state,
)
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.reference_packages import (
    detect_available_reference_packages,
    format_reference_packages_prompt_block,
    run_cran_monte_carlo_batch,
)
from src.stages.v7_hooks import run_stage5_prewrite_compilers_hook

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_s2_transport(url: str, _params: dict[str, Any]) -> tuple[str, int]:
    if "semanticscholar.org" in url:
        return (
            json.dumps(
                {
                    "data": [
                        {
                            "paperId": "s2_l2_1",
                            "title": "Small-Sample CR2 and REML Mixed Models in Cluster Trials",
                            "year": 2024,
                            "authors": [{"name": "James Pustejovsky"}],
                            "venue": "Journal of Educational and Behavioral Statistics",
                            "abstract": "Evaluates REML mixed models and CR2 variance under cluster imbalance.",
                            "citationCount": 25,
                            "externalIds": {"DOI": "10.3102/1076998624000111"},
                        }
                    ]
                }
            ),
            200,
        )
    return ("", 200)


def test_l2_prefreeze_micro_benchmark_reconciles_before_sha256_lock_and_cran_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    prompt_block = format_reference_packages_prompt_block()
    assert "run_cran_monte_carlo_batch" in prompt_block

    work_dir = tmp_path / "l2_prefreeze_session"

    def _mock_llm(stage: str, _sys_p: str, _usr_p: str, _rt: Any) -> str:
        if stage == "query_planner":
            return json.dumps({"semantic_scholar": ["mixed models CR2"], "arxiv": [], "crossref": []})
        if stage == "gap_synthesizer":
            return json.dumps(
                {
                    "candidates": [
                        {
                            "short_title": "REML Mixed Models and CR2 Under Informative Cluster Size",
                            "slug": "reml_cr2_ics",
                            "gap_type": "neutral_comparison",
                            "target_journal": "Journal of Educational and Behavioral Statistics",
                            "recommended_dataset": "Project_STAR",
                            "estimated_cpu_minutes": 4,
                            "candidate_contribution": "Compare OLS CR2, REML lme4 CR2, and broken NaN arm.",
                            "estimand": "iATE = 0.25",
                            "assumptions": ["Blocked randomization"],
                            "failure_evidence": "Small-J undercoverage",
                            "proposed_arms": ["arm_a_ols_cr2", "arm_b_lme4_cr2", "arm_c_unstable_nan"],
                            "nearest_neighbours": [{"paper_id": "P1", "contribution": "CR2", "leaves_open": "ICS"}],
                            "what_simulation_would_show": "Nominal coverage",
                            "what_real_data_would_show": "Project STAR illustration",
                            "success_criteria": ["95% coverage"],
                            "kill_criteria": ["All arms tie"],
                            "when_the_new_method_should_not_win": ["Balanced large J"],
                        }
                    ]
                }
            )
        if stage == "gap_critic":
            return json.dumps({"evaluations": [{"candidate_id": 1, "novelty_score": 8.5, "feasibility_score": 8.8, "rigor_score": 8.7}]})
        if stage == "protocol_drafter":
            cells_36 = [f"cell_{i:02d}" for i in range(1, 37)]
            return json.dumps(
                {
                    "title": "REML Mixed Models and CR2 Across 36 Scenarios",
                    "aims": "Compare three arms across 36 crossed cells.",
                    "data_generating_mechanism": "36-cell crossed factorial grid over J, ICS, and imbalance.",
                    "estimands": "Individual-weighted iATE = 0.25.",
                    "methods": "arm_a_ols_cr2 vs arm_b_lme4_cr2 vs arm_c_unstable_nan.",
                    "confounding_or_bias_scenarios": ["Small J=10"],
                    "arms": ["arm_a_ols_cr2", "arm_b_lme4_cr2", "arm_c_unstable_nan"],
                    "dgp_cells": cells_36,
                }
            )
        if stage == "ademp_red_teamer":
            return json.dumps({"verdict": "PASS", "critiques": []})
        return "{}"

    router = UnifiedLLMRouter(
        profile_path=REPO_ROOT / "runs" / "v11_qmars_claude_cli_sonnet_haiku.yaml",
        mock_caller=_mock_llm,
    )
    discover_methodological_gaps(
        researcher_prompt="Evaluate REML mixed models and CR2 under informative cluster size",
        work_dir=work_dir,
        repo_root=REPO_ROOT,
        router=router,
        transport=_fake_s2_transport,
        n_candidates=1,
        venue="JEBS",
    )
    confirm_gap_candidates(work_dir=work_dir, selected_ids=[1], sign_off_note="Approved L2 test")
    st = load_session_state(work_dir)
    cdir = Path(st["candidate_dirs"]["1"])

    # Inject a slow budget + unstable NaN arm evaluator to prove pre-freeze reconciliation locks a clean SHA-256!
    def _slow_ok(_seed: int, _cid: str) -> dict[str, float]:
        time.sleep(0.002)
        return {"estimate": 0.25, "se": 0.05}

    def _nan_arm(_seed: int, _cid: str) -> dict[str, float]:
        return {"estimate": float("nan"), "se": float("nan")}

    fr = freeze_confirmed_candidate(
        candidate_dir=cdir,
        router=router,
        prefreeze_arm_evaluators={
            "arm_a_ols_cr2": _slow_ok,
            "arm_b_lme4_cr2": _slow_ok,
            "arm_c_unstable_nan": _nan_arm,
        },
        prefreeze_probe_reps=4,
        prefreeze_max_budget_sec=0.001,  # Forces cell right-sizing (< 36 cells, >= 12 floor) and drops unstable NaN arm BEFORE freeze!
    )
    assert (cdir / "prefreeze_benchmark_report.json").is_file()
    frozen_raw = json.loads((cdir / "frozen_protocol.json").read_text(encoding="utf-8"))
    proto_locked = protocol_from_dict(frozen_raw["protocol"])
    assert verify_frozen(proto_locked, fr["protocol_sha256"]) is True
    assert "arm_c_unstable_nan" not in proto_locked.extra["arms"]
    assert proto_locked.extra["arms"] == ["arm_a_ols_cr2", "arm_b_lme4_cr2"]
    assert 12 <= len(proto_locked.extra["dgp_cells"]) < 36


def test_l2_ast_fidelity_rejects_dersimonian_shortcut_and_llm_authors_sympy_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    work_dir = tmp_path / "l2_exec_sympy_session"

    dgp_cells = [f"ics{r}_j{j}_s{s}" for r in (0, 50) for j in (12, 24) for s in (0, 50)]  # 8 cells (> 6 -> 2D faceted!)
    codegen_calls = {"sim": 0, "sympy": 0}

    bad_dl_sim_code = '''
import argparse, json, os
from pathlib import Path
import numpy as np
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_primitives import compute_cell_metrics_with_mcse
from src.research.v7_bridge import SimulationResultsContract

def run_study(frozen_protocol_path: str, output_dir: str, replications: int | None = None) -> dict:
    raw = json.loads(Path(frozen_protocol_path).read_text(encoding="utf-8"))
    proto_sha = str(raw["protocol_sha256"])
    protocol = protocol_from_dict(raw["protocol"])
    if not verify_frozen(protocol, proto_sha):
        raise RuntimeError("Frozen protocol SHA-256 verification failed")
    R = int(replications if replications is not None else protocol.replications)
    dgp_cells = list(protocol.extra.get("dgp_cells") or [])
    arms = list(protocol.extra.get("arms") or [])
    rng = np.random.default_rng(20261218)
    # Closed-form dersimonian shortcut (should be caught by verify_protocol_code_ast_fidelity!)
    dl_tau2 = 0.04
    cells = []
    for cid in dgp_cells:
        for arm in arms:
            est = rng.normal(0.25, 0.05 + 0.0 * dl_tau2, size=R)
            se = np.full(R, 0.05)
            cells.append(compute_cell_metrics_with_mcse(est, se, 0.25, dgp_id=cid, dgp_label=cid, method=arm))
    contract = SimulationResultsContract(
        protocol_sha256=proto_sha, gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title, gap_type=protocol.gap_type, estimand=protocol.estimands,
        replications_executed=R, cells=tuple(cells), nominal_coverage=0.95,
        exploratory_deviation=(R != protocol.replications),
        deviations=(f"Executed {R} vs {protocol.replications}",) if R != protocol.replications else (),
    )
    contract.validate_against_protocol(protocol)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    res_obj = contract.to_v7_results_object()
    (out / "results.json").write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    (out / "research_spec.json").write_text(json.dumps(contract.to_v7_research_spec(protocol), indent=2), encoding="utf-8")
    (out / "data_report.json").write_text(json.dumps(contract.to_v7_data_report(), indent=2), encoding="utf-8")
    return res_obj

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-protocol", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--replications", type=int, default=None)
    a = ap.parse_args()
    run_study(a.frozen_protocol, a.output_dir, a.replications)
'''

    good_reml_sim_code = '''
import argparse, json, os
from pathlib import Path
import numpy as np
import scipy.optimize
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sim_primitives import compute_cell_metrics_with_mcse, compute_pairwise_contrasts
from src.research.v7_bridge import SimulationResultsContract

def _profile_reml_tau2(site_means: np.ndarray, site_vars: np.ndarray) -> float:
    def _neg_reml_ll(tau2: float) -> float:
        v = site_vars + max(tau2, 1e-8)
        w = 1.0 / v
        mu = float(np.sum(w * site_means) / np.sum(w))
        return 0.5 * float(np.sum(np.log(v) + ((site_means - mu) ** 2) / v) + np.log(np.sum(w)))
    opt = scipy.optimize.minimize_scalar(_neg_reml_ll, bounds=(0.0, 2.0), method="bounded")
    return float(opt.x)

def run_study(frozen_protocol_path: str, output_dir: str, replications: int | None = None) -> dict:
    raw = json.loads(Path(frozen_protocol_path).read_text(encoding="utf-8"))
    proto_sha = str(raw["protocol_sha256"])
    protocol = protocol_from_dict(raw["protocol"])
    if not verify_frozen(protocol, proto_sha):
        raise RuntimeError("Frozen protocol SHA-256 verification failed")
    size_scale = float(os.environ.get("QMARS_SAMPLE_SIZE_SCALE", "1.0"))
    R = int(replications if replications is not None else protocol.replications)
    dgp_cells = list(protocol.extra.get("dgp_cells") or [])
    arms = list(protocol.extra.get("arms") or [])
    cells = []
    paired = {}
    for ci, cid in enumerate(dgp_cells):
        rng = np.random.default_rng(20261218 + ci)
        j_base = 12 if "j12" in cid else 24
        J = max(6, int(round(j_base * size_scale)))
        s_var = np.full(J, 0.08)
        est_map, se_map = {}, {}
        for ai, arm in enumerate(arms):
            ests = np.empty(R, dtype=float)
            ses = np.empty(R, dtype=float)
            for r in range(R):
                s_means = rng.normal(0.25, np.sqrt(0.08 + 0.02))
                s_vec = rng.normal(0.25, np.sqrt(s_var + 0.02), size=J)
                if "reml" in arm:
                    t2 = _profile_reml_tau2(s_vec, s_var)
                    w = 1.0 / (s_var + t2)
                    ests[r] = float(np.sum(w * s_vec) / np.sum(w))
                    ses[r] = float(np.sqrt(1.0 / np.sum(w)))
                else:
                    ests[r] = float(np.mean(s_vec))
                    ses[r] = float(np.std(s_vec, ddof=1) / np.sqrt(J))
                _ = s_means
            est_map[arm] = ests
            se_map[arm] = ses
            cells.append(compute_cell_metrics_with_mcse(ests, ses, 0.25, dgp_id=cid, dgp_label=cid, method=arm))
        paired[cid] = compute_pairwise_contrasts(est_map, 0.25, model_ses_by_method=se_map, dgp_id=cid)
    contract = SimulationResultsContract(
        protocol_sha256=proto_sha, gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title, gap_type=protocol.gap_type, estimand=protocol.estimands,
        replications_executed=R, cells=tuple(cells), nominal_coverage=0.95,
        exploratory_deviation=(R != protocol.replications),
        deviations=(f"Executed {R} vs {protocol.replications}",) if R != protocol.replications else (),
    )
    contract.validate_against_protocol(protocol)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    res_obj = contract.to_v7_results_object()
    res_obj["paired_contrasts"] = paired
    (out / "results.json").write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    (out / "research_spec.json").write_text(json.dumps(contract.to_v7_research_spec(protocol), indent=2), encoding="utf-8")
    (out / "data_report.json").write_text(json.dumps(contract.to_v7_data_report(), indent=2), encoding="utf-8")
    return res_obj

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-protocol", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--replications", type=int, default=None)
    a = ap.parse_args()
    run_study(a.frozen_protocol, a.output_dir, a.replications)
'''

    def _mock_pipeline_llm(stage: str, _sys_p: str, usr_p: str, _rt: Any) -> str:
        if stage == "query_planner":
            return json.dumps({"semantic_scholar": ["REML CR2"], "arxiv": [], "crossref": []})
        if stage == "gap_synthesizer":
            return json.dumps(
                {
                    "candidates": [
                        {
                            "short_title": "REML Linear Mixed Model vs Site Mean Under Cluster Imbalance",
                            "slug": "reml_vs_sitemean",
                            "gap_type": "neutral_comparison",
                            "target_journal": "Journal of Educational and Behavioral Statistics",
                            "recommended_dataset": "Project_STAR",
                            "estimated_cpu_minutes": 2,
                            "candidate_contribution": "Head-to-head REML mixed model vs unweighted site mean.",
                            "estimand": "cATE = 0.25",
                            "assumptions": ["Blocked randomization"],
                            "failure_evidence": "Variance trade-off",
                            "proposed_arms": ["arm_a_sitemean", "arm_b_reml_mixed"],
                            "nearest_neighbours": [{"paper_id": "P1", "contribution": "REML", "leaves_open": "Small J"}],
                            "what_simulation_would_show": "Efficiency gain",
                            "what_real_data_would_show": "Project STAR",
                            "success_criteria": ["95% coverage"],
                            "kill_criteria": ["Ties"],
                            "when_the_new_method_should_not_win": ["Equal sizes"],
                        }
                    ]
                }
            )
        if stage == "gap_critic":
            return json.dumps({"evaluations": [{"candidate_id": 1, "novelty_score": 8.6, "feasibility_score": 9.1, "rigor_score": 8.9}]})
        if stage == "protocol_drafter":
            return json.dumps(
                {
                    "title": "REML Mixed-Effects Pooling Versus Equal-Site Averaging",
                    "aims": "Compare equal-site averaging and REML linear mixed model across 8 scenarios.",
                    "data_generating_mechanism": "8-cell crossed factorial grid over ICS, J, and small-site share.",
                    "estimands": "Cluster-weighted cATE = 0.25.",
                    "methods": "arm_a_sitemean vs arm_b_reml_mixed (REML linear mixed model).",
                    "confounding_or_bias_scenarios": ["Small J=12"],
                    "arms": ["arm_a_sitemean", "arm_b_reml_mixed"],
                    "dgp_cells": dgp_cells,
                }
            )
        if stage == "ademp_red_teamer":
            return json.dumps({"verdict": "PASS", "critiques": []})
        if stage == "sim_codegen":
            codegen_calls["sim"] += 1
            if codegen_calls["sim"] == 1:
                return bad_dl_sim_code
            assert "SILENT_APPROXIMATION_REML_TO_CLOSED_FORM" in usr_p
            return good_reml_sim_code
        if stage == "theory_sympy_codegen":
            codegen_calls["sympy"] += 1
            return (
                "import sympy as sp\n"
                "n1, n2 = sp.symbols('n1 n2', positive=True)\n"
                "t1, t2 = sp.symbols('t1 t2', real=True)\n"
                "iate = (n1 * t1 + n2 * t2) / (n1 + n2)\n"
                "cate = (t1 + t2) / 2\n"
                "assert sp.simplify((iate - cate) - (n1 - n2) * (t1 - t2) / (2 * (n1 + n2))) == 0\n"
                "print('SYMPY_THEORY_VERIFIED custom_l2_proof')\n"
            )
        if stage == "micro_falsifier":
            return json.dumps({"findings": []})
        if stage == "manuscript_writer":
            if "SECTION 'abstract'" in usr_p:
                return r"We compare equal-site averaging and REML mixed models over $R = \val{results.replications_executed}$ replications."
            if "SECTION 'theory'" in usr_p:
                return r"\section{Theoretical Model}\label{sec:theory}\begin{equation}\text{iATE}-\text{cATE}=\frac{(n_1-n_2)(\tau_1-\tau_2)}{2(n_1+n_2)}\end{equation}"
            if "SECTION 'introduction'" in usr_p:
                return r"\section{Introduction}\label{sec:intro} Motivating cluster trials \citep{morris2019ademp}."
            if "SECTION 'methods'" in usr_p:
                return r"\section{Simulation Study Design}\label{sec:methods} Evaluated \val{data_report.n_dgps} scenarios."
            if "SECTION 'results'" in usr_p:
                return r"\section{Simulation Results}\label{sec:results} See Table~\ref{tab:sim_tab1_performance} and Figure~\ref{fig:sim_fig1_performance}."
            return r"\section{Discussion}\label{sec:discussion} Practical guidance \citep{boulesteix2013neutral}."
        return "{}"

    router = UnifiedLLMRouter(
        profile_path=REPO_ROOT / "runs" / "v11_qmars_claude_cli_sonnet_haiku.yaml",
        mock_caller=_mock_pipeline_llm,
    )
    discover_methodological_gaps(
        researcher_prompt="Compare REML mixed-effects pooling vs site averaging",
        work_dir=work_dir,
        repo_root=REPO_ROOT,
        router=router,
        transport=_fake_s2_transport,
        n_candidates=1,
        venue="JEBS",
    )
    confirm_gap_candidates(work_dir=work_dir, selected_ids=[1], sign_off_note="Approved")
    cdir = Path(load_session_state(work_dir)["candidate_dirs"]["1"])

    freeze_confirmed_candidate(candidate_dir=cdir, router=router)
    exec_out = execute_frozen_candidate(
        candidate_dir=cdir,
        router=router,
        dry_run_reps=40,
        smoke_reps=12,
        sanity_reps=16,
        run_empirical=False,
        compile_display_preview=False,
        vision_audit=False,
    )
    # Attempt 1 (DerSimonian shortcut) was caught & rejected by AST fidelity gate; Attempt 2 (REML) succeeded!
    assert codegen_calls["sim"] == 2
    assert exec_out["n_cells"] == 16
    pf_rep = json.loads((cdir / "protocol_fidelity_report.json").read_text(encoding="utf-8"))
    assert pf_rep["passed"] is True
    vis_rep = json.loads((cdir / "visual_geometry_report.json").read_text(encoding="utf-8"))
    assert vis_rep["passed"] is True
    assert vis_rep["n_errors"] == 0

    draft_and_compile_candidate_manuscript(
        candidate_dir=cdir,
        router=router,
        compile_pdf=False,
        venue="JEBS",
        enable_step_d3=False,
        run_citation_check=False,
    )
    assert codegen_calls["sympy"] == 1
    assert (cdir / "verify_theory.py").is_file()
    sym_rep = json.loads((cdir / "symbolic_proof_report.json").read_text(encoding="utf-8"))
    assert sym_rep["verified"] is True
    assert sym_rep["custom_script_executed"] is True
    assert sym_rep["custom_script_verified"] is True
    assert "custom_l2_proof" in sym_rep["custom_script_output"]

    emit_provenance_bundle(cdir, track="methodology")
    vb = verify_pipeline_bundle(cdir)
    assert vb["verified"] is True, vb["errors"]


def test_l2_cran_batch_satterthwaite_coverage_and_empirical_v7_hook_table3_m20_clusters(
    tmp_path: Path,
) -> None:
    # 1. Verify CRAN batch lme4_cr2 returns Satterthwaite CI coverage & SimulationCellResult when R is installed
    cat = detect_available_reference_packages()
    if cat["r_runtime_available"] and cat["cran_packages"]["lme4"]["available"] and cat["cran_packages"]["clubSandwich"]["available"]:
        rng = np.random.default_rng(20261218)
        frames = []
        for rep in range(1, 7):
            cl = np.repeat(np.arange(12), 8)
            t = rng.binomial(1, 0.5, size=len(cl)).astype(float)
            x = rng.normal(0.0, 1.0, size=len(cl))
            u = rng.normal(0.0, 0.25, size=12)[cl]
            y = 0.30 * t + 0.4 * x + u + rng.normal(0.0, 1.0, size=len(cl))
            frames.append(pd.DataFrame({"y": y, "treat": t, "x": x, "cluster_id": cl}))
        batch_out = run_cran_monte_carlo_batch(
            frames,
            estimator="lme4_cr2",
            outcome_col="y",
            predictor_cols=["treat", "x"],
            focal_param="treat",
            cluster_col="cluster_id",
            n_cores=2,
            true_value=0.30,
            dgp_id="test_lme4_cr2_cell",
            method_id="arm_b_lme4_cr2",
        )
        assert batch_out["engine"] == "CRAN_BATCH:lme4_cr2"
        assert batch_out["n_converged"] == 6
        assert "cell_result" in batch_out
        assert batch_out["cell_result"].coverage == pytest.approx(
            batch_out["cell_metrics"]["satterthwaite_or_design_ci_coverage"]
        )

    # 2. Verify Empirical v7_hooks automatically reconstructs school clusters, runs M=20 MICE, and runs Table 3!
    emp_dir = tmp_path / "emp_v7_hook_study"
    emp_dir.mkdir()
    rng_e = np.random.default_rng(20261219)
    n_stu = 400
    n_sch = 55
    sch_idx = np.repeat(np.arange(n_sch), int(np.ceil(n_stu / n_sch)))[:n_stu]
    # Invariant school-level fingerprint columns (mimicking HSLS:09 public-use where SCH_ID is suppressed!)
    x1control = (sch_idx % 2 + 1).astype(float)
    x1locale = (sch_idx % 4 + 1).astype(float)
    x1region = (sch_idx % 4 + 1).astype(float)
    x1schoolcli = np.round(-1.5 + (sch_idx * 0.07) % 4.0, 3)
    female = rng_e.binomial(1, 0.5, size=n_stu).astype(float)
    ses = rng_e.normal(0.0, 1.0, size=n_stu)
    prior_ach = 50.0 + 4.0 * ses + rng_e.normal(0.0, 5.0, size=n_stu)
    treat = rng_e.binomial(1, 0.45, size=n_stu).astype(float)
    outcome = 0.35 * treat + 0.25 * ses + 0.04 * prior_ach + rng_e.normal(0.0, 1.0, size=n_stu)
    ses_miss = ses.copy()
    ses_miss[:28] = np.nan

    pd.DataFrame(
        {
            "Y": outcome,
            "T": treat,
            "female": female,
            "ses": ses_miss,
            "prior_ach": prior_ach,
            "X1CONTROL": x1control,
            "X1LOCALE": x1locale,
            "X1REGION": x1region,
            "X1SCHOOLCLI": x1schoolcli,
        }
    ).to_csv(emp_dir / "analytic_input.csv", index=False)

    fake_ctx = SimpleNamespace(
        output_dir=str(emp_dir),
        research_spec={
            "task_type": "causal_soo",
            "outcome_variable": "Y",
            "treatment_variable": "T",
            "covariates": ["female", "ses", "prior_ach"],
            "heterogeneity_subgroups": ["female", "ses"],
        },
        results_object={"task_id": "causal_soo", "estimates": {"M1": {"ate": 0.35, "se": 0.09}}},
        data_report={"analytic_n": n_stu},
        literature_context=None,
        errors=[],
    )
    cfg = {
        "v7": {
            "enabled": True,
            "display_first": {"enabled": False},
            "claim_ledger": {"enabled": False},
        }
    }
    logs: list[str] = []
    run_stage5_prewrite_compilers_hook(ctx=fake_ctx, config=cfg, log_fn=logs.append)

    assert "v11_cluster_reconstruction" in fake_ctx.results_object
    assert fake_ctx.results_object["v11_cluster_reconstruction"]["n_clusters"] >= 50
    assert (emp_dir / "sensitivity_results.json").is_file()
    sens = json.loads((emp_dir / "sensitivity_results.json").read_text(encoding="utf-8"))
    assert sens["multiple_imputation_rubin"]["m_imputations"] == 20
    assert (emp_dir / "heterogeneity_placebo_results.json").is_file()
    assert "v11_heterogeneity_placebo" in fake_ctx.results_object
    assert fake_ctx.results_object["v11_heterogeneity_placebo"]["n_moderators_tested"] >= 1


def test_v11_wave2_plan_from_spec_descriptive_method_tokens() -> None:
    from src.analysis_engine import plan_from_spec

    spec = {
        "task_type": "causal_soo",
        "estimand": "ATT",
        "adjustment_set": ["X1SES", "X1TXMTSCOR"],
        "primary_method": "M2",
        "comparator_method": "M4 doubly robust AIPW estimator in its ATT-targeted form",
        "secondary_methods": [
            "M3 IPW with ATT weights (treated weight 1, control weight pi/(1-pi))",
            "M1 regression adjustment with marginal standardization over the treated arm",
            "Subgroup moderation analyses for sex and school control",
        ],
    }
    meta = {"treatment_col": "T", "outcome_col": "Y"}
    plan = plan_from_spec(spec, meta, ["T", "Y", "X1SES", "X1TXMTSCOR", "_school_id"])
    assert plan.primary == "M2"
    assert plan.methods == ("M2", "M3", "M1", "M4")


def test_v11_wave2_unweighted_contrast_weight_and_memo_unicode() -> None:
    from qmars.rr_loop import _latex_safe_prose_for_memo
    from src.empirical_causal_designs import execute_declared_empirical_sensitivities

    rng = np.random.default_rng(20261219)
    n = 160
    x = rng.normal(0.0, 1.0, size=n)
    t = (x + rng.normal(0.0, 1.0, size=n) > 0.0).astype(float)
    y = (0.15 * t + 0.30 * x + rng.normal(0.0, 1.0, size=n) > 0.0).astype(float)
    # Construct weights correlated with treatment heterogeneity so weighted != unweighted
    wt = np.where(x > 0.0, 4.5, 0.4)
    df = pd.DataFrame(
        {
            "Y": y,
            "T": t,
            "X": np.where(rng.uniform(size=n) < 0.1, np.nan, x),
            "W": wt,
            "cl": [f"S_{i % 20:02d}" for i in range(n)],
        }
    )
    out = execute_declared_empirical_sensitivities(
        df,
        outcome_col="Y",
        treatment_col="T",
        covariate_cols=["X"],
        cluster_col="cl",
        weight_col=None,
        contrast_weight_col="W",
        m_imputations=3,
    )
    assert out["complete_case_primary"]["estimate"] == out["weight_specification_contrast"]["unweighted_estimate"]
    assert out["weight_specification_contrast"]["weighted_estimate"] != out["weight_specification_contrast"]["unweighted_estimate"]

    memo_safe = _latex_safe_prose_for_memo("Score \u2265 7.4 \u00b1 0.1 \u2192 PASS (`R = 1,900`, \u22120.01)")
    assert memo_safe.isascii()
    assert ">=" in memo_safe and "+/-" in memo_safe and "->" in memo_safe

