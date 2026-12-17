r"""Milestone M2 (V9) offline tests ($0 API calls):
- Cryptographic pipeline lineage (`qmars/provenance_dag.py`):
  - `env_lock.json` (git SHA, kernel version, package versions, zero machine-local paths)
  - `pipeline_trace.jsonl` (append-only SHA-256 hash-chained DAG stage execution ledger)
  - `macro_lineage.json` (100% `\val{<key>}` data-chaining from manuscript/tables ->
    `numbers.tex` -> `results.json` / `data_report.json` -> producer script SHA-256 ->
    design lock SHA-256 -> governing Claim Cards)
  - `provenance_manifest.json` (W3C PROV-O JSON-LD) & `ro-crate-metadata.json` (RO-Crate 1.1)
  - `PIPELINE_TRACE.md` (human-readable audit dossier)
- Unified across BOTH methodological (`frozen_protocol.json`) AND empirical (`research_spec.json`,
  `src/numbers.py` `\csname num@...\endcsname` macros) study directories.
- `python -m qmars verify-pipeline` deterministic tamper detection (`PASS` exit 0 -> `FAIL` exit 1
  upon 1-byte tampering to `frozen_protocol.json`, `research_spec.json`, `results.json`,
  `paper.tex`, or `pipeline_trace.jsonl`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from qmars.cli import main as qmars_main
from qmars.kernel import UnifiedLLMRouter
from qmars.provenance_dag import verify_pipeline_bundle
from src.numbers import inventory, render_macros
from src.research.gap_discovery import GapMemo, NearestNeighbour
from src.research.llm_router import V8_DEFAULT_PROFILE_PATH, StageRoute
from src.research.phase2_orchestrator import (
    run_downstream_for_confirmed,
    save_session_state,
)
from src.research.protocol import SimulationProtocol
from src.research.sim_primitives import compute_cell_metrics_with_mcse
from src.research.v7_bridge import SimulationResultsContract


def test_methodological_provenance_bundle_hash_chain_and_tamper_detection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session_dir = tmp_path / "meth_session"
    cdir = session_dir / "candidate_1"
    cdir.mkdir(parents=True, exist_ok=True)

    memo = GapMemo(
        candidate_contribution="Compare OLS and cluster-weighted AIPW under informative cluster size.",
        gap_type="neutral_comparison",
        estimand="Individual iATE = 0.30.",
        assumptions=("Cluster-level ignorability",),
        failure_evidence="OLS targets precision-weighted average under ICS.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Boulesteix et al. (2013)",
                contribution="Neutral comparison guidelines.",
                leaves_open="Cluster-size informative finite-sample trade-offs.",
                resolves="doi:10.1371/journal.pone.0061562",
            ),
        ),
        what_simulation_would_show="Divergence under outcome-ICS stress.",
        what_real_data_would_show="Comparison on clustered school survey data.",
        success_criteria=("Nominal 95% coverage for iATE",),
        kill_criteria=("Tie across all scenarios",),
        when_the_new_method_should_not_win=("Equal cluster sizes baseline",),
        sign_off="approved",
        sign_off_note="M2 provenance test",
    )
    (cdir / "gap_memo.json").write_text(json.dumps(memo.to_dict(), indent=2) + "\n", encoding="utf-8")
    save_session_state(
        session_dir,
        {
            "status": "confirmed",
            "confirmed_candidate_ids": [1],
            "candidate_dirs": {"1": str(cdir)},
            "candidate_stages": {},
            "preregister": False,
            "ademp_framing": False,
        },
    )

    def _mock_llm(stage: str, _sys: str, usr: str, _rt: StageRoute) -> str:
        if stage == "protocol_draft":
            return json.dumps(
                {
                    "title": "OLS versus Cluster-Weighted AIPW Under Informative Cluster Size",
                    "aims": "Compare arm_a_ols and arm_b_cw_aipw.",
                    "data_generating_mechanism": "Equal cluster baseline DGP.",
                    "estimands": "Individual iATE = 0.30.",
                    "methods": "arm_a_ols vs arm_b_cw_aipw.",
                    "performance_measures": [
                        {"measure": "95% CI coverage", "target_mcse": 0.005, "assumed_value": 0.95}
                    ],
                    "seeds": [20261217],
                    "software": "Python 3.12, NumPy",
                    "confounding_or_bias_scenarios": ["Equal cluster sizes baseline"],
                    "arms": ["arm_a_ols", "arm_b_cw_aipw"],
                    "dgp_cells": ["equal_baseline"],
                }
            )
        if stage == "protocol_red_team":
            return json.dumps({"verdict": "PASS", "issues": []})
        if stage == "manuscript_writer":
            if "SECTION 'abstract'" in usr:
                return r"We evaluate estimators across \val{results.replications_executed} Monte Carlo replications."
            if "SECTION 'introduction'" in usr:
                return r"\section{Introduction} Neutral comparison following \citet{boulesteix2013neutral}."
            if "SECTION 'methods'" in usr:
                return (
                    r"\section{Simulation Study Design} Planned \val{results.target_replications} "
                    r"versus \val{results.replications_executed} replications across \val{data_report.n_cells} cells."
                )
            if "SECTION 'results'" in usr:
                return (
                    r"\section{Monte Carlo Simulation Results} See Table~\ref{tab:sim_tab1_performance}; "
                    r"baseline coverage is \val{results.simulation_cells.equal_baseline.arm_a_ols.coverage}."
                )
            return r"\section{Discussion} Regime-specific guidance."
        return json.dumps({"findings": []})

    def _runner(p: SimulationProtocol, p_sha: str, out_d: Path) -> SimulationResultsContract:
        # Also write a dummy generated_sim.py so producer script SHA-256 chaining is exercised
        (out_d / "generated_sim.py").write_text("# mock generated_sim.py\n", encoding="utf-8")
        rng = np.random.default_rng(19)
        c1 = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.08, 50),
            np.full(50, 0.08),
            0.30,
            dgp_id="equal_baseline",
            dgp_label="Equal Cluster Baseline",
            method="arm_a_ols",
        )
        c2 = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.085, 50),
            np.full(50, 0.085),
            0.30,
            dgp_id="equal_baseline",
            dgp_label="Equal Cluster Baseline",
            method="arm_b_cw_aipw",
        )
        return SimulationResultsContract(
            protocol_sha256=p_sha,
            gap_memo_sha256=p.gap_memo_sha256,
            title=p.title,
            gap_type=p.gap_type,
            estimand=p.estimands,
            replications_executed=50,
            cells=(c1, c2),
            exploratory_deviation=True,
            deviations=("50 vs 1,900 replications",),
        )

    router = UnifiedLLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_mock_llm)
    run_downstream_for_confirmed(
        work_dir=session_dir,
        router=router,
        stages=("freeze", "execute", "manuscript"),
        custom_runner=_runner,
        compile_pdf=False,
    )

    # 1. All 6 provenance artifacts exist and contain ZERO machine-local `/Users/` paths
    for fname in (
        "env_lock.json",
        "pipeline_trace.jsonl",
        "macro_lineage.json",
        "provenance_manifest.json",
        "ro-crate-metadata.json",
        "PIPELINE_TRACE.md",
    ):
        fp = cdir / fname
        assert fp.is_file(), f"Missing {fname}"
        txt = fp.read_text(encoding="utf-8")
        assert "/Users/" not in txt, f"Leaked machine-local path in {fname}"

    # 2. Reader-facing `paper.tex` has zero raw SHA-256 digests in default mode, while background manifest locks it
    paper_txt = (cdir / "paper.tex").read_text(encoding="utf-8")
    prov_obj = json.loads((cdir / "provenance_manifest.json").read_text(encoding="utf-8"))
    proto_sha = prov_obj["design_lock"]["protocol_sha256"]
    assert len(proto_sha) == 64
    assert proto_sha[:16] not in paper_txt
    assert prov_obj["@context"] == "https://www.w3.org/ns/prov.jsonld"

    # 3. `macro_lineage.json` chains every referenced `\val{}` macro back to JSON + producer script + Claim Cards
    ml_obj = json.loads((cdir / "macro_lineage.json").read_text(encoding="utf-8"))
    assert ml_obj["unresolved_macros"] == []
    cov_rec = ml_obj["macros"]["results.simulation_cells.equal_baseline.arm_a_ols.coverage"]
    assert cov_rec["resolved"] is True
    assert cov_rec["artifact_source"] == "results.json"
    assert cov_rec["producer_script"] == "generated_sim.py"
    assert len(cov_rec["producer_script_sha256"]) == 64
    assert cov_rec["upstream_design_lock_sha256"] == proto_sha
    assert len(cov_rec["governing_claim_cards"]) >= 1

    # 4. CLI `qmars verify-pipeline` passes on both candidate dir and session dir (`exit 0`)
    capsys.readouterr()
    rc_cand = qmars_main(["verify-pipeline", "--run-dir", str(cdir), "--json"])
    assert rc_cand == 0
    rep_cand = json.loads(capsys.readouterr().out)
    assert rep_cand["verified"] is True
    assert rep_cand["n_trace_events_verified"] == 3

    rc_sess = qmars_main(["verify-pipeline", "--run-dir", str(session_dir), "--json"])
    assert rc_sess == 0
    rep_sess = json.loads(capsys.readouterr().out)
    assert rep_sess["verified"] is True

    # 5. Tamper Vector A: 1-byte mutation in `frozen_protocol.json` -> FAIL (exit 1)
    tamper_proto = tmp_path / "tamper_proto"
    shutil.copytree(cdir, tamper_proto)
    fp_obj = json.loads((tamper_proto / "frozen_protocol.json").read_text(encoding="utf-8"))
    fp_obj["protocol"]["title"] = fp_obj["protocol"]["title"] + " (post-hoc edited)"
    (tamper_proto / "frozen_protocol.json").write_text(json.dumps(fp_obj, indent=2), encoding="utf-8")
    assert qmars_main(["verify-pipeline", "--run-dir", str(tamper_proto)]) == 1

    # 6. Tamper Vector B: 1-byte mutation in `results.json` -> FAIL (exit 1)
    tamper_res = tmp_path / "tamper_res"
    shutil.copytree(cdir, tamper_res)
    res_obj = json.loads((tamper_res / "results.json").read_text(encoding="utf-8"))
    res_obj["replications_executed"] = 9999
    (tamper_res / "results.json").write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    rep_b = verify_pipeline_bundle(tamper_res)
    assert rep_b["verified"] is False
    assert any("results.json" in e for e in rep_b["errors"])

    # 7. Tamper Vector C: unsealed edit + undefined `\val{}` in `paper.tex` -> FAIL (exit 1)
    tamper_tex = tmp_path / "tamper_tex"
    shutil.copytree(cdir, tamper_tex)
    (tamper_tex / "paper.tex").write_text(
        paper_txt + "\n% unsealed\n\\val{results.nonexistent_metric}\n",
        encoding="utf-8",
    )
    rep_c = verify_pipeline_bundle(tamper_tex)
    assert rep_c["verified"] is False
    assert any("paper.tex" in e for e in rep_c["errors"])
    assert any("nonexistent_metric" in e for e in rep_c["errors"])

    # 8. Tamper Vector D: mutating hash-chained `pipeline_trace.jsonl` -> FAIL (exit 1)
    tamper_trace = tmp_path / "tamper_trace"
    shutil.copytree(cdir, tamper_trace)
    t_lines = (tamper_trace / "pipeline_trace.jsonl").read_text(encoding="utf-8").splitlines()
    ev0 = json.loads(t_lines[0])
    ev0["status"] = "failed"
    t_lines[0] = json.dumps(ev0)
    (tamper_trace / "pipeline_trace.jsonl").write_text("\n".join(t_lines) + "\n", encoding="utf-8")
    rep_d = verify_pipeline_bundle(tamper_trace)
    assert rep_d["verified"] is False
    assert any("tampered event digest" in e for e in rep_d["errors"])


def test_empirical_run_directory_macro_lineage_and_verify_pipeline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    emp_dir = tmp_path / "emp_study"
    (emp_dir / "tables").mkdir(parents=True, exist_ok=True)

    spec_obj = {
        "title": "Math Self-Efficacy and College Attendance in HSLS:09",
        "task_type": "causal_soo",
        "dataset_name": "hsls09_public",
        "treatment": "X1MTHEFF",
        "outcome": "X4EVRATNDCLG",
    }
    dr_obj = {
        "dataset_name": "hsls09_public",
        "dataset_sha256": "a" * 64,
        "analytic_n": 14250,
    }
    res_obj = {
        "estimates": {
            "AIPW": {"att": 0.084, "se": 0.012},
            "OLS": {"att": 0.091, "se": 0.011},
        }
    }
    (emp_dir / "research_spec.json").write_text(json.dumps(spec_obj, indent=2), encoding="utf-8")
    (emp_dir / "data_report.json").write_text(json.dumps(dr_obj, indent=2), encoding="utf-8")
    (emp_dir / "results.json").write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    (emp_dir / "data_engineer_generated.py").write_text("# empirical data engineer\n", encoding="utf-8")
    (emp_dir / "analysis_engine.py").write_text("# empirical analyst engine\n", encoding="utf-8")

    # Render empirical-format `numbers.tex` (`\expandafter\newcommand\csname num@...\endcsname{...}`)
    entries = inventory(res_obj, dr_obj)
    (emp_dir / "numbers.tex").write_text(render_macros(entries), encoding="utf-8")
    (emp_dir / "claim_ledger.json").write_text(
        json.dumps(
            {
                "cards": [
                    {
                        "claim_id": "CLM_EMP_PRIMARY_ATT",
                        "evidence": ["results.estimates.AIPW.att", "data_report.analytic_n"],
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (emp_dir / "tables" / "tab1_estimates.tex").write_text(
        r"AIPW & \val{results.estimates.AIPW.att} & \val{results.estimates.AIPW.se} \\" + "\n",
        encoding="utf-8",
    )
    (emp_dir / "paper.tex").write_text(
        r"\documentclass{article}\input{numbers.tex}\begin{document}"
        r"Across $N = \val{data_report.analytic_n}$ students, the AIPW ATT is "
        r"\val{results.estimates.AIPW.att} (SE = \val{results.estimates.AIPW.se})."
        r"\input{tables/tab1_estimates.tex}\end{document}" + "\n",
        encoding="utf-8",
    )
    (emp_dir / "run_status.json").write_text(json.dumps({"released": True}, indent=2), encoding="utf-8")

    # Verify `--emit-if-missing` generates full empirical W3C PROV-O + RO-Crate + macro_lineage and passes (`exit 0`)
    capsys.readouterr()
    rc = qmars_main(["verify-pipeline", "--run-dir", str(emp_dir), "--emit-if-missing", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["verified"] is True
    assert rep["track"] == "empirical"
    assert rep["n_macros_verified"] == 3

    ml = json.loads((emp_dir / "macro_lineage.json").read_text(encoding="utf-8"))
    n_rec = ml["macros"]["data_report.analytic_n"]
    att_rec = ml["macros"]["results.estimates.AIPW.att"]
    assert n_rec["artifact_source"] == "data_report.json"
    assert n_rec["producer_script"] == "data_engineer_generated.py"
    assert att_rec["artifact_source"] == "results.json"
    assert att_rec["producer_script"] == "analysis_engine.py"
    assert att_rec["dataset_sha256"] == "a" * 64
    assert "CLM_EMP_PRIMARY_ATT" in att_rec["governing_claim_cards"]

    # Tampering `research_spec.json` breaks verification (`exit 1`)
    spec_obj["outcome"] = "TAMPERED_OUTCOME"
    (emp_dir / "research_spec.json").write_text(json.dumps(spec_obj, indent=2), encoding="utf-8")
    assert qmars_main(["verify-pipeline", "--run-dir", str(emp_dir)]) == 1
