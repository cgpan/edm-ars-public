"""Milestone M1 (V9) offline tests ($0 API calls):
- `qmars/kernel/dag.py`: ResearchDAG topological ordering, cycle/missing-dep checks,
  hash-verified `--resume` caching (`skipped_cached`), upstream-mutation invalidation,
  event hooks, and `build_empirical_dag_plan`.
- `qmars/kernel/llm.py`: UnifiedLLMRouter resolving both V8 methodology stages and V7
  empirical stages, `deepseek-v4-pro` ban enforcement, and `token_usage.jsonl` logging.
- `qmars/kernel/sandbox_runner.py`: UnifiedSandboxRunner blocking non-portable / silent-
  misbehaviour scripts pre-execution, BLAS thread capping, fail-closed Docker availability
  error when `allow_host_fallback=False`, and `script_sha256` telemetry.
- `qmars/kernel/skill_bridge.py` + 6 modular `skills/methodology/*/SKILL.md` units:
  dynamic subfield matching, pure-ASCII hygiene, and `ademp-preregistration` exclusion
  by default (`preregister=False, ademp_framing=False`).
- End-to-end `run_downstream_for_confirmed(..., resume=True)` DAG checkpoint resume.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qmars.kernel import (
    KERNEL_VERSION,
    DAGNode,
    NodeExecutionRecord,
    ResearchDAG,
    UnifiedLLMRouter,
    UnifiedSandboxRunner,
    build_empirical_dag_plan,
    compose_methodology_skills_for_stage,
    sha256_file,
    sha256_json,
)
from src.research.gap_discovery import GapMemo, NearestNeighbour
from src.research.llm_router import V8_DEFAULT_PROFILE_PATH, StageRoute
from src.research.phase2_orchestrator import (
    run_downstream_for_confirmed,
    save_session_state,
)
from src.research.protocol import SimulationProtocol
from src.research.sim_primitives import compute_cell_metrics_with_mcse
from src.research.v7_bridge import SimulationResultsContract
from src.sandbox import SandboxUnavailableError

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_research_dag_topology_cycles_resume_and_invalidation(tmp_path: Path) -> None:
    assert KERNEL_VERSION.startswith(("9.0", "10.0", "11.0"))

    # 1. Cycle detection & unknown dependency detection
    cyclic = ResearchDAG(dag_id="cyclic-test", track="methodology")
    cyclic.add_node(DAGNode("a", "methodology", lambda _w, _c: {}, depends_on=("b",)))
    cyclic.add_node(DAGNode("b", "methodology", lambda _w, _c: {}, depends_on=("a",)))
    with pytest.raises(ValueError, match="Cycle detected"):
        cyclic.topological_order()

    bad_dep = ResearchDAG(dag_id="bad-dep", track="methodology")
    bad_dep.add_node(DAGNode("a", "methodology", lambda _w, _c: {}, depends_on=("missing",)))
    with pytest.raises(ValueError, match="unknown node"):
        bad_dep.topological_order()

    # 2. Hash-verified `--resume` and automatic downstream invalidation when upstream bytes change
    calls: dict[str, int] = {"step1": 0, "step2": 0}
    events: list[NodeExecutionRecord] = []

    def _h1(wdir: Path, _ctx: dict[str, Any]) -> dict[str, Any]:
        calls["step1"] += 1
        src = (wdir / "seed.txt").read_text(encoding="utf-8").strip()
        (wdir / "out1.json").write_text(json.dumps({"seed": src, "run": calls["step1"]}), encoding="utf-8")
        return {"step1_run": calls["step1"]}

    def _h2(wdir: Path, _ctx: dict[str, Any]) -> dict[str, Any]:
        calls["step2"] += 1
        d1 = json.loads((wdir / "out1.json").read_text(encoding="utf-8"))
        (wdir / "out2.json").write_text(json.dumps({"upstream": d1, "run": calls["step2"]}), encoding="utf-8")
        return {"step2_run": calls["step2"]}

    dag = ResearchDAG(dag_id="resume-test", track="methodology")
    dag.add_node(
        DAGNode(
            node_id="step1",
            track="methodology",
            handler=_h1,
            required_inputs=("seed.txt",),
            expected_outputs=("out1.json",),
        )
    )
    dag.add_node(
        DAGNode(
            node_id="step2",
            track="methodology",
            handler=_h2,
            depends_on=("step1",),
            required_inputs=("out1.json",),
            expected_outputs=("out2.json",),
        )
    )

    # Missing required input fails closed and records failure event
    with pytest.raises(FileNotFoundError, match="seed.txt"):
        dag.execute(tmp_path, on_node_event=events.append)
    assert events[-1].status == "failed"

    # Initial clean run
    (tmp_path / "seed.txt").write_text("alpha\n", encoding="utf-8")
    events.clear()
    rep1 = dag.execute(tmp_path, resume=False, on_node_event=events.append)
    assert rep1.completed is True
    assert calls == {"step1": 1, "step2": 1}
    assert [e.status for e in events] == ["completed", "completed"]

    # Resumed run with unchanged inputs & outputs skips both nodes (`skipped_cached`)
    events.clear()
    rep2 = dag.execute(tmp_path, resume=True, on_node_event=events.append)
    assert rep2.completed is True
    assert calls == {"step1": 1, "step2": 1}
    assert [e.status for e in events] == ["skipped_cached", "skipped_cached"]

    # Mutating `seed.txt` invalidates `step1` AND cascades invalidation to `step2`
    (tmp_path / "seed.txt").write_text("beta\n", encoding="utf-8")
    events.clear()
    rep3 = dag.execute(tmp_path, resume=True, on_node_event=events.append)
    assert rep3.completed is True
    assert calls == {"step1": 2, "step2": 2}
    assert [e.status for e in events] == ["completed", "completed"]

    # 3. Empirical DAG plan declarative structure
    emp_dag = build_empirical_dag_plan()
    assert emp_dag.topological_order() == [
        "formulate",
        "engineer",
        "analyze",
        "displays_and_claims",
        "write",
        "verify_and_release",
    ]


def test_unified_llm_router_bridges_methodology_and_empirical_stages(tmp_path: Path) -> None:
    cfg = {
        "llm_provider": "anthropic",
        "anthropic": {
            "models": {
                "analyst": "claude-sonnet-4-6",
                "writer": "claude-opus-4-6",
            }
        },
        "v7": {
            "routing": {
                "data_engineer": {"provider": "deepseek", "model": "deepseek-chat", "max_tokens": 4096},
            }
        },
        "qmars": {
            "stages": {
                "protocol_draft": {"provider": "deepseek", "model": "deepseek-flash", "max_tokens": 8192},
            }
        },
    }
    tok_log = tmp_path / "token_usage.jsonl"

    def _mock(stage: str, _sys: str, _usr: str, route: StageRoute) -> str:
        return f"ok:{stage}:{route.provider}:{route.model}"

    router = UnifiedLLMRouter(config=cfg, mock_caller=_mock, token_usage_jsonl_path=tok_log)

    # V8 methodology stage
    r_meth = router.resolve_route("protocol_draft")
    assert (r_meth.provider, r_meth.model) == ("deepseek", "deepseek-flash")

    # V7 empirical stages via provider_resolver fallback
    r_de = router.resolve_route("data_engineer")
    assert (r_de.provider, r_de.model) == ("deepseek", "deepseek-chat")
    r_wr = router.resolve_route("writer")
    assert (r_wr.provider, r_wr.model) == ("anthropic", "claude-opus-4-6")

    res = router.call("data_engineer", "sys", "usr")
    assert res.text == "ok:data_engineer:deepseek:deepseek-chat"
    assert tok_log.is_file()
    logged = json.loads(tok_log.read_text(encoding="utf-8").strip().splitlines()[0])
    assert logged["agent"] == "data_engineer"
    assert logged["total_tokens"] >= 2

    # Forbidden `deepseek-v4-pro` fails closed even through V7 empirical routing
    bad_cfg = {
        "llm_provider": "deepseek",
        "v7": {"routing": {"analyst": {"provider": "deepseek", "model": "deepseek-v4-pro"}}},
    }
    bad_router = UnifiedLLMRouter(config=bad_cfg, mock_caller=_mock)
    with pytest.raises(ValueError, match="deepseek-v4-pro"):
        bad_router.resolve_route("analyst")


def test_unified_sandbox_runner_preflight_blas_and_docker_fail_closed(tmp_path: Path) -> None:
    runner = UnifiedSandboxRunner(REPO_ROOT)

    # 1. Blocks unportable signal.SIGALRM script before subprocess launch
    bad_sig = tmp_path / "bad_sig.py"
    bad_sig.write_text("import signal\nsignal.signal(signal.SIGALRM, lambda *a: None)\n", encoding="utf-8")
    res_bad = runner.run_python_script(bad_sig, [], work_dir=tmp_path)
    assert res_bad.backend == "preflight_blocked"
    assert res_bad.returncode == 2
    assert "PORTABILITY" in res_bad.stderr

    # 2. Runs clean script on host_subprocess with BLAS thread vars capped and SHA-256 recorded
    ok_script = tmp_path / "ok_script.py"
    ok_script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({\n"
        "  'omp': os.environ.get('OMP_NUM_THREADS'),\n"
        "  'openblas': os.environ.get('OPENBLAS_NUM_THREADS'),\n"
        "  'scale': os.environ.get('QMARS_SAMPLE_SIZE_SCALE'),\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "env_dump.json"
    res_ok = runner.run_python_script(
        ok_script,
        [str(out_json)],
        work_dir=tmp_path,
        extra_env={"QMARS_SAMPLE_SIZE_SCALE": "2.0"},
    )
    assert res_ok.returncode == 0
    assert res_ok.backend == "host_subprocess"
    assert res_ok.script_sha256 == sha256_file(ok_script)
    dumped = json.loads(out_json.read_text(encoding="utf-8"))
    assert dumped["omp"] == "2"
    assert dumped["openblas"] == "2"
    assert dumped["scale"] == "2.0"

    # 3. Fail-closed when Docker is enabled, image is unreachable, and allow_host_fallback=False
    strict_docker = UnifiedSandboxRunner(
        REPO_ROOT,
        sandbox_config={
            "enabled": True,
            "image": "nonexistent-qmars-image:never",
            "allow_host_fallback": False,
        },
    )
    with pytest.raises(SandboxUnavailableError):
        strict_docker.run_python_script(ok_script, [str(out_json)], work_dir=tmp_path)


def test_dynamic_methodology_skill_bridge_matches_6_subfields_and_respects_prereg_flag() -> None:
    new_skill_dirs = [
        "ordinal-two-step-croon-pv",
        "clustered-cate-ics-aipw",
        "longitudinal-attrition-rubin-aipw",
        "hierarchical-conformal-coverage",
        "complex-survey-dagjk-linearization",
        "intensive-longitudinal-dsem-nickell",
    ]
    for sdir in new_skill_dirs:
        sp = REPO_ROOT / "skills" / "methodology" / sdir / "SKILL.md"
        assert sp.is_file(), f"Missing {sp}"
        raw = sp.read_bytes()
        assert all(b < 128 for b in raw), f"Non-ASCII byte found in {sp}"

    probe_cases = [
        ("ordinal-two-step-croon-pv", "Ordinal two-step factor score regression with Croon bias correction and plausible values"),
        ("clustered-cate-ics-aipw", "Informative cluster size ICS comparing individual iATE and cluster cATE with cluster-robust AIPW"),
        ("longitudinal-attrition-rubin-aipw", "Monotone longitudinal attrition comparing multiple imputation Rubin rules and longitudinal AIPW"),
        ("hierarchical-conformal-coverage", "Hierarchical conformal prediction intervals with group-conditional coverage in clustered schools"),
        ("complex-survey-dagjk-linearization", "Complex survey multistage stratified PSU replicate weights delete-a-group jackknife DAGJK vs Taylor linearization"),
        ("intensive-longitudinal-dsem-nickell", "Intensive longitudinal EMA dynamic structural equation modeling DSEM autoregressive Nickell bias"),
    ]
    for expected_skill, title_ctx in probe_cases:
        block_std, names_std = compose_methodology_skills_for_stage(
            "Analyst",
            title=title_ctx,
            methods=title_ctx,
            preregister=False,
            ademp_framing=False,
        )
        assert expected_skill in names_std, f"Expected {expected_skill} in {names_std}"
        assert "ademp-preregistration" not in names_std
        assert len(block_std) > 100

    # Opting into preregister=True includes `ademp-preregistration` for Writer stage
    _, names_pre = compose_methodology_skills_for_stage(
        "Writer",
        title="Monte Carlo simulation study of clustered estimators with ADEMP preregistration",
        methods="Morris ADEMP preregistered Monte Carlo simulation protocol",
        preregister=True,
        ademp_framing=True,
    )
    assert "ademp-preregistration" in names_pre


def test_downstream_dag_resume_skips_completed_stages_with_zero_extra_llm_calls(tmp_path: Path) -> None:
    cdir = tmp_path / "candidate_1"
    cdir.mkdir(parents=True, exist_ok=True)
    memo = GapMemo(
        candidate_contribution="Compare OLS and cluster-weighted AIPW under informative cluster size.",
        gap_type="neutral_comparison",
        estimand="Individual iATE = 0.30.",
        assumptions=("Cluster-level unconfoundedness",),
        failure_evidence="Unweighted OLS targets precision-weighted estimand under ICS.",
        nearest_neighbours=(
            NearestNeighbour(
                citation="Boulesteix et al. (2013)",
                contribution="Neutral comparison framework.",
                leaves_open="ICS finite-sample comparison.",
                resolves="doi:10.1371/journal.pone.0061562",
            ),
        ),
        what_simulation_would_show="Divergence under outcome-informative cluster size.",
        what_real_data_would_show="Substantive shift on school survey clusters.",
        success_criteria=("Nominal 95% coverage for iATE under ICS",),
        kill_criteria=("Tie across all ICS scenarios",),
        when_the_new_method_should_not_win=("Equal cluster sizes baseline",),
        sign_off="approved",
        sign_off_note="M1 DAG resume test",
    )
    (cdir / "gap_memo.json").write_text(json.dumps(memo.to_dict(), indent=2) + "\n", encoding="utf-8")
    save_session_state(
        tmp_path,
        {
            "status": "confirmed",
            "confirmed_candidate_ids": [1],
            "candidate_dirs": {"1": str(cdir)},
            "candidate_stages": {},
            "preregister": False,
            "ademp_framing": False,
        },
    )

    llm_calls: list[str] = []

    def _mock_llm(stage: str, _sys: str, _usr: str, _rt: StageRoute) -> str:
        llm_calls.append(stage)
        if stage == "protocol_draft":
            return json.dumps(
                {
                    "title": "OLS versus Cluster-Weighted AIPW Under Informative Cluster Size",
                    "aims": "Compare arm_a_ols and arm_b_cw_aipw for individual iATE.",
                    "data_generating_mechanism": "Equal cluster baseline and outcome-ICS stress DGP.",
                    "estimands": "Individual-average treatment effect iATE = 0.30.",
                    "methods": "arm_a_ols vs arm_b_cw_aipw.",
                    "performance_measures": [
                        {"measure": "95% CI coverage", "target_mcse": 0.005, "assumed_value": 0.95}
                    ],
                    "seeds": [20261217],
                    "software": "Python 3.12, NumPy",
                    "confounding_or_bias_scenarios": ["Equal cluster sizes baseline", "Outcome-ICS stress"],
                    "arms": ["arm_a_ols", "arm_b_cw_aipw"],
                    "dgp_cells": ["equal_baseline"],
                }
            )
        if stage == "protocol_red_team":
            return json.dumps({"verdict": "PASS", "issues": []})
        return json.dumps({"findings": []})

    def _custom_runner(p: SimulationProtocol, p_sha: str, _out: Path) -> SimulationResultsContract:
        rng = np.random.default_rng(11)
        c1 = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.08, 40),
            np.full(40, 0.08),
            0.30,
            dgp_id="equal_baseline",
            dgp_label="Equal Cluster Baseline",
            method="arm_a_ols",
        )
        c2 = compute_cell_metrics_with_mcse(
            rng.normal(0.30, 0.085, 40),
            np.full(40, 0.085),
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
            replications_executed=40,
            cells=(c1, c2),
            exploratory_deviation=True,
            deviations=("40 vs planned 1,900 replications",),
        )

    router = UnifiedLLMRouter(profile_path=V8_DEFAULT_PROFILE_PATH, mock_caller=_mock_llm)
    out1 = run_downstream_for_confirmed(
        work_dir=tmp_path,
        router=router,
        stages=("freeze", "execute"),
        custom_runner=_custom_runner,
        compile_pdf=False,
        resume=False,
    )
    calls_after_first = len(llm_calls)
    assert calls_after_first >= 2
    ckpt_p = Path(out1["candidates"]["1"]["dag_checkpoint"])
    assert ckpt_p.is_file()
    assert sha256_json(json.loads(ckpt_p.read_text(encoding="utf-8")))

    # Re-run with `resume=True`: both `freeze` and `execute` must be hash-verified `skipped_cached` with 0 new LLM calls!
    out2 = run_downstream_for_confirmed(
        work_dir=tmp_path,
        router=router,
        stages=("freeze", "execute"),
        custom_runner=_custom_runner,
        compile_pdf=False,
        resume=True,
    )
    assert len(llm_calls) == calls_after_first
    ckpt_obj = json.loads(Path(out2["candidates"]["1"]["dag_checkpoint"]).read_text(encoding="utf-8"))
    assert ckpt_obj["records"]["freeze"]["status"] == "skipped_cached"
    assert ckpt_obj["records"]["execute"]["status"] == "skipped_cached"
