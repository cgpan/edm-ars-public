"""Phase 1f section 2.2: invariants enforced in code, not in prose.

Covers:
  * released means no fail-closed fact (release_invariant_violations);
  * the transformation hash chain in src/finalize.py, including the H2 shape
    (accepted rewrites, identical bytes) and an unrecorded writer;
  * the Critic cannot PASS an analysis with no primary estimate (H14);
  * every terminal state writes run_status.json with its reason (H14).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from src import release as release_module
from src.config import load_config
from src.context import PipelineContext, PipelineState
from src.finalize import _TransformChain, _sha256_text
from src.orchestrator import Orchestrator, apply_primary_estimate_critic_guard
from src.release import (
    APPROVED_FAIL_CLOSED_ON,
    APPROVED_FACT_KEYWORDS,
    decide_release,
    fail_closed_fact_codes,
    observations_from_finalize,
    release_invariant_violations,
)

CONFIG_PATH = str(Path(__file__).parent.parent / "config.yaml")


# ---------------------------------------------------------------------------
# Released means no fact
# ---------------------------------------------------------------------------

def test_every_approved_fact_has_an_observation_keyword() -> None:
    missing = [code for code in APPROVED_FAIL_CLOSED_ON if code not in APPROVED_FACT_KEYWORDS]
    assert not missing, f"approved facts without an observation keyword: {missing}"


def test_decide_release_accepts_every_fact_keyword() -> None:
    params = set(inspect.signature(decide_release).parameters)
    missing = sorted(set(APPROVED_FACT_KEYWORDS.values()) - params)
    assert not missing, f"decide_release has no keyword for: {missing}"


def test_decide_release_blocks_a_broken_transform_chain() -> None:
    decision = decide_release(transform_not_applied=True)
    assert decision.released is False
    assert release_module.SIGNAL_TRANSFORM_NOT_APPLIED in {
        signal.code for signal in decision.signals
    }


def test_release_invariant_catches_a_fact_the_decision_ignored() -> None:
    # The H1 shape: the gate said released while a fail-closed fact was set.
    violations = release_invariant_violations(
        True, {"transform_not_applied": True}, fail_closed_fact_codes({})
    )
    assert violations == {"transform_not_applied": True}


def test_release_invariant_is_empty_for_a_blocked_run() -> None:
    assert release_invariant_violations(
        False, {"transform_not_applied": True}, fail_closed_fact_codes({})
    ) == {}


def test_release_invariant_ignores_non_fail_closed_pending_facts() -> None:
    # running_head_invalid is approved only under the Q27 measurement condition;
    # until it is promoted it must not make a released run a violation.
    assert release_invariant_violations(
        True, {"running_head_invalid": True}, fail_closed_fact_codes({})
    ) == {}


def test_policy_list_extends_the_invariant_set() -> None:
    codes = fail_closed_fact_codes({"fail_closed_on": ["placeholder_text"]})
    assert "placeholder_text" in codes
    assert "transform_not_applied" in codes
    assert release_invariant_violations(True, {"placeholder_text": 2}, codes) == {
        "placeholder_text": 2
    }


def test_observations_from_finalize_maps_a_broken_chain() -> None:
    result = {
        "fail_closed": {},
        "checks": {"by_code": {}},
        "transforms": {"broken": True, "steps": [{"step": "style_pass"}]},
    }
    obs = observations_from_finalize(result)
    assert obs[release_module.SIGNAL_TRANSFORM_NOT_APPLIED] is True


def test_observations_from_finalize_reads_the_explicit_flag() -> None:
    result = {
        "fail_closed": {release_module.SIGNAL_TRANSFORM_NOT_APPLIED: True},
        "checks": {"by_code": {}},
        "transforms": {"broken": False, "steps": []},
    }
    obs = observations_from_finalize(result)
    assert obs[release_module.SIGNAL_TRANSFORM_NOT_APPLIED] is True


# ---------------------------------------------------------------------------
# The transformation hash chain
# ---------------------------------------------------------------------------

def _write_tex(root, text: str) -> None:
    (root / "paper.tex").write_text(text, encoding="utf-8")


def test_chain_records_each_step_and_is_not_broken(tmp_path) -> None:
    _write_tex(tmp_path, "AAA")
    chain = _TransformChain(str(tmp_path), _sha256_text("AAA"))
    chain.begin()
    _write_tex(tmp_path, "AAA BBB")
    chain.end("first", reported_changes=1)
    chain.begin()
    chain.end("noop")
    record = chain.finalise()
    assert record["broken"] is False
    assert [step["step"] for step in record["steps"]] == ["first", "noop"]
    assert record["steps"][0]["changed"] is True
    assert record["steps"][1]["changed"] is False
    assert record["steps"][0]["output_sha256"] == record["steps"][1]["input_sha256"]


def test_chain_flags_an_unrecorded_writer(tmp_path) -> None:
    _write_tex(tmp_path, "AAA")
    chain = _TransformChain(str(tmp_path), _sha256_text("AAA"))
    chain.begin()
    _write_tex(tmp_path, "AAA BBB")
    chain.end("first", reported_changes=1)
    # A writer nobody recorded: the next step's input no longer matches.
    _write_tex(tmp_path, "AAA BBB CCC")
    chain.begin()
    chain.end("second", reported_changes=0)
    record = chain.finalise()
    assert record["broken"] is True
    assert "outside the chain" in record["why"]


def test_chain_flags_accepted_changes_with_identical_bytes(tmp_path) -> None:
    # This is H2 exactly: 845 accepted rewrites, paper.tex unchanged.
    _write_tex(tmp_path, "AAA")
    chain = _TransformChain(str(tmp_path), _sha256_text("AAA"))
    chain.begin()
    chain.end("style_pass", reported_changes=845)
    record = chain.finalise()
    assert record["broken"] is True
    assert "identical bytes" in record["why"]


def test_chain_flags_a_final_file_that_differs_from_the_last_output(tmp_path) -> None:
    _write_tex(tmp_path, "AAA")
    chain = _TransformChain(str(tmp_path), _sha256_text("AAA"))
    chain.begin()
    _write_tex(tmp_path, "AAA BBB")
    chain.end("first", reported_changes=1)
    _write_tex(tmp_path, "AAA BBB CCC")
    record = chain.finalise()
    assert record["broken"] is True
    assert "last recorded output" in record["why"]


def test_chain_flags_no_recorded_transformation(tmp_path) -> None:
    _write_tex(tmp_path, "AAA")
    chain = _TransformChain(str(tmp_path), _sha256_text("AAA"))
    record = chain.finalise()
    assert record["broken"] is True
    assert "no manuscript transformation" in record["why"]


# ---------------------------------------------------------------------------
# The Critic cannot PASS an analysis with no primary estimate (H14)
# ---------------------------------------------------------------------------

def test_critic_guard_records_a_critical_issue() -> None:
    review = {
        "overall_verdict": "PASS",
        "overall_quality_score": 9,
        "critical_issues": [],
        "revision_instructions": {},
    }
    fired = apply_primary_estimate_critic_guard(review, {})
    assert fired is True
    assert review["primary_estimate_missing_guard"] is True
    severities = [issue.get("severity") for issue in review["critical_issues"]]
    assert "critical" in severities
    from src.agents.verdict_evaluator import evaluate_critic_verdict

    evaluated = evaluate_critic_verdict(
        review, revision_cycle=1, max_revision_cycles=2
    )
    assert evaluated.verdict != "PASS"


def test_critic_guard_is_silent_when_an_estimate_exists() -> None:
    review = {"overall_verdict": "PASS", "critical_issues": []}
    fired = apply_primary_estimate_critic_guard(
        review, {"estimates": {"M1": {"ate": 0.12}}}
    )
    assert fired is False
    assert review["critical_issues"] == []


# ---------------------------------------------------------------------------
# Every terminal state writes run_status.json (H14)
# ---------------------------------------------------------------------------

def _make_orchestrator(output_dir) -> Orchestrator:
    config = load_config(CONFIG_PATH)
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="data/raw/nonexistent.csv",
        output_dir=str(output_dir),
        max_revision_cycles=2,
    )
    return Orchestrator(ctx, config, config_path=CONFIG_PATH)


def test_terminal_status_written_for_each_state(tmp_path) -> None:
    cases = [
        (PipelineState.COMPLETED, "without a VERIFYING release record"),
        (PipelineState.INCOMPLETE, "incomplete"),
        (PipelineState.ABORTED, "aborted"),
    ]
    for state, fragment in cases:
        output_dir = tmp_path / state.value
        output_dir.mkdir()
        orch = _make_orchestrator(output_dir)
        orch.ctx.current_state = state
        orch._ensure_terminal_run_status()
        path = output_dir / "run_status.json"
        assert path.exists(), f"no run_status.json for {state.value}"
        status = json.loads(path.read_text(encoding="utf-8"))
        assert status["released"] is False
        assert status["terminal_state"] == state.value
        assert fragment in status["reason"]
        assert status["status_written_by"] == "terminal_writer"
        assert status["provenance"].get("git_sha")


def test_terminal_status_records_the_no_primary_estimate_reason(tmp_path) -> None:
    orch = _make_orchestrator(tmp_path)
    orch.ctx.current_state = PipelineState.INCOMPLETE
    orch.ctx.primary_analysis_failed = True
    orch.ctx.terminal_reason = (
        "primary_analysis_failed: the analysis produced no estimate for the "
        "primary estimand, so WRITING was skipped and no manuscript was written"
    )
    orch._ensure_terminal_run_status()
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert "no estimate for the primary estimand" in status["reason"]
    assert status["analysis"]["primary_analysis_failed"] is True


def test_terminal_status_does_not_overwrite_a_release_record(tmp_path) -> None:
    existing = {"released": True, "reason": "clean from VERIFYING"}
    (tmp_path / "run_status.json").write_text(
        json.dumps(existing), encoding="utf-8"
    )
    orch = _make_orchestrator(tmp_path)
    orch.ctx.current_state = PipelineState.COMPLETED
    orch._ensure_terminal_run_status()
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status == existing


def test_run_writes_a_status_when_a_stage_raises(tmp_path, monkeypatch) -> None:
    orch = _make_orchestrator(tmp_path)
    orch.ctx.current_state = PipelineState.ANALYZING

    def boom() -> None:
        raise RuntimeError("stage exploded")

    monkeypatch.setattr(orch, "_run_state_machine", boom)
    with pytest.raises(RuntimeError):
        orch.run()
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status["terminal_state"] == "ABORTED"
    assert "stage exploded" in status["reason"]
    assert any("stage exploded" in error for error in status["errors"])

def test_an_emitted_caption_encoding_finding_sets_the_fail_closed_fact():
    """The release.py promotion is cosmetic unless finalize flags the fact.

    Harness replay on 2fa1e7b caught exactly this: the finding was emitted but
    fail_closed["figure_caption_encoding_mismatch"] stayed false, so the cell
    released clean while a promoted fact had been observed.
    """
    from src.finalize import FAIL_CLOSED_FINDING_CODES, _flag_findings

    assert "figure_caption_encoding_mismatch" in FAIL_CLOSED_FINDING_CODES
    flags = _flag_findings(
        [{"code": "figure_caption_encoding_mismatch", "severity": "error"}], {}
    )
    assert flags["figure_caption_encoding_mismatch"] is True

def test_the_final_check_battery_replaces_stale_fail_closed_flags():
    """The pre-repair battery cannot leave a stale blocking flag behind.

    Smoke p1f_rev2_x1mtheff_x4college_r1: the first battery saw the Writer's run
    id, the (c4) repair removed it, the final battery reported clean, and the OR
    merge still blocked the cell. The final battery reads every artifact, so its
    value must replace the earlier one.
    """
    from src.finalize import _merge_final_check_flags

    flags = {"code_identifier_in_prose": False, "placeholder_text": False}
    fail_closed = {"code_identifier_in_prose": True, "placeholder_text": False}
    merged = _merge_final_check_flags(fail_closed, flags)
    assert merged["code_identifier_in_prose"] is False
    assert merged["placeholder_text"] is False
    # A fact the final battery does report still blocks.
    merged = _merge_final_check_flags({}, {"code_identifier_in_prose": True})
    assert merged["code_identifier_in_prose"] is True

def test_analysis_result_is_complete_guards_a_bad_retry():
    """A display retry that empties the analysis must not be adopted."""
    from src.decisions import analysis_result_is_complete

    assert analysis_result_is_complete({"all_models": {"m1": {}}}) is True
    assert analysis_result_is_complete({"estimates": {"M1": {"point_estimate": 1.0}}}) is True
    assert analysis_result_is_complete({"all_models": {}, "top_features": []}) is False
    assert analysis_result_is_complete({}) is False
    assert analysis_result_is_complete(None) is False
