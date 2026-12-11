"""The fix trial (2026-11-15): after a DataEngineer revision the run's data
report keeps what the host records.

The post-DataEngineer guards write the host's own records into
self.ctx.data_report and into data_report.json: the positivity guard's
record, the constant test columns it dropped. On the first pass the new
report is the run's report before the guards run. In a revision cycle it
was made the run's report only after them, so those records went into the
report that was being replaced. Of the 28 recorded 1j runs with a guard
record on disk, 26 had a DataEngineer revision; in 23 of those the run's own
report had no guard record, or another one. Dev round 102's x1mtheff_itr:
the DataEngineer had written a record of its own under the same key, the
reconcile step took that for the guard's, and the paper said no
common-support restriction was performed where the file's record says one
was. The numbers below are that run's.

These tests drive _run_agent("DataEngineer"), the revision path, with the
harness of tests/test_revision_guards.py.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import orchestrator as orchestrator_module  # noqa: E402
from src.agents.analyst import positivity_guard_contract_block  # noqa: E402
from src.config import load_config  # noqa: E402
from src.context import PipelineContext, PipelineState  # noqa: E402
from src.orchestrator import Orchestrator, _StageAbort  # noqa: E402

CONFIG_PATH = str(Path(__file__).parent.parent / "config.yaml")

# The host's guard record of dev round 102's x1mtheff_itr, cut to what is read here.
GUARD = {
    "decision": "pass",
    "abort_reason": None,
    "estimand": "ATT",
    "estimand_source": "spec.estimand",
    "common_support_restriction": True,
    "common_support_source": "Q46 ATT default (treated-only common support)",
    "n_treated": 6658,
    "n_control": 4517,
    "n_treated_used": 6657,
    "n_control_used": 4517,
    "n_rows": 11175,
    "n_rows_restricted": 11174,
    "n_discarded_outside_control_support": 1,
    "n_discarded_above_0_95": 0,
    "n_discarded_above_max_control": 1,
    "max_control_propensity": 0.9207825326753039,
}
# The record the DataEngineer wrote under the same key in that run.
AGENTS_OWN = {
    "analytic_n": 13925,
    "population": "analytic_sample",
    "note": "Positivity diagnostics are computed by the Analyst on the analytic sample.",
}


def _report(**overrides: Any) -> dict:
    base = {
        "dataset": "hsls09_public",
        "original_n": 23503,
        "analytic_n": 13925,
        "n_train": 11175,
        "n_test": 2750,
        "outcome_variable": "X4EVRATNDCLG",
        "outcome_type": "binary",
        "validation_passed": True,
        "warnings": [],
    }
    base.update(overrides)
    return base


def _orchestrator(tmp_path: Path) -> Orchestrator:
    config = load_config(CONFIG_PATH)
    config["findings_memory"] = {"enabled": False, "path": str(tmp_path / "memory.yaml")}
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="data/raw/nonexistent.csv",
        output_dir=str(tmp_path),
    )
    return Orchestrator(ctx, config, config_path=CONFIG_PATH)


def _revise(tmp_path: Path, old: dict | None, new: dict, guard: dict | None = GUARD) -> Orchestrator:
    """One DataEngineer revision: the agent returns *new* and writes it to
    data_report.json, as it does in a run; the pre-flight records *guard* by
    the orchestrator's own method and finds no violation."""
    orch = _orchestrator(tmp_path)
    orch.ctx.data_report = old

    def run(**_kwargs: Any) -> dict:
        (tmp_path / "data_report.json").write_text(json.dumps(new), encoding="utf-8")
        return new

    def preflight() -> None:
        if guard is not None:
            orch._record_positivity_guard(copy.deepcopy(guard))
        return None

    orch.data_engineer.run = MagicMock(side_effect=run)  # type: ignore[method-assign]
    orch._run_post_de_preflight = MagicMock(side_effect=preflight)  # type: ignore[method-assign]
    orch._run_agent("DataEngineer", revision_instructions="fix it")
    return orch


def _on_disk(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "data_report.json").read_text(encoding="utf-8"))


def test_the_revised_report_holds_the_guards_record(tmp_path: Path) -> None:
    old = _report(analytic_n=17335, positivity_guard={"decision": "pass", "estimand": "ATE", "n_rows": 13850})
    new = _report()
    orch = _revise(tmp_path, old, new)
    assert orch.ctx.current_state != PipelineState.ABORTED
    assert orch.ctx.data_report is new
    assert orch.ctx.data_report["positivity_guard"] == GUARD
    # The file and the run's own report say the same.
    assert _on_disk(tmp_path)["positivity_guard"] == GUARD
    assert _on_disk(tmp_path) == orch.ctx.data_report


def test_the_report_that_was_replaced_is_not_written_to(tmp_path: Path) -> None:
    earlier_guard = {"decision": "pass", "estimand": "ATE", "n_rows": 13850}
    old = _report(analytic_n=17335, positivity_guard=dict(earlier_guard))
    kept = copy.deepcopy(old)
    _revise(tmp_path, old, _report())
    assert old == kept


def test_round_102s_shape_the_agents_own_record_gives_way_to_the_hosts(tmp_path: Path) -> None:
    new = _report(positivity_guard=dict(AGENTS_OWN))
    orch = _revise(tmp_path, _report(analytic_n=17335), new)
    assert orch.ctx.data_report["positivity_guard"] == GUARD
    assert _on_disk(tmp_path)["positivity_guard"] == GUARD


def test_the_reconcile_step_then_reads_the_hosts_record(tmp_path: Path, monkeypatch) -> None:
    new = _report(positivity_guard=dict(AGENTS_OWN))
    orch = _revise(tmp_path, _report(analytic_n=17335), new)
    seen: list[Any] = []

    def capture(results: dict, record: Any) -> dict:
        seen.append(record)
        return results

    monkeypatch.setattr(orchestrator_module, "_reconcile_positivity_diagnostics", capture)
    orch._reconcile_positivity_diagnostics({"positivity_diagnostics": {"source": "analyst_pooled"}})
    assert seen == [GUARD]
    # And the real function marks the diagnostics with the guard's decision.
    monkeypatch.undo()
    results = orch._reconcile_positivity_diagnostics(
        {"positivity_diagnostics": {"source": "analyst_pooled", "decision": "pass", "n_trimmed": 0}}
    )
    diagnostics = results["positivity_diagnostics"]
    assert diagnostics["source"] == "q46_estimand_aware_guard"
    assert diagnostics["guard_decision"] == "pass" and diagnostics["estimand"] == "ATT"
    assert results["positivity_diagnostics_analyst"]["source"] == "analyst_pooled"


def test_the_analyst_of_the_same_cycle_is_told_the_guard_passed(tmp_path: Path) -> None:
    spec = {"task_type": "causal_itr", "estimand": "ATT"}
    orch = _revise(tmp_path, _report(analytic_n=17335), _report())
    block = positivity_guard_contract_block(orch.ctx.data_report, spec)
    assert "The guard PASSED: estimand='ATT'." in block
    assert "(6657 treated students; discarded 1)." in block
    assert "No passing guard record is available" not in block
    # What the Analyst was told before, from a report without the record.
    assert "No passing guard record is available" in positivity_guard_contract_block(_report(), spec)


def test_a_report_the_guard_records_nothing_for_is_just_the_new_report(tmp_path: Path) -> None:
    new = _report()
    orch = _revise(tmp_path, _report(analytic_n=17335), new, guard=None)
    assert orch.ctx.data_report is new
    assert "positivity_guard" not in orch.ctx.data_report
    assert _on_disk(tmp_path) == new


def test_with_no_earlier_report_the_new_one_gets_the_record(tmp_path: Path) -> None:
    new = _report()
    orch = _revise(tmp_path, None, new)
    assert orch.ctx.data_report is new
    assert orch.ctx.data_report["positivity_guard"] == GUARD


def test_the_constant_columns_the_host_dropped_stay_with_the_revised_report(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    old, new = _report(analytic_n=17335), _report()
    orch.ctx.data_report = old
    dropped = {"columns": ["X1LOCALE_4"], "n_before": 31, "n_after": 30}

    def run(**_kwargs: Any) -> dict:
        (tmp_path / "data_report.json").write_text(json.dumps(new), encoding="utf-8")
        return new

    def preflight() -> None:
        orch._record_constant_column_drop(dropped)
        return None

    orch.data_engineer.run = MagicMock(side_effect=run)  # type: ignore[method-assign]
    orch._run_post_de_preflight = MagicMock(side_effect=preflight)  # type: ignore[method-assign]
    orch._run_agent("DataEngineer", revision_instructions="fix it")
    assert orch.ctx.data_report is new
    assert orch.ctx.data_report.get("constant_columns_dropped") == ["X1LOCALE_4"]
    assert "constant_columns_dropped" not in old


def test_a_revision_that_fails_a_guard_still_aborts(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    orch.ctx.data_report = _report()
    failed = _report(analytic_n=250)
    orch.data_engineer.run = MagicMock(side_effect=[failed])  # type: ignore[method-assign]
    with pytest.raises(_StageAbort):
        orch._run_agent("DataEngineer", revision_instructions="fix it")
    assert orch.ctx.current_state == PipelineState.ABORTED
    assert any("analytic_n=250" in error for error in orch.ctx.errors)
    # The run has ended; its report is the report that failed, as on the first pass.
    assert orch.ctx.data_report is failed


@pytest.mark.parametrize(
    "error", [RuntimeError("the retry call raised"), ValueError("no code block"), TypeError("not a number")]
)
def test_another_error_in_the_guards_puts_the_earlier_report_back(tmp_path: Path, error: Exception) -> None:
    """The review's case. An error in the guards that is no _StageAbort does
    not end a revision cycle: _run_revising logs it and the run goes on to
    WRITING. The report that was never validated must not be the run's."""
    orch = _orchestrator(tmp_path)
    earlier = _report(analytic_n=17335, positivity_guard={"decision": "pass", "estimand": "ATE"})
    kept = copy.deepcopy(earlier)
    orch.ctx.data_report = earlier
    unvalidated = _report(analytic_n=9999)
    orch.data_engineer.run = MagicMock(side_effect=[unvalidated])  # type: ignore[method-assign]
    orch._run_post_de_preflight = MagicMock(side_effect=error)  # type: ignore[method-assign]
    with pytest.raises(type(error)):
        orch._run_agent("DataEngineer", revision_instructions="fix it")
    assert orch.ctx.data_report is earlier
    assert orch.ctx.data_report == kept
    assert orch.ctx.current_state != PipelineState.ABORTED


def test_a_size_that_is_no_number_puts_the_earlier_report_back(tmp_path: Path) -> None:
    # The floor check compares analytic_n with a number; a report without one
    # raises there, before the pre-flight.
    orch = _orchestrator(tmp_path)
    earlier = _report(analytic_n=17335)
    orch.ctx.data_report = earlier
    orch.data_engineer.run = MagicMock(side_effect=[_report(analytic_n=None)])  # type: ignore[method-assign]
    with pytest.raises(TypeError):
        orch._run_agent("DataEngineer", revision_instructions="fix it")
    assert orch.ctx.data_report is earlier


def test_through_the_revision_stage_the_paper_is_written_from_the_earlier_report(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    earlier = _report(analytic_n=17335)
    orch.ctx.data_report = earlier
    orch.ctx.review_report = {"revision_instructions": {"DataEngineer": "fix it"}}
    orch.data_engineer.run = MagicMock(side_effect=[_report(analytic_n=9999)])  # type: ignore[method-assign]
    orch._run_post_de_preflight = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    orch._run_revising()
    assert orch.ctx.current_state == PipelineState.WRITING
    assert orch.ctx.data_report is earlier
    assert (orch.ctx.review_report or {}).get("unverified") is True


def test_the_pre_flights_split_check_reads_the_revised_report(tmp_path: Path) -> None:
    """The real pre-flight, not a double. Its test-split check takes analytic_n
    and n_test from the run's report. The earlier report's split is sound and
    the revised one's is not (100 test students of 13,925): the check now sees
    the revised report, asks the DataEngineer once more, and the second report
    is the run's. Before, it read the earlier report and let the first pass."""
    orch = _orchestrator(tmp_path)
    orch.ctx.research_spec = {"task_type": "prediction"}
    orch.ctx.data_report = _report()
    degenerate, sound = _report(n_train=13825, n_test=100), _report()
    orch.data_engineer.run = MagicMock(side_effect=[degenerate, sound])  # type: ignore[method-assign]
    orch._run_agent("DataEngineer", revision_instructions="fix it")
    assert orch.data_engineer.run.call_count == 2  # type: ignore[attr-defined]
    retry = orch.data_engineer.run.call_args_list[1].kwargs["revision_instructions"]  # type: ignore[attr-defined]
    assert "Test split is degenerate: n_test=100" in retry
    assert orch.ctx.data_report is sound
    assert orch.ctx.current_state != PipelineState.ABORTED


def test_a_retry_inside_the_guards_ends_with_the_retried_report(tmp_path: Path) -> None:
    """The pre-flight finds a violation once: the DataEngineer is asked again,
    and the second report is the run's report with the guard's record."""
    orch = _orchestrator(tmp_path)
    orch.ctx.data_report = _report(analytic_n=17335)
    first, second = _report(n_train=11000, n_test=2925), _report()
    answers = iter([first, second])

    def run(**_kwargs: Any) -> dict:
        report = next(answers)
        (tmp_path / "data_report.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    calls = {"n": 0}

    def preflight() -> str | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return "treatment column missing"
        orch._record_positivity_guard(copy.deepcopy(GUARD))
        return None

    orch.data_engineer.run = MagicMock(side_effect=run)  # type: ignore[method-assign]
    orch._run_post_de_preflight = MagicMock(side_effect=preflight)  # type: ignore[method-assign]
    orch._run_agent("DataEngineer", revision_instructions="fix it")
    assert orch.ctx.data_report is second
    assert orch.ctx.data_report["positivity_guard"] == GUARD
    assert "positivity_guard" not in first
