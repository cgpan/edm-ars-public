"""Audit issue 6: revision cycles must run the guards the first pass runs.

The three deterministic post-DataEngineer guards -- validation retry,
analytic-n floor, and the post-DE pre-flight contract -- lived inline in
_run_engineering. The revision cascade reaches the DataEngineer through
_run_agent instead, and re-entering ENGINEERING is short-circuited at the
top of _run_engineering anyway, so a Critic-targeted DataEngineer re-run ran
none of them: a revision could ship a validation failure, an analytic_n below
the floor, or a matrix that violates the causal data contract, and nothing
downstream would notice.

These tests drive _run_agent("DataEngineer") -- the revision path -- and
assert the guards fire there too.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config
from src.context import PipelineContext, PipelineState
from src.orchestrator import Orchestrator, _StageAbort

CONFIG_PATH = str(Path(__file__).parent.parent / "config.yaml")


def _report(**overrides: Any) -> dict:
    base = {
        "dataset": "hsls09_public",
        "original_n": 23503,
        "analytic_n": 19240,
        "n_train": 15392,
        "n_test": 3848,
        "outcome_variable": "X3TGPAMAT",
        "outcome_type": "continuous",
        "n_predictors_raw": 12,
        "n_predictors_encoded": 28,
        "variables_flagged": [],
        "validation_passed": True,
        "warnings": ["Multilevel structure (students nested in schools) is not modeled."],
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


def _stub_de(orch: Orchestrator, reports: list[dict]) -> None:
    """Make the DataEngineer agent return *reports* in order."""
    orch.data_engineer.run = MagicMock(side_effect=reports)  # type: ignore[method-assign]


def test_the_first_pass_and_the_revision_path_share_one_guard_function() -> None:
    """The refactor's whole point: there is one implementation, not two."""
    import inspect

    engineering_src = inspect.getsource(Orchestrator._run_engineering)
    agent_src = inspect.getsource(Orchestrator._run_agent)
    assert "_validate_de_outputs" in engineering_src
    assert "_validate_de_outputs" in agent_src


def test_revision_with_failed_validation_retries_then_aborts(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    bad = _report(validation_passed=False, warnings=["NaN cells remain in train_X"])
    _stub_de(orch, [bad, dict(bad)])

    with pytest.raises(_StageAbort):
        orch._run_agent("DataEngineer", revision_instructions="fix it")

    assert orch.ctx.current_state == PipelineState.ABORTED
    assert any("validation retry exhausted" in e for e in orch.ctx.errors)
    # One retry, not zero and not two.
    assert orch.data_engineer.run.call_count == 2  # type: ignore[attr-defined]


def test_revision_that_passes_validation_still_checks_analytic_n(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    _stub_de(orch, [_report(analytic_n=250)])

    with pytest.raises(_StageAbort):
        orch._run_agent("DataEngineer", revision_instructions="fix it")

    assert orch.ctx.current_state == PipelineState.ABORTED
    assert any("analytic_n=250" in e for e in orch.ctx.errors)


def test_revision_runs_the_post_de_preflight(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    _stub_de(orch, [_report(), _report()])
    orch._run_post_de_preflight = MagicMock(  # type: ignore[method-assign]
        side_effect=["treatment column missing", "treatment column missing"]
    )

    with pytest.raises(_StageAbort):
        orch._run_agent("DataEngineer", revision_instructions="fix it")

    assert orch.ctx.current_state == PipelineState.ABORTED
    assert orch._run_post_de_preflight.call_count == 2  # type: ignore[attr-defined]


def test_revision_that_passes_every_guard_is_accepted(tmp_path: Path) -> None:
    orch = _orchestrator(tmp_path)
    good = _report()
    _stub_de(orch, [good])
    orch._run_post_de_preflight = MagicMock(return_value=None)  # type: ignore[method-assign]

    orch._run_agent("DataEngineer", revision_instructions="fix it")

    assert orch.ctx.current_state != PipelineState.ABORTED
    assert orch.ctx.data_report == good


def test_the_cascade_stops_instead_of_running_downstream(tmp_path: Path) -> None:
    """Once a guard aborts, the Analyst is never asked to run.

    Phase 1i round-3 contract: a deterministic _StageAbort in a revision cycle
    is TERMINAL, not swallowed. _execute_revisions must let it propagate so
    _run_revising can set the terminal ABORTED state, and it must not walk the
    remaining downstream agents - the original guard intent ("no downstream
    agent runs") stays, now enforced by propagation instead of a silent
    return. The terminal-state half of the contract is covered by
    TestRevisionAbortIsTerminal (tests/test_phase1i_round2_fixes.py).
    """
    orch = _orchestrator(tmp_path)
    _stub_de(orch, [_report(analytic_n=10)])
    orch.ctx.review_report = {
        "revision_instructions": {"DataEngineer": "fix it", "Analyst": "re-run"},
    }
    orch._run_agent = MagicMock(wraps=orch._run_agent)  # type: ignore[method-assign]

    with pytest.raises(_StageAbort) as aborted:
        orch._execute_revisions()
    assert "analytic" in str(aborted.value).lower() or "n floor" in str(aborted.value).lower()

    called_agents = [c.args[0] for c in orch._run_agent.call_args_list]  # type: ignore[attr-defined]
    assert "DataEngineer" in called_agents
    assert "Analyst" not in called_agents
    assert orch.ctx.current_state == PipelineState.ABORTED
