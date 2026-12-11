"""The trial, after run 6: the declared primary analysis is checked after every
Analyst adoption, and a miss gets one targeted retry.

Dev round 96, x1mtheff_itr: the spec's primary analysis is M1. The Analyst's
first script computed it; its two revision scripts (each a whole new script,
written without sight of the earlier one) left it out. The host's
primary_estimate_present means "any estimate at all" and stayed true, so its
own retry never ran, a paper was written, and Finalize blocked it.

These tests pin: the retry's text; when it is issued and when not; what
happens to the retried result; and the three places the host calls it from
(the first analysis, the display retry, each revision cycle).
"""
from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import orchestrator as orchestrator_module
from src.config import load_config
from src.context import PipelineContext, PipelineState
from src.decisions import compute_decisions
from src.orchestrator import Orchestrator, _declared_primary_retry_instructions
from src.release import primary_analysis_status

CONFIG_PATH = str(Path(__file__).parent.parent / "config.yaml")

M1_KEYS = ["estimates.M1.att", "estimates.M1.ci_lower", "estimates.M1.ci_upper"]
SPEC = {
    "primary_analysis": {
        "method": "M1",
        "require_no_error": True,
        "result_keys": list(M1_KEYS),
    }
}
# Round 96's final record in shape: the rule and its value, and no M1.
WITHOUT_M1 = {
    "task_id": "cell",
    "estimates": {
        "M6": {"policy_value": 0.786, "status": "ok"},
        "M7": {
            "policy_value": 0.786,
            "value_gain_vs_best_constant": -0.0025,
            "gain_ci_lower": -0.0056,
            "gain_ci_upper": 0.0005,
        },
    },
    "errors": [],
}
CRITIC = "1) Add estimable flags for the small cells. 2) Record the estimand check."


def _with_m1() -> dict:
    result = copy.deepcopy(WITHOUT_M1)
    result["estimates"]["M1"] = {"att": 0.051, "ci_lower": 0.032, "ci_upper": 0.070}
    return result


def _messages(orch: Any) -> list[str]:
    return [str(entry["message"]) for entry in orch.ctx.log]


def _unit_orchestrator(tmp_path: Path, replies: list, spec: Any = SPEC) -> Any:
    """An orchestrator shell: the adoption seam assigns and nothing is written."""
    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        log=[],
        errors=[],
        results_object=None,
        research_spec=spec,
        revision_cycle=0,
        primary_analysis_failed=False,
    )
    orch._canonicalise_analysis_result = lambda result, *, resumed=False: result
    orch.persisted = []
    orch._persist_results_object = lambda: orch.persisted.append(orch.ctx.results_object)
    orch.analyst = SimpleNamespace(run=MagicMock(side_effect=replies))
    return orch


# ---------------------------------------------------------------- the gap


def test_the_any_estimate_field_cannot_see_a_missing_declared_analysis() -> None:
    """Round 96's shape: the host's field says present, the declared check says failed."""
    assert compute_decisions(copy.deepcopy(WITHOUT_M1))["primary_estimate_present"] is True
    status = primary_analysis_status(SPEC, WITHOUT_M1)
    assert status["failed"] is True
    assert status["missing_keys"] == M1_KEYS


# ---------------------------------------------------------------- the text


def test_the_retry_text_keeps_the_instructions_and_names_the_method_and_keys() -> None:
    status = primary_analysis_status(SPEC, WITHOUT_M1)
    text = _declared_primary_retry_instructions(status, CRITIC)
    assert text.startswith(CRITIC + "\n\n")
    note = text[len(CRITIC) + 2:]
    assert note.startswith("HOST CHECK ON YOUR LAST RESULT")
    assert "declares the primary analysis M1" in note
    for key in M1_KEYS:
        assert key in note
    assert status["detail"] in note
    assert "everything else that is asked of it above" in note


def test_the_retry_text_without_earlier_instructions_is_the_note_alone() -> None:
    status = primary_analysis_status(SPEC, WITHOUT_M1)
    text = _declared_primary_retry_instructions(status, None)
    assert text.startswith("HOST CHECK ON YOUR LAST RESULT")
    assert "asked of it above" not in text
    assert "everything else that is asked of it," in text
    assert _declared_primary_retry_instructions(status, "   ") == text


def test_the_retry_text_asks_for_computation_and_names_the_honest_way_out() -> None:
    status = primary_analysis_status(SPEC, WITHOUT_M1)
    text = _declared_primary_retry_instructions(status, CRITIC)
    assert "Every value must come from code the script runs" in text
    assert "do not copy a number from an earlier result or from this message" in text
    assert "do not write a default, a placeholder or a guessed value" in text
    assert "write no number and no word at those keys: leave them empty (null)" in text
    assert 'set that method\'s own status field to "not_estimable" and give the reason in its notes' in text


def test_the_retry_text_never_invites_dropping_a_recorded_error() -> None:
    """A result can fail only because the run recorded an error that names the method."""
    recorded = _with_m1() | {"errors": ["M1 failed: singular matrix"]}
    status = primary_analysis_status(SPEC, recorded)
    assert status["failed"] is True and status["missing_keys"] == []
    text = _declared_primary_retry_instructions(status, None)
    assert "Do not leave out or hide an error the script meets: fix its cause, and record any error that remains." in text


def test_the_retry_text_carries_no_number_of_the_result() -> None:
    """The note names keys and the check's sentence, never a value."""
    status = primary_analysis_status(SPEC, _with_m1() | {"errors": ["M1 failed: singular"]})
    text = _declared_primary_retry_instructions(status, None)
    for value in ("0.051", "0.032", "0.070", "0.786", "-0.0025"):
        assert value not in text


def test_the_retry_text_survives_a_status_without_its_fields() -> None:
    for status in ({}, None, {"method": None, "required_keys": None, "detail": None}):
        text = _declared_primary_retry_instructions(status, None)
        assert text.startswith("HOST CHECK ON YOUR LAST RESULT: the research spec declares the primary analysis,")
        assert "not_estimable" in text


# ---------------------------------------------------------------- when it is issued


def test_a_result_with_its_declared_analysis_gets_no_retry(tmp_path: Path) -> None:
    orch = _unit_orchestrator(tmp_path, [])
    adopted = _with_m1()
    assert orch._declared_primary_retry(adopted, CRITIC, where="revision cycle 1") is adopted
    assert orch.analyst.run.call_count == 0
    assert _messages(orch) == []
    assert orch.persisted == []


def test_a_missing_declared_analysis_gets_one_retry_with_the_instructions_kept(tmp_path: Path) -> None:
    retried = _with_m1()
    orch = _unit_orchestrator(tmp_path, [retried])
    first = copy.deepcopy(WITHOUT_M1)
    orch.ctx.results_object = first
    result = orch._declared_primary_retry(first, CRITIC, where="revision cycle 1")
    assert orch.analyst.run.call_count == 1
    sent = orch.analyst.run.call_args.kwargs["revision_instructions"]
    assert sent == _declared_primary_retry_instructions(primary_analysis_status(SPEC, first), CRITIC)
    assert result is retried
    assert orch.ctx.results_object is retried
    messages = _messages(orch)
    assert any(
        "Declared primary analysis failed after revision cycle 1" in m and "one targeted Analyst retry" in m
        for m in messages
    )
    assert any("Declared primary analysis present after the targeted retry (revision cycle 1)" in m for m in messages)


def test_a_retry_that_still_lacks_it_is_asked_once_and_never_replaces_the_result(tmp_path: Path) -> None:
    again = copy.deepcopy(WITHOUT_M1)
    again["estimates"]["M7"]["policy_value"] = 0.79
    orch = _unit_orchestrator(tmp_path, [again, _with_m1()])
    first = copy.deepcopy(WITHOUT_M1)
    orch.ctx.results_object = first
    result = orch._declared_primary_retry(first, CRITIC, where="revision cycle 2")
    assert orch.analyst.run.call_count == 1  # never a second retry from one call
    assert result is first and orch.ctx.results_object is first
    assert orch.persisted == [first]  # the kept result is written back
    assert any(
        "still failed after the targeted retry (revision cycle 2)" in m
        and "the adopted result is kept and Finalize will block the release" in m
        for m in _messages(orch)
    )


@pytest.mark.parametrize(
    "retried",
    [
        # the note's own way out: nothing at the keys, the status on the method
        {"task_id": "cell", "estimates": {**WITHOUT_M1["estimates"], "M1": {
            "status": "not_estimable", "att": None, "ci_lower": None, "ci_upper": None,
            "notes": "no overlap in the treated arm"}}},
        # a poorer script: one stray block, and the rule and its value gone
        {"task_id": "cell", "estimates": {"M9": {"estimate": 0.4}}},
        # the keys there, and an error recorded that names the method
        {"task_id": "cell", "errors": ["M1 failed: singular matrix"],
         "estimates": {**WITHOUT_M1["estimates"], "M1": {"att": 0.05, "ci_lower": 0.03, "ci_upper": 0.07}}},
    ],
)
def test_a_retry_that_does_not_satisfy_the_check_is_never_adopted(tmp_path: Path, retried: dict) -> None:
    orch = _unit_orchestrator(tmp_path, [retried])
    first = copy.deepcopy(WITHOUT_M1)
    orch.ctx.results_object = first
    result = orch._declared_primary_retry(first, CRITIC, where="revision cycle 1")
    assert result is first and orch.ctx.results_object is first
    assert orch.persisted == [first]
    assert not any("present after the targeted retry" in m for m in _messages(orch))


def test_the_check_before_adoption_leaves_the_retried_result_as_it_came(tmp_path: Path) -> None:
    retried = _with_m1()
    snapshot = copy.deepcopy(retried)
    orch = _unit_orchestrator(tmp_path, [retried])
    seen: list = []
    orch._canonicalise_analysis_result = lambda result, *, resumed=False: seen.append(copy.deepcopy(result)) or result
    first = copy.deepcopy(WITHOUT_M1)
    orch.ctx.results_object = first
    assert orch._declared_primary_retry(first, None) is retried
    assert seen == [snapshot]  # adoption got the result as the Analyst returned it


def test_a_kept_result_is_written_back_over_the_retrys_file(tmp_path: Path) -> None:
    """The retry's script has rewritten results.json by the time its result is refused."""
    import json

    first = copy.deepcopy(WITHOUT_M1)
    again = copy.deepcopy(WITHOUT_M1)
    again["estimates"]["M7"]["policy_value"] = 0.5

    def rerun(**kwargs: Any) -> dict:
        (tmp_path / "results.json").write_text(json.dumps(again), encoding="utf-8")
        return again

    orch = _unit_orchestrator(tmp_path, [])
    orch.analyst = SimpleNamespace(run=MagicMock(side_effect=rerun))
    orch._persist_results_object = Orchestrator._persist_results_object.__get__(orch)
    orch.ctx.results_object = first
    assert orch._declared_primary_retry(first, CRITIC, where="revision cycle 1") is first
    assert json.loads((tmp_path / "results.json").read_text(encoding="utf-8")) == first


def test_an_empty_retry_never_replaces_a_complete_analysis(tmp_path: Path) -> None:
    orch = _unit_orchestrator(tmp_path, [{"task_id": "cell", "estimates": {}}])
    first = copy.deepcopy(WITHOUT_M1)
    orch.ctx.results_object = first
    result = orch._declared_primary_retry(first, CRITIC, where="revision cycle 1")
    assert result is first
    assert orch.ctx.results_object is first
    assert orch.persisted == [first]  # the kept result is written back
    assert any("rejected: it would replace a complete analysis with an empty one" in m for m in _messages(orch))


@pytest.mark.parametrize("reply", [RuntimeError("the sandbox died"), None, "not a result", []])
def test_a_retry_that_raises_or_returns_nothing_keeps_the_adopted_result(tmp_path: Path, reply: Any) -> None:
    orch = _unit_orchestrator(tmp_path, [reply])
    first = copy.deepcopy(WITHOUT_M1)
    orch.ctx.results_object = first
    result = orch._declared_primary_retry(first, None, where="ANALYZING")
    assert orch.analyst.run.call_count == 1
    assert result is first
    assert orch.ctx.results_object is first
    assert orch.persisted == [first]
    assert any("the adopted result is kept" in m for m in _messages(orch))


@pytest.mark.parametrize(
    "spec",
    [None, {}, {"primary_analysis": "M1"}, {"primary_analysis": {"method": "M1"}}, {"primary_analysis": {"method": "M1", "result_keys": []}}],
)
def test_no_declaration_or_no_keys_means_no_retry(tmp_path: Path, spec: Any) -> None:
    orch = _unit_orchestrator(tmp_path, [], spec=spec)
    first = copy.deepcopy(WITHOUT_M1)
    assert orch._declared_primary_retry(first, CRITIC) is first
    assert orch.analyst.run.call_count == 0


def test_a_context_without_a_spec_means_no_retry(tmp_path: Path) -> None:
    orch = _unit_orchestrator(tmp_path, [])
    del orch.ctx.research_spec
    first = copy.deepcopy(WITHOUT_M1)
    assert orch._declared_primary_retry(first, CRITIC) is first
    assert orch.analyst.run.call_count == 0


def test_the_any_estimate_path_keeps_its_own_retry(tmp_path: Path) -> None:
    """With no estimate at all the older retry has already run; this one stays out."""
    orch = _unit_orchestrator(tmp_path, [])
    orch.ctx.primary_analysis_failed = True
    first = {"task_id": "cell", "estimates": {}}
    assert orch._declared_primary_retry(first, None) is first
    assert orch.analyst.run.call_count == 0


@pytest.mark.parametrize(
    "broken",
    [
        {"att": None, "ci_lower": 0.03, "ci_upper": 0.07},
        {"att": "not estimable: no overlap", "ci_lower": None, "ci_upper": None},
        {"att": 0.05, "ci_lower": 0.03},
    ],
)
def test_a_declared_key_that_is_empty_or_an_error_gets_the_retry_too(tmp_path: Path, broken: dict) -> None:
    orch = _unit_orchestrator(tmp_path, [_with_m1()])
    first = copy.deepcopy(WITHOUT_M1)
    first["estimates"]["M1"] = broken
    orch.ctx.results_object = first
    result = orch._declared_primary_retry(first, None)
    assert orch.analyst.run.call_count == 1
    assert result["estimates"]["M1"]["att"] == 0.051


def test_a_check_that_cannot_run_is_logged_and_asks_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.release as release

    def boom(spec: Any, results: Any) -> dict:
        raise ValueError("no status today")

    monkeypatch.setattr(release, "primary_analysis_status", boom)
    orch = _unit_orchestrator(tmp_path, [])
    first = copy.deepcopy(WITHOUT_M1)
    assert orch._declared_primary_retry(first, CRITIC) is first
    assert orch.analyst.run.call_count == 0
    assert any("Declared-primary check skipped: no status today" in m for m in _messages(orch))


# ---------------------------------------------------------------- where the host calls it


def _real_orchestrator(tmp_path: Path) -> Orchestrator:
    config = load_config(CONFIG_PATH)
    config["findings_memory"] = {"enabled": False, "path": str(tmp_path / "memory.yaml")}
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="data/raw/nonexistent.csv",
        output_dir=str(tmp_path),
    )
    orch = Orchestrator(ctx, config, config_path=CONFIG_PATH)
    orch.ctx.research_spec = copy.deepcopy(SPEC)
    orch._inject_skills = MagicMock()  # type: ignore[method-assign]
    orch._canonicalise_analysis_result = lambda result, *, resumed=False: result  # type: ignore[method-assign]
    orch._persist_results_object = MagicMock()  # type: ignore[method-assign]
    return orch


def test_a_revision_that_drops_the_declared_analysis_is_asked_once_more(tmp_path: Path) -> None:
    """Round 96's case on the revision path: _run_agent("Analyst")."""
    orch = _real_orchestrator(tmp_path)
    orch.ctx.revision_cycle = 2
    restored = _with_m1()
    orch.analyst.run = MagicMock(side_effect=[copy.deepcopy(WITHOUT_M1), restored])  # type: ignore[method-assign]
    orch._run_agent("Analyst", revision_instructions=CRITIC)
    assert orch.analyst.run.call_count == 2
    first_call, second_call = orch.analyst.run.call_args_list
    assert first_call.kwargs["revision_instructions"] == CRITIC
    sent = second_call.kwargs["revision_instructions"]
    assert sent.startswith(CRITIC + "\n\nHOST CHECK ON YOUR LAST RESULT")
    assert orch.ctx.results_object is restored
    assert any("failed after revision cycle 2" in str(e["message"]) for e in orch.ctx.log)


def test_a_revision_that_keeps_the_declared_analysis_runs_the_analyst_once(tmp_path: Path) -> None:
    orch = _real_orchestrator(tmp_path)
    orch.ctx.revision_cycle = 1
    kept = _with_m1()
    orch.analyst.run = MagicMock(side_effect=[kept])  # type: ignore[method-assign]
    orch._run_agent("Analyst", revision_instructions=CRITIC)
    assert orch.analyst.run.call_count == 1
    assert orch.ctx.results_object is kept


def test_each_revision_cycle_gets_its_own_retry(tmp_path: Path) -> None:
    """Round 96 dropped M1 in cycle 1 and again in cycle 2."""
    orch = _real_orchestrator(tmp_path)
    replies = [copy.deepcopy(WITHOUT_M1), _with_m1(), copy.deepcopy(WITHOUT_M1), _with_m1()]
    orch.analyst.run = MagicMock(side_effect=replies)  # type: ignore[method-assign]
    for cycle in (1, 2):
        orch.ctx.revision_cycle = cycle
        orch._run_agent("Analyst", revision_instructions=CRITIC)
        assert "M1" in orch.ctx.results_object["estimates"]
    assert orch.analyst.run.call_count == 4


def _analyzing_orchestrator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, display_states: list) -> Orchestrator:
    orch = _real_orchestrator(tmp_path)
    orch.ctx.data_report = {"dataset": "hsls09_public", "analytic_n": 13925}
    orch._archive_analyst_artifacts = MagicMock()  # type: ignore[method-assign]
    orch._generate_missing_required_displays = MagicMock()  # type: ignore[method-assign]
    orch._save_checkpoint = MagicMock()  # type: ignore[method-assign]
    orch._check_cost = MagicMock()  # type: ignore[method-assign]
    import src.derived_metrics as derived_metrics
    import src.environment_gate as environment_gate
    import src.figure_contract as figure_contract

    monkeypatch.setattr(derived_metrics, "enrich_artifacts", lambda out, result, report: (result, report))
    monkeypatch.setattr(derived_metrics, "persist", lambda out, result, report: None)
    monkeypatch.setattr(environment_gate, "environment_missing_from_artifacts", lambda *a, **k: None)
    states = list(display_states)
    monkeypatch.setattr(
        figure_contract,
        "classified_display_retry",
        lambda *a, **k: states.pop(0) if states else {"retry_required": False},
    )
    return orch


def test_the_first_analysis_without_its_declared_analysis_is_asked_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch = _analyzing_orchestrator(tmp_path, monkeypatch, [{"retry_required": False}])
    restored = _with_m1()
    orch.analyst.run = MagicMock(side_effect=[copy.deepcopy(WITHOUT_M1), restored])  # type: ignore[method-assign]
    orch._run_analyzing()
    assert orch.ctx.current_state == PipelineState.CRITIQUING
    assert orch.analyst.run.call_count == 2
    sent = orch.analyst.run.call_args_list[1].kwargs["revision_instructions"]
    assert sent.startswith("HOST CHECK ON YOUR LAST RESULT")
    assert orch.ctx.results_object is restored
    assert any("failed after ANALYZING" in str(e["message"]) for e in orch.ctx.log)


def test_a_display_retry_that_drops_the_declared_analysis_is_asked_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = {"retry_required": True, "missing_arrays": {"itr_fig1_policy_values": ["x"]}, "instructions": "arrays"}
    orch = _analyzing_orchestrator(tmp_path, monkeypatch, [missing, {"retry_required": False}])
    restored = _with_m1()
    replies = [_with_m1(), copy.deepcopy(WITHOUT_M1), restored]
    orch.analyst.run = MagicMock(side_effect=replies)  # type: ignore[method-assign]
    orch._run_analyzing()
    assert orch.ctx.current_state == PipelineState.CRITIQUING
    assert orch.analyst.run.call_count == 3
    display_instructions = orch.analyst.run.call_args_list[1].kwargs["revision_instructions"]
    sent = orch.analyst.run.call_args_list[2].kwargs["revision_instructions"]
    assert sent.startswith(str(display_instructions).strip() + "\n\nHOST CHECK ON YOUR LAST RESULT")
    assert orch.ctx.results_object is restored
    assert any("failed after the display retry" in str(e["message"]) for e in orch.ctx.log)


def test_a_first_analysis_with_its_declared_analysis_runs_the_analyst_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch = _analyzing_orchestrator(tmp_path, monkeypatch, [{"retry_required": False}])
    kept = _with_m1()
    orch.analyst.run = MagicMock(side_effect=[kept])  # type: ignore[method-assign]
    orch._run_analyzing()
    assert orch.analyst.run.call_count == 1
    assert orch.ctx.results_object is kept
    assert not any("Declared primary" in str(e["message"]) for e in orch.ctx.log)


def test_the_first_check_comes_after_the_environment_gate() -> None:
    """A run that lacks a package ends there; it is not asked for its analysis again."""
    source = inspect.getsource(orchestrator_module.Orchestrator._run_analyzing)
    gate = source.index("environment_missing_from_artifacts(")
    aborted = source.index("PipelineState.ABORTED", gate)
    check = source.index('self._declared_primary_retry(result, None, where="ANALYZING")')
    display = source.index("classified_display_retry(", check)
    assert gate < aborted < check < display
