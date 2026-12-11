"""Phase 1i P0: the round-1 revision crash (recorded evidence).

Every round-1 cell logged "REVISING failed: 'str' object has no attribute
'get'" at revision cycle 2, fell back to WRITING with UNVERIFIED, and ended
with "Could not write the review packet: 'str' object has no attribute
'values'". Root cause: the I14 critic-open-issue diagnostic injected into
review_report["revision_instructions"] flattened the agent -> instruction
mapping into one string. The revision cascade reads that mapping with
.get(agent), and the review-packet writer reads it with .values().

These tests pin the recorded shape (a flattened string, as written by the
round-1 tag) and the fixed shape (a mapping with the diagnosis attached to
the issue's target agent).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import review_packet
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parents[1]

ROUND1_REPORT = (
    ROOT
    / "output"
    / "p1i_smoke_r1_ho_itr_apmath_college_r1"
    / "review_report.json"
)

PENDING_ISSUE = {
    "issue_id": "analysis_review.0.calibration_block_confusion",
    "diagnosis": (
        "The calibration block is the raw block; the paper reports the model "
        "as worse than a constant."
    ),
    "recommendation": "Promote the calibrated block to results.calibration.",
    "target_agent": "Analyst",
    "numbers": [
        {
            "text": "0.5",
            "value": 0.5,
            "artifact": "results.json",
            "artifact_path": "calibration.ece",
            "value_before": 0.5,
            "value_after": None,
            "addressed": False,
        }
    ],
    "status": "open",
    "addressed": False,
}


class _StubOrchestrator(Orchestrator):
    """The revision machinery without the agent construction or the LLM."""

    def __init__(self, ctx) -> None:  # noqa: D107 - test stub
        self.ctx = ctx
        self.log_lines: list[str] = []
        self.task_template = SimpleNamespace(
            get_agent_order=lambda: [
                "ProblemFormulator",
                "DataEngineer",
                "Analyst",
            ]
        )

    def _log(self, *args, **kwargs) -> None:  # noqa: D102 - test stub
        self.log_lines.append(" ".join(str(arg) for arg in args))


def _ctx(tmp_path: Path, **overrides):
    ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        review_report={
            "revision_instructions": {
                "ProblemFormulator": None,
                "DataEngineer": None,
                "Analyst": "old instruction",
            }
        },
        results_object={"calibration": {"ece": 0.5}},
        data_report={},
        revision_cycle=1,
        critic_pending_issues=[],
        critic_issue_history=[],
        critic_open_issues_record=None,
    )
    for key, value in overrides.items():
        setattr(ctx, key, value)
    return ctx


def _run_agents(stub: _StubOrchestrator) -> list[tuple[str, str | None]]:
    calls: list[tuple[str, str | None]] = []

    def _run(agent_name, revision_instructions=None):
        calls.append((agent_name, revision_instructions))

    stub._run_agent = _run  # type: ignore[method-assign]
    return calls


class TestInjectionKeepsTheMapping:
    def test_the_diagnosis_is_appended_to_the_target_agent_entry(
        self, tmp_path: Path
    ) -> None:
        ctx = _ctx(tmp_path, critic_pending_issues=[dict(PENDING_ISSUE)])
        stub = _StubOrchestrator(ctx)
        stub._update_critic_open_issues("REVISE")

        instructions = ctx.review_report["revision_instructions"]
        assert isinstance(instructions, dict), type(instructions)
        assert instructions["Analyst"].startswith("old instruction")
        assert "Reviewer diagnosis:" in instructions["Analyst"]
        assert "0.5" in instructions["Analyst"]
        assert "calibration.ece" in instructions["Analyst"]
        assert PENDING_ISSUE["diagnosis"] in instructions["Analyst"]
        # The other agents' entries are untouched.
        assert instructions["ProblemFormulator"] is None
        assert instructions["DataEngineer"] is None
        assert (
            ctx.review_report["critic_number_check"][
                "injected_into_next_revision"
            ]
            is True
        )

    def test_a_second_cycle_appends_again_without_flattening(
        self, tmp_path: Path
    ) -> None:
        ctx = _ctx(tmp_path, critic_pending_issues=[dict(PENDING_ISSUE)])
        stub = _StubOrchestrator(ctx)
        stub._update_critic_open_issues("REVISE")
        first = ctx.review_report["revision_instructions"]["Analyst"]
        ctx.critic_pending_issues = [dict(PENDING_ISSUE)]
        ctx.revision_cycle = 2
        stub._update_critic_open_issues("REVISE")
        second = ctx.review_report["revision_instructions"]["Analyst"]
        assert isinstance(ctx.review_report["revision_instructions"], dict)
        assert second.count("Reviewer diagnosis:") == 2
        assert len(second) > len(first)


class TestRevisionCascadeExecutes:
    def test_a_mapping_revision_executes_the_targeted_agent(
        self, tmp_path: Path
    ) -> None:
        ctx = _ctx(tmp_path)
        ctx.review_report["revision_instructions"] = {
            "ProblemFormulator": None,
            "DataEngineer": None,
            "Analyst": "fix the calibration block",
        }
        stub = _StubOrchestrator(ctx)
        calls = _run_agents(stub)
        stub._execute_revisions()
        assert calls == [("Analyst", "fix the calibration block")]

    def test_cycle_two_revision_executes_after_the_injection(
        self, tmp_path: Path
    ) -> None:
        """The reproduced round-1 failure: injection then revision, no crash."""
        ctx = _ctx(tmp_path, critic_pending_issues=[dict(PENDING_ISSUE)])
        stub = _StubOrchestrator(ctx)
        stub._update_critic_open_issues("REVISE")
        calls = _run_agents(stub)
        stub._execute_revisions()
        assert len(calls) == 1, calls
        assert calls[0][0] == "Analyst"
        assert "Reviewer diagnosis:" in str(calls[0][1])
        assert PENDING_ISSUE["diagnosis"] in str(calls[0][1])

    def test_a_legacy_flattened_string_does_not_crash_the_cascade(
        self, tmp_path: Path
    ) -> None:
        ctx = _ctx(tmp_path)
        ctx.review_report["revision_instructions"] = (
            "{'ProblemFormulator': None, 'Analyst': 'old instruction'}"
        )
        stub = _StubOrchestrator(ctx)
        calls = _run_agents(stub)
        stub._execute_revisions()
        assert calls == []
        assert any("not an agent->instruction mapping" in line for line in stub.log_lines)


class TestReviewPacketWrites:
    def _write(self, tmp_path: Path, report: dict) -> str:
        return review_packet.write_review_packet(
            str(tmp_path),
            status={"released": True, "reason": "test", "release": {"signals": []}},
            findings=[],
            review_report=report,
        )

    def test_the_recorded_round1_shape_writes_a_packet(self, tmp_path: Path) -> None:
        if not ROUND1_REPORT.is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        report = json.loads(ROUND1_REPORT.read_text(encoding="utf-8"))
        assert isinstance(report.get("revision_instructions"), str)
        path = self._write(tmp_path, report)
        text = Path(path).read_text(encoding="utf-8")
        assert "# Review packet" in text
        assert "recorded instructions (unstructured)" in text

    def test_a_flattened_string_writes_without_the_values_crash(
        self, tmp_path: Path
    ) -> None:
        report = {
            "overall_verdict": "REVISE",
            "effective_verdict": "REVISE",
            "overall_quality_score": 0.4,
            "unverified": False,
            "analysis_review": {"issues": []},
            "revision_instructions": (
                "{'ProblemFormulator': None, 'Analyst': 'old instruction'}"
            ),
        }
        path = self._write(tmp_path, report)
        text = Path(path).read_text(encoding="utf-8")
        assert "# Review packet" in text
        assert "recorded instructions (unstructured)" in text

    def test_the_fixed_mapping_prints_per_agent_instructions(
        self, tmp_path: Path
    ) -> None:
        report = {
            "overall_verdict": "REVISE",
            "effective_verdict": "REVISE",
            "overall_quality_score": 0.4,
            "unverified": False,
            "analysis_review": {"issues": []},
            "revision_instructions": {
                "ProblemFormulator": None,
                "DataEngineer": None,
                "Analyst": "Reviewer diagnosis: fix the calibration block",
            },
        }
        path = self._write(tmp_path, report)
        text = Path(path).read_text(encoding="utf-8")
        assert "**Analyst**: Reviewer diagnosis: fix the calibration block" in text

    def test_the_recorded_round1_shape_does_not_crash_the_cascade(
        self, tmp_path: Path
    ) -> None:
        if not ROUND1_REPORT.is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        report = json.loads(ROUND1_REPORT.read_text(encoding="utf-8"))
        ctx = _ctx(tmp_path)
        ctx.review_report = report
        stub = _StubOrchestrator(ctx)
        calls = _run_agents(stub)
        stub._execute_revisions()
        assert calls == []
