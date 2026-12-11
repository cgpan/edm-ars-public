"""An actionable critical finding earns a cycle (Q17 second half).

pcc_08 says "the spec declared an analysis nobody ran". That is missing work,
not a broken object, so re-running the Analyst is a real fix. Every other
critical check keeps the old ABORT, because another cycle does not fix an empty
battery or an unanswerable question.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.orchestrator import Orchestrator
from src.pre_critic_checks import CheckFailure, PreCriticResult


def _result(failures: list[CheckFailure]) -> PreCriticResult:
    # has_critical is a property on PreCriticResult, not a constructor field.
    return PreCriticResult(failures=failures)


def _report(failures: list[CheckFailure]) -> dict:
    orch = Orchestrator.__new__(Orchestrator)
    return Orchestrator._synthesize_pre_critic_report(orch, _result(failures))


def _failure(check_id: str, severity: str, agent: str = "Analyst") -> CheckFailure:
    return CheckFailure(
        check_id=check_id, severity=severity, message="m", target_agent=agent
    )


class TestVerdict:
    def test_no_critical_failure_is_revise(self) -> None:
        assert _report([_failure("pcc_01", "major")])["overall_verdict"] == "REVISE"

    def test_an_empty_battery_still_aborts(self) -> None:
        # The historical reason ABORT was unconditional, and still is.
        assert _report([_failure("pcc_02", "critical")])["overall_verdict"] == "ABORT"

    def test_a_missing_declared_analysis_earns_a_cycle(self) -> None:
        report = _report([_failure("pcc_08", "critical")])
        assert report["overall_verdict"] == "REVISE"
        assert report["revision_instructions"]["Analyst"]

    def test_a_mix_that_includes_a_real_defect_still_aborts(self) -> None:
        report = _report(
            [_failure("pcc_08", "critical"), _failure("pcc_02", "critical")]
        )
        assert report["overall_verdict"] == "ABORT"

    def test_pcc_08_alone_does_not_hide_other_major_failures(self) -> None:
        report = _report(
            [_failure("pcc_08", "critical"), _failure("pcc_01", "major")]
        )
        assert report["overall_verdict"] == "REVISE"
