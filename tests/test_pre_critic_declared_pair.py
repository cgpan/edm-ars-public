"""A declared-but-unrun analysis arrives as pcc_07 AND pcc_08 (run 3).

The carve-out originally required the critical set to be exactly {pcc_08}. Run
run_20261031_152357 showed the same defect reported twice -- once from the
question's wording (pcc_07) and once from the spec's declaration (pcc_08) -- so
the carve-out never applied and the run aborted anyway.

pcc_08 is the evidence that makes the pair actionable: it names the result key
that was owed. pcc_07 alone is still prose-only, so it still aborts.
"""
from __future__ import annotations

from src.orchestrator import Orchestrator
from src.pre_critic_checks import CheckFailure, PreCriticResult


def _report(ids: list[tuple[str, str]]) -> dict:
    orch = Orchestrator.__new__(Orchestrator)
    failures = [
        CheckFailure(check_id=i, severity=s, message="m", target_agent="Analyst")
        for i, s in ids
    ]
    return Orchestrator._synthesize_pre_critic_report(orch, PreCriticResult(failures))


class TestDeclaredPair:
    def test_the_pair_earns_a_cycle(self) -> None:
        report = _report([("pcc_07", "critical"), ("pcc_08", "critical")])
        assert report["overall_verdict"] == "REVISE"

    def test_pcc_08_alone_still_earns_a_cycle(self) -> None:
        assert _report([("pcc_08", "critical")])["overall_verdict"] == "REVISE"

    def test_pcc_07_alone_still_aborts(self) -> None:
        # Prose alone cannot say which result key was owed.
        assert _report([("pcc_07", "critical")])["overall_verdict"] == "ABORT"

    def test_the_pair_plus_a_real_defect_still_aborts(self) -> None:
        report = _report(
            [("pcc_07", "critical"), ("pcc_08", "critical"), ("pcc_02", "critical")]
        )
        assert report["overall_verdict"] == "ABORT"

    def test_a_major_failure_beside_the_pair_is_not_hidden(self) -> None:
        report = _report(
            [("pcc_07", "critical"), ("pcc_08", "critical"), ("pcc_01", "major")]
        )
        assert report["overall_verdict"] == "REVISE"

    def test_a_major_declaration_beside_a_critical_prose_finding_earns_a_cycle(self) -> None:
        # run_20261031_161306: pcc_08 is only MAJOR, so the critical set was
        # {pcc_07} alone and the run still aborted with three declared
        # analyses unproduced.
        report = _report([("pcc_07", "critical"), ("pcc_08", "major")])
        assert report["overall_verdict"] == "REVISE"
