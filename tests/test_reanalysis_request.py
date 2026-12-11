"""A Rigor finding is an analysis problem, not a Limitations sentence (issue 4).

The gate routed Methodological Rigor and Empirical Support failures into the
Limitations section, so the cheapest way to clear one was to add a caveat -
the failure Kirgis et al. (2026) document. build_reanalysis_request records
what should be re-analysed instead. Acting on it is a separate, config-gated
change; this pins the decision.
"""
from __future__ import annotations

from src.review_gate import build_reanalysis_request


def _area(dimension: str, agent: str = "Analyst") -> dict:
    return {"dimension": dimension, "score": "4", "target_agent": agent}


class TestNotRequired:
    def test_a_passing_gate_needs_no_reanalysis(self) -> None:
        request = build_reanalysis_request(
            [_area("Methodological Rigor")], passed=True, cycles_used=1, max_cycles=2
        )
        assert request["required"] is False
        assert "passed" in request["reason"]

    def test_a_prose_dimension_needs_no_reanalysis(self) -> None:
        request = build_reanalysis_request(
            [_area("Clarity of Communication", "Writer")],
            passed=False,
            cycles_used=1,
            max_cycles=2,
        )
        assert request["required"] is False

    def test_no_focus_areas_needs_nothing(self) -> None:
        assert build_reanalysis_request(
            [], passed=False, cycles_used=1, max_cycles=2
        )["required"] is False


class TestRequired:
    def test_rigor_is_an_analysis_problem(self) -> None:
        request = build_reanalysis_request(
            [_area("Methodological Rigor")], passed=False, cycles_used=1, max_cycles=2
        )
        assert request["required"] is True
        assert request["actionable"] is True
        assert request["target_agent"] == "Analyst"
        assert "Methodological Rigor" in request["instruction"]

    def test_empirical_support_is_an_analysis_problem(self) -> None:
        request = build_reanalysis_request(
            [_area("Empirical Support / Results")],
            passed=False,
            cycles_used=0,
            max_cycles=2,
        )
        assert request["actionable"] is True

    def test_the_instruction_forbids_translation_into_a_caveat(self) -> None:
        request = build_reanalysis_request(
            [_area("Methodological Rigor")], passed=False, cycles_used=1, max_cycles=2
        )
        assert "limitations sentence" in request["instruction"].lower()

    def test_exhausted_cycles_are_recorded_not_actionable(self) -> None:
        request = build_reanalysis_request(
            [_area("Methodological Rigor")], passed=False, cycles_used=2, max_cycles=2
        )
        assert request["required"] is True
        assert request["actionable"] is False
        assert "exhausted" in request["reason"]

    def test_a_mixed_focus_set_takes_only_the_analysis_dimensions(self) -> None:
        request = build_reanalysis_request(
            [
                _area("Clarity of Communication", "Writer"),
                _area("Methodological Rigor"),
            ],
            passed=False,
            cycles_used=1,
            max_cycles=2,
        )
        assert request["dimensions"] == ["Methodological Rigor"]
