"""Q18: one targeted Analyst retry when declared analyses are absent.

Five runs showed the Analyst honouring research_spec.required_analyses about
half the time. pcc_08 reports the omission, but only after the Critic has been
paid for. The retry happens at ANALYZING, names the missing keys, and is bounded
to one attempt per run.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.orchestrator import Orchestrator


def _orch(spec: dict, results: dict, retried: bool = False) -> Orchestrator:
    orch = Orchestrator.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        research_spec=spec,
        results_object=results,
        errors=[],
        required_analyses_retried=retried,
    )
    orch._log = lambda *a, **k: None  # type: ignore[method-assign]
    return orch


class TestDetection:
    def test_no_declaration_means_nothing_missing(self) -> None:
        assert _orch({"research_question": "q"}, {"a": 1})._missing_declared_analyses({"a": 1}) == []

    def test_an_empty_declaration_means_nothing_missing(self) -> None:
        assert _orch({"required_analyses": []}, {})._missing_declared_analyses({}) == []

    def test_a_declared_key_present_is_not_missing(self) -> None:
        orch = _orch({"required_analyses": ["incremental_validity"]}, {})
        results = {"incremental_validity": {"delta": 0.01}}
        assert orch._missing_declared_analyses(results) == []

    def test_matching_ignores_case_and_nesting(self) -> None:
        orch = _orch({"required_analyses": ["Incremental_Validity"]}, {})
        assert orch._missing_declared_analyses({"d": {"incremental_validity": 1}}) == []

    def test_absent_keys_are_named(self) -> None:
        orch = _orch({"required_analyses": ["alpha", "beta"]}, {})
        assert orch._missing_declared_analyses({"alpha": 1}) == ["beta"]

    def test_non_dict_results_means_everything_is_missing(self) -> None:
        orch = _orch({"required_analyses": ["alpha"]}, {})
        assert orch._missing_declared_analyses(None) == ["alpha"]


class TestRetry:
    def test_a_missing_analysis_triggers_exactly_one_retry(self) -> None:
        orch = _orch({"required_analyses": ["incremental_validity"]}, {})
        calls: list[str | None] = []

        class _Analyst:
            def run(self, revision_instructions: str | None = None) -> dict:
                calls.append(revision_instructions)
                return {"incremental_validity": {"delta": 0.02}}

        orch.analyst = _Analyst()
        out = orch._retry_missing_declared_analyses({"all_models": {}})
        assert calls and calls[0] is not None
        assert "incremental_validity" in calls[0]
        assert out == {"incremental_validity": {"delta": 0.02}}
        assert orch.ctx.errors

    def test_a_second_call_does_not_retry_again(self) -> None:
        orch = _orch({"required_analyses": ["incremental_validity"]}, {}, retried=True)
        calls: list[str | None] = []

        class _Analyst:
            def run(self, revision_instructions: str | None = None) -> dict:
                calls.append(revision_instructions)
                return {}

        orch.analyst = _Analyst()
        out = orch._retry_missing_declared_analyses({})
        assert calls == []
        assert out == {}

    def test_a_successful_analysis_does_not_retry(self) -> None:
        results = {"incremental_validity": {"delta": 0.02}}
        orch = _orch({"required_analyses": ["incremental_validity"]}, results)
        calls: list[str | None] = []

        class _Analyst:
            def run(self, revision_instructions: str | None = None) -> dict:
                calls.append(revision_instructions)
                return {}

        orch.analyst = _Analyst()
        assert orch._retry_missing_declared_analyses(results) is results
        assert calls == []

    def test_a_failed_retry_keeps_the_first_result(self) -> None:
        orch = _orch({"required_analyses": ["incremental_validity"]}, {})
        first = {"all_models": {"XGBoost": {}}}

        class _Analyst:
            def run(self, revision_instructions: str | None = None) -> dict:
                raise RuntimeError("boom")

        orch.analyst = _Analyst()
        assert orch._retry_missing_declared_analyses(first) is first
        assert any("retry failed" in e for e in orch.ctx.errors)
