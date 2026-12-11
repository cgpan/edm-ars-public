"""pcc_08: a spec may DECLARE the analyses it requires (Q17, first half).

pcc_07 infers the required analysis from the research question's wording. It
caught a real omission in run_20261031_145326 -- and caught it only after the
Analyst had run, so the run aborted. pcc_08 lets a spec say what it requires,
so the same defect can be caught from a declaration rather than from prose.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from src.pre_critic_checks import run_pre_critic_checks


def _ctx(spec: dict, results: dict) -> SimpleNamespace:
    return SimpleNamespace(
        research_spec=spec,
        results_object=results,
        task_type="prediction",
        data_report={"validation_passed": True, "analytic_n": 20000},
        errors=[],
    )


def _run(ctx):
    return run_pre_critic_checks(ctx, Path(tempfile.mkdtemp()))


def _ids(result) -> list[str]:
    return [f.check_id for f in result.failures]


class TestDeclaredAnalyses:
    def test_a_declared_analysis_that_ran_is_clean(self) -> None:
        ctx = _ctx(
            {"research_question": "Predict GPA.", "required_analyses": ["auc"]},
            {"all_models": {"XGBoost": {"auc": 0.81}}},
        )
        assert "pcc_08" not in _ids(_run(ctx))

    def test_a_declared_analysis_that_did_not_run_is_reported(self) -> None:
        ctx = _ctx(
            {"research_question": "Predict GPA.", "required_analyses": ["incremental_validity"]},
            {"all_models": {"XGBoost": {"auc": 0.81}}},
        )
        result = _run(ctx)
        assert "pcc_08" in _ids(result)
        failure = next(f for f in result.failures if f.check_id == "pcc_08")
        assert failure.severity == "major"
        assert failure.target_agent == "Analyst"
        assert "incremental_validity" in failure.message

    def test_no_declaration_changes_nothing(self) -> None:
        ctx = _ctx({"research_question": "Predict GPA."}, {"all_models": {}})
        assert "pcc_08" not in _ids(_run(ctx))

    def test_an_empty_declaration_changes_nothing(self) -> None:
        ctx = _ctx(
            {"research_question": "Predict GPA.", "required_analyses": []},
            {"all_models": {}},
        )
        assert "pcc_08" not in _ids(_run(ctx))

    def test_matching_ignores_case_and_nesting(self) -> None:
        ctx = _ctx(
            {"research_question": "Predict GPA.", "required_analyses": ["Incremental_Validity"]},
            {"diagnostics": {"incremental_validity": {"delta_auc": 0.01}}},
        )
        assert "pcc_08" not in _ids(_run(ctx))

    def test_several_missing_analyses_are_all_named(self) -> None:
        ctx = _ctx(
            {"research_question": "Predict GPA.", "required_analyses": ["alpha", "beta"]},
            {"all_models": {}},
        )
        failure = next(
            f for f in _run(ctx).failures if f.check_id == "pcc_08"
        )
        assert "alpha" in failure.message and "beta" in failure.message
