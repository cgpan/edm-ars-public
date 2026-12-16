"""Offline unit & mock tests for V7 M3.1 Stage 1 Methodological Red-Teamer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.agents.problem_formulator import ProblemFormulator
from src.agents.red_teamer import (
    REPORT_FILENAME,
    RedTeamer,
    format_red_team_feedback,
    run_stage1_red_team_cycle,
    validate_red_team_report,
)
from src.context import PipelineContext


def _sample_registry() -> dict[str, Any]:
    return {
        "name": "hsls09_public",
        "variables": {
            "outcomes": [
                {
                    "name": "X4EVRATNDCLG",
                    "description": "Ever attended college by 2016",
                    "wave": "second_followup_2016",
                    "type": "binary",
                }
            ],
            "predictors": {
                "academic": [
                    {
                        "name": "X1TXMTSCOR",
                        "description": "Base year math score",
                        "wave": "base_year_2009",
                        "type": "continuous",
                    },
                    {
                        "name": "X1MTHEFF",
                        "description": "Base year math self-efficacy",
                        "wave": "base_year_2009",
                        "type": "continuous",
                    },
                    {
                        "name": "X4FB16ENRSTAT",
                        "description": "2016 enrollment status (same wave as outcome)",
                        "wave": "second_followup_2016",
                        "type": "categorical",
                    },
                ],
                "demographic": [
                    {
                        "name": "X1SES",
                        "description": "Base year SES composite",
                        "wave": "base_year_2009",
                        "type": "continuous",
                    },
                    {
                        "name": "X1SEX",
                        "description": "Student sex",
                        "wave": "base_year_2009",
                        "type": "categorical",
                    },
                ],
            },
        },
    }


def _sample_spec(*, leaky: bool = True) -> dict[str, Any]:
    preds = ["X1TXMTSCOR", "X1SES", "X1MTHEFF", "X1SEX"]
    if leaky:
        preds.append("X4FB16ENRSTAT")
    return {
        "task_type": "prediction",
        "dataset": "hsls09_public",
        "research_question": "How well do 9th-grade predictors forecast college attendance?",
        "outcome_variable": "X4EVRATNDCLG",
        "outcome_type": "binary",
        "predictor_set": preds,
        "subgroup_analyses": ["X1SEX"],
    }


def _sample_config(tmp_path: Path, *, enabled: bool = True) -> dict[str, Any]:
    return {
        "llm_provider": "anthropic",
        "per_stage_providers": {
            "problem_formulator": {"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "low"},
            "red_teamer": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "medium"},
        },
        "v7": {
            "enabled": enabled,
            "red_teamer": {"enabled": enabled, "min_patch_severity": "major", "max_critiques": 6},
        },
        "paths": {
            "data_registry": "data_registry/",
            "agent_prompts": "agent_prompts/",
        },
    }


def _make_ctx(tmp_path: Path, *, locked: dict | None = None) -> PipelineContext:
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="data/raw/dummy.csv",
        output_dir=str(tmp_path),
        task_type="prediction",
    )
    ctx.locked_research_spec = locked
    return ctx


class _StubRedTeamer(RedTeamer):
    """Avoids real API client initialization by overriding __init__ and call_llm."""

    canned_response: str = ""
    calls: list[dict[str, Any]] = []

    def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
        self.ctx = context
        self.agent_name = "red_teamer"
        self.config = config
        self._provider = "anthropic"
        self.model = "claude-sonnet-5-5"
        self.max_tokens = 4096
        self.system_prompt = ""
        self.skills = None

    def call_llm(self, user_message: str, **kwargs: Any) -> str:
        self.__class__.calls.append({"user_message": user_message, **kwargs})
        return self.__class__.canned_response


class TestRedTeamValidation:
    def test_drops_ungrounded_and_malformed_critiques(self) -> None:
        reg = _sample_registry()
        spec = _sample_spec(leaky=True)
        raw = {
            "verdict": "PATCH_REQUIRED",
            "critiques": [
                # Valid grounded critical critique citing real registry variable
                {
                    "severity": "critical",
                    "category": "temporal_leakage",
                    "target_field": "predictor_set",
                    "evidence_source": "registry",
                    "evidence_quote": "X4FB16ENRSTAT is measured at second_followup_2016, same wave as X4EVRATNDCLG",
                    "critique": "Predictor X4FB16ENRSTAT causes same-wave temporal leakage.",
                    "required_patch": "Remove X4FB16ENRSTAT from predictor_set.",
                },
                # Hallucinated variable not present anywhere in registry/spec/lit
                {
                    "severity": "critical",
                    "category": "temporal_leakage",
                    "target_field": "predictor_set",
                    "evidence_source": "registry",
                    "evidence_quote": "ZZ99FAKEVAR_XYZ",
                    "critique": "Remove fake variable.",
                    "required_patch": "Drop ZZ99FAKEVAR_XYZ.",
                },
                # Missing required_patch on major critique
                {
                    "severity": "major",
                    "category": "estimand_rq_mismatch",
                    "target_field": "research_question",
                    "evidence_source": "spec",
                    "evidence_quote": "X4EVRATNDCLG",
                    "critique": "Something vague",
                    "required_patch": "",
                },
                # Valid minor critique
                {
                    "severity": "minor",
                    "category": "low_novelty_or_overlap",
                    "target_field": "research_question",
                    "evidence_source": "spec",
                    "evidence_quote": "college attendance",
                    "critique": "Clarify differentiation in RQ wording.",
                    "required_patch": "",
                },
            ],
            "novelty_assessment": {"score": 7, "overlap_papers": [], "differentiation_suggestion": "Emphasize calibration."},
        }
        validated = validate_red_team_report(raw, research_spec=spec, registry=reg)
        assert validated["verdict"] == "PATCH_REQUIRED"
        assert validated["needs_patch"] is True
        assert validated["n_critical"] == 1
        assert validated["n_major"] == 0
        assert validated["n_minor"] == 1
        assert len(validated["critiques"]) == 2
        assert len(validated["dropped_critiques"]) == 2
        reasons = {d["reason"] for d in validated["dropped_critiques"]}
        assert "ungrounded_evidence_quote" in reasons
        assert "missing_required_patch" in reasons

    def test_minor_only_critiques_do_not_trigger_patch(self) -> None:
        reg = _sample_registry()
        spec = _sample_spec(leaky=False)
        raw = {
            "verdict": "PATCH_REQUIRED",  # LLM claims patch needed, but only minor critique
            "critiques": [
                {
                    "severity": "minor",
                    "category": "low_novelty_or_overlap",
                    "target_field": "research_question",
                    "evidence_source": "spec",
                    "evidence_quote": "X1MTHEFF",
                    "critique": "Could sharpen RQ phrasing slightly.",
                    "required_patch": "Optional wording polish.",
                }
            ],
        }
        validated = validate_red_team_report(raw, research_spec=spec, registry=reg)
        assert validated["verdict"] == "PASS"
        assert validated["needs_patch"] is False
        assert format_red_team_feedback(validated) == ""


class TestStage1RedTeamCycle:
    def test_skipped_when_locked_research_spec(self, tmp_path: Path) -> None:
        spec = _sample_spec(leaky=True)
        ctx = _make_ctx(tmp_path, locked=spec)
        cfg = _sample_config(tmp_path, enabled=True)
        pf = MagicMock()
        _StubRedTeamer.calls = []

        out_spec, out_lit, report = run_stage1_red_team_cycle(
            ctx=ctx,
            config=cfg,
            problem_formulator=pf,
            research_spec=spec,
            literature_context={"papers": []},
            retrieved_literature={"papers": []},
            red_teamer_cls=_StubRedTeamer,
        )
        assert report["skipped"] is True
        assert report["reason"] == "locked_research_spec"
        assert out_spec == spec
        assert len(_StubRedTeamer.calls) == 0
        pf.patch_spec.assert_not_called()
        assert not (tmp_path / REPORT_FILENAME).exists()

    def test_skipped_when_disabled(self, tmp_path: Path) -> None:
        spec = _sample_spec(leaky=True)
        ctx = _make_ctx(tmp_path, locked=None)
        cfg = _sample_config(tmp_path, enabled=False)
        pf = MagicMock()
        _StubRedTeamer.calls = []

        out_spec, _, report = run_stage1_red_team_cycle(
            ctx=ctx,
            config=cfg,
            problem_formulator=pf,
            research_spec=spec,
            literature_context={"papers": []},
            retrieved_literature={"papers": []},
            red_teamer_cls=_StubRedTeamer,
        )
        assert report["skipped"] is True
        assert out_spec == spec
        assert len(_StubRedTeamer.calls) == 0

    def test_unlocked_run_patches_leaky_spec_and_persists_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        leaky_spec = _sample_spec(leaky=True)
        clean_spec = _sample_spec(leaky=False)
        ctx = _make_ctx(tmp_path, locked=None)
        cfg = _sample_config(tmp_path, enabled=True)
        reg = _sample_registry()

        pf = MagicMock()
        pf.load_registry.return_value = reg
        pf.patch_spec.return_value = {
            "research_spec": clean_spec,
            "literature_context": {"papers": [{"paperId": "p1", "title": "College Attendance"}]},
        }

        _StubRedTeamer.calls = []
        _StubRedTeamer.canned_response = (
            "```json\n"
            + json.dumps(
                {
                    "verdict": "PATCH_REQUIRED",
                    "critiques": [
                        {
                            "severity": "critical",
                            "category": "temporal_leakage",
                            "target_field": "predictor_set",
                            "evidence_source": "registry",
                            "evidence_quote": "X4FB16ENRSTAT wave second_followup_2016 matches outcome X4EVRATNDCLG",
                            "critique": "Same-wave leakage in predictor_set.",
                            "required_patch": "Drop X4FB16ENRSTAT from predictor_set.",
                        }
                    ],
                    "novelty_assessment": {"score": 8, "overlap_papers": [], "differentiation_suggestion": ""},
                }
            )
            + "\n```"
        )

        # Stub feasibility screen to CLEAN for both pre and post.
        monkeypatch.setattr(
            "src.agents.red_teamer._screen_spec_safe",
            lambda spec, **kw: {"verdict": "CLEAN", "kills": [], "warns": [], "penalty": 0.0},
        )
        task_template = MagicMock()
        task_template.validate_research_spec.side_effect = (
            lambda spec, r, a: ["TEMPORAL VIOLATION: X4FB16ENRSTAT"]
            if "X4FB16ENRSTAT" in (spec.get("predictor_set") or [])
            else []
        )

        final_spec, final_lit, report = run_stage1_red_team_cycle(
            ctx=ctx,
            config=cfg,
            problem_formulator=pf,
            research_spec=leaky_spec,
            literature_context={"papers": []},
            retrieved_literature={"papers": []},
            task_template=task_template,
            red_teamer_cls=_StubRedTeamer,
        )

        assert len(_StubRedTeamer.calls) == 1
        assert "cache_prefix" in _StubRedTeamer.calls[0]
        pf.patch_spec.assert_called_once()
        assert final_spec == clean_spec
        assert "X4FB16ENRSTAT" not in final_spec["predictor_set"]
        assert report["patched"] is True
        assert report["reverted_due_to_regression"] is False
        assert report["changed_fields"] == ["predictor_set"]
        assert (tmp_path / REPORT_FILENAME).is_file()
        saved = json.loads((tmp_path / REPORT_FILENAME).read_text(encoding="utf-8"))
        assert saved["patched"] is True

    def test_patch_reverted_when_introducing_feasibility_kill(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pre_spec = _sample_spec(leaky=False)
        broken_spec = {**pre_spec, "outcome_variable": "NONEXISTENT_COL"}
        ctx = _make_ctx(tmp_path, locked=None)
        cfg = _sample_config(tmp_path, enabled=True)
        reg = _sample_registry()

        pf = MagicMock()
        pf.load_registry.return_value = reg
        pf.patch_spec.return_value = {"research_spec": broken_spec, "literature_context": {"papers": []}}

        _StubRedTeamer.calls = []
        _StubRedTeamer.canned_response = json.dumps(
            {
                "verdict": "PATCH_REQUIRED",
                "critiques": [
                    {
                        "severity": "major",
                        "category": "estimand_rq_mismatch",
                        "target_field": "outcome_variable",
                        "evidence_source": "spec",
                        "evidence_quote": "X4EVRATNDCLG",
                        "critique": "Tighten outcome specification.",
                        "required_patch": "Clarify outcome definition.",
                    }
                ],
            }
        )

        def _fake_screen(spec, **kw):
            if spec.get("outcome_variable") == "NONEXISTENT_COL":
                return {"verdict": "KILL", "kills": ["F-VAR-NOT-IN-DATA"], "warns": [], "penalty": 0.0}
            return {"verdict": "CLEAN", "kills": [], "warns": [], "penalty": 0.0}

        monkeypatch.setattr("src.agents.red_teamer._screen_spec_safe", _fake_screen)

        final_spec, _, report = run_stage1_red_team_cycle(
            ctx=ctx,
            config=cfg,
            problem_formulator=pf,
            research_spec=pre_spec,
            literature_context={"papers": []},
            retrieved_literature={"papers": []},
            red_teamer_cls=_StubRedTeamer,
        )

        assert final_spec == pre_spec
        assert report["patched"] is False
        assert report["reverted_due_to_regression"] is True
        assert report["regression_details"]["new_feasibility_kills"] == ["F-VAR-NOT-IN-DATA"]

    def test_problem_formulator_patch_spec_uses_cache_prefix(self, tmp_path: Path) -> None:
        ctx = _make_ctx(tmp_path, locked=None)
        pf = object.__new__(ProblemFormulator)
        pf.ctx = ctx
        pf.agent_name = "problem_formulator"
        pf.config = _sample_config(tmp_path, enabled=True)
        pf._provider = "anthropic"
        pf.model = "claude-haiku-5-5"
        pf.task_template = MagicMock()
        pf.task_template.validate_research_spec.return_value = []
        pf.dataset_adapter = MagicMock()
        pf.load_registry = lambda: _sample_registry()
        pf.load_task_template = lambda: {"task_type": "prediction"}
        pf._filter_hallucinated_papers = lambda lit, pool: lit
        pf._filter_literature_quality = lambda lit, spec, reg: lit

        seen_calls: list[dict[str, Any]] = []

        def _fake_call_llm(msg: str, **kwargs: Any) -> str:
            seen_calls.append({"msg": msg, **kwargs})
            return (
                "```json\n"
                + json.dumps(
                    {
                        "research_spec": _sample_spec(leaky=False),
                        "literature_context": {"papers": []},
                    }
                )
                + "\n```"
            )

        pf.call_llm = _fake_call_llm  # type: ignore[assignment]

        out = pf.patch_spec(
            research_spec=_sample_spec(leaky=True),
            red_team_feedback="Remove X4FB16ENRSTAT",
            registry=_sample_registry(),
            s2_context={"papers": []},
        )
        assert len(seen_calls) == 1
        assert "cache_prefix" in seen_calls[0]
        assert "X4FB16ENRSTAT" not in out["research_spec"]["predictor_set"]
