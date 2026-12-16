"""Offline unit & concurrency tests for V7 M3.3 Stage 4 Parallel Clean-Context Critic."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.agents.critic import Critic
from src.agents.parallel_critic import (
    MethodologistAuditor,
    SubstantiveAuditor,
    merge_parallel_critic_reports,
    run_parallel_critic,
)
from src.agents.verdict_evaluator import evaluate_critic_verdict
from src.context import PipelineContext
from src.cost import TokenUsage, load_usage, record_usage
from src.obligations import derive_obligations
from src.run_guard import RunGuard


class TestDeterministicMerger:
    def test_weighted_score_and_obligations_and_verdict_evaluator_integration(self) -> None:
        method_out = {
            "recommended_verdict": "PASS",
            "problem_formulation_method_score": 8,
            "problem_formulation_issues": [],
            "data_preparation_review": {"score": 9, "issues": []},
            "analysis_review": {
                "score": 8,
                "issues": [
                    {
                        "severity": "major",
                        "category": "balance",
                        "description": "One covariate retains post-match |SMD| = 0.12.",
                        "recommendation": "Check whether caliper refinement resolves balance.",
                        "target_agent": "Analyst",
                    }
                ],
            },
            "consistency_findings": [],
            "writer_obligations": [
                {
                    "id": "WM01",
                    "severity": "major",
                    "instruction": "State matched sample n = 14,042 and tighter-caliper sensitivity.",
                    "assert_kind": "tex_contains",
                    "assert_values": ["14,042"],
                }
            ],
            "revision_instructions": {"Analyst": None, "Writer": "Report residual SMD=0.12."},
            "summary": "Statistical pipeline is sound with minor balance caveat.",
        }
        subst_out = {
            "recommended_verdict": "PASS",
            "problem_formulation_substantive_score": 9,
            "problem_formulation_issues": [],
            "substantive_review": {
                "score": 9,
                "educational_meaningfulness": "Substantively informative for postsecondary access.",
                "rival_explanations": ["Unobserved parental academic support", "School sorting"],
                "venue_alignment": "Well aligned with AERA Open.",
                "issues": [],
            },
            "novelty_review": {
                "score": 8,
                "compared_to_prior_runs": "Adds adaptive caliper sensitivity.",
                "contribution_builds_on_memory": True,
            },
            "writer_obligations": [
                {
                    "id": "WS01",
                    "severity": "major",
                    "instruction": "Discuss unobserved parental academic support as a rival explanation.",
                    "assert_kind": "manual",
                    "assert_values": [],
                }
            ],
            "revision_instructions": {"Writer": "Address rival explanations in Discussion."},
            "summary": "Strong educational framing and clear AERA Open fit.",
        }

        merged = merge_parallel_critic_reports(
            method_out,
            subst_out,
            has_findings_memory=True,
            data_validation_passed=True,
        )
        # PF = round(0.6*8 + 0.4*9) = round(8.4) = 8
        assert merged["problem_formulation_review"]["score"] == 8
        # overall = round(0.25*8 + 0.25*9 + 0.30*8 + 0.20*9) = round(8.45) = 8
        assert merged["overall_quality_score"] == 8
        assert merged["overall_verdict"] == "PASS"
        assert "novelty_review" in merged
        assert len(merged["writer_obligations"]) == 2
        assert [o["id"] for o in merged["writer_obligations"]] == ["WO01", "WO02"]

        # Verify seamless consumption by obligations.py and verdict_evaluator.py
        obs = derive_obligations(merged)
        assert len(obs) >= 2
        assert obs[0].assert_kind == "tex_contains"
        assert obs[0].assert_values == ["14,042"]

        verdict = evaluate_critic_verdict(merged, revision_cycle=0, max_revision_cycles=1)
        assert verdict.verdict == "PASS"
        assert verdict.n_critical == 0
        assert verdict.n_major == 1

    def test_failed_data_validation_forces_critical_revise_and_omits_null_novelty(self) -> None:
        merged = merge_parallel_critic_reports(
            {"recommended_verdict": "PASS", "data_preparation_review": {"score": 9, "issues": []}},
            {"recommended_verdict": "PASS", "novelty_review": {"score": 7}},
            has_findings_memory=False,
            data_validation_passed=False,
        )
        assert "novelty_review" not in merged
        assert merged["overall_verdict"] == "REVISE"
        verdict = evaluate_critic_verdict(merged, revision_cycle=0, max_revision_cycles=1)
        assert verdict.verdict == "REVISE"
        assert verdict.n_critical == 1

    def test_abort_only_honored_when_backed_by_critical_issue(self) -> None:
        # Unsupported ABORT without critical -> downgraded to PASS/REVISE
        m1 = merge_parallel_critic_reports(
            {"recommended_verdict": "ABORT", "analysis_review": {"score": 8, "issues": []}},
            {"recommended_verdict": "PASS", "substantive_review": {"score": 8, "issues": []}},
        )
        assert m1["overall_verdict"] == "PASS"

        # Supported ABORT with critical -> ABORT
        m2 = merge_parallel_critic_reports(
            {
                "recommended_verdict": "ABORT",
                "analysis_review": {
                    "score": 2,
                    "issues": [
                        {
                            "severity": "critical",
                            "category": "leakage",
                            "description": "Target column leaked into predictors.",
                            "recommendation": "Abort.",
                            "target_agent": "DataEngineer",
                        }
                    ],
                },
            },
            {"recommended_verdict": "PASS", "substantive_review": {"score": 8, "issues": []}},
        )
        assert m2["overall_verdict"] == "ABORT"
        ev = evaluate_critic_verdict(m2, revision_cycle=0, max_revision_cycles=1)
        assert ev.verdict == "ABORT"

    def test_writer_targeted_majors_and_compliant_checks_route_without_spurious_revise(self) -> None:
        method_out = {
            "recommended_verdict": "REVISE",
            "problem_formulation_method_score": 8,
            "data_preparation_review": {
                "score": 8,
                "issues": [
                    {
                        "severity": "major",
                        "category": "missingness_protocol_compliance",
                        "description": "X1PAREDU is 18.3% missing; this is compliant.",
                        "recommendation": "No action required.",
                        "target_agent": "DataEngineer",
                    }
                ],
            },
            "analysis_review": {
                "score": 8,
                "issues": [
                    {
                        "severity": "major",
                        "category": "estimator_disagreement",
                        "description": "M2 diverges from M1/M4/M5.",
                        "recommendation": "Report estimator disagreement prominently in Results.",
                        "target_agent": "Writer",
                    },
                    {
                        "severity": "major",
                        "category": "sensitivity_incompleteness",
                        "description": "Rosenbaum bounds missing.",
                        "recommendation": "Acknowledge missing Rosenbaum bounds in Limitations.",
                        "target_agent": "Writer",
                    },
                ],
            },
            "revision_instructions": {"DataEngineer": None, "Analyst": None, "Writer": "Report caveats."},
        }
        subst_out = {
            "recommended_verdict": "REVISE",
            "problem_formulation_substantive_score": 8,
            "substantive_review": {
                "score": 7,
                "educational_meaningfulness": "Modest ATT.",
                "issues": [
                    {
                        "severity": "major",
                        "category": "practical_significance",
                        "description": "Needs benchmarks.",
                        "recommendation": "Benchmark ATT against prior achievement.",
                        "target_agent": "Writer",
                    },
                    {
                        "severity": "major",
                        "category": "rival_explanations",
                        "description": "Must discuss motivation confounding.",
                        "recommendation": "Add Threats to Interpretation subsection.",
                        "target_agent": "Writer",
                    },
                ],
            },
            "writer_obligations": [
                {
                    "id": "WS01",
                    "severity": "major",
                    "instruction": "Benchmark ATT against prior achievement.",
                    "assert_kind": "manual",
                    "assert_values": [],
                }
            ],
            "revision_instructions": {"ProblemFormulator": None, "Writer": "Improve Discussion."},
        }
        merged = merge_parallel_critic_reports(method_out, subst_out, data_validation_passed=True)
        assert merged["overall_verdict"] == "PASS"
        assert merged["parallel_critic"]["n_major_merged"] == 0
        assert merged["parallel_critic"]["n_writer_majors_routed"] == 4
        # 1 explicit obligation + 3 distinct promoted Writer-major recommendations = 4
        assert len(merged["writer_obligations"]) == 4
        ev = evaluate_critic_verdict(merged, revision_cycle=0, max_revision_cycles=1)
        assert ev.verdict == "PASS"
        assert ev.unverified is False
        assert ev.n_major == 0


class TestParallelExecutionAndCleanContext:
    def test_both_auditors_run_concurrently_with_isolated_contexts(self, tmp_path: Path) -> None:
        barrier = threading.Barrier(2, timeout=3.0)
        captured: dict[str, dict[str, str]] = {}

        class _ConcurrentMethodologist(MethodologistAuditor):
            def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
                self.ctx = context
                self.agent_name = "critic_methodologist"
                self.config = config
                self._provider = "anthropic"
                self.model = "claude-sonnet-5-5"
                self.max_tokens = 8192
                self.system_prompt = ""
                self.skills = None

            def call_llm(self, user_message: str, **kwargs: Any) -> str:
                barrier.wait()
                captured["method"] = {
                    "cache_prefix": str(kwargs.get("cache_prefix") or ""),
                    "suffix": user_message,
                }
                return json.dumps(
                    {
                        "recommended_verdict": "PASS",
                        "problem_formulation_method_score": 8,
                        "data_preparation_review": {"score": 8, "issues": []},
                        "analysis_review": {"score": 8, "issues": []},
                        "writer_obligations": [
                            {
                                "id": "WM01",
                                "severity": "major",
                                "instruction": "State analytic n = 1,234.",
                                "assert_kind": "tex_contains",
                                "assert_values": ["1,234"],
                            }
                        ],
                        "summary": "Methodologist OK.",
                    }
                )

        class _ConcurrentSubstantive(SubstantiveAuditor):
            def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
                self.ctx = context
                self.agent_name = "critic_substantive"
                self.config = config
                self._provider = "anthropic"
                self.model = "claude-sonnet-5-5"
                self.max_tokens = 6144
                self.system_prompt = ""
                self.skills = None

            def call_llm(self, user_message: str, **kwargs: Any) -> str:
                barrier.wait()
                captured["subst"] = {
                    "cache_prefix": str(kwargs.get("cache_prefix") or ""),
                    "suffix": user_message,
                }
                return json.dumps(
                    {
                        "recommended_verdict": "PASS",
                        "problem_formulation_substantive_score": 9,
                        "substantive_review": {
                            "score": 9,
                            "educational_meaningfulness": "Clear policy contribution.",
                            "rival_explanations": ["Selection bias"],
                            "issues": [],
                        },
                        "summary": "Substantive OK.",
                    }
                )

        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path="dummy.csv",
            output_dir=str(tmp_path),
            task_type="causal_soo",
        )
        ctx.research_spec = {"task_type": "causal_soo", "research_question": "Test RQ"}
        ctx.literature_context = {"papers": [{"title": "Unique Lit Paper XYZ", "year": 2024}]}
        ctx.data_report = {"analytic_n": 1234, "validation_passed": True}
        ctx.results_object = {"estimand": "ATT", "estimates": {"M2": {"point_estimate": 0.12}}}

        critic = object.__new__(Critic)
        critic.ctx = ctx
        critic.agent_name = "critic"
        critic.config = {
            "v7": {"enabled": True, "parallel_critic": {"enabled": True}},
            "writer": {"venue": "AERA_OPEN"},
        }
        critic.skills = None
        critic._executor = None
        critic.task_template = MagicMock()
        critic.task_template.get_agent_order.return_value = ["ProblemFormulator", "DataEngineer", "Analyst"]
        critic.dataset_adapter = MagicMock()
        critic.load_registry = lambda: {"name": "hsls09_public", "variables": {}}
        critic._load_checklist = lambda: {"checklist_marker": "UNIQUE_METHOD_CHECKLIST_TOKEN"}

        merged = run_parallel_critic(
            critic_agent=critic,
            research_spec=ctx.research_spec,
            data_report=ctx.data_report,
            results_object=ctx.results_object,
            revision_cycle=0,
            methodologist_cls=_ConcurrentMethodologist,
            substantive_cls=_ConcurrentSubstantive,
        )

        # Concurrency proved by barrier passing without BrokenBarrierError!
        assert merged["overall_verdict"] == "PASS"
        assert (tmp_path / "review_report.json").is_file()
        assert (tmp_path / "critic_reasoning.txt").is_file()
        reasoning = (tmp_path / "critic_reasoning.txt").read_text(encoding="utf-8")
        assert "Methodologist OK." in reasoning
        assert "Substantive OK." in reasoning

        # Verify clean-context separation:
        assert "UNIQUE_METHOD_CHECKLIST_TOKEN" in captured["method"]["cache_prefix"]
        assert "Unique Lit Paper XYZ" not in captured["method"]["cache_prefix"]
        assert "Unique Lit Paper XYZ" in captured["subst"]["cache_prefix"]
        assert "UNIQUE_METHOD_CHECKLIST_TOKEN" not in captured["subst"]["cache_prefix"]


class TestThreadSafeMeteringAndRunGuard:
    def test_concurrent_record_usage_and_run_guard_observe(self, tmp_path: Path) -> None:
        cfg = {
            "pricing": {
                "per_million_tokens": {
                    "claude-sonnet-5-5": {
                        "input": 2.0,
                        "cache_write": 2.5,
                        "cached_input": 0.1,
                        "output": 10.0,
                    }
                }
            },
            "pipeline": {"cost_budget_usd": 10.0, "max_llm_calls": 100},
        }
        guard = RunGuard(str(tmp_path), cfg)
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for j in range(10):
                    guard.before_call(stage="CRITIQUING", agent=f"auditor_{idx}")
                    u = TokenUsage(
                        agent=f"auditor_{idx}",
                        model="claude-sonnet-5-5",
                        provider="anthropic",
                        prompt_tokens=1000,
                        completion_tokens=200,
                        timestamp="2026-12-12T12:00:00",
                    )
                    record_usage(str(tmp_path), u)
                    guard.observe(u)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=(1,))
        t2 = threading.Thread(target=_worker, args=(2,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert not errors
        rows = load_usage(str(tmp_path))
        assert len(rows) == 20
        assert guard.snapshot()["calls"] == 20
