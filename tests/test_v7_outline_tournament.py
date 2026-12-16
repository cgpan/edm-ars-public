"""Offline unit & mock tests for V7 M3.4 Stage 5 Best-of-3 Outline Tournament."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.agents.outline_agent import (
    TOURNAMENT_FILENAME,
    OutlineAgent,
    OutlineJudge,
    _balanced_pairs,
    _outline_structural_prior,
)
from src.agents.provider_resolver import resolve_provider_for_stage
from src.context import PipelineContext


def _make_outline_agent(tmp_path: Path, *, tournament_enabled: bool = True, double: bool = False) -> OutlineAgent:
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="dummy.csv",
        output_dir=str(tmp_path),
        task_type="causal_soo",
    )
    ctx.research_spec = {
        "task_type": "causal_soo",
        "research_question": "Does math self-efficacy affect college enrollment?",
        "estimand": "ATT",
    }
    ctx.data_report = {"analytic_n": 14042}
    ctx.results_object = {
        "estimand": "ATT",
        "estimates": {"M2": {"point_estimate": 0.08, "se": 0.01}},
        "adaptive_probes": {
            "probes": {
                "causal_tighter_caliper": {"status": "ok", "metrics": {"point_estimate": 0.078}}
            }
        },
    }
    ctx.review_report = {
        "substantive_review": {"rival_explanations": ["Unobserved academic motivation"]},
        "writer_obligations": [
            {"id": "WO01", "severity": "major", "instruction": "Discuss unobserved motivation."}
        ],
    }

    agent = object.__new__(OutlineAgent)
    agent.ctx = ctx
    agent.agent_name = "outline_agent"
    agent.config = {
        "llm_provider": "anthropic",
        "writer": {"venue": "AERA_OPEN"},
        "v7": {
            "enabled": tournament_enabled,
            "outline_tournament": {
                "enabled": tournament_enabled,
                "n_candidates": 3,
                "double_orientation": double,
            },
        },
    }
    agent._provider = "anthropic"
    agent.model = "claude-haiku-5-5"
    agent.max_tokens = 8192
    agent._executor = None
    agent.task_template = MagicMock()
    agent.dataset_adapter = MagicMock()
    return agent


class TestTournamentHelpers:
    def test_balanced_pairs_three_candidates_zero_position_bias(self) -> None:
        pairs = _balanced_pairs(["outline_A", "outline_B", "outline_C"], double_orientation=False)
        assert pairs == [
            ("outline_A", "outline_B"),
            ("outline_B", "outline_C"),
            ("outline_C", "outline_A"),
        ]
        # Each candidate appears once left and once right
        lefts = [p[0] for p in pairs]
        rights = [p[1] for p in pairs]
        assert sorted(lefts) == sorted(rights) == ["outline_A", "outline_B", "outline_C"]

        double = _balanced_pairs(["outline_A", "outline_B", "outline_C"], double_orientation=True)
        assert len(double) == 6

    def test_structural_prior_penalizes_unbuilt_display_and_rewards_probe_coverage(self) -> None:
        good = {
            "title": "Self-Efficacy and College Access",
            "sections": ["Introduction", "Method", "Results", "Discussion"],
            "notes": "Covers causal_tighter_caliper sensitivity and rival explanations.",
        }
        bad = {
            "sections": ["Intro", "Results"],
            "displays": ["dropped_fig_99"],
        }
        res = {"adaptive_probes": {"probes": {"causal_tighter_caliper": {"status": "ok"}}}}
        rev = {"substantive_review": {"rival_explanations": ["Selection"]}}
        p_good = _outline_structural_prior(good, unbuilt_displays={"dropped_fig_99"}, results_object=res, review_report=rev)
        p_bad = _outline_structural_prior(bad, unbuilt_displays={"dropped_fig_99"}, results_object=res, review_report=rev)
        assert p_good > p_bad + 1.0

    def test_provider_resolver_supports_outline_judge_with_fallback(self) -> None:
        cfg_fallback = {
            "per_stage_providers": {
                "outline_agent": {"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "low"}
            }
        }
        r1 = resolve_provider_for_stage("outline_judge", cfg_fallback)
        assert r1.name == "anthropic"
        assert r1.model == "claude-haiku-5-5"

        cfg_explicit = {
            "per_stage_providers": {
                "outline_agent": {"provider": "anthropic", "model": "claude-haiku-5-5"},
                "outline_judge": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "low"},
            }
        }
        r2 = resolve_provider_for_stage("outline_judge", cfg_explicit)
        assert r2.model == "claude-sonnet-5-5"


@pytest.mark.live_review_gate
class TestBestOfThreeOutlineTournament:
    def test_tournament_caches_shared_prefix_ranks_via_bt_and_persists_both_files(self, tmp_path: Path) -> None:
        agent = _make_outline_agent(tmp_path, tournament_enabled=True)
        gen_calls: list[dict[str, Any]] = []
        judge_calls: list[dict[str, Any]] = []

        canned_outlines = [
            json.dumps({"title": "Outline A", "sections": ["Intro", "Method", "Results", "Discussion"]}),
            json.dumps(
                {
                    "title": "Outline B (Best)",
                    "sections": ["Intro", "Method", "Results", "Discussion"],
                    "notes": "Integrates causal_tighter_caliper sensitivity and rival explanations.",
                }
            ),
            json.dumps({"title": "Outline C", "sections": ["Intro", "Method", "Results", "Discussion"]}),
        ]

        def _fake_gen(msg: str, **kwargs: Any) -> str:
            gen_calls.append({"msg": msg, **kwargs})
            return "```json\n" + canned_outlines[len(gen_calls) - 1] + "\n```"

        agent.call_llm = _fake_gen  # type: ignore[assignment]

        class _StubJudge(OutlineJudge):
            def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
                self.ctx = context
                self.agent_name = "outline_judge"
                self.config = config
                self._provider = "anthropic"
                self.model = "claude-sonnet-5-5"
                self.max_tokens = 1536
                self.system_prompt = ""
                self.skills = None

            def call_llm(self, user_message: str, **kwargs: Any) -> str:
                judge_calls.append({"msg": user_message, **kwargs})
                # Always prefer outline_B, then outline_C over outline_A
                if "Candidate LEFT (outline_B)" in user_message:
                    w = "LEFT"
                elif "Candidate RIGHT (outline_B)" in user_message:
                    w = "RIGHT"
                elif "Candidate LEFT (outline_C)" in user_message:
                    w = "LEFT"
                else:
                    w = "RIGHT"
                return json.dumps(
                    {
                        "winner": w,
                        "narrative_coherence_winner": w,
                        "rq_results_alignment_winner": w,
                        "venue_fit_winner": w,
                        "rationale": f"{w} has sharper RQ-Results alignment.",
                    }
                )

        winner = agent.run(judge_cls=_StubJudge)

        assert len(gen_calls) == 3
        assert len(judge_calls) == 3
        # Exact same cache_prefix reused across all 3 outline generations and all 3 judge calls!
        prefixes = {c["cache_prefix"] for c in gen_calls + judge_calls}
        assert len(prefixes) == 1
        shared_prefix = next(iter(prefixes))
        assert "causal_tighter_caliper" in shared_prefix
        assert "Unobserved academic motivation" in shared_prefix

        assert winner["title"] == "Outline B (Best)"
        assert (tmp_path / "paper_outline.json").is_file()
        assert (tmp_path / TOURNAMENT_FILENAME).is_file()
        t_rec = json.loads((tmp_path / TOURNAMENT_FILENAME).read_text(encoding="utf-8"))
        assert t_rec["winner_id"] == "outline_B"
        assert t_rec["strength_order"][0] == "outline_B"
        assert t_rec["bt_posterior"]["converged"] is True
        assert len(t_rec["matches"]) == 3

    def test_disabled_tournament_keeps_single_legacy_call(self, tmp_path: Path) -> None:
        agent = _make_outline_agent(tmp_path, tournament_enabled=False)
        calls: list[str] = []
        agent.call_llm = lambda msg, **kw: (calls.append(msg) or json.dumps({"title": "Legacy Single"}))  # type: ignore[assignment]

        out = agent.run()
        assert len(calls) == 1
        assert out["title"] == "Legacy Single"
        assert not (tmp_path / TOURNAMENT_FILENAME).exists()

    def test_single_valid_candidate_skips_judge_gracefully(self, tmp_path: Path) -> None:
        agent = _make_outline_agent(tmp_path, tournament_enabled=True)
        responses = ["not json", json.dumps({"title": "Only Survivor", "sections": ["A", "B", "C", "D"]}), "{broken"]
        idx = {"i": 0}

        def _fake(msg: str, **kw: Any) -> str:
            r = responses[idx["i"]]
            idx["i"] += 1
            return r

        agent.call_llm = _fake  # type: ignore[assignment]
        judge_called = {"n": 0}

        class _FailIfCalledJudge(OutlineJudge):
            def __init__(self, *a: Any, **k: Any) -> None:
                judge_called["n"] += 1

        out = agent.run(judge_cls=_FailIfCalledJudge)
        assert out["title"] == "Only Survivor"
        assert judge_called["n"] == 0
