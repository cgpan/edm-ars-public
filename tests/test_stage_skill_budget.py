"""Per-stage skill budget (audit issue 10).

50 of the 70 shipped skills are tagged mandatory. Mandatory skills bypass the
per-layer cap (src/skills/matcher.py) AND the per-tier size budget
(src/skills/composer.py), so the only character ceiling in the system applied
to the non-mandatory tail of an already oversized prompt. Measured prompts run
28k-141k characters.

The budget added here REPORTS, it does not truncate: a mandatory skill is a
rule that prevents silent corruption, so exceeding the budget is an authoring
problem to surface, not a licence to delete the rule.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.skills import Skill, format_skills_for_prompt
from src.skills.composer import _OVER_BUDGET_PREFIX


def _skill(name: str, body_chars: int, severity: str = "mandatory") -> Skill:
    return Skill(
        name=name,
        layer="methodology",
        description=name,
        body="x" * body_chars,
        rule_severity=severity,  # type: ignore[arg-type]
        trigger_keywords=[],
        applicable_stages=["Analyst"],
        priority=1,
    )


class TestBudgetReporting:
    def test_within_budget_adds_nothing(self) -> None:
        block = format_skills_for_prompt([_skill("small", 100)], max_total_chars=10_000)
        assert _OVER_BUDGET_PREFIX not in block

    def test_no_budget_keeps_the_old_behaviour(self) -> None:
        block = format_skills_for_prompt([_skill("big", 50_000)])
        assert _OVER_BUDGET_PREFIX not in block

    def test_over_budget_reports_the_overage(self) -> None:
        block = format_skills_for_prompt(
            [_skill("big", 5_000)], max_total_chars=1_000
        )
        assert _OVER_BUDGET_PREFIX in block
        assert "stage budget" in block

    def test_over_budget_never_drops_a_skill(self) -> None:
        skills = [_skill("a", 3_000), _skill("b", 3_000)]
        block = format_skills_for_prompt(skills, max_total_chars=100)
        for s in skills:
            assert s.name in block

    def test_the_diagnostic_names_the_largest_units(self) -> None:
        block = format_skills_for_prompt(
            [_skill("huge", 9_000), _skill("tiny", 10)], max_total_chars=100
        )
        tail = block[block.index(_OVER_BUDGET_PREFIX):]
        assert "huge" in tail
        assert tail.index("huge") < tail.index("tiny") or "tiny" not in tail

    def test_the_diagnostic_says_nothing_was_dropped(self) -> None:
        block = format_skills_for_prompt([_skill("a", 2_000)], max_total_chars=10)
        assert "Nothing was dropped" in block


class TestBossBudgetWiring:
    def _agent(self, config: dict[str, Any]) -> Any:
        from src.agents.base import BaseAgent

        class _Agent(BaseAgent):
            def run(self, **kwargs: Any) -> dict:
                return {}

        agent = _Agent.__new__(_Agent)
        agent.config = config
        agent.agent_name = "Analyst"
        agent.skills = [_skill("big", 5_000)]
        agent.system_prompt = "prefix {{SKILLS}} suffix"
        return agent

    def test_absent_config_means_no_budget(self) -> None:
        agent = self._agent({})
        assert agent._stage_skill_budget() is None
        assert _OVER_BUDGET_PREFIX not in agent.render_system_prompt()

    def test_default_applies_to_every_stage(self) -> None:
        agent = self._agent({"skills": {"max_chars_per_stage": {"default": 100}}})
        assert agent._stage_skill_budget() == 100
        assert _OVER_BUDGET_PREFIX in agent.render_system_prompt()

    def test_a_stage_override_wins(self) -> None:
        cfg = {"skills": {"max_chars_per_stage": {"default": 100, "Analyst": 10**6}}}
        agent = self._agent(cfg)
        assert agent._stage_skill_budget() == 10**6
        assert _OVER_BUDGET_PREFIX not in agent.render_system_prompt()

    def test_a_null_budget_disables_it(self) -> None:
        agent = self._agent({"skills": {"max_chars_per_stage": None}})
        assert agent._stage_skill_budget() is None

    def test_an_int_budget_is_accepted(self) -> None:
        agent = self._agent({"skills": {"max_chars_per_stage": 500}})
        assert agent._stage_skill_budget() == 500

    def test_the_shipped_config_sets_a_budget(self) -> None:
        import yaml

        cfg = yaml.safe_load(
            Path(__file__).parent.parent.joinpath("config.yaml").read_text()
        )
        assert "max_chars_per_stage" in (cfg.get("skills") or {})


class TestMeasuredSizes:
    """The measurement the budget exists because of."""

    def test_a_real_stage_prompt_exceeds_a_hypothetical_100k_budget(self) -> None:
        """Pin the scale, not the exact number.

        The auditor measured 28k-141k characters across 30 stage x task
        combinations. This asserts that a plausible stage prompt is large
        enough that a 100k budget is not hypothetical, using the real skill
        files (no API call).
        """
        from src.skills import SkillRegistry

        registry = SkillRegistry(skills_root=Path("skills"))
        skills = [s for s in registry.all() if s.applies_to_stage("Analyst")]
        assert skills, "no Analyst skills loaded; skills/ is missing"
        block = format_skills_for_prompt(skills, max_total_chars=100_000)
        assert len(block) > 20_000, (
            "the Analyst skill block is unexpectedly small; the budget "
            "measurement in the CHANGELOG may be stale"
        )

    def test_most_shipped_skills_are_mandatory(self) -> None:
        """The fact the budget exists for, re-measured rather than quoted."""
        from src.skills import SkillRegistry

        registry = SkillRegistry(skills_root=Path("skills"))
        all_skills = registry.all()
        mandatory = [s for s in all_skills if s.rule_severity == "mandatory"]
        assert len(all_skills) >= 60
        assert len(mandatory) / len(all_skills) > 0.5, (
            f"{len(mandatory)}/{len(all_skills)} mandatory; if this dropped, "
            "the prompt-size measurement should be re-run"
        )
