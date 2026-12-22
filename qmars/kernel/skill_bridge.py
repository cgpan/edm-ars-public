"""Dynamic `SkillRegistry` bridge (`qmars/kernel/skill_bridge.py`) for methodological stages.

Replaces monolithic hardcoded subfield prompt blocks with dynamic, stage-aware skill
matching from `skills/methodology/*/SKILL.md`, while honoring the user's `preregister`
and `ademp_framing` mode flags (excluding `ademp-preregistration` when standard
social-science framing is active).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.skills.composer import format_skills_for_prompt
from src.skills.registry import SkillRegistry
from src.skills.schema import Skill

REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def _cached_registry(skills_dir: str) -> SkillRegistry:
    return SkillRegistry(Path(skills_dir))


def compose_methodology_skills_for_stage(
    stage: str,
    *,
    title: str = "",
    aims: str = "",
    estimands: str = "",
    methods: str = "",
    dgp: str = "",
    dataset: str = "",
    preregister: bool = False,
    ademp_framing: bool = False,
    skills_root: str | Path | None = None,
    max_chars: int = 16000,
) -> tuple[str, list[str]]:
    """Match and compose methodological `SKILL.md` units for *stage* (`'Analyst'` or `'Writer'`).

    Returns `(formatted_prompt_block, matched_skill_names)`.
    """
    root_p = Path(skills_root) if skills_root is not None else (REPO_ROOT / "skills")
    if not root_p.is_dir():
        return "", []

    reg = _cached_registry(str(root_p.resolve()))
    context_blob = " ".join(x for x in (title, aims, estimands, methods, dgp) if x)
    composed: list[Skill] = reg.match_and_compose(
        stage=stage,
        task_type="simulation",
        dataset=dataset or "simulation_dgp",
        context=context_blob,
        top_k_per_layer={"methodology": 8, "writing": 3, "task-type": 2, "dataset": 2},
    )

    if not (preregister or ademp_framing):
        composed = [s for s in composed if s.name != "ademp-preregistration"]

    if not composed:
        return "", []

    rendered = format_skills_for_prompt(composed, max_chars=max_chars)
    return rendered, [s.name for s in composed]


def compose_meta_analysis_skills_for_stage(
    stage: str,
    *,
    title: str = "",
    research_question: str = "",
    synthesis_mode: str = "pairwise_che",
    dataset: str = "",
    skills_root: str | Path | None = None,
    max_chars: int = 18000,
) -> tuple[str, list[str]]:
    """Match and compose internal runtime `SKILL.md` units for `--track meta_analysis`."""
    root_p = Path(skills_root) if skills_root is not None else (REPO_ROOT / "skills")
    if not root_p.is_dir():
        return "", []

    reg = _cached_registry(str(root_p.resolve()))
    context_blob = " ".join(
        x
        for x in (
            title,
            research_question,
            synthesis_mode,
            "meta-analysis prisma mars polarity che rve cr2 prediction interval funnel 3psm pet-peese",
        )
        if x
    )
    composed: list[Skill] = reg.match_and_compose(
        stage=stage,
        task_type="meta_analysis",
        dataset=dataset or "meta_corpus",
        context=context_blob,
        top_k_per_layer={"task-type": 2, "methodology": 8, "writing": 2, "dataset": 2},
    )
    composed = [s for s in composed if s.name != "acm-acmart-sigconf-template"]
    if not composed:
        return "", []
    rendered = format_skills_for_prompt(composed, max_chars=max_chars)
    return rendered, [s.name for s in composed]
