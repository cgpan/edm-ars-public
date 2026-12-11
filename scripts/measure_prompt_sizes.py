#!/usr/bin/env python
"""Measure the injected skill block and system prompt, per stage and task type.

Audit issue 10 found no per-stage character budget at all, and the fix shipped a
placeholder (120,000) pending a measurement. This is that measurement: it loads
the real skills, composes what each stage would actually receive, and renders it
into the stage's real system prompt. No API call, no model, no network.

Usage:
    python scripts/measure_prompt_sizes.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.orchestrator import _resolve_skill_caps  # noqa: E402
from src.skills import SkillRegistry, format_skills_for_prompt  # noqa: E402

#: The stages that receive an injected skill block.
STAGES: tuple[str, ...] = (
    "ProblemFormulator",
    "DataEngineer",
    "Analyst",
    "Critic",
    "OutlineAgent",
    "Writer",
)
TASK_TYPES: tuple[str, ...] = (
    "prediction",
    "causal_soo",
    "causal_itr",
    "causal_did",
    "psychometrics",
)
CONTEXT = (
    "Predict postsecondary enrolment from ninth-grade attitudes in HSLS:09, "
    "with clustered schools, survey weights and a held-out test set."
)


#: Stage name -> prompt file stem. The files use snake_case; the stage names
#: do not, and a naive lower() found only "analyst" and "critic".
_FILE_STEM = {
    "ProblemFormulator": "problem_formulator",
    "DataEngineer": "data_engineer",
    "Analyst": "analyst",
    "Critic": "critic",
    "OutlineAgent": "outline_agent",
    "Writer": "writer",
}


def _prompt_file(stage: str, task_type: str) -> Path:
    base = Path("agent_prompts")
    stem = _FILE_STEM.get(stage, stage.lower())
    specific = base / f"{stem}_{task_type}.yaml"
    return specific if specific.exists() else base / f"{stem}.yaml"


def measure(registry: SkillRegistry, config: dict) -> list[dict]:
    rows: list[dict] = []
    for task_type in TASK_TYPES:
        caps = _resolve_skill_caps(task_type)
        for stage in STAGES:
            skills = registry.match_and_compose(
                stage=stage,
                task_type=task_type,
                dataset="hsls09_public",
                context=CONTEXT,
                top_k_per_layer=caps,
            )
            block = format_skills_for_prompt(skills)
            mandatory = sum(1 for s in skills if s.rule_severity == "mandatory")

            prompt_path = _prompt_file(stage, task_type)
            system = ""
            if prompt_path.exists():
                try:
                    import yaml

                    data = yaml.safe_load(prompt_path.read_text(encoding="utf-8")) or {}
                    raw = data.get("system_prompt") or data.get("system") or ""
                    system = str(raw)
                except Exception:  # noqa: BLE001
                    system = ""
            rendered = len(system.replace("{{SKILLS}}", block)) if system else 0
            rows.append(
                {
                    "task_type": task_type,
                    "stage": stage,
                    "n_skills": len(skills),
                    "n_mandatory": mandatory,
                    "skill_block_chars": len(block),
                    "system_prompt_chars": rendered,
                    "prompt_file": str(prompt_path) if prompt_path.exists() else None,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=None)
    parser.add_argument("--budget", type=int, default=None,
                        help="count how many stage x task rows exceed this budget")
    args = parser.parse_args(argv)

    config = load_config("config.yaml")
    registry = SkillRegistry(skills_root=Path("skills"))
    rows = measure(registry, config)

    rows.sort(key=lambda r: -r["system_prompt_chars"])
    print(f"{'task':14} {'stage':18} {'skills':>7} {'mand':>5} {'block':>8} {'prompt':>8}")
    for row in rows:
        print(
            f"{row['task_type']:14} {row['stage']:18} {row['n_skills']:>7} "
            f"{row['n_mandatory']:>5} {row['skill_block_chars']:>8} "
            f"{row['system_prompt_chars']:>8}"
        )

    sizes = [r["system_prompt_chars"] for r in rows if r["system_prompt_chars"]]
    if sizes:
        print(
            f"\n{len(sizes)} measured prompt(s): min {min(sizes)}, "
            f"median {sorted(sizes)[len(sizes) // 2]}, max {max(sizes)}"
        )
    if args.budget is not None:
        over = [r for r in rows if r["system_prompt_chars"] > args.budget]
        print(f"{len(over)} of {len(rows)} exceed {args.budget} chars")

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"rows: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
