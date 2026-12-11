"""The prompt-size measurement exists and still runs (audit issue 10).

The per-stage budget is only defensible if something measures what it bounds.
scripts/measure_prompt_sizes.py does that offline; this test keeps it working
and keeps the shipped budget justified by the numbers it produces.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "measure_prompt_sizes.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("measure_prompt_sizes", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMeasurement:
    def test_the_script_exists(self) -> None:
        assert SCRIPT.exists()

    def test_every_stage_and_task_is_measured(self) -> None:
        module = _load_module()
        from src.config import load_config
        from src.skills import SkillRegistry

        rows = module.measure(SkillRegistry(skills_root=ROOT / "skills"),
                              load_config(str(ROOT / "config.yaml")))
        assert len(rows) == len(module.STAGES) * len(module.TASK_TYPES)

    def test_every_prompt_file_resolves(self) -> None:
        module = _load_module()
        missing = [
            (stage, task)
            for task in module.TASK_TYPES
            for stage in module.STAGES
            if not module._prompt_file(stage, task).exists()
        ]
        assert not missing, missing

    def test_the_shipped_budget_flags_only_the_outliers(self) -> None:
        """120,000 must be between the median and the max, or it is pointless."""
        module = _load_module()
        from src.config import load_config
        from src.skills import SkillRegistry

        config = load_config(str(ROOT / "config.yaml"))
        rows = module.measure(SkillRegistry(skills_root=ROOT / "skills"), config)
        sizes = sorted(r["system_prompt_chars"] for r in rows)
        budget = config["skills"]["max_chars_per_stage"]["default"]
        assert sizes[len(sizes) // 2] < budget < sizes[-1]
        over = [r for r in rows if r["system_prompt_chars"] > budget]
        assert 1 <= len(over) <= len(rows) // 5, (
            f"{len(over)} of {len(rows)} prompts exceed the budget; a budget "
            "outside the top fifth is either decoration or noise"
        )
