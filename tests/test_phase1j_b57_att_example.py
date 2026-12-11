"""Batch 57 (J7): fix the HSLS:09 ATT sign error in causal-estimand-definition.

Proves:
- The HSLS-grounded ATT example in skills/methodology/causal-estimand-definition/SKILL.md
  defines +ATT = E[Y(1) - Y(0) | T=1] conditioned on treated students (T = 1), not
  minus the ATT or a whole-sample contrast.
- GENERATED_RUN_SUBSTITUTIONS["skill:causal-estimand-definition"][1] matches the updated
  SKILL.md verbatim (count == 1) while keeping the generated-run ATT example unchanged.
- Hand-written datasets receive the corrected skill unmodified; generated runs receive
  the neutral ATT example with no HSLS wording or survey variable codes.
- SkillRegistry.match_and_compose delivers the corrected wording across all applicable
  causal task types and stages, and drift in the ATT block raises RunRegistryError.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import dataset_texts as dt
from src import registry_resolver as rr
from src.skills.registry import SkillRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_PATH = (
    REPO_ROOT
    / "skills"
    / "methodology"
    / "causal-estimand-definition"
    / "SKILL.md"
)
_HSLS_CODE_RE = re.compile(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b")


def _att_example_section(skill_text: str) -> str:
    _, sep1, rest = skill_text.partition("**HSLS-grounded ATT example:**")
    assert sep1, "SKILL.md missing HSLS-grounded ATT example heading"
    section, sep2, _ = rest.partition("## Target-population taxonomy")
    assert sep2, "SKILL.md missing Target-population taxonomy heading"
    return "**HSLS-grounded ATT example:**" + section.rstrip()


def _activate_gen_demo(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path / "gen_run"
    folder.mkdir(parents=True, exist_ok=True)
    reg = {
        "name": "gen_demo",
        "display_name": "Demo Survey 2022",
        "data_file": "demo.sav",
        "levels": {"student": 2500},
        "temporal_order": ["wave_1", "wave_2"],
        "survey_design": {"replicate_weights": {"available": False}},
        "variables": {
            "outcomes": [{"name": "outcome_y", "type": "binary", "wave": "wave_2"}],
            "predictors": {
                "bg": [{"name": "treat_t", "type": "continuous", "wave": "wave_1"}]
            },
        },
    }
    data = yaml.safe_dump(reg, sort_keys=False).encode("utf-8")
    (folder / rr.REGISTRY_FILE).write_bytes(data)
    record = {
        "path": rr.REGISTRY_FILE,
        "sha256": rr.sha256_of(data),
        "source": "test_b57",
    }
    return folder, record


def test_hsls_att_example_defines_positive_att_on_treated() -> None:
    raw = SKILL_PATH.read_text(encoding="utf-8")
    block = _att_example_section(raw)
    assert "`E[Y(1) - Y(0) | T=1]`" in block
    assert "among students with above-median" in block
    assert "(`T = 1`), the expected" in block
    assert "difference between their" in block
    assert "outcome under above-median" in block
    assert "and what it would have been under below-median" in block
    # Inverted-sign and whole-sample phrases from the old defect must be gone.
    assert "had instead been" not in block
    assert "stayed" not in block
    assert "expected change in" not in block


def test_dataset_texts_table_entry_matches_updated_skill_exactly() -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    skill = reg.get("causal-estimand-definition")
    assert skill is not None
    old, count, variants = dt.GENERATED_RUN_SUBSTITUTIONS[
        "skill:causal-estimand-definition"
    ][1]
    assert count == 1
    assert skill.body.count(old) == 1
    assert old == _att_example_section(skill.body)
    assert "`E[Y(1) - Y(0) | T=1]`" in old
    assert "had instead been" not in old
    assert variants == {
        "any": (
            "**ATT example:** for a binary treatment `T` and an outcome `Y`,\n"
            "\n"
            "> ATT = among the treated units, the expected difference between the outcome\n"
            "> under treatment and the outcome they would have had untreated:\n"
            "> `E[Y(1) - Y(0) | T=1]`."
        )
    }


def test_generated_run_substitution_keeps_neutral_att_example_and_drops_hsls_block(
    tmp_path: Path,
) -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    skill = reg.get("causal-estimand-definition")
    assert skill is not None
    folder, record = _activate_gen_demo(tmp_path)
    with rr.activated(folder, record):
        sub = dt.substitute("skill:causal-estimand-definition", skill.body, "gen_demo")
    assert "**ATT example:** for a binary treatment `T` and an outcome `Y`," in sub
    assert "`E[Y(1) - Y(0) | T=1]`." in sub
    assert "**HSLS-grounded ATT example:**" not in sub
    assert "had instead been" not in sub
    assert "HSLS" not in sub
    assert _HSLS_CODE_RE.search(sub) is None


@pytest.mark.parametrize(
    "dataset_name",
    [
        "hsls09_public",
        "els_2002",
        "did_els_hsls_panel",
        "assistments_0910",
        None,
    ],
)
def test_hand_written_datasets_receive_corrected_att_example_unmodified(
    dataset_name: str | None,
) -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    skill = reg.get("causal-estimand-definition")
    assert skill is not None
    result = dt.substitute("skill:causal-estimand-definition", skill.body, dataset_name)
    assert result is skill.body
    block = _att_example_section(result)
    assert "`E[Y(1) - Y(0) | T=1]`" in block
    assert "had instead been" not in block


def test_skill_registry_match_and_compose_delivers_corrected_att_on_hsls_and_neutral_on_generated(
    tmp_path: Path,
) -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    folder, record = _activate_gen_demo(tmp_path)
    for task_type in ("causal_soo", "causal_itr"):
        for stage in ("ProblemFormulator", "DataEngineer", "Analyst", "Critic", "Writer"):
            hw_composed = reg.match_and_compose(
                stage=stage, task_type=task_type, dataset="hsls09_public", context=""
            )
            hw_map = {s.name: s.body for s in hw_composed}
            assert "causal-estimand-definition" in hw_map
            hw_block = _att_example_section(hw_map["causal-estimand-definition"])
            assert "among students with above-median" in hw_block
            assert "`E[Y(1) - Y(0) | T=1]`" in hw_block
            assert "had instead been" not in hw_block

            with rr.activated(folder, record):
                gen_composed = reg.match_and_compose(
                    stage=stage, task_type=task_type, dataset="gen_demo", context=""
                )
            gen_map = {s.name: s.body for s in gen_composed}
            assert "causal-estimand-definition" in gen_map
            gen_body = gen_map["causal-estimand-definition"]
            assert "**ATT example:**" in gen_body
            assert "`E[Y(1) - Y(0) | T=1]`" in gen_body
            assert "**HSLS-grounded ATT example:**" not in gen_body
            assert "had instead been" not in gen_body


def test_skill_drift_in_att_example_raises_run_registry_error(tmp_path: Path) -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    skill = reg.get("causal-estimand-definition")
    assert skill is not None
    drifted = skill.body.replace(
        "among students with above-median", "if every above-median student had instead been"
    )
    folder, record = _activate_gen_demo(tmp_path)
    with rr.activated(folder, record):
        with pytest.raises(rr.RunRegistryError, match="causal-estimand-definition"):
            dt.substitute("skill:causal-estimand-definition", drifted, "gen_demo")
