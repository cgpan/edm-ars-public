"""The ProblemFormulator is asked for required_analyses (Q17 reachability).

The field, the check (pcc_08) and the bounded re-analysis verdict all existed
while nothing produced the field -- a mechanism that could never fire. This test
pins that the prompt asks for it, so the chain is reachable.
"""
from __future__ import annotations

from pathlib import Path

import yaml

PROMPT = Path(__file__).parent.parent / "agent_prompts" / "problem_formulator.yaml"


def _text() -> str:
    data = yaml.safe_load(PROMPT.read_text(encoding="utf-8"))
    return str(data.get("system_prompt") or "")


class TestRequiredAnalysesIsRequested:
    def test_the_output_schema_lists_the_field(self) -> None:
        assert '"required_analyses"' in _text()

    def test_the_instructions_explain_the_commitment(self) -> None:
        text = _text()
        assert "incremental" in text
        assert "pcc_08" in text

    def test_it_says_the_key_may_be_omitted(self) -> None:
        assert "Omit the key" in _text()

    def test_it_names_concrete_result_keys(self) -> None:
        text = _text()
        assert "incremental_validity" in text

    def test_the_prompt_still_parses_as_yaml(self) -> None:
        assert yaml.safe_load(PROMPT.read_text(encoding="utf-8"))
