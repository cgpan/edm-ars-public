"""A locked spec can declare the analyses it requires (Q17/Q18).

required_analyses drives pcc_08 and the Analyst retry. It was absent from the
locked-spec vocabulary, so a paired study could not declare it -- the exact
field a controlled comparison needs.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.main import SPEC_KEYS_HONOURED, _warn_on_unrecognised_spec_keys  # noqa: E402


class TestVocabulary:
    def test_required_analyses_is_honoured(self) -> None:
        assert "required_analyses" in SPEC_KEYS_HONOURED

    def test_a_spec_declaring_it_produces_no_warning(self, capsys) -> None:
        spec = {
            "task_type": "prediction",
            "dataset": "hsls09_public",
            "required_analyses": ["incremental_validity"],
        }
        _warn_on_unrecognised_spec_keys(spec, "spec.json")
        out = capsys.readouterr()
        assert "required_analyses" not in (out.out + out.err)

    def test_an_unknown_key_is_still_warned_about(self, capsys) -> None:
        _warn_on_unrecognised_spec_keys({"totally_unknown_key": 1}, "spec.json")
        out = capsys.readouterr()
        assert "totally_unknown_key" in (out.out + out.err)
