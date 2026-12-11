"""Phase 1i round-1 fix: the prose-decimal rule counts only real changes.

Round-1 psy_els_mathse_calibration blocked with transform_not_applied:
"step prose_decimal_rule reported 2 change(s) but wrote identical bytes".
The rule called the Writer rewrite callable, which returned the sentence
unchanged; the code incremented "rewritten" anyway. The transform chain
correctly treats a step that reports changes but writes identical bytes as a
broken chain, so the whole cell blocked.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.finalize import _TransformChain, _apply_prose_decimal_rule

ROOT = Path(__file__).resolve().parents[1]

CHAIN_TEXT = (
    ROOT
    / "output"
    / "p1i_smoke_r1_psy_els_mathse_calibration_r1"
    / "chain_steps"
    / "05_verify_references.tex"
)


def _run(tmp_path: Path, text: str, rewrite) -> tuple[str, dict]:
    (tmp_path / "paper.tex").write_text(text, encoding="utf-8")
    return _apply_prose_decimal_rule(
        text, str(tmp_path), {}, rewrite, lambda _m: None
    )


class TestProseDecimalCountsOnlyRealChanges:
    def test_a_no_op_rewrite_is_recorded_not_counted(self, tmp_path: Path) -> None:
        if not CHAIN_TEXT.is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        text = CHAIN_TEXT.read_text(encoding="utf-8")
        out, report = _run(tmp_path, text, lambda sentence, extra=None: sentence)
        assert out == text
        assert report["rewritten"] == 0
        assert report["unchanged_rewrites"] > 0
        assert report["rewritten"] + report["deleted"] == 0

    def test_a_real_rewrite_is_counted_and_written(self, tmp_path: Path) -> None:
        if not CHAIN_TEXT.is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        from src.finalize import _prose_decimal_findings

        text = CHAIN_TEXT.read_text(encoding="utf-8")
        findings = _prose_decimal_findings(text) or []
        assert findings, "the recorded chain text must carry an unkeyed decimal"
        first_sentence = str(findings[0].get("sentence") or "")
        assert first_sentence

        def rewrite(sentence: str, extra=None) -> str:
            return "The quantity is reported in the table."

        out, report = _run(tmp_path, text, rewrite)
        # One accepted rewrite per attempt round; every accepted rewrite is a
        # real byte change and is written.
        assert report["rewritten"] >= 1
        assert report["unchanged_rewrites"] == 0
        assert out != text
        assert (tmp_path / "paper.tex").read_text(encoding="utf-8") == out


class TestChainGuardStillFlagsADishonestCount:
    def test_a_step_reporting_changes_without_writing_breaks_the_chain(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "paper.tex").write_text("original", encoding="utf-8")
        chain = _TransformChain(str(tmp_path), initial_sha=None)
        chain.begin()
        chain.end("noop", reported_changes=0)
        assert chain.broken is False
        chain.begin()
        chain.end("liar", reported_changes=2)
        assert chain.broken is True
        assert any("wrote identical bytes" in line for line in chain.why)

    def test_the_round1_shape_is_now_a_clean_zero_count(self, tmp_path: Path) -> None:
        if not CHAIN_TEXT.is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        text = CHAIN_TEXT.read_text(encoding="utf-8")
        _out, report = _run(tmp_path, text, lambda sentence, extra=None: sentence)
        assert report["rewritten"] == 0
        assert report["deleted"] == 0
        # The failure mode the chain flagged was rewritten=2 with no write.
        assert report.get("unchanged_rewrites", 0) > 0
