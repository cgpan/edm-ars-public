"""PHASE1I I11 (K9): math survives every rewrite.

The production path is replayed on ho_psy_interest's own recorded chain
(output/p1h_smoke_r2_ho_psy_interest_identity_invariance_r1):

  * snapshot 10_content_repairs.tex is the text before the step-11 consistency
    review; its recorded consistency finding quotes the sentence that begins
    with the closing display bracket and the recorded rewrite drops it;
  * the shipped consistency splice must reject that rewrite and keep snapshot
    10 byte-identical, so the equation from snapshot 10 survives;
  * the same production name-label pass deletes lambda_4 and lambda_5 when fed
    the recorded snapshot 11 (the observed defect) and leaves them when fed the
    guarded text (the fix).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CELL = REPO / "output" / "p1h_smoke_r2_ho_psy_interest_identity_invariance_r1"
STEP10 = CELL / "chain_steps" / "10_content_repairs.tex"
STEP11 = CELL / "chain_steps" / "11_consistency_review.tex"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _recorded_finding() -> dict:
    finalize = json.loads((CELL / "finalize.json").read_text(encoding="utf-8"))
    for item in finalize["consistency_review"]["findings"]:
        if item.get("status") == "fixed" and item.get("rewritten_sentence"):
            return item
    raise AssertionError("the recorded chain has no fixed consistency rewrite")


@pytest.fixture(scope="module")
def cells_present() -> None:
    if not STEP10.exists() or not STEP11.exists():
        pytest.skip("the recorded ho_psy_interest chain is not in this checkout")


def test_the_recorded_step11_rewrite_changes_the_math_delimiters(
    cells_present: None,
) -> None:
    from src.rewrite_contract import validate_math_preserved

    finding = _recorded_finding()
    original = finding["original_sentence"]
    replacement = finding["rewritten_sentence"]
    assert original.lstrip().startswith("\\]")
    assert "\\]" not in replacement
    ok, reasons = validate_math_preserved(original, replacement)
    assert ok is False
    assert any("math delimiter balance changed" in reason for reason in reasons)


def test_the_consistency_splice_rejects_it_and_keeps_the_previous_text(
    cells_present: None,
) -> None:
    from src.finalize import _apply_consistency_rewrites

    finding = _recorded_finding()
    tex_before = _read(STEP10)
    calls: list[str] = []

    def recorded_rewriter(instruction: str, sentence: str, finding: dict | None = None):
        calls.append(sentence)
        return finding.get("rewritten_sentence") or ""

    config = {
        "verification": {
            "consistency_review": {
                "enabled": True,
                "severity_floor": "major",
                "max_rewrites": 2,
            }
        }
    }
    tex_after, records = _apply_consistency_rewrites(
        tex_before,
        [dict(finding)],
        recorded_rewriter,
        config,
        lambda *args, **kwargs: None,
    )
    assert calls, "the recorded sentence reached the rewriter"
    assert records[0]["status"] != "fixed"
    assert "math" in records[0]["reason"]
    # The previous text stays, byte for byte: the equation from snapshot 10
    # (both displays, both lambdas, the closing bracket) is intact.
    assert tex_after == tex_before
    for token in ("\\lambda\\_4", "\\lambda\\_5", "\\text{S1MPERSON2}.", "\\]"):
        assert token in tex_after


def test_the_equation_from_snapshot_10_reaches_the_downstream_repairs(
    cells_present: None,
) -> None:
    """The equation survives the downstream name-label pass, both ways.

    Both sides run the SAME production name-label functions finalize calls.
    Since prose's I11/K9 hardening, src/name_labels._math_spans treats an
    UNCLOSED display equation as math up to the end of its paragraph. That is
    defence in depth: the recorded step-11 text no longer loses lambda_4 and
    lambda_5 to the name-label pass (the pre-1i deletion cannot be reproduced
    any more), while its display is still unbalanced, so only the rewrite guard
    above -- which rejects the step-11 rewrite and keeps snapshot 10 -- makes
    the released text balanced. The guard stays load-bearing; this test pins
    both protections.
    """
    from src.name_labels import (
        identifier_labels,
        replace_identifiers_in_prose,
        replace_machine_tokens_in_prose,
        replace_runtime_terms_in_prose,
    )

    results = json.loads((CELL / "results.json").read_text(encoding="utf-8"))
    labels = identifier_labels(results, "hsls09_public")

    def name_label_pass(tex: str) -> str:
        tex, _ = replace_identifiers_in_prose(
            tex, results=results, dataset="hsls09_public"
        )
        tex, _ = replace_runtime_terms_in_prose(tex)
        tex, _ = replace_machine_tokens_in_prose(tex, display_titles={}, labels=labels)
        return tex

    step10 = _read(STEP10)
    step11 = _read(STEP11)
    # The recorded step-11 text is still UNBALANCED (its closing display
    # delimiter was dropped by the rewrite); this is why it can never ship.
    assert step10.count("\\[") == step10.count("\\]")
    assert step11.count("\\[") == step11.count("\\]") + 1
    # Defence in depth: even on the recorded (unguarded) step-11 text, the
    # name-label pass now treats the unclosed display as math to the paragraph
    # end and leaves the equation intact. The pre-1i deletion is not
    # reproducible by this pass any more.
    unguarded = name_label_pass(step11)
    assert unguarded.count("\\lambda\\_4") == 1
    assert unguarded.count("\\lambda\\_5") == 1
    assert unguarded.count("\\[") == unguarded.count("\\]") + 1
    # The guarded text (rewrite rejected -> snapshot 10) keeps both lambdas AND
    # its display delimiters balanced, so the equation reaches the PDF intact.
    guarded = name_label_pass(step10)
    assert guarded.count("\\lambda\\_4") == 1
    assert guarded.count("\\lambda\\_5") == 1
    assert guarded.count("\\[") == guarded.count("\\]")
    assert "\\]" in guarded


def test_validate_rewrite_rejects_a_changed_or_unbalanced_math_span() -> None:
    from src.rewrite_contract import (
        protect,
        validate_math_preserved,
        validate_rewrite,
    )

    # A changed span is rejected.
    ok, reasons = validate_math_preserved("the estimate $x^2$ is", "the estimate $x^3$ is")
    assert ok is False and any("math span changed" in reason for reason in reasons)
    # An unbalanced display is rejected.
    ok, reasons = validate_math_preserved("we write \\[a", "we write \\[a\\]")
    assert ok is False
    assert any("math delimiter balance changed" in reason for reason in reasons)
    # The single rewrite contract every rewriter uses rejects it too (this is
    # the path the style pass takes): the output drops the stray closing
    # delimiter, exactly as the recorded step-11 rewrite did.
    original = "the equation \\] opens the paragraph"
    masked, mapping = protect(original)
    rewritten = masked.replace("\\]", "")
    ok, reasons = validate_rewrite(original, masked, rewritten, mapping, mode="sentence")
    assert ok is False
    assert any("math" in reason for reason in reasons)


def test_a_balanced_rewrite_still_passes() -> None:
    from src.rewrite_contract import validate_math_preserved

    ok, reasons = validate_math_preserved(
        "the estimate is $x^2$ and the display is \\[y = 1\\]",
        "the estimate remains $x^2$ while the display is \\[y = 1\\]",
    )
    assert ok is True, reasons
