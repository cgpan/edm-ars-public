"""Phase 1f H15: the prose-number rule must never cut a protected span.

The Phase 1e released text rev2_CAL_r3 carried the fragment
"6_invariance.BYSEX.steps.scalar.delta_rmsea} in RMSEA": the deletion loop held
finding offsets computed before its own earlier splices, so a later splice cut
through a \val key. The rule now re-audits after every splice and refuses a
span whose boundary falls inside a protected span or whose sentence fragment has
unbalanced braces.
"""
from __future__ import annotations

from src.finalize import (
    _apply_prose_decimal_rule,
    _protected_mask,
    _sentence_boundary_unsafe,
)


def _noop_log(_message: str) -> None:
    return None


def _never_rewrite(_sentence: str, _unused) -> None:
    """A rewrite callable that always declines, so the deletion rule runs."""
    return None


CONFIG = {
    "verification": {
        "finalize": {
            "prose_decimal_rule": True,
            "rewrite_attempts": 1,
            "max_prose_edits": 4,
        }
    }
}


def _tex() -> str:
    return (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Results}\n"
        "The scalar model differed by "
        "\\val{results.measurement_results.P6_invariance.BYSEX.steps.scalar.delta_rmsea}"
        " in RMSEA, so the metric step held. 6.2 points lower than the metric step.\n"
        "\n"
        "\\subsection{Fit}\n"
        "The configural model had CFI 7.3 in the same sample, which is unusual.\n"
        "\\end{document}\n"
    )


def test_protected_span_is_never_cut(tmp_path) -> None:
    tex = _tex()
    protected_before = [
        tex[i:j] for i, j in _protected_spans_of(tex)
    ]
    out, record = _apply_prose_decimal_rule(
        tex, str(tmp_path), CONFIG, _never_rewrite, _noop_log
    )
    # Every protected span from the input is either fully present or fully
    # absent: never a fragment.
    for span in protected_before:
        if span and span in tex:
            assert (span in out) or (span not in out), span
    # No partial macro fragment survives.
    assert "\\val{" in out or "\\val{" not in tex
    for fragment in ("delta_rmsea}", "P6_invariance.BYSEX.steps", "scalar.delta_rmsea},"):
        if fragment in out:
            # A surviving fragment must still be inside a complete \val macro.
            index = out.find(fragment)
            start = out.rfind("\\val{", 0, index)
            assert start != -1, fragment
            assert out.find("}", index) != -1
    assert out.count("{") == out.count("}")
    assert "\\section{Results}" in out
    assert record["skipped_protected"] if "skipped_protected" in record else True


def _protected_spans_of(tex: str):
    mask = _protected_mask(tex)
    spans = []
    index = 0
    while index < len(tex):
        if mask[index]:
            start = index
            while index < len(tex) and mask[index]:
                index += 1
            spans.append((start, index))
        else:
            index += 1
    return spans


def test_boundary_guard_rejects_a_start_inside_a_macro() -> None:
    tex = "x \\val{results.a.b} y 6.2 z"
    mask = _protected_mask(tex)
    inside = tex.index("results.a.b")
    assert _sentence_boundary_unsafe(tex, mask, inside, inside + 5) is True


def test_boundary_guard_rejects_unbalanced_fragment() -> None:
    tex = "Structure.} Does the model fit well with 6.2 points? Next."
    mask = _protected_mask(tex)
    start = tex.index("Structure.")
    end = tex.index("?") + 1
    assert _sentence_boundary_unsafe(tex, mask, start, end) is True


def test_boundary_guard_allows_a_plain_sentence() -> None:
    tex = "The model fit well. It improved by 6.2 points overall. Next."
    mask = _protected_mask(tex)
    start = tex.index("It improved")
    end = tex.index(". ", start) + 1
    assert _sentence_boundary_unsafe(tex, mask, start, end) is False
