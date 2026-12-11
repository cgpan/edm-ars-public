"""Regression: LaTeX math is not a code identifier (Phase 1e clean-copy FP)."""
from __future__ import annotations

from src.manuscript_checks import check_code_identifiers


def test_math_subscripts_are_not_code_identifiers() -> None:
    """lambda_1..7 inside math must not fire the fail-closed fact.

    Found on the hand-cleaned fixture: display-math environments were not
    blanked, so a psychometric paper printing lambda_1 in an equation was
    reported as code-in-prose. Math is a symbol, not a code identifier.
    """
    tex = (
        "The loading $\\lambda_1$ and the threshold \\(\\lambda_2\\) are "
        "estimated.\n"
        "\\begin{equation}\n\\lambda_1 = a + b\n\\end{equation}\n"
        "\\begin{align}\n\\lambda_3 \&= c\n\\end{align}\n"
    )
    findings = check_code_identifiers(tex, [])
    flagged = [finding.message for finding in findings]
    assert not any("lambda_" in message for message in flagged), flagged


def test_real_code_identifiers_in_prose_still_fire() -> None:
    tex = "The certified analysis_helpers.psy_cfa wrapper was called.\n"
    findings = check_code_identifiers(tex, [])
    messages = " ".join(finding.message for finding in findings)
    assert "analysis_helpers" in messages
    assert "psy_cfa" in messages
