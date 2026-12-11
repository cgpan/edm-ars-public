r"""Phase 1e section 2.5: the restricted Writer LaTeX subset, offline.

The Writer may emit paragraphs, section headings, \val/\ref/citation commands,
inline and display math, \emph and the float placeholder lines.  Anything else
is rejected BEFORE compiling, and an offending paragraph is regenerated under
the section 2.4 contract; a failed repair keeps the original text.
"""
from __future__ import annotations

from pathlib import Path

from src.manuscript_linter import (
    lint_and_repair_writer_subset,
    lint_writer_subset,
)

ALLOWED = r"""\section{Methods}
\subsection{Measures}
The scale had seven items (n = \val{results.analytic_n}); see
\textcite{meredith1993} and \ref{fig:roc}.
\begin{equation}
\alpha = \frac{k}{k-1}\left(1 - \frac{\sum \sigma^2_i}{\sigma^2_t}\right)
\end{equation}
This paragraph is emphatic about \emph{measurement} and costs 5\% of nothing.
[[FIGURE:itr_fig1_policy_values]]
"""

CLEAN_JUDGE = {
    "claims_added": [],
    "claims_dropped": [],
    "claims_strengthened": [],
}


def test_allowed_subset_passes() -> None:
    assert lint_writer_subset(ALLOWED) == []


def test_float_environment_is_rejected() -> None:
    findings = lint_writer_subset(
        r"\begin{table}[t]\caption{A table}\begin{tabular}{lr}a & b\end{tabular}\end{table}"
    )
    assert findings
    assert any("environment" in str(item["message"]) for item in findings)
    assert all(item["code"] == "writer_latex_subset_violation" for item in findings)


def test_unknown_commands_are_rejected() -> None:
    findings = lint_writer_subset(
        r"This is \textbf{bold} and \input{tables/x} prose."
    )
    commands = {item["command"] for item in findings}
    assert r"\textbf" in commands
    assert r"\input" in commands


def test_repair_replaces_a_violating_paragraph(tmp_path: Path) -> None:
    original = (
        r"\begin{center}This paragraph has a forbidden environment around "
        r"an ordinary long sentence.\end{center}"
    )
    cleaned = (
        "This paragraph has a forbidden environment around an ordinary "
        "long sentence."
    )

    def llm_call(_masked: str) -> str:
        return cleaned

    result = lint_and_repair_writer_subset(
        original,
        llm_call=llm_call,
        judge_call=lambda _original, _rewritten: CLEAN_JUDGE,
        log_path=tmp_path / "rewrites.json",
    )
    assert result["changes"] is True
    assert len(result["repaired"]) == 1
    assert not result["unrepaired"]
    assert "center" not in str(result["tex"])


def test_failed_repair_keeps_the_original() -> None:
    original = (
        r"\begin{center}This paragraph has a forbidden environment around "
        r"an ordinary long sentence.\end{center}"
    )

    def llm_call(_masked: str) -> str:
        raise RuntimeError("provider down")

    result = lint_and_repair_writer_subset(original, llm_call=llm_call)
    assert result["changes"] is False
    assert result["tex"] == original
    assert result["unrepaired"]
