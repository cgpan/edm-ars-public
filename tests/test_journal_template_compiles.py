"""The journal template must compile a manuscript that has a figure.

The Writer's system prompt (rule 9) and the latex-figure-discipline skill both
REQUIRE \Description{...} on every figure, because acmart defines it. apa7 does
not, so every journal manuscript containing a figure died with

    ! Undefined control sequence. l.127 \Description

and a journal manuscript without a figure compiled fine -- which is why the
template could look healthy for a whole release. This test compiles both cases.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).parent.parent / "templates" / "paper_template_journal.tex"

pytestmark = pytest.mark.skipif(
    shutil.which("pdflatex") is None,
    reason="pdflatex is not on PATH; the template compile check needs TeX",
)

BODY = "\n".join(
    [
        r"\section{Methods}",
        "Text.",
        r"\begin{figure}",
        r"\includegraphics[width=2in]{fig.png}",
        r"\caption{A figure.}",
        r"\Description{A line rising from left to right.}",
        r"\label{fig:x}",
        r"\end{figure}",
        r"See Figure~\ref{fig:x}.",
    ]
)


def _figure(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1], [0, 1])
    fig.savefig(path)
    plt.close(fig)


def _fill(template: str, body: str) -> str:
    return (
        template.replace("%%PLACEHOLDER:TITLE%%", "T")
        .replace("%%PLACEHOLDER:SHORTTITLE%%", "S")
        .replace("%%PLACEHOLDER:AUTHORS%%", "EDM-ARS")
        .replace("%%PLACEHOLDER:ABSTRACT%%", "A")
        .replace("%%PLACEHOLDER:KEYWORDS%%", "k")
        .replace("%%PLACEHOLDER:PAPER_BODY%%", body)
    )


def _compile(work: Path, name: str) -> list[str]:
    # The template now inputs numbers.tex unconditionally (Phase 1c §2.1:
    # a missing numbers file must fail, never print keys). The compile test
    # supplies the include the Writer always writes.
    numbers = work / "numbers.tex"
    if not numbers.exists():
        numbers.write_text("% test fixture: no keys are cited here\n")
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"],
        cwd=work,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode in (0, 1), result.stderr[-500:]
    log = (work / f"{name}.log").read_text(errors="replace")
    return [line for line in log.splitlines() if line.startswith("!")]


class TestJournalTemplate:
    def test_the_template_defines_description(self) -> None:
        text = TEMPLATE.read_text()
        assert "\\providecommand{\\Description}" in text or "\\newcommand{\\Description}" in text

    def test_a_journal_paper_with_a_figure_compiles(self, tmp_path: Path) -> None:
        _figure(tmp_path / "fig.png")
        (tmp_path / "j.tex").write_text(_fill(TEMPLATE.read_text(), BODY))
        errors = _compile(tmp_path, "j")
        assert errors == [], errors
        assert (tmp_path / "j.pdf").exists()

    def test_the_check_would_catch_a_regression(self, tmp_path: Path) -> None:
        """Without the definition the same body must fail.

        A test that passes whether or not the fix is present proves nothing;
        this asserts the failure mode still exists so the guard above is real.
        """
        _figure(tmp_path / "fig.png")
        broken = _fill(TEMPLATE.read_text(), BODY).replace(
            "\\providecommand{\\Description}[2][]{#2}", ""
        )
        (tmp_path / "k.tex").write_text(broken)
        errors = _compile(tmp_path, "k")
        assert errors, "expected an undefined-control-sequence error"
        # TeX reports the reason on the "!" line and the offending control
        # sequence on the context line after it, so the token is checked in
        # the log rather than in the error line alone.
        log = (tmp_path / "k.log").read_text(errors="replace")
        assert "Description" in log
