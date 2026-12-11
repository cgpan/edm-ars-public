"""Phase 1j batch 45: the appendix the journal template dropped.

The assembler places the appendix-only displays where %%PLACEHOLDER:APPENDIX%%
stands. The journal template, on which every Phase 1j paper is built, had an
APPENDIX block and no such line, so every appendix display was dropped while
the assembly record listed it as placed: 73 recorded runs, 105 displays, 42 of
the runs released (the builder's reviews/n30/b45/appendix_survey.py). The
template gains the line; the record lists a display as placed only when the
template held the slot; and the appendix's floats are placed [!htbp], so that
none floats above the "Appendix" heading (a compile of round 109's
psychometric paper showed the first one there with [t]).
"""
from __future__ import annotations

from pathlib import Path

from src.assembler import assemble_manuscript
from tests.test_phase1f_figures import _front, _sidecar_payload, _write_run

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = (ROOT / "templates" / "paper_template_journal.tex").read_text(encoding="utf-8")
FIGURE = "psy_fig_a1_loadings"
PLAN = {
    FIGURE: {
        "id": FIGURE,
        "title": "Standardized Loadings With Confidence Intervals",
        "appendix": True,
        "required": False,
        "main_text": False,
    }
}


def _assemble(tmp_path: Path, template: str):
    sidecar = _sidecar_payload(
        FIGURE,
        kind="loadings",
        apa_title="Standardized Loadings With Confidence Intervals",
        note="Points are standardized loadings. Horizontal lines are 95% confidence intervals.",
    )
    run = _write_run(tmp_path, [sidecar])
    return assemble_manuscript(
        template=template,
        front=_front(),
        sections=[{"name": "Results", "body": "\\section{Results}\n\nMain text only."}],
        results={"figure_sidecars": [sidecar]},
        output_dir=str(run),
        display_plan=PLAN,
        required_displays=(),
    )


def test_the_journal_template_prints_the_appendix_after_the_references(tmp_path: Path) -> None:
    tex, report = _assemble(tmp_path, JOURNAL)
    assert "\\section*{Appendix}" in tex
    assert tex.index("\\printbibliography") < tex.index("\\section*{Appendix}") < tex.index(FIGURE + ".pdf")
    assert report["placement"]["appendix"] == [FIGURE]
    assert not report["placement"].get("appendix_dropped")


def test_an_appendix_float_is_placed_here_first(tmp_path: Path) -> None:
    tex, _report = _assemble(tmp_path, JOURNAL)
    appendix = tex.split("\\section*{Appendix}", 1)[-1]
    assert "\\begin{figure}[!htbp]" in appendix
    assert "\\begin{figure}[t]" not in appendix


def test_a_template_without_the_slot_records_the_drop(tmp_path: Path) -> None:
    template = JOURNAL.replace("%%PLACEHOLDER:APPENDIX%%", "")
    tex, report = _assemble(tmp_path, template)
    assert "\\section*{Appendix}" not in tex
    assert report["placement"]["appendix"] == []
    assert report["placement"]["appendix_dropped"] == [FIGURE]
    assert any("appendix" in str(warning).lower() for warning in report["warnings"])
