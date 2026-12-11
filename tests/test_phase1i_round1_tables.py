"""Phase 1i round-1 fixes -- tables and numbers (verifier-a owner files).

Production-path tests on the recorded round-1 cell's own artifacts:

* ho_cau P2 table_clipped: the 28-row balance table was set at the apa7
  manuscript double-spaced 21.75pt row pitch and ran 663pt tall (bbox
  136..799 on a 792pt page).  The layout producer now plans the vertical
  extent and single-spaces / downsizes the tabular until the float fits the
  text block.  The test rebuilds the table from results.json, renders it
  through render_table_tex, compiles it in a minimal apa7 document and
  measures the tabular bbox in the PDF (a control compile with the old
  full-size layout shows the clipping).
* ho_cau P4 apa_p_zero: the recorded 0.000 is a post-matching |SMD| table
  cell, not a p value (the page-check row is a false positive); separately,
  a Writer-typed literal "p = 0.000" is now rewritten to "p < .001".
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import numbers
from src import tables

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
HO_CAU = OUTPUT / "p1i_smoke_r1_ho_cau_apmath_college_r1"

PREAMBLE = (
    "\\documentclass[man,floatsintext,longtable]{apa7}\n"
    "\\usepackage{booktabs,array}\n"
    "\\title{Test manuscript}\n"
    "\\author{Test Author}\n"
    "\\affiliation{Test University}\n"
    "\\shorttitle{Test}\n"
    "\\begin{document}\n"
    "\\maketitle\n"
    "\\input{table}\n"
    "\\end{document}\n"
)


def _record(display_id: str) -> dict:
    results = json.loads((HO_CAU / "results.json").read_text(encoding="utf-8"))
    data_report = json.loads((HO_CAU / "data_report.json").read_text(encoding="utf-8"))
    spec = json.loads((HO_CAU / "research_spec.json").read_text(encoding="utf-8"))
    labels = tables.variable_label_map(str(HO_CAU), data_report)
    built = tables.build_apa_table(
        display_id, spec, results, data_report=data_report, labels=labels
    )
    assert built is not None
    return tables._build_table_record(
        display_id, built, caption=str(built.get("caption") or "")
    )


def _compile_table(record: dict, tmp_path: Path) -> tuple[Path, str]:
    table_tex = tables.render_table_tex(record)
    (tmp_path / "table.tex").write_text(table_tex, encoding="utf-8")
    (tmp_path / "main.tex").write_text(PREAMBLE, encoding="utf-8")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
    log = (tmp_path / "main.log").read_text(encoding="utf-8", errors="replace")
    return tmp_path / "main.pdf", log


def _table_bbox(pdf_path: Path) -> tuple[float, float, float]:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    try:
        for page in doc:
            for table in page.find_tables().tables:
                bbox = table.bbox
                return bbox[2], bbox[3], page.rect.height
    finally:
        doc.close()
    raise AssertionError("the compiled document has no detected table")


class TestTallTableFitsPage:
    def test_the_vertical_plan_single_spaces_the_tall_balance_table(self) -> None:
        record = _record("cau_tab1_balance")
        layout = record["layout"]
        assert record["n_rows"] >= 20, record["n_rows"]
        assert layout["font_size"] == "small", layout.get("font_size")
        assert layout["line_stretch"] == "1.0", layout.get("line_stretch")
        assert layout["fits_height"] is True, layout
        assert (
            layout["estimated_float_height_pt"] <= layout["page_text_height_pt"]
        ), layout
        tex = tables.render_table_tex(record)
        assert "{\\small\\linespread{1.0}\\selectfont" in tex, tex[:600]

    def test_the_short_estimates_table_keeps_the_normal_layout(self) -> None:
        record = _record("cau_tab2_estimates")
        layout = record["layout"]
        assert layout["font_size"] == "", layout.get("font_size")
        assert layout["line_stretch"] is None, layout.get("line_stretch")
        tex = tables.render_table_tex(record)
        assert "\\linespread{1.0}" not in tex

    @pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
    def test_compiled_table_is_no_longer_clipped(self, tmp_path: Path) -> None:
        record = _record("cau_tab1_balance")
        pdf, log = _compile_table(record, tmp_path)
        assert "Float too large for page" not in log, log[-800:]
        right, bottom, page_height = _table_bbox(pdf)
        assert bottom <= page_height - 18, (right, bottom, page_height)

    @pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
    def test_the_pre_fix_layout_still_clips(self, tmp_path: Path) -> None:
        record = _record("cau_tab1_balance")
        control = copy.deepcopy(record)
        control["layout"].pop("font_size", None)
        control["layout"].pop("line_stretch", None)
        pdf, log = _compile_table(control, tmp_path)
        right, bottom, page_height = _table_bbox(pdf)
        assert (
            "Float too large for page" in log
            or bottom > page_height - 18
            or right > 612 - 18
        ), (bottom, page_height, right)


class TestLiteralPZero:
    def test_a_writer_typed_p_zero_is_rewritten_to_the_apa_floor(self) -> None:
        tex = "The comparison was significant (p = 0.000) and again p=.000."
        out, record = numbers.normalize_tex_units(tex, [])
        assert "p = 0.000" not in out
        assert "p=.000" not in out
        assert out.count("p < .001") == 2, out
        assert record["p_zero_literal"] == 2, record

    def test_the_recorded_ho_cau_paper_has_no_literal_p_zero(self) -> None:
        tex = (HO_CAU / "paper.tex").read_text(encoding="utf-8", errors="replace")
        out, record = numbers.normalize_tex_units(tex, [])
        assert "p = 0.000" not in out and "p=.000" not in out
        assert record["p_zero_literal"] == 0, record
        # The P4 row's 0.000 is a post-matching |SMD| cell, not a p value.
        balance = _record("cau_tab1_balance")
        printed = [
            str(cell.get("text"))
            for row in balance["rows"]
            for cell in row
        ]
        assert "0.000" in printed
        assert not any(str(cell.get("text")) == "0.000" for row in balance["rows"] for cell in row[:1])
