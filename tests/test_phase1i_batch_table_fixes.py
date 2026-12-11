"""Phase 1i batch terminal pass (verifier-a): table height planner regression.

The batch found one carried-fix gap: output/p1i_ho_itr_apmath_college_r3's
itr_tab3_subgroups overflowed ("Float too large for page by 18.9092pt") even
though the recorded plan said it fit (estimated tabular 515.2pt vs a 648pt text
block).  The planner counted wrapped rows with a ceil(total_width/column_width)
model, which ignores that a rag-right p{} cell breaks at word boundaries and so
needs more lines; it also ignored the header row and indented continuation
rows.  The estimator now simulates the greedy word wrap (explicit hyphens are
break opportunities, indented rows lose 1em) and counts header/spanner rows.

Production-path test on the cell's own artifacts: rebuild the table record from
results.json through build_apa_table/_build_table_record, render it, assemble
the float with the production assembler, and compile it in a minimal apa7
document; the float must fit and the log must have no "Float too large".
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import assembler, tables

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "output" / "p1i_ho_itr_apmath_college_r3"

PREAMBLE = (
    "\\documentclass[man,floatsintext,longtable]{apa7}\n"
    "\\usepackage{booktabs,array,threeparttable}\n"
    "\\title{Test manuscript}\n"
    "\\author{Test Author}\n"
    "\\affiliation{Test University}\n"
    "\\shorttitle{Test}\n"
    "\\begin{document}\n"
    "\\maketitle\n"
    "\\input{table}\n"
    "\\end{document}\n"
)


def _rebuilt_record(table_id: str) -> dict:
    results = json.loads((CELL / "results.json").read_text(encoding="utf-8"))
    data_report = json.loads((CELL / "data_report.json").read_text(encoding="utf-8"))
    spec = json.loads((CELL / "research_spec.json").read_text(encoding="utf-8"))
    labels = tables.variable_label_map(str(CELL), data_report)
    built = tables.build_apa_table(
        table_id, spec, results, data_report=data_report, labels=labels
    )
    assert built is not None
    return tables._build_table_record(
        table_id, built, caption=str(built.get("caption") or "")
    )


class TestWrappedTableHeightPlan:
    def test_the_itr_subgroup_table_is_planned_with_a_vertical_fit(self) -> None:
        record = _rebuilt_record("itr_tab3_subgroups")
        layout = record["layout"]
        assert layout["font_size"] == "small", layout
        assert layout["line_stretch"] == "1.0", layout
        assert layout["fits_height"] is True, layout
        assert layout["estimated_float_height_pt"] <= layout["page_text_height_pt"], layout
        tex = tables.render_table_tex(record)
        assert "{\\small\\linespread{1.0}\\selectfont" in tex, tex[:600]

    def test_a_short_table_keeps_the_normal_plan(self) -> None:
        record = _rebuilt_record("itr_tab1_sample")
        layout = record["layout"]
        assert layout["font_size"] == "", layout
        assert layout["line_stretch"] is None, layout

    @pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
    def test_the_assembled_subgroup_float_no_longer_overflows(
        self, tmp_path: Path
    ) -> None:
        record = _rebuilt_record("itr_tab3_subgroups")
        (tmp_path / "tables").mkdir()
        (tmp_path / "tables" / "itr_tab3_subgroups.tex").write_text(
            tables.render_table_tex(record), encoding="utf-8"
        )
        entry = {
            "id": "itr_tab3_subgroups",
            "kind": "table",
            "title": str(record.get("caption") or ""),
            "file": "tables/itr_tab3_subgroups.tex",
            "output_dir": str(tmp_path),
            "note": str(record.get("note") or ""),
        }
        (tmp_path / "table.tex").write_text(
            assembler.build_table_float(entry), encoding="utf-8"
        )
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
        assert "Float too large" not in log, log[-1000:]
        import pymupdf

        doc = pymupdf.open(tmp_path / "main.pdf")
        try:
            boxes = [t.bbox for page in doc for t in page.find_tables().tables]
        finally:
            doc.close()
        assert boxes, "the compiled document has no detected table"
        right, bottom = boxes[0][2], boxes[0][3]
        assert bottom <= 792 - 18 and right <= 612 - 18, (right, bottom)
