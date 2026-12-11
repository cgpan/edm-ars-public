"""Phase 1i round-3 fix pass (verifier-a: table assembly producer).

ho_cau's released paper failed P2 table_clipped on cau_tab1_balance with
paper.log "Float too large for page by 332.8161pt".  The table's own record
planned a fitting vertical layout ({\small\linespread{1.0}\selectfont\
renewcommand{\arraystretch}{1.0}, estimated float 566pt < 648pt text block),
but src.assembler._table_body reduced the complete tables/<id>.tex float to
"\begin{tabular}...\end{tabular}" and dropped that group, so the assembled
paper set the 34-row table at the apa7 'man' double-spaced pitch and the float
overflowed by 332.8pt.  _table_body now carries the producer's vertical-fit
group into the assembled float.

Read-only test: builds the float from the round-3 cell's own
tables/cau_tab1_balance.tex through the production assembler path, and (when
pdflatex is available) compiles a minimal apa7 document to prove the float now
fits the page.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import assembler

ROOT = Path(__file__).resolve().parents[1]
HO_CAU = ROOT / "output" / "p1i_smoke_r3_ho_cau_apmath_college_r1"
HO_ITR = ROOT / "output" / "p1i_smoke_r3_ho_itr_apmath_college_r1"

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


def _entry(table_id: str) -> dict:
    record = json.loads((HO_CAU / "tables" / (table_id + ".json")).read_text(encoding="utf-8"))
    return {
        "id": table_id,
        "kind": "table",
        "title": str(record.get("caption") or ""),
        "file": "tables/" + table_id + ".tex",
        "output_dir": str(HO_CAU),
        "note": str(record.get("note") or ""),
    }


class TestAssembledTableKeepsTheVerticalFit:
    def test_the_balance_table_group_is_carried_into_the_float(self) -> None:
        tex = assembler.build_table_float(_entry("cau_tab1_balance"))
        assert "\\linespread{1.0}" in tex, tex[:600]
        assert "\\renewcommand{\\arraystretch}{1.0}" in tex
        # The group must close after the tabular, not leave it unbalanced.
        position = tex.find("\\linespread{1.0}")
        end = tex.find("\\end{tabular}", position)
        assert end > position
        tail = tex[end + len("\\end{tabular}"):]
        assert tail.lstrip().startswith("}"), tail[:120]

    def test_a_short_table_gets_no_size_group(self) -> None:
        tex = assembler.build_table_float(_entry("cau_tab2_estimates"))
        assert "\\linespread{1.0}" not in tex

    @pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
    def test_the_assembled_balance_float_no_longer_overflows(self, tmp_path: Path) -> None:
        (tmp_path / "table.tex").write_text(
            assembler.build_table_float(_entry("cau_tab1_balance")), encoding="utf-8"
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
        assert "Float too large" not in log, log[-800:]
        import pymupdf

        doc = pymupdf.open(tmp_path / "main.pdf")
        try:
            boxes = [
                table.bbox
                for page in doc
                for table in page.find_tables().tables
            ]
        finally:
            doc.close()
        assert boxes, "the compiled document has no detected table"
        right, bottom = boxes[0][2], boxes[0][3]
        assert bottom <= 792 - 18 and right <= 612 - 18, (right, bottom)

class TestTableCaptionEscaping:
    """Round-3 itr_tab3_subgroups: a pre-escaped caption must not double-escape.

    tables.render_table_tex(_tex_escape) saw the builder's already-escaped
    '95\%' and escaped the backslash to \textbackslash{} before escaping the
    percent again, so the generated tables/<id>.tex caption read
    '95\textbackslash{}\%' while paper.tex (assembler path) was correct.
    """

    def test_a_pre_escaped_percent_is_left_as_one_escape(self) -> None:
        from src import tables

        escaped = tables._tex_escape("Subgroup Policy Values With 95\\% Confidence Intervals")
        assert escaped == "Subgroup Policy Values With 95\\% Confidence Intervals", escaped
        assert "textbackslash" not in escaped

    def test_a_bare_backslash_is_still_escaped(self) -> None:
        from src import tables

        # Longstanding behaviour: the generated \textbackslash{} command's own
        # braces are escaped by the generic brace rule, so the printed form is
        # a\textbackslash\{\}b; the point here is that a bare a\b is escaped
        # at all (and a pre-escaped \% is not escaped twice).
        assert tables._tex_escape("a\\b") == "a\\textbackslash\\{\\}b"

    def test_the_rendered_subgroup_caption_uses_one_escape(self) -> None:
        import json

        from src import tables

        record = json.loads(
            (HO_ITR / "tables" / "itr_tab3_subgroups.json").read_text(encoding="utf-8")
        )
        tex = tables.render_table_tex(record)
        caption = next(line for line in tex.splitlines() if "\\caption{" in line)
        assert "95\\%" in caption, caption
        assert "textbackslash" not in caption, caption
