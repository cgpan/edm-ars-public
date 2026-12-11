"""Phase 1i round-1 references fixes: the released manuscript is what the
invariant battery audits.

Round-1 record: all ten cells carried a critical
INV_DANGLING_CITATION_KEY finding (10, 5-10 keys each) and every cell was
either released with "?" citations or blocked for unrelated facts. The keys
were real in paper.tex.orig-latex -- a superseded writer-stage draft snapshotted
by the first repair pass -- but finalize had already rewritten them in the
released paper.tex (chain step verify_references), so no reader ever saw them.
The battery preferred the backup; it now audits the released file, and a check
that deliberately measures the pre-repair draft reads paper_as_produced.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.finalize import (
    _apply_released_citation_fact,
    _released_dangling_citation_keys,
)
from src.invariants import RunArtifacts, run_invariants

ROOT = Path(__file__).resolve().parents[1]
CELL = ROOT / "output" / "p1i_smoke_r1_ho_itr_apmath_college_r1"

BIB = """@article{seed_bandura1997,
  title = {Self-efficacy},
  author = {Bandura, Albert},
  year = {1997}
}
@article{seed_wagner2002,
  title = {Test},
  author = {Wagner, A.},
  year = {2002}
}
"""

DANGLING_TEX = r"""\begin{document}
This is supported by \cite{4d701a7ba02a770f808d8facc8b853eec09dbae4, seed_bandura1997}.
\end{document}
"""

CLEAN_TEX = r"""\begin{document}
This is supported by \cite{seed_bandura1997}.
\end{document}
"""


def _cell(tmp_path: Path, paper: str, produced: str | None = None) -> Path:
    (tmp_path / "paper.tex").write_text(paper, encoding="utf-8")
    (tmp_path / "references.bib").write_text(BIB, encoding="utf-8")
    if produced is not None:
        (tmp_path / "paper.tex.orig-latex").write_text(produced, encoding="utf-8")
    return tmp_path


def _dangling(run: Path) -> list:
    return [
        finding
        for finding in run_invariants(str(run))
        if finding.code == "INV_DANGLING_CITATION_KEY"
    ]


class TestReleasedManuscriptIsAudited:
    def test_a_stale_orig_latex_does_not_create_a_dangling_finding(
        self, tmp_path: Path
    ) -> None:
        """The round-1 shape: released paper.tex clean, stale backup dangling."""
        run = _cell(tmp_path, CLEAN_TEX, produced=DANGLING_TEX)
        assert RunArtifacts(str(run)).paper_name == "paper.tex"
        assert _dangling(run) == []

    def test_the_same_keys_in_the_released_paper_tex_still_fire(
        self, tmp_path: Path
    ) -> None:
        run = _cell(tmp_path, DANGLING_TEX, produced=CLEAN_TEX)
        findings = _dangling(run)
        assert len(findings) == 1
        evidence = findings[0].evidence or {}
        assert "4d701a7ba02a770f808d8facc8b853eec09dbae4" in evidence.get(
            "dangling", []
        )
        assert "seed_bandura1997" not in evidence.get("dangling", [])

    def test_the_recorded_round1_cell_has_no_dangling_finding(self) -> None:
        if not (CELL / "paper.tex").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        assert _dangling(CELL) == []

    def test_the_released_files_carry_no_dangling_key(self) -> None:
        if not (CELL / "paper.tex").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        assert _released_dangling_citation_keys(str(CELL)) == []

    def test_the_recorded_round1_shape_still_existed_in_the_backup(self) -> None:
        if not (CELL / "paper.tex.orig-latex").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        produced = (CELL / "paper.tex.orig-latex").read_text(encoding="utf-8")
        assert "4d701a7ba02a770f808d8facc8b853eec09dbae4" in produced
        released = (CELL / "paper.tex").read_text(encoding="utf-8")
        assert "4d701a7ba02a770f808d8facc8b853eec09dbae4" not in released

class TestReleasedCitationFact:
    """A released paper that would print "?" sets the blocking fact."""

    def _run(self, tmp_path: Path, paper: str, bib: str) -> tuple[dict, list]:
        (tmp_path / "paper.tex").write_text(paper, encoding="utf-8")
        (tmp_path / "references.bib").write_text(bib, encoding="utf-8")
        lines: list[str] = []
        result = {
            "citation_keys": {},
            "fail_closed": {"citation_outside_bibliography": False},
        }
        dangling = _apply_released_citation_fact(
            result, str(tmp_path), lambda message: lines.append(message)
        )
        return result, dangling

    def test_a_dangling_released_key_blocks_release(self, tmp_path: Path) -> None:
        paper = r"""\begin{document}\cite{missing_key, seed_bandura1997}\end{document}"""
        result, dangling = self._run(tmp_path, paper, BIB)
        assert dangling == ["missing_key"]
        assert result["fail_closed"]["citation_outside_bibliography"] is True
        assert result["citation_keys"]["dangling_released"] == ["missing_key"]

    def test_a_resolved_released_key_leaves_the_fact_false(
        self, tmp_path: Path
    ) -> None:
        paper = r"""\begin{document}\cite{seed_bandura1997}\end{document}"""
        result, dangling = self._run(tmp_path, paper, BIB)
        assert dangling == []
        assert result["fail_closed"]["citation_outside_bibliography"] is False

    def test_the_recorded_round1_released_files_leave_the_fact_false(self) -> None:
        if not (CELL / "paper.tex").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        lines: list[str] = []
        result = {
            "citation_keys": {},
            "fail_closed": {"citation_outside_bibliography": False},
        }
        dangling = _apply_released_citation_fact(
            result, str(CELL), lambda message: lines.append(message)
        )
        assert dangling == []
        assert result["fail_closed"]["citation_outside_bibliography"] is False
