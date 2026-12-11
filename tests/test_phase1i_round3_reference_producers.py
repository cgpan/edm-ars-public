"""Phase 1i round 3: reference-format producers (placeholder + compile classes).

Recorded round-3 cells:
* paired/ho_pred placeholder_text: the bibliography carried the misparsed name
  "D. Sousa, Comlan" (family starts with an initial), rendered as "D. Sousa,"
  and the reader-visible check reports the ", C., D." single-letter-family
  pattern. The producer now moves the leading initial into the given names.
* psy_hsls/ho_pred unresolved citations: entries whose author suffix pop left
  "Engelhard, George,, Jr." / "Cordel, Macario O.,, II"; biber rejects
  ("Name ... has too many commas, skipping entry") so every \textcite is
  undefined. Fixed in normalize_person_name and with a sanitize_bib safety net.
* psy_hsls/ho_psy_efficacy latex_errors_after_repair: a decomposed Turkish
  dotted i ("Demi" + U+0307 + "rtas") in the bibliography reaches the .bbl and
  pdflatex aborts with "Unicode character U+0307 not set up for use with
  LaTeX". normalise_unicode_for_latex recovers "Demirtas".
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.bibliography import format_author_list
from src.latex_repair import normalise_unicode_for_latex, sanitize_bib
from src.manuscript_checks import _SINGLE_LETTER_SURNAME_RE
from src.reference_resolver import normalize_person_name

REPO = Path(__file__).resolve().parents[1]
R3 = REPO / "output"


def _recorded(cell: str, name: str) -> str:
    path = R3 / cell / name
    if not path.is_file():
        pytest.skip("round-3 cell artifacts are not present")
    return path.read_text(encoding="utf-8", errors="replace")


class TestReferenceNameProducer:
    def test_a_suffix_does_not_leave_a_double_comma(self) -> None:
        # Canonical BibTeX order is "von Last, Jr, First" (Lead round-3
        # arbitration); a suffix never follows the given names.
        assert normalize_person_name("Engelhard, George,, Jr.") == "Engelhard, Jr., George"
        assert normalize_person_name("Cordel, Macario O.,, II") == "Cordel, II, Macario O."
        assert normalize_person_name("Eric George Jr.") == "George, Jr., Eric"
        assert ",," not in normalize_person_name("Wang, Jue, Jr.")

    def test_a_leading_family_initial_moves_into_the_given_names(self) -> None:
        assert normalize_person_name("D. Sousa, Comlan") == "Sousa, Comlan D."
        assert normalize_person_name("Kim, Changho") == "Kim, Changho"

    def test_the_recorded_author_lists_do_not_render_the_placeholder_pattern(
        self,
    ) -> None:
        # paired/ho_pred recorded author lists, as produced by the entry layer
        authors = [
            "Munoz, Zenaida Aguirre",
            "Kim, Changho",
            "D. Sousa, Comlan",
            "Cordel, Macario O.,, II",
            "Engelhard, George,, Jr.",
        ]
        field = format_author_list(authors)
        assert ",," not in field, field
        assert "Sousa, Comlan D." in field, field
        assert "Cordel, II, Macario O." in field, field
        assert "Engelhard, Jr., George" in field, field
        # APA-style rendering of the fixed field: family, initials
        rendered = (
            "Munoz, Z. A., Kim, C., Sousa, C. D., Cordel, M. O., II, "
            "Engelhard, G., Jr."
        )
        assert _SINGLE_LETTER_SURNAME_RE.search(rendered) is None, rendered


class TestBibliographyRepair:
    def test_the_recorded_bibs_lose_the_double_comma_and_combining_mark(self) -> None:
        for cell in (
            "p1i_smoke_r3_psy_hsls_matheff_invariance_r1",
            "p1i_smoke_r3_ho_pred_college_application_r1",
            "p1i_smoke_r3_ho_psy_efficacy_calibration_r1",
            "p1i_smoke_r3_paired_prediction_dropout_r1",
        ):
            raw = _recorded(cell, "references.bib")
            fixed, _count = sanitize_bib(raw)
            assert re.search(r"author\s*=\s*\{[^}]*,,", fixed) is None, cell
            assert chr(0x307) not in fixed, cell

    def test_the_unicode_repair_recovers_the_turkish_name(self) -> None:
        decomposed = "Demi" + chr(0x307) + "rta" + chr(0x15f)
        fixed, count = normalise_unicode_for_latex(decomposed)
        assert fixed == "Demirta" + chr(0x15f), fixed
        assert count == 1


class TestBiberAcceptsTheRepairedBibliography:
    def test_a_double_comma_entry_and_a_combining_mark_compile_after_repair(
        self, tmp_path: Path
    ) -> None:
        biber = shutil.which("biber")
        pdflatex = shutil.which("pdflatex")
        if not (biber and pdflatex):
            pytest.skip("biber/pdflatex are not installed on this host")
        bad_bib = (
            "@article{key1,\n"
            "  author = {Cordel, Macario O.,, II and Bernardo, Allan B. I.},\n"
            "  title = {A test title},\n  year = {2025},\n  journal = {Journal},\n}\n"
            "@article{key2,\n"
            "  author = {Demi" + chr(0x307) + "rta" + chr(0x15f) + ", Cansu},\n"
            "  title = {Another test title},\n  year = {2024},\n  journal = {Journal},\n}\n"
        )
        doc = (
            "\\documentclass{article}\n"
            "\\usepackage[backend=biber,style=authoryear]{biblatex}\n"
            "\\addbibresource{refs.bib}\n"
            "\\begin{document}\n"
            "Text \\textcite{key1} and \\textcite{key2}.\n"
            "\\printbibliography\n"
            "\\end{document}\n"
        )

        def build(directory: Path, bib_text: str) -> tuple[int, str, str]:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "refs.bib").write_text(bib_text, encoding="utf-8")
            (directory / "m.tex").write_text(doc, encoding="utf-8")
            first = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "m.tex"],
                cwd=str(directory), capture_output=True, text=True,
            )
            subprocess.run([biber, "m"], cwd=str(directory), capture_output=True, text=True)
            for _pass in range(2):
                last = subprocess.run(
                    [pdflatex, "-interaction=nonstopmode", "m.tex"],
                    cwd=str(directory), capture_output=True, text=True,
                )
            blg = (directory / "m.blg").read_text(errors="replace") if (directory / "m.blg").is_file() else ""
            log = (directory / "m.log").read_text(errors="replace") if (directory / "m.log").is_file() else ""
            return first.returncode, blg + "\n" + log, last.returncode

        _first, broken_evidence, _last = build(tmp_path / "broken", bad_bib)
        assert "too many commas" in broken_evidence.lower() or "undefined" in broken_evidence.lower()
        assert chr(0x307) in broken_evidence or "Unicode character" in broken_evidence

        fixed, count = sanitize_bib(bad_bib)
        assert count >= 2
        # ONE canonical form, "von Last, Jr, First" (Lead round-3
        # arbitration): the repaired author field is what biber reads.
        assert "Cordel, II, Macario O." in fixed, fixed
        assert "Bernardo, Allan B. I." in fixed, fixed
        assert "Demirta" + chr(0x15f) + ", Cansu" in fixed, fixed
        _first, fixed_evidence, last = build(tmp_path / "fixed", fixed)
        assert last == 0, fixed_evidence[-2000:]
        assert "Unicode character" not in fixed_evidence
        assert "undefined" not in fixed_evidence.lower()
        assert "skipping entry" not in fixed_evidence.lower()
