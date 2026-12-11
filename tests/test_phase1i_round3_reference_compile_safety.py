"""Phase 1i round 3: reference compile safety (biber author skip / empty cites).

Recorded round-3 psy_hsls/x1mtheff_itr/ho_pred blocked on unresolved_reference
because a Crossref author with a suffix was rendered "Engelhard, George,, Jr.";
biber rejects the empty comma part ("Name ... has too many commas, skipping
entry"), drops the entry from paper.bbl, and the release log then has a
patently-undefined citation even though the key is in references.bib.  The
compile also logged an empty citation key, i.e. an empty citation slot.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src import finalize as finalize_module
from src.bibliography import _crossref_authors

ROOT = Path(__file__).resolve().parents[1]
R3_PSY = ROOT / "output" / "p1i_smoke_r3_psy_hsls_matheff_invariance_r1"


def test_a_crossref_suffix_renders_the_biber_valid_three_part_order() -> None:
    authors = _crossref_authors(
        {
            "author": [
                {"family": "Engelhard", "given": "George,", "suffix": "Jr."},
                {"family": "Wang", "given": "Jue"},
            ]
        }
    )
    assert authors == ("Engelhard, Jr., George", "Wang, Jue")
    assert not any(",," in author for author in authors)


def test_empty_citation_slots_are_removed_before_compile() -> None:
    """Phase 1j WP2: an empty NARRATIVE command takes its sentence with it (it
    stood where the subject was); empty parenthetical slots and empty list
    tokens are removed as before."""
    tex = (
        r"\textcite{} shows more. Text \parencite{alpha,} and "
        r"\textcite{beta, } more.\cite{}"
    )
    fixed, removed = finalize_module._drop_empty_citation_commands(tex)
    assert removed == 4
    assert "shows more" not in fixed
    assert "\\textcite{}" not in fixed and "\\cite{}" not in fixed
    assert "\\parencite{alpha}" in fixed and "\\textcite{beta}" in fixed


def test_a_recorded_double_comma_author_is_repaired_not_dropped(
    tmp_path: Path,
) -> None:
    if not R3_PSY.is_dir():
        pytest.skip("round-3 recorded cell is not in this checkout")
    shutil.copy2(R3_PSY / "references.bib", tmp_path / "references.bib")
    tex = (R3_PSY / "paper.tex").read_text(encoding="utf-8", errors="replace")
    fixed_tex, record = finalize_module._remove_malformed_references(
        tex, str(tmp_path), lambda _message: None
    )
    fixed_tex, record = finalize_module._remove_malformed_references(
        fixed_tex, str(tmp_path), lambda _message: None
    )
    bib = (tmp_path / "references.bib").read_text(encoding="utf-8", errors="replace")
    assert ",," not in bib
    assert "Engelhard, Jr., George" in bib
    assert record["dropped"] == []
    assert record["citations_removed"] == 0
    # No empty citation command can survive the pre-compile pass.
    assert "\\textcite{}" not in fixed_tex and "\\cite{}" not in fixed_tex


def test_the_recorded_cell_recompiles_without_unresolved_citations(
    tmp_path: Path,
) -> None:
    if shutil.which("pdflatex") is None or shutil.which("biber") is None:
        pytest.skip("pdflatex/biber are not installed on this host")
    if not R3_PSY.is_dir():
        pytest.skip("round-3 recorded cell is not in this checkout")
    from src.latex_repair import compile_and_repair

    cell = tmp_path / "psy_hsls"
    shutil.copytree(R3_PSY, cell)
    tex = (cell / "paper.tex").read_text(encoding="utf-8", errors="replace")
    fixed_tex, _record = finalize_module._remove_malformed_references(
        tex, str(cell), lambda _message: None
    )
    (cell / "paper.tex").write_text(fixed_tex, encoding="utf-8")
    result = compile_and_repair(str(cell))
    assert result.unresolved_citations == [], result.unresolved_citations
    assert result.unresolved_references == [], result.unresolved_references
    blg = (cell / "paper.blg").read_text(encoding="utf-8", errors="replace")
    assert "skipping entry" not in blg
    assert (cell / "paper.pdf").is_file()


def test_the_compile_record_exposes_source_artifact_hashes(tmp_path: Path) -> None:
    if not R3_PSY.is_dir():
        pytest.skip("round-3 recorded cell is not in this checkout")
    hashes = finalize_module._source_artifact_hashes(str(R3_PSY))
    assert set(hashes) == {"paper.tex", "references.bib", "numbers.tex"}
    assert all(len(value) == 64 for value in hashes.values())
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "paper.tex").write_text("same", encoding="utf-8")
    (cell / "references.bib").write_text("same", encoding="utf-8")
    (cell / "numbers.tex").write_text("same", encoding="utf-8")
    before = finalize_module._source_artifact_hashes(str(cell))
    record = {"input_hashes": before}
    assert finalize_module._sources_changed_since_compile(record, str(cell)) is False
    (cell / "paper.tex").write_text("changed", encoding="utf-8")
    assert finalize_module._sources_changed_since_compile(record, str(cell)) is True


def test_the_shared_canonical_bibtex_author_form() -> None:
    """ONE canonical suffix position: von Last, Jr, First (Lead round-3 ruling)."""
    from src.bibliography import canonical_bibtex_author_name

    cases = {
        "Engelhard, George,, Jr.": "Engelhard, Jr., George",
        "Engelhard, George, Jr.": "Engelhard, Jr., George",
        "Engelhard, Jr., George": "Engelhard, Jr., George",
        "Cordel, Macario O.,, II": "Cordel, II, Macario O.",
        "Cordel, Macario O., II": "Cordel, II, Macario O.",
        "Wang, Jue": "Wang, Jue",
        "Wang": "Wang",
        "": "",
    }
    for raw, expected in cases.items():
        assert canonical_bibtex_author_name(raw) == expected, raw
    assert _crossref_authors(
        {"author": [{"family": "Engelhard", "given": "George,", "suffix": "Jr."}]}
    ) == ("Engelhard, Jr., George",)


def test_both_safety_nets_share_the_one_canonical_form(tmp_path: Path) -> None:
    """Lead round-3 arbitration: verifier-b's net and evidence's net agree.

    normalize_person_name, latex_repair.repair_author_field_commas (inside
    sanitize_bib) and finalize._normalise_bibtex_author_names all use
    src.bibliography.canonical_bibtex_author_name, so the recorded bad names
    come out byte-identical and biber can never pick a different 3-part parse.
    """
    from src.reference_resolver import normalize_person_name
    from src.latex_repair import repair_author_field_commas

    if not R3_PSY.is_dir():
        pytest.skip("round-3 recorded cell is not in this checkout")
    shutil.copy2(R3_PSY / "references.bib", tmp_path / "references.bib")
    bib = (tmp_path / "references.bib").read_text(encoding="utf-8", errors="replace")
    net_bib, _count = repair_author_field_commas(bib)
    net_line = [line for line in net_bib.splitlines() if "Engelhard" in line][0]
    tex = (R3_PSY / "paper.tex").read_text(encoding="utf-8", errors="replace")
    _fixed_tex, _record = finalize_module._remove_malformed_references(
        tex, str(tmp_path), lambda _message: None
    )
    finalize_bib = (tmp_path / "references.bib").read_text(encoding="utf-8", errors="replace")
    finalize_line = [line for line in finalize_bib.splitlines() if "Engelhard" in line][0]
    assert "Engelhard, Jr., George" in net_line
    assert "Engelhard, Jr., George" in finalize_line
    # The canonical helper and the resolver agree on the suffix form.
    for raw in ("Engelhard, George,, Jr.", "Cordel, Macario O.,, II"):
        from src.bibliography import canonical_bibtex_author_name

        assert normalize_person_name(raw) == canonical_bibtex_author_name(raw), raw
