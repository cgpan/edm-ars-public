"""Round nine (2026-11-09, N10 Part 4): the bibliography.

Owner-approved with the prompt: a field the paper's pdflatex setup cannot
typeset is replaced by an ASCII transliteration before the compile when one
exists, and otherwise removed from the entry (title/author/year make the entry
incomplete for the completeness gate instead); the author list never writes an
empty name or " and and " and never joins a corporate name ending in "And" to the
next author; an entry whose author list still has an empty or single-letter
family name is incomplete. Synthetic entries; no model call, no paid call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import bibliography  # noqa: E402
from src.bibliography import (  # noqa: E402
    entry_completeness,
    format_author_list,
    record_from_crossref,
    sanitise_bib_unicode_fields,
)
from src.latex_repair import RepairResult, compile_and_repair  # noqa: E402

ARABIC = "\u0645\u062c\u0644\u0629 \u0627\u0644\u062c\u0627\u0645\u0639\u0629"

BIB = (
    "@article{key1,\n"
    "  author    = {Kim, Dong-Ryool},\n"
    "  title     = {A study of things},\n"
    "  year      = {2023},\n"
    "  journal = {" + ARABIC + "},\n"
    "  publisher = {Islamic University of Gaza},\n"
    "  doi       = {10.33976/x},\n"
    "}\n"
)


def test_a_non_typesettable_field_is_removed_and_recorded() -> None:
    text, edits = sanitise_bib_unicode_fields(BIB)
    assert "journal" not in text
    assert "publisher" in text
    assert "doi       = {10.33976/x}" in text
    assert len(edits) == 1
    edit = edits[0]
    assert edit["key"] == "key1"
    assert edit["field"] == "journal"
    assert edit["action"] == "removed (no ASCII transliteration)"
    assert "U+0645" in edit["detail"]


def test_a_transliterable_field_is_replaced() -> None:
    bib = "@article{k,\n  note = {Fullwidth \uff21},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "{Fullwidth A}" in text
    assert edits[0]["action"] == "replaced by ASCII transliteration"


def test_latin_script_fields_are_untouched() -> None:
    bib = "@article{k,\n  journal = {E\u011fitimde ve Psikolojide \u00d6lme},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert text == bib
    assert edits == []


def test_identity_fields_are_left_for_the_completeness_gate() -> None:
    bib = "@article{k,\n  title     = {" + ARABIC + "},\n  journal = {J},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert ARABIC in text
    assert edits == []
    verdict = entry_completeness(
        {
            "key": "k",
            "fields": {
                "author": "Kim, Dong-Ryool",
                "title": ARABIC,
                "year": "2023",
                "journal": "J",
            },
        }
    )
    assert verdict["complete"] is False
    assert any("untypesettable" in item for item in verdict["missing"])


def test_a_single_letter_family_name_marks_the_entry_incomplete() -> None:
    verdict = entry_completeness(
        {
            "key": "k",
            "fields": {
                "author": "Kim, Dong-Ryool and A, Bee",
                "title": "A title",
                "year": "2020",
                "journal": "J",
            },
        }
    )
    assert verdict["complete"] is False
    assert any("single-letter" in item for item in verdict["missing"])


def test_the_author_list_never_writes_an_empty_name_or_and_and() -> None:
    assert format_author_list([]) == ""
    assert format_author_list(["", "Kim, Dong-Ryool"]) == "Kim, Dong-Ryool"
    corporate = "Instruction, Korean Association For Learner-Centered Curriculum And"
    out = format_author_list([corporate, "Kim, Dong-Ryool"])
    assert "and and" not in out.lower()
    assert out == "Kim, Dong-Ryool and " + corporate


def test_an_org_only_crossref_author_is_omitted() -> None:
    message = {
        "DOI": "10.1/x",
        "author": [
            {"name": "Korean Association For Learner-Centered Curriculum And Instruction"},
            {"given": "Dong-Ryool", "family": "Kim"},
        ],
        "title": ["A title"],
        "issued": {"date-parts": [[2023]]},
        "type": "journal-article",
        "container-title": ["A journal"],
    }
    record = record_from_crossref("k", message)
    assert record.authors == ("Kim, Dong-Ryool",)
    assert "and and" not in format_author_list(record.authors).lower()


def test_the_repair_result_records_the_field_edits() -> None:
    result = RepairResult()
    result.bib_field_edits = [
        {
            "key": "k",
            "field": "journal",
            "action": "removed (no ASCII transliteration)",
            "detail": "U+0645",
        }
    ]
    assert result.to_dict()["bib_field_edits"] == result.bib_field_edits


def test_compile_and_repair_applies_and_records_the_field_edits(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nText.\n\\end{document}\n",
        encoding="utf-8",
    )
    (run / "references.bib").write_text(BIB, encoding="utf-8")
    result = compile_and_repair(
        str(run), compile_fn=lambda directory, name: {"returncode": 0},
        log_fn=lambda message: None,
    )
    assert "journal" not in (run / "references.bib").read_text(encoding="utf-8")
    assert result.bib_field_edits
    assert result.bib_field_edits[0]["field"] == "journal"
