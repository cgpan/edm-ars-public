"""Round ten (2026-11-09, N11 Part 3): Crossref organisation authors.

Owner-approved with prompt N11 Part 3: keep d7dc13d's omission when the
Crossref record also names at least one person; when organisations are a
record's only authors, keep each as ONE braced group author ({Name}) so a
group-authored work keeps its author and its citations; log every omitted
organisation with the entry's key and the name.

No model call, no paid call; synthetic Crossref messages and the recorded
x4college messages are replayed separately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import bibliography  # noqa: E402

ORG = "Korean Association For Learner-Centered Curriculum And Instruction"
ORG_AND = "Korean Association For Learner-Centered Curriculum And"
KIM = {"family": "Kim", "given": "Dong-Ryool"}


def _message(authors: list[dict], **extra) -> dict:
    message = {
        "author": authors,
        "title": ["A study of something"],
        "container-title": ["Journal of Studies"],
        "volume": "12",
        "issue": "3",
        "page": "1-10",
        "DOI": "10.1234/example",
        "issued": {"date-parts": [[2020, 1, 1]]},
        "type": "journal-article",
    }
    message.update(extra)
    return message


def test_an_organisation_beside_persons_is_omitted_and_logged() -> None:
    logs: list[str] = []
    record = bibliography.record_from_crossref(
        "orgbeside2020", _message([KIM, {"name": ORG_AND}]), log=logs.append
    )
    assert record.authors == ("Kim, Dong-Ryool",)
    assert len(logs) == 1
    assert "orgbeside2020" in logs[0]
    assert ORG_AND in logs[0]
    field = bibliography.format_author_list(record.authors)
    assert "and and" not in field.lower()
    assert bibliography.entry_completeness(
        bibliography._raw_bib_entries(record.bibtex())[0]
    )["complete"] is True


def test_the_x4college_shape_keeps_the_person_author() -> None:
    logs: list[str] = []
    message = _message([
        {"name": ORG_AND},
        {"family": "Yang", "given": "Gon Sung"},
    ])
    record = bibliography.record_from_crossref("x4college2020", message, log=logs.append)
    assert record.authors == ("Yang, Gon Sung",)
    assert len(logs) == 1 and "x4college2020" in logs[0]
    assert "and and" not in bibliography.format_author_list(record.authors).lower()


def test_an_organisation_only_record_becomes_one_braced_group_author() -> None:
    logs: list[str] = []
    record = bibliography.record_from_crossref(
        "group2020", _message([{"name": ORG_AND}]), log=logs.append
    )
    assert record.authors == ("{" + ORG_AND + "}",)
    assert logs == []  # kept, not omitted
    field = bibliography.format_author_list(record.authors)
    assert field == "{" + ORG_AND + "}"
    assert "and and" not in field.lower()
    bib = record.bibtex()
    assert "author    = {{" + ORG_AND + "}}" in bib
    entry = bibliography._raw_bib_entries(bib)[0]
    verdict = bibliography.entry_completeness(entry)
    assert verdict["complete"] is True, verdict["missing"]


def test_two_organisations_only_are_two_braced_group_authors() -> None:
    record = bibliography.record_from_crossref(
        "groups2020", _message([{"name": ORG_AND}, {"name": "Second Society"}])
    )
    assert record.authors == (
        "{" + ORG_AND + "}",
        "{Second Society}",
    )
    field = bibliography.format_author_list(record.authors)
    assert field == "{" + ORG_AND + "} and {Second Society}"
    assert "and and" not in field.lower()
    assert bibliography.author_family_problem(field) == ""


def test_format_author_list_keeps_group_authors_apart_from_people() -> None:
    corporate = "Instruction, Korean Association For Learner-Centered Curriculum And"
    out = bibliography.format_author_list([corporate, "{" + ORG_AND + "}"])
    assert out.startswith("{" + ORG_AND + "} and ")
    assert "and and" not in out.lower()


def test_author_family_problem_still_flags_a_single_letter_family_name() -> None:
    assert "single-letter" in bibliography.author_family_problem("Morales-GarcíaA. Wilter C.")
    assert bibliography.author_family_problem("{" + ORG_AND + "}") == ""
    assert "empty" in bibliography.author_family_problem("")
