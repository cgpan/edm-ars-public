"""2026-11-17: an honorific in front of an author's name is a whole word.

The pattern that strips "Dr." from "Dr.Yunshu Zhang" had no word boundary, so
it took the first letters of every name that begins like an honorific. In dev
round 105 the reference list of psy_hsls_matheff_invariance printed "Anderson,
e. A." for Drew A. Anderson (references.bib: "Anderson, ew A."), and the run
was blocked for a misparsed author name.
"""
from __future__ import annotations

import pytest

from src.bibliography import _crossref_authors
from src.reference_resolver import normalize_person_name


@pytest.mark.parametrize("raw,expected", [
    # names that begin like an honorific keep every letter
    ("Drew A. Anderson", "Anderson, Drew A."),
    ("Drake B. Smith", "Smith, Drake B."),
    ("Mrinal K. Das", "Das, Mrinal K."),
    ("Sirius Black", "Black, Sirius"),
    ("Msgana Tesfaye", "Tesfaye, Msgana"),
    ("Reva Singh", "Singh, Reva"),
    ("Dameon Clarke", "Clarke, Dameon"),
    ("Profeta, Livio", "Profeta, Livio"),
    ("Drasgow, Fritz", "Drasgow, Fritz"),
    ("Revelle, William", "Revelle, William"),
    ("Mroczek, Daniel K.", "Mroczek, Daniel K."),
    ("Sirin, Selcuk R.", "Sirin, Selcuk R."),
    # an honorific that is one still goes
    ("Dr.Yunshu Zhang", "Zhang, Yunshu"),
    ("Dr. Jane Doe", "Doe, Jane"),
    ("Dr Jane Doe", "Doe, Jane"),
    ("dr. jane Doe", "Doe, jane"),
    ("Prof. Ian Wu", "Wu, Ian"),
    ("Professor Ian Wu", "Wu, Ian"),
    ("Mr Tom Hill", "Hill, Tom"),
    ("Mrs. Ann Lee", "Lee, Ann"),
    ("Ms. Ann Lee", "Lee, Ann"),
    ("Sir Tim Hunt", "Hunt, Tim"),
    ("Rev. Al Green", "Green, Al"),
])
def test_only_a_whole_word_is_an_honorific(raw, expected):
    assert normalize_person_name(raw) == expected


@pytest.mark.parametrize("raw", ["Prof", "Rev", "Sir", "Dame", "Dr", "Dr.", "Mrs."])
def test_a_name_that_is_only_an_honorific_is_no_person_as_before(raw):
    assert normalize_person_name(raw) == ""


def test_what_is_not_repaired_here():
    # Initials written as a word that is also an honorific still lose the given name, as before.
    assert normalize_person_name("DR Cox") == normalize_person_name("Cox")
    assert normalize_person_name("MS Kim") == normalize_person_name("Kim")


def test_round_105s_author_keeps_his_name_through_the_crossref_path():
    message = {"author": [
        {"given": "Lauren M.", "family": "Schaefer"},
        {"given": "Drew A.", "family": "Anderson"},
        {"given": "J. Kevin", "family": "Thompson"},
    ]}
    assert _crossref_authors(message, key="k") == (
        "Schaefer, Lauren M.", "Anderson, Drew A.", "Thompson, J. Kevin",
    )
