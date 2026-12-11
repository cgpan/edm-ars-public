"""The fix trial (2026-11-10), repair 1: a family-name particle is not an initial.

Round 2's psy_hsls was blocked by placeholder_text ("single-letter family name
in an author list: ', C., D.'"): its reference list printed "D. Matos, M. G.".
The producer was src/bibliography._LOWER_INITIAL_RE, whose dot was unescaped:
"de " matched as a letter plus any character, so the particle "de" was
rewritten as the initial "D.". With the dot escaped only a real one-letter
initial ("t.") is uppercased.

This repair does not restore Crossref's family name ("Gaspar de Matos"): the
author is still split at the particle before this step. That is a separate
item of the fix list (8b).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import bibliography, manuscript_checks  # noqa: E402


@pytest.mark.parametrize("name", [
    "de Matos, Margarida Gaspar",      # the recorded entry (round 2, psy_hsls)
    "Gaspar de Matos, Margarida",      # Crossref's own family name
    "la Fuente, Ana",
    "el Hassan, Karma",
    "al Otaiba, Stephanie",
    "di Sessa, Andrea",
    "du Toit, Stephen",
    "van der Linden, Wim J.",
    "von Davier, Matthias",
    "Li, Xu",
])
def test_a_particle_or_a_short_name_is_left_alone(name: str) -> None:
    assert bibliography._uppercase_name_initials(name) == name


@pytest.mark.parametrize("name, expected", [
    ("Khatun, t. Rokeya", "Khatun, T. Rokeya"),   # the case the step was written for
    ("Na, i. N. M.", "Na, I. N. M."),
    ("el Hassan, k.", "el Hassan, K."),
    ("de Matos, m. g.", "de Matos, M. G."),
])
def test_a_real_lower_case_initial_is_still_uppercased(name: str, expected: str) -> None:
    assert bibliography._uppercase_name_initials(name) == expected


def test_the_author_field_keeps_the_particle() -> None:
    field = bibliography.format_author_list([
        "Salado, Vanesa", "Moreno-Maldonado, Concepción",
        "de Matos, Margarida Gaspar", "Rivera, Francisco",
    ])
    assert "de Matos, Margarida Gaspar" in field
    assert "D. Matos" not in field
    assert field.count(" and ") == 3


def test_the_recorded_author_no_longer_trips_the_one_letter_family_check() -> None:
    """The printed reference line, before and after. The check is unchanged:
    it still reads "C., D." as a one-letter family name."""
    check = manuscript_checks._SINGLE_LETTER_SURNAME_RE
    printed_in_round_2 = (
        "Salado, V., Gaspar, T., Moreno-Maldonado, C., D. Matos, M. G., & Rivera, F. (2024)."
    )
    printed_now = (
        "Salado, V., Gaspar, T., Moreno-Maldonado, C., de Matos, M. G., & Rivera, F. (2024)."
    )
    assert check.search(printed_in_round_2) is not None
    assert check.search(printed_now) is None
