"""Number keys may contain digits; they live inside \csname.

Run 20261031_153334 produced 34 macros whose names carried digits from the JSON
key (XCoup7a508c). TeX reads a control sequence as ending before the first
digit, so the digits became text and the paper never compiled.

Phase 1b replaced per-leaf control sequences with one command, \val{<key>},
that looks the key up through \csname num@<key>\endcsname. Inside \csname any
character is allowed, so a key may keep its digits and underscores -- which is
the point, because the key is the artifact path and stripping it was what made
the old names unreadable. These tests pin the new contract and keep the old
failure from returning by the front door: no bare \newcommand{\name} may be
emitted for a number.
"""
from __future__ import annotations

import re

from src.numbers import check_macro_usage, inventory, render_macros

RESULTS = {
    "all_models": {"XCoup7a508c": {"v": 13.02}, "X1SEX": {"v": 1.2}},
    "n": 19240,
}


class TestKeys:
    def test_a_digit_in_a_json_key_is_kept_in_the_key(self) -> None:
        keys = [e.key for e in inventory(RESULTS, None)]
        assert any("XCoup7a508c" in key for key in keys)

    def test_keys_are_unique(self) -> None:
        entries = inventory(RESULTS, None)
        assert len({e.key for e in entries}) == len(entries)

    def test_a_key_carries_no_character_that_breaks_a_latex_argument(self) -> None:
        for entry in inventory(RESULTS, None):
            assert not re.search(r"[%#{}\\ ]", entry.key), entry.key

    def test_every_key_is_defined_through_csname(self) -> None:
        text = render_macros(inventory(RESULTS, None))
        assert not re.findall(r"\\newcommand\{\\", text)
        for entry in inventory(RESULTS, None):
            assert text.count("\\csname num@" + entry.key + "\\endcsname{") == 1

    def test_a_key_with_a_digit_gets_its_own_definition(self) -> None:
        text = render_macros(inventory(RESULTS, None))
        assert [
            line
            for line in text.splitlines()
            if "XCoup7a508c" in line and "csname" in line
        ]


class TestUsage:
    def test_an_unknown_key_is_reported(self) -> None:
        usage = check_macro_usage(r"\val{results.nope}", inventory(RESULTS, None))
        assert usage["unknown"] == ["results.nope"]

    def test_a_known_key_is_accepted(self) -> None:
        entries = inventory(RESULTS, None)
        usage = check_macro_usage("\\val{" + entries[0].key + "}", entries)
        assert usage["ok"] is True
