"""2026-11-17: the collinearity guard reads an indicator column written as True/False.

pandas writes a bool column to a CSV as the words True and False. The guard
read a cell that is no number as 0, so every such column was a column of
zeros to it. In dev round 103 it dropped all sixteen sex, race, locale and
school-control indicators of ho_itr_apmath_college as "constant column"
(collinearity_report.json: 35 columns in, 19 out). The words are 1 and 0 now;
a column that really is constant is dropped as before.
"""
from __future__ import annotations

import csv
from pathlib import Path

from src import collinearity
from src.collinearity import analyse, check_and_repair


def _rows(as_words: bool) -> tuple[list[str], list[dict[str, str]]]:
    columns = ["treat", "score", "sex_female", "race_a", "race_b", "never"]
    rows = []
    for index in range(60):
        female = index % 2 == 0
        race_a = index % 5 == 0
        race_b = index % 7 == 3

        def cell(flag: bool) -> str:
            return str(flag) if as_words else ("1" if flag else "0")

        rows.append({
            "treat": "1" if index % 3 == 0 else "0",
            "score": str(round(50 + (index * 37 % 23) * 0.9 - index * 0.11, 3)),
            "sex_female": cell(female),
            "race_a": cell(race_a),
            "race_b": cell(race_b),
            "never": cell(False),
        })
    return columns, rows


def test_a_cell_is_read_as_before_except_the_two_words():
    assert collinearity._cell_number("1.5") == 1.5
    assert collinearity._cell_number("") == 0.0 and collinearity._cell_number(None) == 0.0
    assert collinearity._cell_number("True") == 1.0 and collinearity._cell_number("False") == 0.0
    assert collinearity._cell_number(" true ") == 1.0 and collinearity._cell_number("FALSE") == 0.0
    assert collinearity._cell_number(True) == 1.0 and collinearity._cell_number(False) == 0.0
    # Anything else that is no number is still 0: a level name is not an indicator.
    assert collinearity._cell_number("Female") == 0.0 and collinearity._cell_number("yes") == 0.0


def test_a_cell_that_refuses_a_comparison_is_zero_as_it_was():
    class Refuses:
        def __eq__(self, other):
            raise TypeError("boolean value of NA is ambiguous")

        def __float__(self):
            raise TypeError("no number")

    assert collinearity._cell_number(Refuses()) == 0.0


def test_indicators_written_as_words_are_judged_like_the_same_indicators_written_as_digits():
    columns, digits = _rows(as_words=False)
    _, words = _rows(as_words=True)
    keep_digits, report_digits = analyse(digits, columns)
    keep_words, report_words = analyse(words, columns)
    assert keep_words == keep_digits == ["treat", "score", "sex_female", "race_a", "race_b"]
    assert report_words.dropped == report_digits.dropped
    assert [(item["column"], item["reason"]) for item in report_words.dropped] == [("never", "constant column")]


def test_the_guard_keeps_them_on_disk(tmp_path: Path):
    columns, rows = _rows(as_words=True)
    for name in ("train_X.csv", "test_X.csv"):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    report = check_and_repair(str(tmp_path))
    assert report is not None
    assert [item["column"] for item in report.dropped] == ["never"]
    with open(tmp_path / "train_X.csv", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
        first = next(csv.reader(handle))
    assert header == ["treat", "score", "sex_female", "race_a", "race_b"]
    # The guard removes columns; it does not rewrite a kept cell.
    assert first[2] == "True"


def test_a_pair_of_complementary_indicators_loses_one_of_the_two_as_it_does_in_digits():
    # Round 103's shape: sex as two indicators, each the other's complement. Read as zeros, both
    # went as "constant column"; read as numbers, the pair rule takes one, whichever way the cells
    # are spelled.
    def frame(as_words: bool):
        columns, rows = _rows(as_words)
        for row in rows:
            female = row["sex_female"] in ("True", "1")
            row["sex_male"] = (str(not female) if as_words else ("0" if female else "1"))
        return columns[:3] + ["sex_male"] + columns[3:], rows

    columns, digits = frame(as_words=False)
    _, words = frame(as_words=True)
    keep_digits, report_digits = analyse(digits, columns)
    keep_words, report_words = analyse(words, columns)
    assert keep_words == keep_digits
    assert report_words.dropped == report_digits.dropped
    reasons = {item["column"]: item["reason"] for item in report_words.dropped}
    assert reasons == {"never": "constant column", "sex_female": "|r| with sex_male"}
    assert "sex_male" in keep_words and "sex_female" not in keep_words


def test_the_reference_coding_reader_reads_the_words_too():
    _, rows = _rows(as_words=True)
    values = collinearity._float_column(rows, "sex_female")
    assert sorted(set(values.tolist())) == [0.0, 1.0]
    assert collinearity._float_column(rows, "never").tolist() == [0.0] * 60
