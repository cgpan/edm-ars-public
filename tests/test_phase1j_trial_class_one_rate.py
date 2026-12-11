"""The fix trial (2026-11-15): a class balance recorded as class_1 is printed
in the row of the sample it is provably a rate of.

Dev round 102's two papers print Table 1 with sizes only and the note "The
analysis did not record an outcome rate for these samples", beside a fixed
sentence that gives the outcome rate of the analytic sample; the falsifier
read the note as false. Both data reports hold the rate as
class_balance.class_1, a name the sample table did not read: on 2026-11-11
nothing said whose rate that leaf was. Since 2026-11-14
src.fact_position.balance_sample says whose it is by the report's own
arithmetic. Where it does, the table prints the rate in that sample's row;
where it does not, the table is what it was. The sizes and rates below are
the recorded runs'.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src import assembler, tables
from src import fact_position as fp
from src.fact_sheet import code_sentences
from src.numbers import inventory

OUTCOME = "ever attended any postsecondary institution by the end of February 2016"
NONE_RECORDED = (
    "The analysis did not record an outcome rate for these samples, so the table "
    "reports sample sizes only."
)
RATE_NOTE = "Outcome rate is the proportion of the row's sample with the outcome equal to one."
NO_SPLIT_RATE = "The analysis did not record a split-specific outcome rate."
MOVED = (
    "The outcome rate in the %s split row is the class balance recorded for the data, "
    "which is that split's rate and not the whole analytic sample's."
)
PROMISE = "the analytic sample, the training and evaluation splits, and the outcome rate"

# Dev round 102, x1mtheff_itr: the balance is the analytic sample's (10,801 of 13,925).
X1_102 = {
    "original_n": 23503,
    "analytic_n": 13925,
    "n_train": 11175,
    "n_test": 2750,
    "class_balance": {"class_0": 3124 / 13925, "class_1": 10801 / 13925},
}
# Dev round 102, ho_itr_apmath_college: the analytic sample's too (12,474 of 16,487).
HO_102 = {
    "original_n": 23503,
    "analytic_n": 16487,
    "n_train": 13281,
    "n_test": 3206,
    "class_balance": {"class_0": 4013 / 16487, "class_1": 12474 / 16487},
}
# Dev round 101, x1mtheff_itr: the training split's (10,415 of 13,850).
X1_101 = {
    "original_n": 23503,
    "analytic_n": 17335,
    "n_train": 13850,
    "n_test": 3485,
    "class_balance": {"class_0": 3435 / 13850, "class_1": 10415 / 13850},
}


def _table(report: dict, results: dict | None = None, family: str = "itr") -> dict:
    results = {"analytic_n": report["analytic_n"]} if results is None else results
    table = tables._build_sample_table(copy.deepcopy(results), copy.deepcopy(report), {}, family)
    assert table is not None
    return table


def _rows(table: dict) -> dict:
    return {row[0]: row[1:] for row in table["rows"]}


# --- whose rate it is ----------------------------------------------------------------------

def test_the_recorded_shapes_and_what_the_arithmetic_says() -> None:
    assert fp.balance_sample(X1_102) == "analytic" and fp.balance_sample(HO_102) == "analytic"
    assert fp.balance_sample(X1_101) == "train"
    assert tables._outcome_rate(X1_102) is None
    assert tables._class_one_judged(X1_102) == (10801 / 13925, "analytic")
    assert tables._class_one_judged(HO_102) == (12474 / 16487, "analytic")
    assert tables._class_one_judged(X1_101) == (10415 / 13850, "train")


# --- the analytic sample's rate ------------------------------------------------------------

def test_round_102s_tables_print_the_rate_beside_the_analytic_sample() -> None:
    table = _table(X1_102)
    assert table["header"] == ["Sample", "n", "Outcome rate"]
    assert table["column_kinds"] == ["text", "count", "proportion"]
    assert _rows(table) == {
        "Analytic sample": ["13{,}925", ".776"],
        "Training split": ["11{,}175", "--"],
        "Test split": ["2{,}750", "--"],
    }
    assert table["notes"] == [RATE_NOTE, NO_SPLIT_RATE]
    assert NONE_RECORDED not in table["notes"]
    results = {"analytic_n": 16487, "positivity_diagnostics": {"n_after_trim": 9946}}
    table = _table(HO_102, results)
    assert _rows(table) == {
        "Analytic sample": ["16{,}487", ".757"],
        "Training split": ["13{,}281", "--"],
        "Test split": ["3{,}206", "--"],
        "Retained after trimming": ["9{,}946", "--"],
    }
    assert table["notes"] == [RATE_NOTE, NO_SPLIT_RATE]


def test_the_table_and_the_fixed_sentence_now_say_the_same() -> None:
    results = {"analytic_n": 13925, "estimand": "ATT", "participant_flow": {"task_type": "causal_itr", "stages": {}}}
    entries = inventory(copy.deepcopy(results), copy.deepcopy(X1_102))
    sentences = code_sentences(copy.deepcopy(results), copy.deepcopy(X1_102), entries, OUTCOME)
    assert "In the analytic sample the outcome rate" in sentences["outcome_rate"]
    assert "data_report.class_balance.class_1" in sentences["outcome_rate"]
    assert _rows(_table(X1_102, results))["Analytic sample"] == ["13{,}925", ".776"]


def test_the_rate_is_printed_when_the_analysis_recorded_no_n_of_its_own() -> None:
    assert _rows(_table(X1_102, {}))["Analytic sample"] == ["13{,}925", ".776"]
    assert _rows(_table(X1_102, {"analytic_n": 13925.0}))["Analytic sample"][1] == ".776"


@pytest.mark.parametrize("own_n", [10560, 13924, "13925", 13925.5, True])
def test_the_rate_is_not_printed_beside_another_n(own_n) -> None:
    # Dev round 101's ho_itr shape: the analysis kept another sample than the
    # data report's, so the first row's n is not the sample the rate is of.
    # An n that is no whole number cannot be shown to be the same sample.
    table = _table(X1_102, {"analytic_n": own_n})
    assert table["header"] == ["Sample", "n"]
    assert NONE_RECORDED in table["notes"]


# --- a split's rate ------------------------------------------------------------------------

def test_round_101s_table_prints_the_rate_in_the_training_splits_row() -> None:
    table = _table(X1_101)
    assert _rows(table) == {
        "Analytic sample": ["17{,}335", "--"],
        "Training split": ["13{,}850", ".752"],
        "Test split": ["3{,}485", "--"],
    }
    assert table["notes"] == [RATE_NOTE, MOVED % "Training"]


def test_a_test_splits_rate_goes_into_the_test_splits_row_also_beside_another_n() -> None:
    # Round 2's ho_itr shape: the balance is the test split's (2,823 of 3,686)
    # and the analysis kept 10,267 of the data report's 17,335.
    report = {
        "analytic_n": 17335, "n_train": 13649, "n_test": 3686,
        "class_balance": {"class_0": 863 / 3686, "class_1": 2823 / 3686, "n_0": 863, "n_1": 2823},
    }
    assert tables._class_one_judged(report) == (2823 / 3686, "test")
    table = _table(report, {"analytic_n": 10267})
    rows = _rows(table)
    assert rows["Analytic sample"] == ["10{,}267", "--"]
    assert rows["Training split"] == ["13{,}649", "--"]
    assert rows["Test split"] == ["3{,}686", ".766"]
    assert MOVED % "Test" in table["notes"]
    assert any(note.startswith("The sizes in the training-split and test-split rows") for note in table["notes"])


def test_a_splits_rate_is_never_printed_in_the_first_row() -> None:
    # A prediction run's shape: the analysis recorded a rate for each split.
    # A rate under "1" stays in the first row there, as before
    # (tests/test_phase1j_trial_balance_sample.py); one under class_1 was
    # never printed there and is not now.
    results = {
        "analytic_n": 17335,
        "imbalance_handling": {"models": {"m": {"n_positive": 10415, "n_negative": 3435}}},
        "calibration": {"base_rate": 0.7599},
    }
    table = _table(X1_101, results, family="pred")
    assert _rows(table) == {
        "Analytic sample": ["17{,}335", "--"],
        "Training split": ["13{,}850", ".752"],
        "Test split": ["3{,}485", ".760"],
    }
    assert table["caption"] == "Sample and Outcome Rate"
    notes = " ".join(table["notes"])
    assert "is the class balance recorded for the data" not in notes
    assert "the training-split class counts; the test-partition base rate" in notes


def test_a_prediction_table_gets_the_analytic_samples_rate_in_its_first_row() -> None:
    # A prediction run whose analysis recorded a rate for each split, and whose
    # data report holds the analytic sample's rate as class_1: the first row
    # had no rate, and has it now. The two split rows are the analysis's own.
    results = {
        "analytic_n": 13925,
        "imbalance_handling": {"models": {"m": {"n_positive": 8700, "n_negative": 2475}}},
        "calibration": {"base_rate": 0.7640},
    }
    table = _table(X1_102, results, family="pred")
    assert table["caption"] == "Sample and Outcome Rate"
    assert _rows(table) == {
        "Analytic sample": ["13{,}925", ".776"],
        "Training split": ["11{,}175", ".779"],
        "Test split": ["2{,}750", ".764"],
    }
    notes = " ".join(table["notes"])
    assert "the analytic-sample class balance; the training-split class counts; the test-partition base rate" in notes
    assert "is the class balance recorded for the data" not in notes


def test_a_rate_that_fits_the_analytic_sample_and_a_split_is_not_printed() -> None:
    # The review's case: a test split of exactly a fifth of the sample. The
    # test split's rate, 2,119 of 2,785, is 10,595 of 13,925 as well, and
    # balance_sample gives it to the analytic sample "as before". Nothing says
    # which it is, so the table prints none.
    report = {
        "analytic_n": 13925, "n_train": 11140, "n_test": 2785,
        "class_balance": {"class_0": 666 / 2785, "class_1": 2119 / 2785},
    }
    assert fp.balance_sample(report) == "analytic"
    assert tables._fits_a_split_too(report, 2119 / 2785) is True
    assert tables._class_one_judged(report) == (None, "")
    table = _table(report)
    assert table["header"] == ["Sample", "n"]
    assert table["notes"] == [NONE_RECORDED]
    # Round 102's rate fits its analytic sample only.
    assert tables._fits_a_split_too(X1_102, 10801 / 13925) is False
    assert tables._fits_a_split_too(HO_102, 12474 / 16487) is False
    # Sizes that are no whole numbers are no sizes.
    assert tables._fits_a_split_too({"n_train": "11140", "n_test": None}, 0.5) is False


def test_a_report_the_host_enriched_with_another_samples_counts_is_as_before() -> None:
    """A limit, kept: on a first-pass report the host adds the test split's two
    counts beside the Data Engineer's rate (src.derived_metrics.enrich_artifacts),
    and balance_sample then gives no verdict on the rate. The table has sizes
    only there, as before this fix."""
    report = copy.deepcopy(X1_102)
    report["class_balance"] = {"class_0": 3124 / 13925, "class_1": 10801 / 13925, "n_0": 640, "n_1": 2110}
    assert fp.balance_sample(report) == ""
    assert _table(report)["notes"] == [NONE_RECORDED]


# --- where nothing is certain, nothing changes ---------------------------------------------

@pytest.mark.parametrize(
    "balance",
    [
        {"class_0": 0.224, "class_1": 0.776},                          # rounded
        {"class_0": 0.22434, "class_1": 0.77566},                      # rounded to five
        {"class_1": 10801 / 13925 + 3e-6},                             # fits no size
        {"class_1": "0.7756552962298026"},                             # no number
        {"class_1": True},
        {"class_1": 1.7756552962298026},
        {"class_1": None},
        {"n_1": 10801, "n_0": 3124},                                   # counts, no rate
        {"class_1": 10801 / 13925, "n_1": 2100, "n_0": 650},           # counts of another sample
    ],
)
def test_a_rate_whose_sample_is_not_certain_is_not_printed(balance: dict) -> None:
    report = copy.deepcopy(X1_102)
    report["class_balance"] = balance
    assert tables._class_one_judged(report) == (None, "")
    table = _table(report)
    assert table["header"] == ["Sample", "n"]
    assert table["notes"] == [NONE_RECORDED]


def test_a_rate_the_table_already_read_is_not_this_rules() -> None:
    report = copy.deepcopy(X1_102)
    report["class_balance"] = {"0": 3124 / 13925, "1": 10801 / 13925}
    assert tables._class_one_judged(report) == (None, "")
    assert _rows(_table(report))["Analytic sample"] == ["13{,}925", ".776"]
    # Both names: the one the table always read decides, as before.
    report["class_balance"] = {"1": 0.5, "class_1": 10801 / 13925}
    assert tables._class_one_judged(report) == (None, "")
    assert _rows(_table(report))["Analytic sample"] == ["13{,}925", ".500"]
    report["class_balance"] = {"positive": 0.5, "class_1": 10801 / 13925}
    assert tables._class_one_judged(report) == (None, "")
    assert _rows(_table(report))["Analytic sample"] == ["13{,}925", ".500"]


def test_no_balance_and_no_report_are_as_before() -> None:
    report = copy.deepcopy(X1_102)
    report.pop("class_balance")
    assert tables._class_one_judged(report) == (None, "")
    assert _table(report)["notes"] == [NONE_RECORDED]
    assert tables._class_one_judged({}) == (None, "")
    assert tables._class_one_judged({"class_balance": 0.77}) == (None, "")


# --- the sentence above the table ----------------------------------------------------------

def test_the_table_is_introduced_for_what_it_now_holds(tmp_path: Path) -> None:
    """Through the production writer: the record has the rate column, and the
    sentence that introduces the table names the rate, which it now holds."""
    spec = {"task_type": "causal_itr", "required_displays": [
        {"id": "itr_tab1_sample", "kind": "table", "title": "Sample and Evaluation Split", "required": True}]}
    tables.write_apa_tables(spec, {"analytic_n": 13925}, str(tmp_path), data_report=copy.deepcopy(X1_102))
    record = json.loads((tmp_path / "tables" / "itr_tab1_sample.json").read_text(encoding="utf-8"))
    assert record["header"] == ["Sample", "n", "Outcome rate"]
    assert tables.sizes_only_citation("itr_tab1_sample", record) is None
    entries = assembler.table_display_entries(str(tmp_path), required_ids=["itr_tab1_sample"], plan={})
    sentence = assembler._display_citation_sentence(entries[0])
    assert sentence == "Table~\\ref{tab:itr_tab1_sample} reports " + PROMISE + "."
    tex = (tmp_path / "tables" / "itr_tab1_sample.tex").read_text(encoding="utf-8")
    assert ".776" in tex and "did not record an outcome rate" not in tex
