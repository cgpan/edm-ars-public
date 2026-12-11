"""The fix trial (2026-11-14, after run 11): the data report's class balance is
printed for the sample it is a rate of.

The Data Engineer's contract does not fix the sample of the balance. Of the 30
recorded 1j runs with a balance, its rate is a whole number of students of the
analytic sample in 14, of the training split in 7 and of the test split in 4.
The host printed every one as the analytic sample's. Dev round 100's
x1mtheff_itr: "Analytic sample 15,518 .761", where .761 is the rate of the
2,941 students of the test split and the analytic sample's is .762. The sizes
and rates below are that run's and its sister cell's.
"""
from __future__ import annotations

import copy

import pytest

from src import fact_position as fp
from src import tables
from src.fact_sheet import code_sentences
from src.numbers import inventory, verified_numbers_block

LABELS = {"X1SEX": "Student's sex"}
OUTCOME = "ever attended any postsecondary institution by the end of February 2016"
# Dev round 100, x1mtheff_itr: the balance is the test split's (2,237 of 2,941).
X1_REPORT = {
    "original_n": 23503,
    "analytic_n": 15518,
    "n_train": 12577,
    "n_test": 2941,
    "class_balance": {"1": 0.7606256375382523, "0": 0.2393743624617477},
    "class_balance_full_analytic": {"1": 0.7619538600335095, "0": 0.23804613996649052},
    "class_balance_test_split": {"1": 0.7606256375382523, "0": 0.2393743624617477},
    "treatment_variable": "X1MTHEFF",
}
# Dev round 100, ho_itr_apmath_college: the balance is the analytic sample's (13,054 of 17,335).
HO_REPORT = {
    "original_n": 23503,
    "analytic_n": 17335,
    "n_train": 13964,
    "n_test": 3371,
    "class_balance": {"1": 13054 / 17335, "0": 4281 / 17335},
    "treatment_variable": "X3TCREDAPMTH",
}
RESULTS = {"analytic_n": 15518, "estimand": "ATE", "participant_flow": {"task_type": "causal_itr", "stages": {}}}
MOVED = (
    "The outcome rate in the %s split row is the class balance recorded for the data, "
    "which is that split's rate and not the whole analytic sample's."
)


def _train_report(shape: str = "1") -> dict:
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {shape: 9500 / 12577, shape.replace("1", "0"): 3077 / 12577}
    return report


def test_round_100s_two_balances() -> None:
    assert round(0.7606256375382523 * 2941) == 2237
    assert fp.balance_sample(X1_REPORT) == "test"
    assert fp.balance_sample(HO_REPORT) == "analytic"
    assert fp.balance_sample(_train_report()) == "train"
    assert fp.balance_sample(_train_report("class_1")) == "train"


@pytest.mark.parametrize("rate", [0.761, 0.7606, 0.76063, 0.75, 0.5])
def test_a_rounded_rate_says_nothing(rate: float) -> None:
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"1": rate, "0": 1 - rate}
    assert fp.balance_sample(report) == ""


@pytest.mark.parametrize("rate", [0, 1, 0.0, 1.0, True, "0.7606256375382523", None, float("nan"), 1.7606256375382523])
def test_what_is_not_a_rate_says_nothing(rate) -> None:
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"1": rate, "0": 0.2393743624617477}
    assert fp.balance_sample(report) == ""


@pytest.mark.parametrize("balance", [None, 0.76, "x", [], {}, {"0": 0.2393743624617477}, {"positive": 0.7606256375382523}])
def test_a_balance_without_a_class_one_rate_says_nothing(balance) -> None:
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = balance
    assert fp.balance_sample(report) == ""
    assert fp.balance_sample(None) == "" and fp.balance_sample({}) == ""


def test_a_rate_that_fits_no_size_or_two_splits_says_nothing() -> None:
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"1": 0.7606256375382523 + 3e-6, "0": 0.2393713624617477}
    assert fp.balance_sample(report) == ""
    # The same rate is a whole number of students of both splits: no verdict.
    report = copy.deepcopy(X1_REPORT)
    report["n_train"] = 2 * 2941
    report["analytic_n"] = 3 * 2941 + 1
    assert fp.balance_sample(report) == ""
    # The analytic sample comes first when the rate fits it too.
    report["analytic_n"] = 3 * 2941
    assert fp.balance_sample(report) == "analytic"


def test_sizes_that_are_not_whole_numbers_are_not_sizes() -> None:
    report = copy.deepcopy(X1_REPORT)
    report["n_test"] = 2941.0
    assert fp.balance_sample(report) == "test"
    for size in (2941.5, "2941", None, True, 0, -2941):
        report["n_test"] = size
        assert fp.balance_sample(report) == "", size


def test_two_class_counts_say_which_sample_by_their_sum() -> None:
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"class_1": 0.7606256375382523, "class_0": 0.2393743624617477, "n_1": 2237, "n_0": 704}
    assert fp.balance_sample(report) == "test"
    report["class_balance"] = {"n_1": 9500, "n_0": 3077}
    assert fp.balance_sample(report) == "train"
    report["class_balance"] = {"n_1": 11824, "n_0": 3694}
    assert fp.balance_sample(report) == "analytic"
    # Counts that add up to none of the three sizes say nothing, whatever the rate beside them.
    report["class_balance"] = {"1": 0.7606256375382523, "n_1": 2237, "n_0": 700}
    assert fp.balance_sample(report) == ""


@pytest.mark.parametrize("shape", ["1", "class_1"])
def test_counts_beside_a_rate_that_is_not_theirs_say_nothing(shape: str) -> None:
    # The host adds the test split's two counts beside a rate the Data
    # Engineer recorded, and keeps the recorded rate. Here the rate is the
    # analytic sample's (11,824 of 15,518) and the counts are the test
    # split's (2,237 and 704): the counts are no evidence about the rate.
    analytic_rate = 11824 / 15518
    zero = shape.replace("1", "0")
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {zero: 1 - analytic_rate, shape: analytic_rate, "n_0": 704, "n_1": 2237}
    assert fp.balance_sample(report) == ""
    report["class_balance"] = {zero: 1 - analytic_rate, shape: analytic_rate, "n_0": 3077, "n_1": 9500}
    assert fp.balance_sample(report) == ""
    # Nor do counts beside something that is no rate.
    for rate in ("0.76", True, 1, [0.76]):
        report["class_balance"] = {shape: rate, "n_0": 704, "n_1": 2237}
        assert fp.balance_sample(report) == "", rate
    # With the rate that is theirs, they say whose it is; alone, too.
    report["class_balance"] = {shape: 2237 / 2941, "n_0": 704, "n_1": 2237}
    assert fp.balance_sample(report) == "test"
    report["class_balance"] = {"n_0": 704, "n_1": 2237}
    assert fp.balance_sample(report) == "test"


def test_the_analytic_samples_rate_stays_in_its_row_beside_another_samples_counts() -> None:
    analytic_rate = 11824 / 15518
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"0": 1 - analytic_rate, "1": analytic_rate, "n_0": 3077, "n_1": 9500}
    rows = {row[0]: row[1:] for row in _table(report)["rows"]}
    assert rows["Analytic sample"] == ["15{,}518", ".762"]
    assert rows["Training split"] == ["12{,}577", "--"]
    entries = inventory(copy.deepcopy(RESULTS), copy.deepcopy(report))
    describes = fp.describes_overrides(entries, copy.deepcopy(RESULTS), copy.deepcopy(report))
    assert "data_report.class_balance.1" not in describes


def test_counts_that_fit_both_splits_say_nothing() -> None:
    report = copy.deepcopy(X1_REPORT)
    report["n_train"] = 2941
    report["analytic_n"] = 5882
    report["class_balance"] = {"n_1": 2237, "n_0": 704}
    assert fp.balance_sample(report) == ""
    # The analytic sample still comes first when the counts add up to it.
    report["class_balance"] = {"n_1": 4474, "n_0": 1408}
    assert fp.balance_sample(report) == "analytic"


# --- the sample table --------------------------------------------------------------------

def _table(report: dict, results: dict | None = None) -> dict:
    return tables._build_sample_table(copy.deepcopy(RESULTS if results is None else results), copy.deepcopy(report), LABELS, "itr")


def test_the_test_splits_rate_is_printed_in_the_test_splits_row() -> None:
    table = _table(X1_REPORT)
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows["Analytic sample"] == ["15{,}518", "--"]
    assert rows["Training split"] == ["12{,}577", "--"]
    assert rows["Test split"] == ["2{,}941", ".761"]
    assert MOVED % "Test" in table["notes"]
    notes = " ".join(table["notes"])
    # No count gave the moved rate, and the note says so of no rate.
    assert "computed from the recorded split class counts" not in notes
    assert "The analysis did not record a split-specific outcome rate." not in notes
    assert "the analytic-sample class balance" not in notes


def test_the_training_splits_rate_is_printed_in_the_training_splits_row() -> None:
    table = _table(_train_report())
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows["Analytic sample"] == ["15{,}518", "--"]
    assert rows["Training split"] == ["12{,}577", ".755"]
    assert rows["Test split"] == ["2{,}941", "--"]
    assert MOVED % "Training" in table["notes"]
    assert "computed from the recorded split class counts" not in " ".join(table["notes"])


def test_a_moved_rate_and_a_counted_rate_are_told_apart_in_the_notes() -> None:
    # The training split's rate from the analysis's own class counts, and the
    # test split's from the data report's balance: each note names its own.
    results = copy.deepcopy(RESULTS)
    results["imbalance_handling"] = {"models": {"m": {"n_positive": 9583, "n_negative": 2994}}}
    table = _table(X1_REPORT, results)
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows["Training split"] == ["12{,}577", ".762"]
    assert rows["Test split"] == ["2{,}941", ".761"]
    assert (
        "Split-specific outcome rates are computed from the recorded split class counts "
        "(the training-split class counts)."
    ) in table["notes"]
    assert MOVED % "Test" in table["notes"]


def test_the_analyses_own_rate_is_kept_when_it_records_another_sample() -> None:
    # Dev round 97's shape: the analysis kept 10,314 students and its own
    # nested data report gives their rate. That rate stays in the analytic
    # row whatever sample the data report's balance is a rate of.
    results = copy.deepcopy(RESULTS)
    results["analytic_n"] = 10314
    results["data_report"] = {"analytic_n": 10314, "class_balance": {"1": 0.868, "0": 0.132}}
    assert fp.balance_sample(X1_REPORT) == "test"
    rows = {row[0]: row[1:] for row in _table(X1_REPORT, results)["rows"]}
    assert rows["Analytic sample"] == ["10{,}314", ".868"]
    assert rows["Test split"] == ["2{,}941", ".761"]
    # Without a nested rate of its own the row has none, as before.
    results.pop("data_report")
    rows = {row[0]: row[1:] for row in _table(X1_REPORT, results)["rows"]}
    assert rows["Analytic sample"] == ["10{,}314", "--"]


def test_a_balance_of_the_analytic_sample_or_of_no_known_sample_is_printed_as_before() -> None:
    results = copy.deepcopy(RESULTS)
    results["analytic_n"] = 17335
    table = _table(HO_REPORT, results)
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows["Analytic sample"] == ["17{,}335", ".753"]
    assert rows["Test split"] == ["3{,}371", "--"]
    assert "The analysis did not record a split-specific outcome rate." in table["notes"]
    rounded = copy.deepcopy(X1_REPORT)
    rounded["class_balance"] = {"1": 0.761, "0": 0.239}
    rows = {row[0]: row[1:] for row in _table(rounded)["rows"]}
    assert rows["Analytic sample"] == ["15{,}518", ".761"]
    assert rows["Test split"] == ["2{,}941", "--"]


def test_where_the_splits_row_has_its_own_rate_nothing_is_moved_and_nothing_left_out() -> None:
    # The recorded prediction runs: the analysis records a rate for each
    # split, and tests/test_phase1g_tables.py holds that such a table gives a
    # rate in each of its three rows. The balance is moved only into a row
    # that has no rate; here the table is what it was.
    results = copy.deepcopy(RESULTS)
    results["calibration"] = {"base_rate": 0.7599}
    table = _table(X1_REPORT, results)
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows["Test split"] == ["2{,}941", ".760"]
    assert rows["Analytic sample"] == ["15{,}518", ".761"]
    assert "the test-partition base rate" in " ".join(table["notes"])
    assert "is the class balance recorded for the data" not in " ".join(table["notes"])
    # Round 1's ho_pred shape: the balance is the training split's, and the
    # analysis recorded both splits' rates.
    results["imbalance_handling"] = {"models": {"m": {"n_positive": 9500, "n_negative": 3077}}}
    table = _table(_train_report(), results)
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows == {"Analytic sample": ["15{,}518", ".755"], "Training split": ["12{,}577", ".755"],
                    "Test split": ["2{,}941", ".760"]}
    assert "is the class balance recorded for the data" not in " ".join(table["notes"])


def test_a_rate_under_another_name_is_not_moved_on_the_strength_of_counts_beside_it() -> None:
    # The table also reads a rate under "positive" or "event". balance_sample
    # does not judge that leaf: two counts of the test split beside it say
    # whose counts they are, not whose rate it is.
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"positive": 11824 / 15518, "n_1": 2237, "n_0": 704}
    assert fp.balance_sample(report) == "test" and fp.balance_rate(report) is None
    table = _table(report)
    rows = {row[0]: row[1:] for row in table["rows"]}
    assert rows["Analytic sample"] == ["15{,}518", ".762"]
    assert rows["Test split"] == ["2{,}941", "--"]
    assert "is the class balance recorded for the data" not in " ".join(table["notes"])
    # The judged leaf itself is moved, whatever else the balance holds.
    report["class_balance"] = {"1": 2237 / 2941, "positive": 0.5, "n_1": 2237, "n_0": 704}
    rows = {row[0]: row[1:] for row in _table(report)["rows"]}
    assert rows["Analytic sample"] == ["15{,}518", "--"] and rows["Test split"] == ["2{,}941", ".761"]


# --- the fixed sentence and the key table --------------------------------------------------

def test_the_fixed_sentence_is_not_written_of_a_splits_rate() -> None:
    def sentences(balance: dict) -> dict:
        report = copy.deepcopy(X1_REPORT)
        report["class_balance"] = balance
        entries = inventory(copy.deepcopy(RESULTS), copy.deepcopy(report))
        return code_sentences(copy.deepcopy(RESULTS), report, entries, OUTCOME)

    # The shape the sentence reads, with the analytic sample's own rate: written.
    whole = sentences({"class_1": 11824 / 15518, "class_0": 3694 / 15518})
    assert "this rate describes the whole analytic sample" in whole["outcome_rate"]
    # The same shape with a split's rate: not written.
    assert "outcome_rate" not in sentences({"class_1": 9500 / 12577, "class_0": 3077 / 12577})
    assert "outcome_rate" not in sentences({"class_1": 2237 / 2941, "class_0": 704 / 2941})
    whole = copy.deepcopy(HO_REPORT)
    whole["class_balance"] = {"class_1": 13054 / 17335, "class_0": 4281 / 17335}
    results = copy.deepcopy(RESULTS)
    results["analytic_n"] = 17335
    entries = inventory(results, whole)
    sentences = code_sentences(results, whole, entries, OUTCOME)
    assert "this rate describes the whole analytic sample" in sentences["outcome_rate"]


def test_the_key_table_says_whose_rate_it_is() -> None:
    results, report = copy.deepcopy(RESULTS), copy.deepcopy(X1_REPORT)
    entries = inventory(results, report)
    notes = fp.position_notes(entries, results, report)
    describes = fp.describes_overrides(entries, results, report)
    for leaf in ("1", "0"):
        key = "data_report.class_balance." + leaf
        assert notes[key].endswith("a figure of the test split, not of the whole analytic sample"), key
        assert describes[key] == "test split"
    # The report's other balances are other keys: nothing is said of them here.
    assert not any(key.startswith("data_report.class_balance_") for key in describes)
    block = verified_numbers_block(entries, notes=notes, describes=describes)
    row = next(line for line in block.splitlines() if line.startswith("| data_report.class_balance.1 |"))
    assert "| test split |" in row and "analytic sample" not in row.split("|")[6]


def test_the_key_table_is_unchanged_for_a_balance_of_the_analytic_sample() -> None:
    results = copy.deepcopy(RESULTS)
    results["analytic_n"] = 17335
    report = copy.deepcopy(HO_REPORT)
    entries = inventory(results, report)
    notes = fp.position_notes(entries, results, report)
    assert fp.describes_overrides(entries, results, report) == {}
    assert "split" not in notes["data_report.class_balance.1"]


def test_a_gap_and_a_split_are_both_said() -> None:
    # The analysis kept another sample than the data report's, and the balance is the test split's.
    results = copy.deepcopy(RESULTS)
    results["analytic_n"] = 10096
    report = copy.deepcopy(X1_REPORT)
    entries = inventory(results, report)
    notes = fp.position_notes(entries, results, report)
    describes = fp.describes_overrides(entries, results, report)
    assert describes["data_report.class_balance.1"] == "test split"
    assert describes["data_report.analytic_n"] == fp.REPORT_SAMPLE_WORDS
    assert "a figure of the test split" in notes["data_report.class_balance.1"]
    assert fp.GAP_NOTES["balance"] in notes["data_report.class_balance.1"]
