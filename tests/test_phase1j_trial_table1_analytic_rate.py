"""2026-11-17: Table 1's analytic row prints the analytic sample's own outcome rate.

Where the data report's class balance is a split's rate by its own arithmetic
and the analysis recorded a rate for each split, the analytic row kept the
balance, so that the row had a rate. In dev round 105 both prediction papers
printed the training split's rate beside the analytic sample's size:

* paired_prediction_dropout_v1: "Analytic sample 17,335 .043", where .043 is
  599 of the training split's 13,974 and the two splits together hold 599 and
  163 of 17,335, or .044 (one falsifier read graded the row an error);
* ho_pred_college_application: .869 beside 16,835, where the two splits hold
  11,594 and 3,063 of 16,835, or .871.

The values below are those two runs' own (data_report.json, results.json).
The analytic sample's rate is counted from the two splits' recorded counts
and is never a guess: each count must be its split's own, and where the rate
cannot be counted the row is what it was.

A first cut accepted any recorded split rate that made a whole number of its
split. Its review showed that this is necessary and not sufficient: training
counts after resampling, a rounded test rate and a calibration record of half
the test rows all passed. Those cases are pinned below as not counted.

The rule acts in one branch only: the data report's balance is recorded under
"1", is a split's rate by its own arithmetic, and that split's row holds a
rate the analysis recorded. A balance recorded as class_1 and a rounded
balance are other branches, and are pinned below as what they were. The
builder is shared with the treatment-rule Table 1; the rule is the same there.
"""
from __future__ import annotations

import copy

import pytest

from src.tables import _analytic_rate_from_splits, _analytic_row_rate, _build_sample_table

PAIRED_REPORT = {
    "analytic_n": 17335, "n_train": 13974, "n_test": 3361,
    "class_balance": {"0": 0.9571346786889938, "1": 0.042865321311006156},
}
PAIRED_RESULTS = {
    "analytic_n": 17335,
    "imbalance_handling": {"models": {"XGBoost": {"n_positive": 599, "n_negative": 13375}}},
    "calibration": {"base_rate": 0.04849747099077655, "n": 3361},
}
HO_PRED_REPORT = {
    "analytic_n": 16835, "n_train": 13345, "n_test": 3490,
    "class_balance": {"1": 0.8687898089171975, "0": 0.13121019108280255},
}
HO_PRED_RESULTS = {
    "imbalance_handling": {"models": {"LogisticRegression": {"n_positive": 11594, "n_negative": 1751}}},
    "calibration": {"base_rate": 0.877650429799427, "n": 3490},
}


def _rows(results, report):
    table = _build_sample_table(results, report, {}, "prediction")
    return {row[0]: row[1:] for row in table["rows"]}, table


def test_round_105s_two_prediction_tables_print_the_analytic_samples_own_rate():
    assert _analytic_row_rate(PAIRED_RESULTS, PAIRED_REPORT) == 762 / 17335
    rows, table = _rows(PAIRED_RESULTS, PAIRED_REPORT)
    assert rows["Analytic sample"] == ["17{,}335", ".044"]
    assert rows["Training split"] == ["13{,}974", ".043"]
    assert rows["Test split"] == ["3{,}361", ".048"]
    assert _analytic_row_rate(HO_PRED_RESULTS, HO_PRED_REPORT) == 14657 / 16835
    rows, _ = _rows(HO_PRED_RESULTS, HO_PRED_REPORT)
    assert rows["Analytic sample"] == ["16{,}835", ".871"]
    assert rows["Training split"] == ["13{,}345", ".869"]
    assert rows["Test split"] == ["3{,}490", ".878"]


def test_the_note_says_where_the_rows_rate_comes_from():
    _, table = _rows(PAIRED_RESULTS, PAIRED_REPORT)
    note = " ".join(table["notes"])
    assert "the analytic sample's rate from the two splits' counts together" in note
    assert "the analytic-sample class balance" not in note
    assert "the training-split class counts; the test-partition base rate" in note


def test_it_is_counted_and_never_guessed():
    # The analytic sample is not the two splits together.
    assert _analytic_rate_from_splits(PAIRED_RESULTS, dict(PAIRED_REPORT, n_test=3360)) is None
    # A split without a recorded rate.
    results = copy.deepcopy(PAIRED_RESULTS)
    del results["calibration"]
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None
    # A size that is no whole number, or absent (the row's size is the analysis's own when it records one).
    assert _analytic_rate_from_splits(PAIRED_RESULTS, dict(PAIRED_REPORT, n_train=None)) is None
    assert _analytic_rate_from_splits(dict(PAIRED_RESULTS, analytic_n=17335.5), PAIRED_REPORT) is None
    assert _analytic_rate_from_splits(dict(PAIRED_RESULTS, analytic_n=17000), PAIRED_REPORT) is None
    # A rate outside 0 to 1.
    results = copy.deepcopy(PAIRED_RESULTS)
    results["calibration"]["base_rate"] = 1.5
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None


def test_training_counts_after_resampling_are_not_the_training_splits():
    # The review's first case: counts of a resampled training set (13,375 and 13,375) beside a
    # training split of 13,974. Their sum is not the split's size, so nothing is counted from them.
    results = copy.deepcopy(PAIRED_RESULTS)
    results["imbalance_handling"]["models"] = {"XGBoost": {"n_positive": 13375, "n_negative": 13375}}
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None
    results["imbalance_handling"]["models"] = {"XGBoost": {"n_positive": 6687, "n_negative": 13375}}
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None
    # The row is then what it was: the kept balance.
    assert _analytic_row_rate(results, PAIRED_REPORT) == PAIRED_REPORT["class_balance"]["1"]


def test_a_rounded_test_rate_is_not_a_count_even_when_it_makes_a_whole_number():
    # The review's second case: .05 of 3,400 is 170 exactly, and .0485 of 4,000 is 194.
    for rate, n_test in ((0.05, 3400), (0.0485, 4000)):
        results = copy.deepcopy(PAIRED_RESULTS)
        results["calibration"] = {"base_rate": rate, "n": n_test}
        report = dict(PAIRED_REPORT, n_test=n_test, analytic_n=13974 + n_test)
        results["analytic_n"] = 13974 + n_test
        assert round(rate * n_test) / n_test == rate
        assert _analytic_rate_from_splits(results, report) is None


def test_a_calibration_record_of_other_rows_or_of_no_stated_rows_is_not_the_test_splits():
    # The review's third case: the calibration record says it is of 1,680 rows; the test split has 3,361.
    results = copy.deepcopy(PAIRED_RESULTS)
    results["calibration"]["n"] = 1680
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None
    # Its second look: a record that does not say how many rows it is of.
    del results["calibration"]["n"]
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None
    results["calibration"]["n"] = 3361
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) == 762 / 17335


def test_a_pair_with_the_right_sum_and_the_wrong_positives_is_not_counted():
    # The second look's first case: the two classes exchanged (13,375 and 599 still add up to 13,974),
    # and a pair that adds up but is not the balance's (650 and 13,324).
    for positive, negative in ((13375, 599), (650, 13324)):
        results = copy.deepcopy(PAIRED_RESULTS)
        results["imbalance_handling"]["models"] = {"XGBoost": {"n_positive": positive, "n_negative": negative}}
        assert positive + negative == 13974
        assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None
        assert _analytic_row_rate(results, PAIRED_REPORT) == PAIRED_REPORT["class_balance"]["1"]


def test_a_rate_of_another_number_type_is_judged_by_its_value():
    # The second look's second case: a numpy scalar's repr is "np.float64(0.05)", which looked like many
    # decimals. The stand-in below prints the same way.
    class Scalar(float):
        def __repr__(self):
            return "np.float64(" + float.__repr__(self) + ")"

    results = copy.deepcopy(PAIRED_RESULTS)
    results["calibration"] = {"base_rate": Scalar(0.05), "n": 3400}
    results["analytic_n"] = 13974 + 3400
    report = dict(PAIRED_REPORT, n_test=3400, analytic_n=13974 + 3400)
    assert _analytic_rate_from_splits(results, report) is None
    # A true rate of that type is counted like a plain one.
    results = copy.deepcopy(PAIRED_RESULTS)
    results["calibration"]["base_rate"] = Scalar(0.04849747099077655)
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) == 762 / 17335


def test_a_model_rows_own_count_of_the_test_split_is_taken_first():
    results = copy.deepcopy(PAIRED_RESULTS)
    results["all_models"] = {"XGBoost": {"auc": 0.8, "n_positive_true": 163, "n_test": 3361}}
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) == 762 / 17335
    # A model row of another number of rows is not the test split's.
    results["all_models"] = {"XGBoost": {"auc": 0.8, "n_positive_true": 80, "n_test": 1680}}
    del results["calibration"]
    assert _analytic_rate_from_splits(results, PAIRED_REPORT) is None


def test_the_other_branches_are_what_they_were():
    # A balance recorded as class_1 that is the training split's: the analytic row has no rate,
    # before and after (rounds 2 and 91 have this shape), though the same counts could give one.
    report = dict(PAIRED_REPORT, class_balance={"class_0": 0.9571346786889938, "class_1": 0.042865321311006156})
    assert _analytic_row_rate(PAIRED_RESULTS, report) is None
    rows, _ = _rows(PAIRED_RESULTS, report)
    assert rows["Analytic sample"] == ["17{,}335", "--"]
    # A rounded balance is of no known sample and is printed in the analytic row, as before.
    report = dict(PAIRED_REPORT, class_balance={"1": 0.0429, "0": 0.9571})
    rows, table = _rows(PAIRED_RESULTS, report)
    assert rows["Analytic sample"] == ["17{,}335", ".043"]
    assert "the analytic-sample class balance" in " ".join(table["notes"])


@pytest.mark.parametrize("change", ["rounded_test_rate", "sizes_do_not_add_up"])
def test_where_it_cannot_be_counted_the_row_is_what_it_was(change):
    results, report = copy.deepcopy(PAIRED_RESULTS), copy.deepcopy(PAIRED_REPORT)
    if change == "rounded_test_rate":
        results["calibration"]["base_rate"] = 0.0485
    else:
        report["n_test"] = 3360
    assert _analytic_row_rate(results, report) == report["class_balance"]["1"]
    rows, table = _rows(results, report)
    assert rows["Analytic sample"] == ["17{,}335", ".043"]
    assert "the analytic-sample class balance" in " ".join(table["notes"])


def test_a_balance_that_is_the_analytic_samples_own_is_printed_as_before():
    # 762 of 17,335: the balance is the analytic sample's by its own arithmetic; no split's rate
    # is in this row and nothing is counted in its place.
    report = dict(PAIRED_REPORT, class_balance={"1": 762 / 17335, "0": 1 - 762 / 17335})
    assert _analytic_row_rate(PAIRED_RESULTS, report) == 762 / 17335
    rows, table = _rows(PAIRED_RESULTS, report)
    assert rows["Analytic sample"] == ["17{,}335", ".044"]
    assert "the analytic-sample class balance" in " ".join(table["notes"])
