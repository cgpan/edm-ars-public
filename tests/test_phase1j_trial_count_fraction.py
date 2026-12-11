"""The fix trial (2026-11-14, after run 12): a key typed as a count by its name
is not printed as a count when its recorded value has a fractional part.

Dev round 101's ho_itr_apmath_college recorded the causal forest's average
effect on the overlap population as estimates.M5.ate_on_overlap = 0.114. The
name ends in "overlap", a count word, so the host typed it as a count, showed
the Writer "0 | count" and defined the paper's macro as 0; the paper printed
"an average effect of 0" twice (two of the falsifier's six errors). Round 2's
x1mtheff_itr had the same error. In the 47 recorded 1j runs 23 keys are of
this kind: 3 such averages, 14 interval bounds of a table's rows (typed by the
word "rows" above them, -0.18 shown as 0), 5 medians and one mean cluster size.
"""
from __future__ import annotations

import math
import re

import pytest

from src import numbers
from src.numbers import COUNT, GENERAL, P_VALUE, inventory, verified_numbers_block

RESULTS = {
    "analytic_n": 17335,
    "estimates": {
        "M5": {"ate_on_overlap": 0.11375976417261248, "n": 10560, "n_overlap": 10560.0},
        "M1": {"att": 0.0366, "n": 17335.0000000001, "df": 123.4, "n_effective": 1234.56, "n_weighted": 1523.7},
    },
    "table1_brr": {"rows": [{"ci_lower": -0.1774671886792545, "ci_upper": -0.10992709868320591, "n": 100}]},
    "icc": {"k_bar": 14.95563348509085, "median_cluster_size": 10.0, "k": 15},
    "measurement_results": {"P1_ctt": {"pair_n": {"median": 18905.5, "min": 18000}}},
    "tuning": {"max_depth": 5.0, "n_folds": 5},
}
REPORT = {"analytic_n": 17335, "original_n": 23503}
KEY = "results.estimates.M5.ate_on_overlap"


def _entries() -> dict:
    return {entry.key: entry for entry in inventory(RESULTS, REPORT)}


def test_round_101s_forest_average_is_not_shown_as_zero() -> None:
    entry = _entries()[KEY]
    assert numbers.classify(entry.key) == COUNT          # the name alone still says count
    assert entry.kind == GENERAL and entry.rendered == "0.11"
    block = verified_numbers_block(list(_entries().values()))
    row = next(line for line in block.splitlines() if line.startswith("| " + KEY + " |"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[2] == "0.11" and cells[3] == "general"


@pytest.mark.parametrize(
    "key, rendered",
    [
        ("results.table1_brr.rows.0.ci_lower", numbers.MINUS + "0.18"),
        ("results.table1_brr.rows.0.ci_upper", numbers.MINUS + "0.11"),
        ("results.icc.k_bar", "14.96"),
        ("results.measurement_results.P1_ctt.pair_n.median", "18905.50"),
        ("results.estimates.M1.df", "123.40"),
    ],
)
def test_a_fraction_under_a_count_name_is_printed_as_the_fraction_it_is(key: str, rendered: str) -> None:
    entry = _entries()[key]
    assert entry.kind == GENERAL and entry.rendered == rendered


@pytest.mark.parametrize(
    "key, rendered",
    [
        ("results.analytic_n", "17{,}335"),
        ("results.estimates.M5.n", "10{,}560"),
        ("results.estimates.M5.n_overlap", "10{,}560"),          # a whole number under the same count word
        ("results.estimates.M1.n", "17{,}335"),                  # float noise is not a fraction
        ("results.icc.median_cluster_size", "10"),
        ("results.icc.k", "15"),
        ("results.measurement_results.P1_ctt.pair_n.min", "18{,}000"),
        ("results.tuning.max_depth", "5"),
        ("results.tuning.n_folds", "5"),
        ("results.table1_brr.rows.0.n", "100"),
        ("data_report.original_n", "23{,}503"),
        # A sample size stays a count whatever its value: a weighted or an
        # effective n is cited as "n = ...", and a general number bound that
        # way would be read as a statistic taken for a count.
        ("results.estimates.M1.n_effective", "1{,}235"),
        ("results.estimates.M1.n_weighted", "1{,}524"),
    ],
)
def test_a_whole_number_or_a_sample_size_under_a_count_name_stays_a_count(key: str, rendered: str) -> None:
    entry = _entries()[key]
    assert entry.kind == COUNT and entry.rendered == rendered


@pytest.mark.parametrize(
    "value, kind",
    [
        (0.11375976417261248, GENERAL), (-0.1774671886792545, GENERAL), (18905.5, GENERAL),
        (0.004, GENERAL), (-0.004, GENERAL), (0.0004, GENERAL), (5.3, GENERAL), (5.01, GENERAL), (4.99, GENERAL),
        (0.5, GENERAL), (-3.5, GENERAL), (1234567.25, GENERAL),
        (17335.0, COUNT), (17335, COUNT), (0.0, COUNT), (0, COUNT), (-3.0, COUNT),
        (17335.0000000001, COUNT), (17334.9999999999, COUNT),
        # The general rendering of these is a whole number with zeros behind
        # it ("5.00", "100.00", "0.00"): they stay counts.
        (5.004, COUNT), (4.996, COUNT), (99.999, COUNT), (4e-6, COUNT), (1e-5, COUNT), (-5e-7, COUNT),
        (None, COUNT), (True, COUNT), ("0.5", COUNT), (float("nan"), COUNT), (float("inf"), COUNT),
    ],
)
def test_only_a_fraction_that_would_print_overrules_the_count_name(value, kind: str) -> None:
    assert numbers._value_aware_kind_from_value(KEY, COUNT, value) == kind


def test_no_count_is_turned_into_a_number_that_prints_as_a_whole_number_with_decimals() -> None:
    # The number audit calls "5.00 students" a count printed with decimals.
    # Whatever this rule turns from a count into a general number must show
    # a decimal that is not zero.
    values = [0.004, 0.0004, 4e-6, 4e-5, -0.004, 5.004, 4.996, 99.999, 5.005, 4.99, 5.3, 1234.5604, 0.114,
              18905.5, 14.9556, 12.0000004, 0.5, -3.5, 1e-9, 0.00005, 0.00004999]
    results = {"x": {"v%d_overlap" % i: value for i, value in enumerate(values)}}
    entries = inventory(results, {})
    assert len(entries) == len(values)
    turned = 0
    for entry in entries:
        assert numbers.classify(entry.key) == COUNT
        shown = entry.rendered.replace(numbers.MINUS, "")
        if entry.kind == GENERAL:
            turned += 1
            assert re.fullmatch(r"\d+\.\d*[1-9]\d*", shown), (entry.value, entry.rendered)
        else:
            assert entry.kind == COUNT and re.fullmatch(r"[\d{},]+", shown), (entry.value, entry.rendered)
    assert turned >= 10


@pytest.mark.parametrize(
    "key, value, overruled",
    [
        (KEY, 0.114, True), ("results.icc.k_bar", 14.96, True), ("results.t.rows.0.ci_lower", -0.18, True),
        ("results.x.n", 10.5, False), ("results.x.nobs", 10.5, False), ("results.x.n_weighted", 1523.7, False),
        ("results.x.N_Effective", 5321.4, False), ("results.x.pair_n", 10.5, True), ("results.x.min_n", 10.5, True),
        (KEY, 12.0, False), (KEY, 12, False), (KEY, None, False), (KEY, True, False), (KEY, math.nan, False),
    ],
)
def test_the_rule_by_its_three_conditions(key: str, value, overruled: bool) -> None:
    assert numbers._fraction_overrules_count(key, value) is overruled


def test_the_other_kinds_are_as_they_were() -> None:
    assert numbers._has_fraction(0.5) and not numbers._has_fraction(2.0) and not numbers._has_fraction(2)
    assert not numbers._has_fraction(math.nan) and not numbers._has_fraction(True)
    # A p-value keeps its kind whatever its value; the other kinds take the old path.
    assert numbers._value_aware_kind_from_value("results.x.p_value", P_VALUE, 0.5) == P_VALUE
    assert numbers._value_aware_kind_from_value("results.estimates.M1.att", GENERAL, 0.0366) == GENERAL
    assert numbers._value_aware_kind_from_value("results.x.things", GENERAL, 12.0) == COUNT
