"""Phase 1j batch 39: the collinearity guard before the analysis.

Round 108 stopped on it: in the self-efficacy run the guard crashed ("list
index out of range") and the run went on without it. Its VIF step computed
every VIF once and dropped every column above the limit by an index into a
list it rebuilt after each drop: an index could run off the end (the crash)
or name another column (a silent wrong drop). And its protected list never
held the treatment column (the spec's treatment is a mapping).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src import collinearity
from src.orchestrator import collinearity_protected

ROOT = Path(__file__).resolve().parents[1]
#: A recorded design the old guard crashed on (IndexError), the same bytes in
#: the builder's copy and in the project.
RECORDED_CRASH = ROOT / "output" / "p1j_r2_x1mtheff_itr_r1" / "train_X.csv"
SELF_EFFICACY_SPEC = {"treatment": {"variable": "X1MTHEFF", "operationalization": "median_split_binary"}}
#: A recorded design whose old guard made a silent wrong drop that the file
#: still reproduces (the batch's review), the same bytes in both places.
RECORDED_WRONG_DROP = ROOT / "output" / "p1j_r2_ho_cau_apmath_college_r1" / "train_X.csv"
RANK = "adds no rank"


def _rank_with_intercept(rows: list[dict[str, str]], names: list[str]) -> tuple[int, int]:
    matrix = np.column_stack([np.ones(len(rows))] + [[collinearity._cell_number(row.get(name)) for row in rows] for name in names])
    return int(np.linalg.matrix_rank(matrix)), matrix.shape[1]


def _rows(columns: dict[str, np.ndarray]) -> tuple[list[dict[str, float]], list[str]]:
    names = list(columns)
    n = len(next(iter(columns.values())))
    return [{name: float(columns[name][i]) for name in names} for i in range(n)], names


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def test_a_near_collinear_set_loses_its_worst_member_not_an_independent_column() -> None:
    # the old loop dropped b, then d (the independent column, recorded with
    # c's VIF), then a, and kept c alone
    rng = np.random.default_rng(7)
    n = 400
    z = rng.normal(size=n)
    rows, names = _rows({
        "a": z + rng.normal(scale=0.05, size=n),
        "b": z + rng.normal(scale=0.05, size=n),
        "c": z + rng.normal(scale=0.05, size=n),
        "d": rng.normal(size=n),
    })
    keep, report = collinearity.analyse(rows, names)
    assert "d" in keep
    dropped = [item["column"] for item in report.dropped]
    assert set(dropped) <= {"a", "b", "c"} and dropped
    assert len(keep) >= 2


def test_a_near_singular_dummy_set_loses_one_level_by_vif() -> None:
    # Every level kept, one carrying a little numerical noise (as some
    # recorded designs do): the set is near-singular and its VIFs are large
    # and positive. The old loop dropped several levels (and SES with them,
    # by a stale index).
    rng = np.random.default_rng(11)
    n = 600
    level = rng.integers(0, 4, size=n)
    columns = {f"LOCALE_{k}": (level == k).astype(float) for k in range(4)}
    columns["LOCALE_3"] = columns["LOCALE_3"] + rng.normal(scale=1e-4, size=n)
    columns["SES"] = rng.normal(size=n)
    rows, names = _rows(columns)
    keep, report = collinearity.analyse(rows, names)
    vif_drops = [item["column"] for item in report.dropped if item["reason"] == "VIF"]
    assert len(vif_drops) == 1 and vif_drops[0].startswith("LOCALE_")
    assert "SES" in keep and sum(1 for name in keep if name.startswith("LOCALE_")) == 3


def test_a_protected_column_over_the_vif_limit_is_kept_and_named_and_another_column_goes() -> None:
    # treat is nearly x1 + x2, with no pair at |r| >= 0.999, so the VIF step
    # (not the pair step) meets it: treat over the limit is kept and named in
    # kept_protected, and one of x1 and x2 goes (all three start over the
    # limit). The old loop dropped x1 and then y, the independent column, by
    # a stale index.
    rng = np.random.default_rng(2)
    n = 1000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    rows, names = _rows({"treat": x1 + x2 + rng.normal(scale=0.05, size=n), "x1": x1, "x2": x2, "y": rng.normal(size=n)})
    keep, report = collinearity.analyse(rows, names, protected=("treat",))
    assert "treat" in keep and "treat" in report.kept_protected
    assert all(item["reason"] == "VIF" for item in report.dropped)
    assert len([item for item in report.dropped if item["column"] in ("x1", "x2")]) == 1
    assert "y" in keep


def test_an_exact_dummy_set_loses_its_last_level_by_rank_and_nothing_by_vif() -> None:
    # Every level kept and the levels adding up to one: the VIF step may see
    # it or not, by roundoff (the batch's review); the rank walk always does.
    rng = np.random.default_rng(11)
    n = 600
    level = rng.integers(0, 4, size=n)
    columns = {f"LOCALE_{k}": (level == k).astype(float) for k in range(4)}
    columns["SES"] = rng.normal(size=n)
    rows, names = _rows(columns)
    keep, report = collinearity.analyse(rows, names)
    assert [(item["column"], item["reason"].startswith(RANK)) for item in report.dropped] == [("LOCALE_3", True)]
    assert keep == ["LOCALE_0", "LOCALE_1", "LOCALE_2", "SES"]
    assert report.dropped[0]["statistic"] == 0.0


def test_an_exact_combination_loses_the_column_that_completes_it() -> None:
    rng = np.random.default_rng(13)
    n = 500
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    rows, names = _rows({"x1": x1, "x2": x2, "x3": x1 + 2.0 * x2, "x4": rng.normal(size=n)})
    keep, report = collinearity.analyse(rows, names)
    assert keep == ["x1", "x2", "x4"]
    assert [item["column"] for item in report.dropped] == ["x3"]
    assert report.dropped[0]["reason"].startswith(RANK)


def test_a_near_exact_combination_in_the_band_the_vif_step_cannot_judge_goes_by_rank() -> None:
    # The second look at batch 39: with a tolerance of 1e-8, x3 = x1 + x2 plus
    # noise of 3e-8 was kept by the walk and then missed by the VIF step,
    # whose pseudo-inverse cannot judge a VIF near 1e15.
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 400
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        rows, names = _rows({"x1": x1, "x2": x2, "x3": x1 + x2 + 3e-8 * rng.normal(size=n), "x4": rng.normal(size=n)})
        keep, report = collinearity.analyse(rows, names)
        assert keep == ["x1", "x2", "x4"], seed
        assert report.dropped[0]["reason"].startswith(RANK)
        assert 0.0 < report.dropped[0]["share_unexplained"] < collinearity.RANK_TOLERANCE


def test_a_design_with_no_more_rows_than_columns_says_so() -> None:
    rng = np.random.default_rng(19)
    rows, names = _rows({f"x{k}": rng.normal(size=4) for k in range(6)})
    keep, report = collinearity.analyse(rows, names)
    by_rank = [item for item in report.dropped if item["reason"].startswith(RANK)]
    assert len(keep) == 3 and len(by_rank) == 3
    assert all("no more rows than columns" in item["reason"] for item in by_rank)


def test_protected_columns_go_first_in_the_walk_and_are_never_dropped() -> None:
    rng = np.random.default_rng(17)
    n = 500
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # treat is exactly x1 + x2 and comes last in the file: walked first, it
    # stays, and x2 (which then adds nothing) goes.
    rows, names = _rows({"x1": x1, "x2": x2, "treat": x1 + x2})
    keep, report = collinearity.analyse(rows, names, protected=("treat",))
    assert keep == ["x1", "treat"]
    assert [item["column"] for item in report.dropped] == ["x2"]
    # Two protected columns that are one: both kept, both named.
    rows, names = _rows({"a": x1, "b": 2.0 * x1, "c": x2})
    keep, report = collinearity.analyse(rows, names, protected=("a", "b"))
    assert keep == ["a", "b", "c"] and report.kept_protected == ["a", "b"]


@pytest.mark.skipif(not RECORDED_CRASH.exists(), reason="the recorded design file is absent")
def test_the_recorded_design_that_crashed_the_old_guard_ends_full_rank_with_the_treatment() -> None:
    names, rows = _read(RECORDED_CRASH)
    protected = collinearity_protected(SELF_EFFICACY_SPEC, names)
    assert protected == ("X1MTHEFF_binary",)
    keep, report = collinearity.analyse(rows, names, protected=protected)
    assert "X1MTHEFF_binary" in keep
    assert {"X1SES", "X1TXMTSCOR"} <= set(keep)
    for pair in (("X1SEX_Female", "X1SEX_Male"), ("X1CONTROL_Catholic or other private", "X1CONTROL_Public")):
        assert sum(1 for name in pair if name in keep) == 1, pair
    by_rank = [item["column"] for item in report.dropped if item["reason"].startswith(RANK)]
    assert by_rank == [
        "X1RACE_White, non-Hispanic",
        "X1PAREDU_Ph.D/M.D/Law/other high lvl prof degree",
        "X1LOCALE_Town",
    ]
    assert not [item for item in report.dropped if item["reason"] == "VIF"]
    rank, width = _rank_with_intercept(rows, keep)
    assert rank == width


@pytest.mark.skipif(not RECORDED_WRONG_DROP.exists(), reason="the recorded design file is absent")
def test_the_recorded_wrong_drop_is_not_made_and_the_design_ends_full_rank() -> None:
    names, rows = _read(RECORDED_WRONG_DROP)
    protected = collinearity_protected({"treatment": {"variable": "apmth_credit_any_derived"}}, names)
    assert protected == ("apmth_credit_any_derived",)
    keep, report = collinearity.analyse(rows, names, protected=protected)
    # The old guard dropped this level by a stale index (its own VIF is 1.45,
    # recorded with 6.04e12).
    assert "X1STUEDEXPCT_Complete a Bachelor's degree" in keep
    assert [item["column"] for item in report.dropped] == [
        "X1SEX_Female",
        "X1CONTROL_Catholic or other private",
        "X1LOCALE_Town",
    ]
    rank, width = _rank_with_intercept(rows, keep)
    assert rank == width


def test_the_treatment_is_protected_under_the_one_spelling_the_design_holds() -> None:
    spec = {
        "treatment": {"variable": "X1MTHEFF", "operationalization": "median_split_binary"},
        "outcome_variable": "X4EVRATNDCLG",
        "group_variable": "X1SEX",
    }
    without_header = collinearity_protected(spec)
    assert {"X1MTHEFF", "X1MTHEFF_binary", "X1MTHEFF_derived", "X4EVRATNDCLG", "X1SEX"} <= set(without_header)
    assert not any(name.startswith("{") for name in without_header)
    assert collinearity_protected(None) == ()
    header = ["X1SES", "X1MTHEFF_binary", "X1MTHEFF_derived"]
    assert collinearity_protected(spec, header) == ("X4EVRATNDCLG", "X1SEX", "X1MTHEFF_binary")
    assert collinearity_protected(spec, ["x1mtheff_binary", "X1SES"])[-1] == "x1mtheff_binary"
    quartile = {"treatment": {"variable": "X1MTHEFF", "operationalization": "quartile_split"}}
    assert collinearity_protected(quartile, ["X1SES", "X1MTHEFF_quartile"]) == ("X1MTHEFF_quartile",)
    assert collinearity_protected(quartile, ["X1SES"]) == ()


def test_two_spellings_of_the_treatment_are_reduced_to_the_protected_one() -> None:
    rng = np.random.default_rng(3)
    n = 300
    treated = (rng.normal(size=n) > 0).astype(float)
    rows, names = _rows({"X1MTHEFF_binary": treated, "X1MTHEFF_derived": treated.copy(), "X1SES": rng.normal(size=n)})
    protected = collinearity_protected(SELF_EFFICACY_SPEC, names)
    keep, report = collinearity.analyse(rows, names, protected=protected)
    assert keep == ["X1MTHEFF_binary", "X1SES"]
    assert [item["column"] for item in report.dropped] == ["X1MTHEFF_derived"]


def test_the_report_states_the_rule_the_code_applies() -> None:
    rule = collinearity.CollinearityReport().to_dict()["rule"]
    assert "earlier" in rule and "later" not in rule
    assert "one column at a time" in rule and "again" in rule
    assert "adds no rank" in rule and "reference" in rule
