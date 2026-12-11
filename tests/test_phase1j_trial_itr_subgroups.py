"""The fix trial (2026-11-11): the subgroup rows of a treatment-rule paper.

estimates.M7.subgroup_value_parity had no helper behind it. In dev round 94
the generated code left it empty in both treatment-rule runs, and both papers
were blocked on the missing subgroup table; in three earlier runs it held
numbers of .03 to .20 beside an overall policy value of .79 to .97.

The policy-value helper now computes the rows from its own cross-fitted
scores and records them in the run folder; the contract puts them into the
result when the recorded M7 is that helper call. These tests pin:

* the helper's return value and every number in it are what they were;
* nothing is written outside a run folder;
* the rows: their shape, their numbers, and that they add up to the policy value;
* which attributes get rows, and that anything doubtful is skipped, not guessed;
* small levels and levels in few clusters;
* the contract's adoption, its refusals, its marks and its idempotence;
* the three callers pass the run folder.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers, itr_contract
from src.results_view import is_superseded_key

ADJUSTMENT = ["x1", "x2", "X1SEX_Male", "X1RACE_B", "X1RACE_C"]
RULE = ["x1", "x2"]
RECORD = analysis_helpers.ITR_POLICY_VALUE_RECORD

#: The helper's return on frame() before the change (reviews/facts_build/
#: pin_policy_value.py in the reviewer's folder, run on the commit before).
PINNED = {
    "policy_value": 0.5358591157181106,
    "value_treat_all": 0.589987256951069,
    "value_treat_none": 0.5598330795130012,
    "value_gain_vs_best_constant": -0.05412814123295839,
    "gain_ci_lower": -0.08463362343725014,
    "gain_ci_upper": -0.02841755566052347,
    "se_method": "cluster_bootstrap",
    "n_folds": 5,
}
#: The rows on frame() with 200 draws: (value, n, positive, interval).
PINNED_ROWS = {
    ("X1SEX", "Female"): (0.5467976082577345, 609, 355, 0.4892485874705336, 0.6173851444249643),
    ("X1SEX", "Male"): (0.5245874711214423, 591, 332, 0.4712258175988772, 0.5825273194615339),
    ("X1RACE", "A"): (0.5257545291867894, 416, 240, 0.47271661567668855, 0.5996646239740918),
    ("X1RACE", "B"): (0.5621093370706672, 419, 250, 0.5104647112891744, 0.6290112081273259),
    ("X1RACE", "C"): (0.5172417602395031, 365, 197, 0.46761068757148466, 0.5815724132869308),
}


def frame(n: int = 1200, clusters: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    school = rng.integers(0, clusters, size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    male = rng.integers(0, 2, size=n)
    race = rng.integers(0, 3, size=n)
    logit = 0.4 * x1 - 0.3 * x2 + 0.2 * male
    t = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    p = 1 / (1 + np.exp(-(0.3 + 0.5 * x1 + 0.4 * t * (x2 > 0) - 0.2 * (race == 2))))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "x1": x1, "x2": x2,
        "X1SEX_Female": 1 - male, "X1SEX_Male": male,
        "X1RACE_A": (race == 0).astype(int), "X1RACE_B": (race == 1).astype(int),
        "X1RACE_C": (race == 2).astype(int),
        "T": t, "Y": y, "_school_id": school,
    })


def small() -> pd.DataFrame:
    return frame(n=600, clusters=20)


def call(df: pd.DataFrame, **kwargs) -> dict:
    options = {"groups": df["_school_id"].to_numpy(), "n_boot": 200}
    options.update(kwargs)
    return analysis_helpers.itr_crossfit_policy_value(df, "T", "Y", ADJUSTMENT, RULE, **options)


def run_folder(tmp_path: Path, monkeypatch, header: str | None = "X1SEX,X1RACE") -> Path:
    """A folder the helper takes for a run folder: it holds a frame record."""
    (tmp_path / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    if header is not None:
        (tmp_path / analysis_helpers.ITR_PROTECTED_FILE).write_text(header + "\nFemale,A\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def last_call(folder: Path) -> dict:
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    assert record["schema"] == "itr_policy_value_record/1"
    return record["calls"][-1]


def rows_of(folder: Path) -> dict:
    return last_call(folder)["subgroup_value_parity"]


# --------------------------------------------------------------------------
# the helper: what it returns and where it writes
# --------------------------------------------------------------------------
def test_the_return_value_is_what_it_was_outside_a_run_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = call(frame())
    assert list(out) == list(PINNED)
    for key, value in PINNED.items():
        assert out[key] == (value if isinstance(value, (str, int)) else pytest.approx(value, abs=1e-12))
    assert os.listdir(tmp_path) == []


def test_the_return_value_is_what_it_was_inside_a_run_folder(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch)
    out = call(frame())
    assert list(out) == list(PINNED)
    for key, value in PINNED.items():
        assert out[key] == (value if isinstance(value, (str, int)) else pytest.approx(value, abs=1e-12))
    assert last_call(folder)["values"] == out


def test_nothing_is_written_beside_the_module_or_in_a_plain_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / analysis_helpers.ITR_PROTECTED_FILE).write_text("X1SEX\nFemale\n", encoding="utf-8")
    call(small(), n_boot=5)
    assert not (tmp_path / RECORD).exists()
    assert not (Path(analysis_helpers.__file__).resolve().parent / RECORD).exists()


def test_a_copy_of_the_module_in_a_run_folder_writes_beside_itself(tmp_path, monkeypatch):
    """The sandbox imports the run folder's copy; the working directory may be elsewhere."""
    run = tmp_path / "run"
    elsewhere = tmp_path / "elsewhere"
    run.mkdir()
    elsewhere.mkdir()
    (run / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    (run / analysis_helpers.ITR_PROTECTED_FILE).write_text("X1SEX\nFemale\n", encoding="utf-8")
    shutil.copy2(analysis_helpers.__file__, run / "analysis_helpers.py")
    spec = importlib.util.spec_from_file_location("analysis_helpers_run_copy", run / "analysis_helpers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(elsewhere)
    df = small()
    module.itr_crossfit_policy_value(df, "T", "Y", ADJUSTMENT, RULE, groups=df["_school_id"].to_numpy(), n_boot=5)
    assert sorted(rows_of(run)) == ["X1SEX"]
    assert os.listdir(elsewhere) == []


# --------------------------------------------------------------------------
# the rows
# --------------------------------------------------------------------------
def test_the_rows_have_the_table_shape_and_add_up_to_the_policy_value(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch)
    df = frame()
    out = call(df)
    recorded = last_call(folder)
    rows = recorded["subgroup_value_parity"]
    assert sorted(rows) == ["X1RACE", "X1SEX"]
    assert sorted(rows["X1SEX"]) == ["Female", "Male"]
    assert sorted(rows["X1RACE"]) == ["A", "B", "C"]
    assert itr_contract.subgroup_value_parity_problems(rows) == []
    for attribute, levels in rows.items():
        assert sum(row["n"] for row in levels.values()) == len(df)
        assert sum(row["n_positive"] for row in levels.values()) == int(df["Y"].sum())
        weighted = sum(row["policy_value"] * row["n"] for row in levels.values()) / len(df)
        assert weighted == pytest.approx(out["policy_value"], abs=1e-12)
        for level, row in levels.items():
            assert set(row) == {"policy_value", "n", "n_positive", "ci_lower", "ci_upper"}
            assert row["ci_lower"] < row["policy_value"] < row["ci_upper"]
            assert row["n"] == int(df[attribute + "_" + level].sum())
    assert recorded["n"] == len(df) and recorded["n_boot"] == 200 and recorded["clustered"] is True
    assert recorded["subgroup_rows_without_a_level"] == {"X1SEX": 0, "X1RACE": 0}
    assert recorded["subgroup_attributes_skipped"] == {} and recorded["subgroup_error"] is None
    assert recorded["subgroup_levels_not_reported"] == {} and recorded["subgroup_levels_without_interval"] == {}
    assert recorded["subgroup_note"] is None


def test_the_rows_numbers_are_pinned(tmp_path, monkeypatch):
    """A level's value is the mean of ITS rows' scores, and its interval the
    2.5th and 97.5th percentiles of that mean over the draws."""
    folder = run_folder(tmp_path, monkeypatch)
    call(frame())
    rows = rows_of(folder)
    for (attribute, level), (value, n, positive, lower, upper) in PINNED_ROWS.items():
        row = rows[attribute][level]
        assert row["n"] == n and row["n_positive"] == positive
        assert row["policy_value"] == pytest.approx(value, abs=1e-12)
        assert row["ci_lower"] == pytest.approx(lower, abs=1e-12)
        assert row["ci_upper"] == pytest.approx(upper, abs=1e-12)


def test_a_non_binary_outcome_has_no_positive_count(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    df = small()
    df["Y"] = df["Y"].astype(float)
    df.loc[df.index[-1], "Y"] = 0.5   # one value, in the last row
    call(df, n_boot=5)
    for row in rows_of(folder)["X1SEX"].values():
        assert "n_positive" not in row and isinstance(row["policy_value"], float)


def test_without_the_protected_file_the_record_has_the_values_and_no_rows(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header=None)
    out = call(small(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["values"] == out and recorded["subgroup_value_parity"] == {}


# --------------------------------------------------------------------------
# which attributes get rows
# --------------------------------------------------------------------------
def test_a_continuous_attribute_and_a_missing_one_are_skipped_with_a_reason(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX,x1,X1LOCALE")
    call(small(), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1SEX"]
    assert "distinct values" in recorded["subgroup_attributes_skipped"]["x1"]
    assert "neither indicator columns nor a column" in recorded["subgroup_attributes_skipped"]["X1LOCALE"]
    assert recorded["subgroup_note"] == (
        "Not reported, because the analysis frame does not record its levels: x1, X1LOCALE.")


def test_the_treatment_and_the_outcome_are_never_attributes(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="Y,X1SEX,T")
    call(small(), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1SEX"]
    assert recorded["subgroup_attributes_skipped"] == {}


def test_a_header_with_a_byte_order_mark_and_an_index_column_is_read(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header=None)
    (folder / analysis_helpers.ITR_PROTECTED_FILE).write_text(
        "﻿X1SEX,Unnamed: 0,,X1RACE\nFemale,0,,A\n", encoding="utf-8")
    call(small(), n_boot=5)
    assert sorted(rows_of(folder)) == ["X1RACE", "X1SEX"]


def test_a_row_with_an_imputed_fraction_has_no_level(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1RACE")
    df = frame()
    columns = ["X1RACE_A", "X1RACE_B", "X1RACE_C"]
    df[columns] = df[columns].astype(float)
    df.loc[:14, columns] = [0.4, 0.35, 0.25]
    call(df, n_boot=20)
    recorded = last_call(folder)
    assert recorded["subgroup_rows_without_a_level"] == {"X1RACE": 15}
    assert sum(row["n"] for row in recorded["subgroup_value_parity"]["X1RACE"].values()) == len(df) - 15
    assert recorded["subgroup_note"] == (
        "15 of the 1,200 students have no single recorded level of X1RACE and are in no row.")


def test_a_level_without_a_column_makes_the_attribute_unreadable(tmp_path, monkeypatch):
    """A reference level left out: its rows have no indicator set. No rows, not a partial table."""
    folder = run_folder(tmp_path, monkeypatch)
    df = small().drop(columns=["X1RACE_A"])
    call(df, n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1SEX"]
    reason = recorded["subgroup_attributes_skipped"]["X1RACE"]
    assert "do not divide the rows into levels" in reason and " rows have none set and 0 have more than one" in reason
    assert reason.endswith("a level of the protected file has no column (A)")


def with_levels(folder: Path, header: str, *rows: str) -> None:
    (folder / analysis_helpers.ITR_PROTECTED_FILE).write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_rows_with_no_recorded_level_are_left_out_when_every_named_level_has_a_column(tmp_path, monkeypatch):
    """Round 94's ho_itr frame: 4 students have neither sex indicator set, and both sexes have a column."""
    folder = run_folder(tmp_path, monkeypatch, header=None)
    with_levels(folder, "X1SEX,X1RACE", "Female,A", "Male,B", "Male,C", "Female,A")
    df = frame()
    df.loc[df.index[:20], ["X1SEX_Female", "X1SEX_Male"]] = [0, 0]
    call(df, n_boot=20)
    recorded = last_call(folder)
    assert recorded["subgroup_rows_without_a_level"] == {"X1SEX": 20, "X1RACE": 0}
    assert sum(row["n"] for row in recorded["subgroup_value_parity"]["X1SEX"].values()) == len(df) - 20
    assert recorded["subgroup_note"] == (
        "20 of the 1,200 students have no single recorded level of X1SEX and are in no row.")


def test_rows_with_none_set_are_not_guessed_when_the_named_levels_cannot_be_matched(tmp_path, monkeypatch):
    """A coded frame (X1SEX_0, X1SEX_1) beside labels (Female, Male): a level could be missing."""
    folder = run_folder(tmp_path, monkeypatch, header=None)
    with_levels(folder, "X1SEX", "Female", "Male")
    df = small().rename(columns={"X1SEX_Female": "X1SEX_0", "X1SEX_Male": "X1SEX_1"})
    df.loc[df.index[:20], ["X1SEX_0", "X1SEX_1"]] = [0, 0]
    analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", ["x1", "x2", "X1SEX_1", "X1RACE_B", "X1RACE_C"], RULE,
        groups=df["_school_id"].to_numpy(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert recorded["subgroup_attributes_skipped"]["X1SEX"].endswith(
        "a level of the protected file has no column (Female, Male)")


def test_rows_with_none_set_are_not_guessed_when_the_file_names_no_level(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header=None)
    with_levels(folder, "X1SEX", "", "")
    df = small()
    df.loc[df.index[:20], ["X1SEX_Female", "X1SEX_Male"]] = [0, 0]
    call(df, n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert recorded["subgroup_attributes_skipped"]["X1SEX"].endswith("the protected file does not name its levels")


def test_the_levels_the_protected_file_names():
    """A column with too many distinct values names no levels; a short row is tolerated."""
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        lines = ["X1SEX,X1SES,X1RACE"] + ["Female,%d.5,A" % index for index in range(20)] + ["Male"]
        Path(folder, analysis_helpers.ITR_PROTECTED_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
        levels = analysis_helpers._itr_protected_levels(folder, ["X1SEX", "X1SES", "X1RACE", "absent"])
        assert levels == {"X1SEX": {"Female", "Male"}, "X1RACE": {"A"}}
        assert analysis_helpers._itr_protected_levels(folder + "/missing", ["X1SEX"]) == {}


@pytest.mark.parametrize("case", ["two_set", "interaction", "missing_flag"])
def test_columns_that_are_not_a_division_into_levels_give_no_rows(tmp_path, monkeypatch, case):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    df = small()
    if case == "two_set":
        df.loc[df.index[:40], ["X1SEX_Female", "X1SEX_Male"]] = [1, 1]
    elif case == "interaction":
        df["X1SEX_Male_x_T"] = df["X1SEX_Male"] * df["T"]
    else:
        df = df.drop(columns=["X1SEX_Female"])
        df["X1SEX_missing"] = 0
        first_females = df.index[df["X1SEX_Male"] == 0][:10]
        df.loc[first_females, "X1SEX_missing"] = 1
    call(df, n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert "do not divide the rows into levels" in recorded["subgroup_attributes_skipped"]["X1SEX"]


def test_a_scaled_column_that_shares_the_prefix_is_not_an_indicator(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    df = small()
    df["X1SEX_score"] = np.random.default_rng(1).random(len(df))
    call(df, n_boot=5)
    assert sorted(rows_of(folder)["X1SEX"]) == ["Female", "Male"]


def test_a_longer_attributes_columns_are_its_own(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1RACE,X1RACE_ETH")
    df = small()
    df["X1RACE_ETH_H"] = (df["x1"] > 0).astype(int)
    df["X1RACE_ETH_N"] = 1 - df["X1RACE_ETH_H"]
    call(df, n_boot=5)
    rows = rows_of(folder)
    assert sorted(rows["X1RACE"]) == ["A", "B", "C"]
    assert sorted(rows["X1RACE_ETH"]) == ["H", "N"]


def test_coded_indicators_and_a_plain_coded_column_give_levels(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX,region,urban")
    df = small().rename(columns={"X1SEX_Female": "X1SEX_0", "X1SEX_Male": "X1SEX_1"})
    df["region"] = np.where(df["x1"] > 0, 2.0, 1.0)
    df["urban"] = np.where(df["x2"] > 0, "city", " town ")
    analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", ["x1", "x2", "X1SEX_1", "X1RACE_B", "X1RACE_C"], RULE,
        groups=df["_school_id"].to_numpy(), n_boot=5)
    rows = rows_of(folder)
    assert sorted(rows["X1SEX"]) == ["0", "1"]
    assert sorted(rows["region"]) == ["1", "2"]
    assert sorted(rows["urban"]) == ["city", "town"]


def test_a_standardised_column_is_not_a_set_of_levels(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="zsex")
    df = small()
    df["zsex"] = (df["X1SEX_Male"] - df["X1SEX_Male"].mean()) / df["X1SEX_Male"].std()
    call(df, n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert "not whole" in recorded["subgroup_attributes_skipped"]["zsex"]


def test_one_indicator_column_alone_is_not_a_set_of_levels(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    call(small().drop(columns=["X1SEX_Female"]), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert "only one indicator column" in recorded["subgroup_attributes_skipped"]["X1SEX"]


def test_too_many_rows_without_a_level_skip_the_attribute(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="region")
    df = small()
    df["region"] = np.where(df["x1"] > 0, "north", "south").astype(object)
    df.loc[df.index[:100], "region"] = None
    call(df, n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert recorded["subgroup_attributes_skipped"]["region"] == "100 of 600 rows have no single level of region"


# --------------------------------------------------------------------------
# small levels and levels in few clusters
# --------------------------------------------------------------------------
def test_a_level_with_fewer_than_thirty_rows_gets_no_row(tmp_path, monkeypatch):
    assert analysis_helpers.ITR_SUBGROUP_MIN_ROWS == 30
    folder = run_folder(tmp_path, monkeypatch, header="group")
    df = small()
    df["group"] = "common"
    df.loc[df.index[:29], "group"] = "rare"
    df.loc[df.index[29:59], "group"] = "thirty"
    call(df, n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]["group"]) == ["common", "thirty"]
    assert recorded["subgroup_value_parity"]["group"]["thirty"]["n"] == 30
    assert recorded["subgroup_levels_not_reported"] == {"group": {"rare": 29}}
    assert "Levels with fewer than 30 students are not reported (group: rare (n = 29))." in recorded["subgroup_note"]


def test_an_attribute_whose_levels_are_all_small_is_skipped(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    monkeypatch.setattr(analysis_helpers, "ITR_SUBGROUP_MIN_ROWS", 10_000)
    call(small(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert recorded["subgroup_attributes_skipped"] == {"X1SEX": "no level of X1SEX has 10000 rows"}


def test_a_level_in_few_clusters_gets_a_row_without_an_interval(tmp_path, monkeypatch):
    assert analysis_helpers.ITR_SUBGROUP_MIN_CLUSTERS == 10
    folder = run_folder(tmp_path, monkeypatch, header="site")
    df = frame()
    df["site"] = np.where(df["_school_id"] < 9, "few", "many")
    call(df, n_boot=20)
    recorded = last_call(folder)
    rows = recorded["subgroup_value_parity"]["site"]
    assert rows["few"]["n"] >= 30 and "ci_lower" not in rows["few"] and "ci_upper" not in rows["few"]
    assert rows["many"]["ci_lower"] < rows["many"]["ci_upper"]
    assert recorded["subgroup_levels_without_interval"] == {"site": ["few"]}
    assert "fewer than 10 clusters (site: few)" in recorded["subgroup_note"]
    assert itr_contract.subgroup_value_parity_problems(recorded["subgroup_value_parity"]) == []


# --------------------------------------------------------------------------
# the record file
# --------------------------------------------------------------------------
def test_the_record_keeps_the_newest_calls(tmp_path, monkeypatch):
    assert analysis_helpers.ITR_POLICY_VALUE_RECORD_CALLS == 50
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    monkeypatch.setattr(analysis_helpers, "ITR_POLICY_VALUE_RECORD_CALLS", 3)
    df = small()
    for seed in range(5):
        call(df, n_boot=5, random_state=seed)
    record = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    assert [item["random_state"] for item in record["calls"]] == [2, 3, 4]
    assert not (folder / (RECORD + ".tmp")).exists()


def test_numpy_typed_arguments_are_recorded(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    out = call(small(), n_boot=5, random_state=np.int64(3), n_folds=np.int64(5))
    recorded = last_call(folder)
    assert recorded["random_state"] == 3 and recorded["values"]["n_folds"] == 5
    assert recorded["values"]["policy_value"] == out["policy_value"]
    assert not (folder / (RECORD + ".tmp")).exists()


def test_an_unreadable_old_record_is_replaced(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    (folder / RECORD).write_text("not json", encoding="utf-8")
    call(small(), n_boot=5)
    assert len(json.loads((folder / RECORD).read_text(encoding="utf-8"))["calls"]) == 1


def test_a_failed_write_fails_nothing_and_leaves_no_file(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    df = small()
    out = call(df, n_boot=5)
    (folder / RECORD).unlink()

    def refuse(*_args, **_kwargs):
        raise OSError("read-only")

    monkeypatch.setattr(analysis_helpers.os, "replace", refuse)
    assert call(df, n_boot=5) == out
    assert sorted(os.listdir(folder)) == sorted([analysis_helpers.ITR_FRAME_RECORD, analysis_helpers.ITR_PROTECTED_FILE])


def test_a_failure_while_reading_the_attributes_fails_nothing(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")

    def broken(*_args, **_kwargs):
        raise RuntimeError("no labels")

    monkeypatch.setattr(analysis_helpers, "_itr_subgroup_masks", broken)
    out = call(small(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["values"] == out and recorded["subgroup_value_parity"] == {}
    assert recorded["subgroup_error"] == "RuntimeError: no labels"


# --------------------------------------------------------------------------
# the contract: whose rows the result holds
# --------------------------------------------------------------------------
HELPER_ROWS = {
    "X1SEX": {
        "Female": {"policy_value": 0.80, "n": 60, "n_positive": 47, "ci_lower": 0.74, "ci_upper": 0.86},
        "Male": {"policy_value": 0.72, "n": 40, "n_positive": 28, "ci_lower": 0.63, "ci_upper": 0.80},
    }
}
HELPER_VALUES = {"policy_value": 0.768, "value_treat_all": 0.77, "value_treat_none": 0.74,
                 "value_gain_vs_best_constant": -0.002, "gain_ci_lower": -0.01, "gain_ci_upper": 0.004,
                 "se_method": "cluster_bootstrap", "n_folds": 5}
IMPROVISED = {"X1SEX": {"Female": {"policy_value": 0.044, "n": 13}, "Male": {"policy_value": 0.028, "n": 12}}}


def a_call(**changes) -> dict:
    base = {"values": dict(HELPER_VALUES), "n": 100, "n_boot": 1000,
            "subgroup_value_parity": copy.deepcopy(HELPER_ROWS), "subgroup_note": None}
    base.update(changes)
    return base


def helper_record(*calls: dict) -> dict:
    return {"schema": itr_contract.HELPER_RECORD_SCHEMA, "helper": "analysis_helpers.itr_crossfit_policy_value",
            "calls": list(calls) or [a_call()]}


def results_with(parity, **m7_changes) -> dict:
    m7 = dict(HELPER_VALUES)
    m7["subgroup_value_parity"] = copy.deepcopy(parity)
    m7.update(m7_changes)
    return {"estimates": {"M7": m7}}


def adopt(results: dict, record=None) -> dict:
    itr_contract.adopt_helper_subgroup_values(results, helper_record() if record is None else record)
    return results["estimates"]["M7"]


def test_an_empty_recorded_mapping_gets_the_helpers_rows():
    m7 = adopt(results_with({}))
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    assert m7["subgroup_value_parity_analyst"] == {}
    assert m7["subgroup_value_parity_source"] == itr_contract.HELPER_SUBGROUP_SOURCE
    assert itr_contract.subgroup_value_parity_usable(m7["subgroup_value_parity"])
    assert m7["n"] == 100 and "n_analyst" not in m7


def test_rows_written_by_the_analysis_code_are_replaced_and_kept_for_audit():
    m7 = adopt(results_with(IMPROVISED, subgroup_value_parity_note="base rates"),
               helper_record(a_call(subgroup_note="5 of the 100 students have no single recorded level of X1SEX and are in no row.")))
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    assert m7["subgroup_value_parity_analyst"] == IMPROVISED
    assert m7["subgroup_value_parity_note"].startswith("5 of the 100 students")
    assert m7["subgroup_value_parity_note_analyst"] == "base rates"
    for key in ("subgroup_value_parity_analyst", "subgroup_value_parity_note_analyst", "n_analyst"):
        assert is_superseded_key(key)


def test_the_codes_note_is_not_left_beside_the_helpers_rows():
    m7 = adopt(results_with({}, subgroup_value_parity_note="M7 or rule prediction unavailable; not computed."))
    assert m7["subgroup_value_parity_note"] is None
    assert m7["subgroup_value_parity_note_analyst"] == "M7 or rule prediction unavailable; not computed."


def test_the_row_count_is_the_helpers_own():
    m7 = adopt(results_with({}, n=13925))
    assert m7["n"] == 100 and m7["n_analyst"] == 13925
    same = adopt(results_with({}, n=100))
    assert same["n"] == 100 and "n_analyst" not in same
    for bad in (None, 0, -3, 99.5, "100", True):
        kept = adopt(results_with({}, n=13925), helper_record(a_call(n=bad)))
        assert kept["n"] == 13925 and "n_analyst" not in kept


def test_the_superseded_keys_are_in_no_number_list():
    from src import numbers

    results = results_with(IMPROVISED, n=13925)
    adopt(results)
    found: list = []
    numbers._walk({"results": results}, (), found)
    paths = [".".join(path) for path, _value in found]
    assert any(path.endswith("subgroup_value_parity.X1SEX.Female.policy_value") for path in paths)
    assert any(path.endswith("M7.n") for path in paths)
    assert not any("_analyst" in path for path in paths)


def test_the_source_mark_is_plain_words():
    """The Writer can read it; a module path in prose would block a release."""
    mark = itr_contract.HELPER_SUBGROUP_SOURCE
    assert "." not in mark and "_" not in mark and "analysis" not in mark


def test_adoption_is_idempotent():
    results = results_with(IMPROVISED, n=13925, subgroup_value_parity_note="mine")
    adopt(results)
    once = copy.deepcopy(results)
    adopt(results)
    assert results == once
    assert results["estimates"]["M7"]["subgroup_value_parity_analyst"] == IMPROVISED


def test_rows_the_code_writes_after_an_adoption_become_the_audit_copy():
    """Cycle 2's code loads the adopted record and writes rows of its own: same fit, new rows."""
    results = results_with(IMPROVISED)
    adopt(results)
    rewritten = {"X1SEX": {"Female": {"policy_value": 0.5, "n": 3}}}
    results["estimates"]["M7"]["subgroup_value_parity"] = copy.deepcopy(rewritten)
    m7 = adopt(results)
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    assert m7["subgroup_value_parity_analyst"] == rewritten


def test_a_later_fit_that_is_no_helper_call_loses_every_mark():
    """Cycle 2 records another fit into the adopted record: the rows are the code's, and no mark may say otherwise."""
    results = results_with(IMPROVISED, n=13925, subgroup_value_parity_note="mine")
    adopt(results)
    m7 = results["estimates"]["M7"]
    code_rows = {"X1SEX": {"Female": {"policy_value": 0.61, "n": 7}}}
    m7.update(policy_value=0.7681, subgroup_value_parity=copy.deepcopy(code_rows))
    m7 = adopt(results)
    assert m7["subgroup_value_parity"] == code_rows
    for key in ("subgroup_value_parity_source", "subgroup_value_parity_analyst",
                "subgroup_value_parity_note_analyst", "n_analyst"):
        assert key not in m7


@pytest.mark.parametrize("change", [
    {"policy_value": 0.7681},
    {"value_treat_all": 0.76},
    {"value_treat_none": None},
    {"policy_value": float("nan")},
    {"policy_value": "0.768"},
    {"policy_value": round(0.768123456, 4), "value_treat_all": 0.77},
])
def test_a_recorded_m7_that_is_not_the_helpers_call_is_left_alone(change):
    record = helper_record(a_call(values=dict(HELPER_VALUES, policy_value=0.768123456)
                                  if "0.7681" in repr(change.get("policy_value")) and len(change) == 2 else dict(HELPER_VALUES)))
    results = results_with(IMPROVISED, n=13925, **change)
    before = copy.deepcopy(results)
    itr_contract.adopt_helper_subgroup_values(results, record)
    assert results == before


@pytest.mark.parametrize("record", [
    None, {}, [], "text", {"schema": itr_contract.HELPER_RECORD_SCHEMA}, {"calls": "x"},
    {"calls": [None, {"values": None}, {"values": {"policy_value": 0.768}}]},
])
def test_no_usable_record_changes_nothing(record):
    results = results_with({}, n=13925)
    before = copy.deepcopy(results)
    itr_contract.adopt_helper_subgroup_values(results, record)
    assert results == before


@pytest.mark.parametrize("rows", [
    {}, None, {"X1SEX": {}}, {"X1SEX": {"Female": {"n": 5}}}, {"X1SEX": {"Female": {"policy_value": None}}},
])
def test_helper_rows_that_cannot_make_the_table_are_not_adopted(rows):
    # Changed 2026-11-11 after dev round 95. Until then this test pinned that
    # the analysis code's own mapping stayed in place when the helper's call
    # formed no usable row. In round 95 that left ten such rows (.07 to .31
    # beside an overall .96) in a paper's subgroup table. They are withheld
    # now: kept for audit, out of the mapping the table reads.
    results = results_with(IMPROVISED)
    m7 = adopt(results, helper_record(a_call(subgroup_value_parity=rows)))
    assert m7["subgroup_value_parity"] == {}
    assert m7["subgroup_value_parity_analyst"] == IMPROVISED
    assert m7["subgroup_value_parity_withheld"] == itr_contract.HELPER_WITHHELD_REASON
    assert "subgroup_value_parity_source" not in m7
    assert m7["n"] == 100   # the call is still the recorded fit: its row count stands


def test_of_several_calls_of_the_fit_the_one_with_most_draws_then_the_newest():
    few = a_call(n_boot=2, subgroup_value_parity={"X1SEX": {"Female": {"policy_value": 0.1, "n": 31}}})
    other_fit = a_call(values=dict(HELPER_VALUES, policy_value=0.9),
                       subgroup_value_parity={"X1SEX": {"Female": {"policy_value": 0.9, "n": 39}}})
    older = a_call(subgroup_value_parity={"X1SEX": {"Female": {"policy_value": 0.2, "n": 32}}})
    m7 = adopt(results_with({}), helper_record(older, a_call(), other_fit, few))
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    m7 = adopt(results_with({}), helper_record(a_call(), older, few))
    assert m7["subgroup_value_parity"]["X1SEX"]["Female"]["policy_value"] == 0.2


def test_no_m7_or_no_results_is_left_alone():
    assert itr_contract.adopt_helper_subgroup_values({}, helper_record()) == {}
    assert itr_contract.adopt_helper_subgroup_values({"estimates": {"M1": {}}}, helper_record()) == {"estimates": {"M1": {}}}
    assert itr_contract.adopt_helper_subgroup_values({"estimates": {"M7": "failed"}}, helper_record()) == {"estimates": {"M7": "failed"}}


def test_the_contract_seam_reads_the_run_folder_and_clears_the_stale_verdict(tmp_path):
    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(json.dumps(helper_record()), encoding="utf-8")
    results = results_with({}, subgroup_value_parity_problems=["subgroup_value_parity is an empty mapping"])
    out = itr_contract.ensure_itr_contract(results, {}, output_dir=str(tmp_path))
    m7 = out["estimates"]["M7"]
    assert m7["subgroup_value_parity"] == HELPER_ROWS and "subgroup_value_parity_problems" not in m7


def test_the_contract_seam_without_a_run_folder_or_a_record_is_as_before(tmp_path):
    for output_dir in (None, str(tmp_path), str(tmp_path / "missing")):
        out = itr_contract.ensure_itr_contract(results_with({}), {}, output_dir=output_dir)
        m7 = out["estimates"]["M7"]
        assert m7["subgroup_value_parity"] == {}
        assert m7["subgroup_value_parity_problems"] == [
            "subgroup_value_parity is an empty mapping: the analysis recorded no subgroup values"]
        assert "n" not in m7
    assert itr_contract.ensure_itr_contract(results_with({}), {})["estimates"]["M7"]["subgroup_value_parity"] == {}


@pytest.mark.parametrize("text", ["not json", "[]", json.dumps({"schema": "other/1", "calls": []})])
def test_a_record_file_that_is_not_the_helpers_is_not_read(tmp_path, text):
    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(text, encoding="utf-8")
    assert itr_contract.read_helper_record(str(tmp_path)) is None
    assert itr_contract.read_helper_record(None) is None and itr_contract.read_helper_record("") is None


def test_the_helper_and_the_contract_name_the_same_file_and_schema(tmp_path, monkeypatch):
    assert itr_contract.HELPER_RECORD_FILE == analysis_helpers.ITR_POLICY_VALUE_RECORD
    folder = run_folder(tmp_path, monkeypatch)
    df = small()
    out = call(df, n_boot=20)
    record = itr_contract.read_helper_record(str(folder))
    assert record is not None and record["calls"][-1]["values"] == out
    # generated code that copies the helper's numbers, leaves the rows empty and counts the frame's rows wrongly
    results = {"estimates": {"M7": dict(out, subgroup_value_parity={}, n=13925)}}
    adopted = itr_contract.ensure_itr_contract(results, {}, output_dir=str(folder))["estimates"]["M7"]
    assert sorted(adopted["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]
    assert adopted["n"] == len(df) and adopted["n_analyst"] == 13925
    assert adopted["policy_value"] == out["policy_value"]


def test_a_main_call_followed_by_many_other_calls_is_still_found(tmp_path, monkeypatch):
    """A per-level loop of further helper calls after the main one must not evict it."""
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX")
    main = a_call()
    others = [a_call(values=dict(HELPER_VALUES, policy_value=0.5 + index / 1000), subgroup_value_parity={})
              for index in range(analysis_helpers.ITR_POLICY_VALUE_RECORD_CALLS - 1)]
    analysis_helpers._itr_write_policy_value_record(str(folder), main)
    for other in others:
        analysis_helpers._itr_write_policy_value_record(str(folder), other)
    record = itr_contract.read_helper_record(str(folder))
    assert len(record["calls"]) == analysis_helpers.ITR_POLICY_VALUE_RECORD_CALLS
    assert adopt(results_with({}), record)["subgroup_value_parity"] == HELPER_ROWS


def test_the_subgroup_table_is_built_from_the_adopted_rows():
    from src import tables

    results = results_with({})
    adopt(results)
    table = tables._build_subgroup_values(results, {}, {"X1SEX": "Sex"}, "itr")
    assert table is not None
    assert table["header"] == ["Subgroup", "Level", "n", "Positive cases", "Policy value", "95\\% CI"]
    assert [row[1] for row in table["rows"]] == ["Female", "Male"]
    assert [row[2] for row in table["rows"]] == ["60", "40"]


def test_the_policy_value_table_and_figure_read_the_helpers_row_count():
    """Table 2's note and a rebuilt Figure 1 take M7.n; after adoption that is the call's own count."""
    from src import tables

    results = results_with({})
    results["participant_flow"] = {"stages": {"evaluated": {"n": 3000, "applicable": True}}}
    adopt(results, helper_record(a_call(n=600)))
    table = tables._build_policy_values(results, {"n_test": 600}, {}, "itr")
    assert "Evaluation sample, n = 600." in " ".join(table["notes"])


# --------------------------------------------------------------------------
# the three callers pass the run folder
# --------------------------------------------------------------------------
def test_the_orchestrators_seam_passes_the_run_folder(tmp_path):
    from src.orchestrator import Orchestrator

    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(json.dumps(helper_record()), encoding="utf-8")

    class Context:
        output_dir = str(tmp_path)
        research_spec = {"task_type": "causal_itr"}
        locked_research_spec = None

    class Host:
        ctx = Context()
        logged: list = []

        def _log(self, *args):
            self.logged.append(args)

    host = Host()
    out = Orchestrator._ensure_itr_contract(host, results_with({}))
    assert out["estimates"]["M7"]["subgroup_value_parity"] == HELPER_ROWS
    assert host.logged == []


def test_finalizes_primary_analysis_seam_passes_the_run_folder(tmp_path):
    from src import finalize

    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(json.dumps(helper_record()), encoding="utf-8")
    (tmp_path / "research_spec.json").write_text(json.dumps({"task_type": "causal_itr"}), encoding="utf-8")
    results = results_with({})
    finalize._collect_primary_analysis(str(tmp_path), results)
    assert results["estimates"]["M7"]["subgroup_value_parity"] == HELPER_ROWS


def test_finalize_loads_a_result_with_the_helpers_rows(tmp_path):
    from src import finalize

    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(json.dumps(helper_record()), encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(results_with({})), encoding="utf-8")
    (tmp_path / "research_spec.json").write_text(json.dumps({"task_type": "causal_itr"}), encoding="utf-8")
    (tmp_path / "data_report.json").write_text("{}", encoding="utf-8")

    class Context:
        results_object = None
        errors: list = []

    loaded = finalize._load_artifacts(Context(), str(tmp_path))
    assert loaded[0]["estimates"]["M7"]["subgroup_value_parity"] == HELPER_ROWS
