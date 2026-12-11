"""The fix trial (2026-11-13): a subgroup level named by a missing-value code.

Dev round 97, x1mtheff_itr (released): the frame coded missing race as a level
named MISSING, the policy-value helper reported the level it was given, and the
paper's subgroup table printed a race row named "MISSING" for 696 students. In
the same round ho_itr_apmath_college's frame left the same students without a
level, and its table's note says they are in no row. A level whose name is a
code for "no value" is now a row without a level in both shapes of frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers
from src.analysis_helpers import (
    ITR_NO_LEVEL_NAMES,
    _itr_subgroup_labels,
    _itr_subgroup_masks,
)

RECORD = analysis_helpers.ITR_POLICY_VALUE_RECORD
RULE = ["x1", "x2"]


def frame(n: int = 600, clusters: int = 20, seed: int = 7) -> pd.DataFrame:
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


def with_missing_indicator(n_missing: int = 40) -> pd.DataFrame:
    """Race as indicator columns, one of them named MISSING (round 97's shape)."""
    df = frame()
    rows = df.index[:n_missing]
    df["X1RACE_MISSING"] = 0
    df.loc[rows, ["X1RACE_A", "X1RACE_B", "X1RACE_C"]] = 0
    df.loc[rows, "X1RACE_MISSING"] = 1
    return df


def run_folder(tmp_path: Path, monkeypatch, header: str) -> Path:
    (tmp_path / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    (tmp_path / analysis_helpers.ITR_PROTECTED_FILE).write_text(header + "\nFemale,A\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def last_call(folder: Path) -> dict:
    return json.loads((folder / RECORD).read_text(encoding="utf-8"))["calls"][-1]


# --------------------------------------------------------------------------
# the labels
# --------------------------------------------------------------------------
def test_the_names_taken_for_no_level() -> None:
    assert ITR_NO_LEVEL_NAMES == ("missing", "nan", "<na>", "")
    for name in analysis_helpers.DIF_MISSING_GROUP_LABELS:
        assert (name in ITR_NO_LEVEL_NAMES) == (name != "none")
    assert "none" not in ITR_NO_LEVEL_NAMES
    assert analysis_helpers.ITR_VALUE_LABELS_MISSING.lower() in ITR_NO_LEVEL_NAMES


def test_an_indicator_column_named_missing_is_no_level() -> None:
    df = with_missing_indicator(40)
    labels, reason = _itr_subgroup_labels(df, "X1RACE", ("X1SEX", "X1RACE"))
    assert reason is None
    assert sorted({label for label in labels if label is not None}) == ["A", "B", "C"]
    assert sum(1 for label in labels if label is None) == 40
    assert all(label is None for label in labels[:40])


def test_before_the_fix_the_indicator_gave_a_level_of_that_name() -> None:
    # The defect, kept on record: the column's name after the prefix is the
    # level's name, so the family holds a level called MISSING.
    family = analysis_helpers._itr_indicator_family(with_missing_indicator(40), "X1RACE", ("X1SEX", "X1RACE"))
    assert "MISSING" in [level for level, _values in family]


@pytest.mark.parametrize("code", ["MISSING", "Missing", " missing ", "nan", "NaN", "<NA>", "<na>"])
def test_a_text_column_holding_the_code_gives_no_level(code: str) -> None:
    df = frame()
    df["region"] = np.where(df["x1"] > 0, "north", "south").astype(object)
    df.loc[df.index[:25], "region"] = code
    labels, reason = _itr_subgroup_labels(df, "region", ("region",))
    assert reason is None
    assert sorted({label for label in labels if label is not None}) == ["north", "south"]
    assert sum(1 for label in labels if label is None) == 25


@pytest.mark.parametrize("name", ["Missing data", "not missing", "Unknown", "Other", "N", "0", "-9", "None", "none"])
def test_a_name_that_only_resembles_a_code_stays_a_level(name: str) -> None:
    df = frame()
    df["region"] = np.where(df["x1"] > 0, "north", "south").astype(object)
    df.loc[df.index[:25], "region"] = name
    labels, reason = _itr_subgroup_labels(df, "region", ("region",))
    assert reason is None
    assert name in {label for label in labels if label is not None}
    assert sum(1 for label in labels if label is None) == 0


def test_a_real_level_named_none_keeps_its_rows() -> None:
    # "None" as a level's own name (no programme): most of the rows. Taken for
    # no value, the attribute would lose its rows or vanish.
    df = frame()
    df["programme"] = np.where(df["x1"] > 1.0, "IEP", "None").astype(object)
    labels, reason = _itr_subgroup_labels(df, "programme", ("programme",))
    assert reason is None
    assert sorted(set(labels)) == ["IEP", "None"]
    assert sum(1 for label in labels if label is None) == 0


def test_an_indicator_column_named_none_is_a_level() -> None:
    df = frame()
    high = (df["x1"] > 1.0).astype(int)
    df["IEP_Yes"] = high
    df["IEP_None"] = 1 - high
    labels, reason = _itr_subgroup_labels(df, "IEP", ("IEP",))
    assert reason is None
    assert sorted(set(labels)) == ["None", "Yes"]


def test_whole_number_codes_are_unchanged() -> None:
    df = frame()
    df["region"] = np.where(df["x1"] > 0, 2.0, 1.0)
    labels, reason = _itr_subgroup_labels(df, "region", ("region",))
    assert reason is None
    assert sorted(set(labels)) == ["1", "2"]


def test_a_frame_without_such_a_level_has_the_same_labels_as_before() -> None:
    df = frame()
    for attribute, levels in (("X1SEX", ["Female", "Male"]), ("X1RACE", ["A", "B", "C"])):
        labels, reason = _itr_subgroup_labels(df, attribute, ("X1SEX", "X1RACE"))
        assert reason is None
        assert sorted(set(labels)) == levels


def test_the_masks_count_the_rows_as_unlabelled_and_have_no_such_level() -> None:
    masks, skipped, unlabelled = _itr_subgroup_masks(with_missing_indicator(40), ("X1SEX", "X1RACE"))
    assert skipped == {}
    assert unlabelled == {"X1SEX": 0, "X1RACE": 40}
    assert sorted(level for attribute, level in masks if attribute == "X1RACE") == ["A", "B", "C"]
    assert sum(int(mask.sum()) for (attribute, _level), mask in masks.items() if attribute == "X1RACE") == 560


def test_too_many_such_rows_skip_the_attribute_like_any_rows_without_a_level() -> None:
    # The existing limit: more than a tenth of the rows without a level.
    df = with_missing_indicator(100)
    labels, reason = _itr_subgroup_labels(df, "X1RACE", ("X1SEX", "X1RACE"))
    assert labels is None
    assert reason == "100 of 600 rows have no single level of X1RACE"


# --------------------------------------------------------------------------
# the helper's record and note
# --------------------------------------------------------------------------
def test_the_helpers_record_has_no_row_of_that_name_and_says_who_is_in_no_row(tmp_path, monkeypatch) -> None:
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX,X1RACE")
    df = with_missing_indicator(40)
    adjustment = ["x1", "x2", "X1SEX_Male", "X1RACE_B", "X1RACE_C", "X1RACE_MISSING"]
    result = analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", adjustment, RULE, groups=df["_school_id"].to_numpy(), n_boot=5)
    recorded = last_call(folder)
    rows = recorded["subgroup_value_parity"]
    assert sorted(rows["X1RACE"]) == ["A", "B", "C"]
    assert sum(row["n"] for row in rows["X1RACE"].values()) == 560
    assert recorded["subgroup_rows_without_a_level"]["X1RACE"] == 40
    assert "MISSING" not in json.dumps(rows)
    assert "MISSING" not in json.dumps(recorded["subgroup_levels_not_reported"])
    assert "40 of the 600 students have no single recorded level of X1RACE" in recorded["subgroup_note"]
    # The overall numbers do not depend on the subgroup rows.
    assert isinstance(result["policy_value"], float)


def test_the_overall_values_are_the_same_with_and_without_the_rows(tmp_path, monkeypatch) -> None:
    df = with_missing_indicator(40)
    adjustment = ["x1", "x2", "X1SEX_Male", "X1RACE_B", "X1RACE_C", "X1RACE_MISSING"]
    outside = analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", adjustment, RULE, groups=df["_school_id"].to_numpy(), n_boot=5)
    run_folder(tmp_path, monkeypatch, header="X1SEX,X1RACE")
    inside = analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", adjustment, RULE, groups=df["_school_id"].to_numpy(), n_boot=5)
    for key in ("policy_value", "value_treat_all", "value_treat_none", "value_gain_vs_best_constant"):
        assert inside[key] == outside[key]


def test_a_small_level_of_that_name_is_no_longer_listed_as_not_reported(tmp_path, monkeypatch) -> None:
    # Round 97's sex column: four students in a level named MISSING, which the
    # helper listed as a level too small to report.
    folder = run_folder(tmp_path, monkeypatch, header="X1SEX,X1RACE")
    df = frame()
    df["X1SEX_MISSING"] = 0
    rows = df.index[:4]
    df.loc[rows, ["X1SEX_Female", "X1SEX_Male"]] = 0
    df.loc[rows, "X1SEX_MISSING"] = 1
    analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", ["x1", "x2", "X1SEX_Male", "X1RACE_B", "X1RACE_C"], RULE,
        groups=df["_school_id"].to_numpy(), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]["X1SEX"]) == ["Female", "Male"]
    assert recorded["subgroup_rows_without_a_level"]["X1SEX"] == 4
    assert recorded["subgroup_levels_not_reported"].get("X1SEX", {}) == {}
