"""The fix trial (2026-11-11): a 0/1 outcome's subgroup rows stay inside 0 to 1.

A subgroup row is the mean of the helper's doubly-robust scores over a
level's students, and its interval the 2.5th and 97.5th percentiles of that
mean over the cluster-bootstrap draws. Neither is bounded. The paper's table
calls the value an estimated probability. On dev round 95's
ho_itr_apmath_college frame, where the overall value is .96, four race rows
have an upper end above 1 (up to 1.03): the fresh review of this batch found
them, and the batch's own group-name change is what brings race rows into
that table.

For a 0/1 outcome the helper now gives an interval end beyond the range as 0
or 1 (the value it bounds lies in the range, so the interval loses no
coverage), and forms no row for a level whose value itself is outside the
range. Both are recorded, and the helper's note says so. An outcome that is
not 0/1 is left as it was.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers, itr_contract, tables
from tests.test_phase1j_trial_itr_subgroups import (
    ADJUSTMENT, PINNED_ROWS, RULE, call, frame, last_call, run_folder,
)


def near_one(seed: int = 7, base: float = 4.5, n: int = 1200, clusters: int = 40) -> pd.DataFrame:
    """frame() with an outcome that nearly everyone has (about .99)."""
    rng = np.random.default_rng(seed)
    school = rng.integers(0, clusters, size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    male = rng.integers(0, 2, size=n)
    race = rng.integers(0, 3, size=n)
    logit = 0.4 * x1 - 0.3 * x2 + 0.2 * male
    t = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    p = 1 / (1 + np.exp(-(base + 0.5 * x1 + 0.4 * t * (x2 > 0) - 0.2 * (race == 2))))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "x1": x1, "x2": x2,
        "X1SEX_Female": 1 - male, "X1SEX_Male": male,
        "X1RACE_A": (race == 0).astype(int), "X1RACE_B": (race == 1).astype(int),
        "X1RACE_C": (race == 2).astype(int),
        "T": t, "Y": y, "_school_id": school,
    })


def rows_and_record(tmp_path, monkeypatch, df: pd.DataFrame, **kwargs):
    folder = run_folder(tmp_path, monkeypatch)
    out = call(df, **kwargs)
    return out, last_call(folder)


def test_an_interval_end_beyond_the_range_is_given_as_the_bound(tmp_path, monkeypatch):
    out, recorded = rows_and_record(tmp_path, monkeypatch, near_one())
    rows = recorded["subgroup_value_parity"]
    cut = recorded["subgroup_levels_interval_truncated"]
    assert cut == {"X1SEX": ["Female"], "X1RACE": ["B"]}
    for attribute, levels in rows.items():
        for level, row in levels.items():
            assert 0.0 <= row["ci_lower"] <= row["policy_value"] <= row["ci_upper"] <= 1.0, (attribute, level)
            assert (row["ci_upper"] == 1.0) == (level in cut.get(attribute, [])), (attribute, level)
    assert "An interval end outside the range of a probability is given as 0 or 1 (X1SEX: Female | X1RACE: B)." \
        in recorded["subgroup_note"]
    assert out["subgroup_value_parity"] == rows
    assert itr_contract.subgroup_value_parity_problems(rows) == []


def test_the_note_keeps_level_names_with_commas_apart():
    note = analysis_helpers._itr_subgroup_note(
        100, {}, {}, {}, {},
        truncated={"X1RACE": ["Hispanic, race specified", "Black/African-American, non-Hispanic"], "X1SEX": ["Male"]},
        out_of_range={"X1RACE": {"Hispanic, no race specified": 155, "Asian, non-Hispanic": 40}},
    )
    assert note == (
        "A level whose value falls outside the range of a probability is not reported "
        "(X1RACE: Hispanic, no race specified (n = 155); Asian, non-Hispanic (n = 40)). "
        "An interval end outside the range of a probability is given as 0 or 1 "
        "(X1RACE: Hispanic, race specified; Black/African-American, non-Hispanic | X1SEX: Male)."
    )
    assert analysis_helpers._itr_subgroup_note(100, {}, {}, {}, {}) is None


def test_a_level_whose_value_is_outside_the_range_gets_no_row(tmp_path, monkeypatch):
    _out, recorded = rows_and_record(tmp_path, monkeypatch, near_one())
    assert recorded["subgroup_levels_out_of_range"] == {"X1RACE": {"C": 365}}
    assert sorted(recorded["subgroup_value_parity"]["X1RACE"]) == ["A", "B"]
    assert sorted(recorded["subgroup_value_parity"]["X1SEX"]) == ["Female", "Male"]
    assert "A level whose value falls outside the range of a probability is not reported (X1RACE: C (n = 365))." \
        in recorded["subgroup_note"]
    assert "X1RACE" not in recorded["subgroup_attributes_skipped"]


def test_the_eight_values_do_not_change_with_it(tmp_path, monkeypatch):
    df = near_one()
    monkeypatch.chdir(tmp_path)
    outside = call(df)
    (tmp_path / "run").mkdir()
    out, _recorded = rows_and_record(tmp_path / "run", monkeypatch, df)
    assert dict(out) == dict(outside)


def test_the_table_prints_the_bound(tmp_path, monkeypatch):
    out, _recorded = rows_and_record(tmp_path, monkeypatch, near_one())
    results = {"estimates": {"M7": dict(out, subgroup_value_parity=out["subgroup_value_parity"])}}
    table = tables._build_subgroup_values(results, {}, {"X1SEX": "Sex", "X1RACE": "Race"}, "itr")
    cells = {(row[0], row[1]): row[5] for row in table["rows"]}
    assert cells[("Sex", "Female")].endswith(", 1.000]") and cells[("Race", "B")].endswith(", 1.000]")
    assert ("Race", "C") not in cells
    for cell in cells.values():
        ends = [float(number) for number in re.findall(r"\d*\.\d+", cell)]
        assert len(ends) == 2 and 0.0 <= ends[0] <= ends[1] <= 1.0, cell      # no end above 1 anywhere


def test_an_attribute_with_no_level_inside_the_range_is_skipped_with_that_reason(tmp_path, monkeypatch):
    real = analysis_helpers.itr_dr_pseudo_outcomes

    def shifted(*args, **kwargs):
        return real(*args, **kwargs) + 2.0           # every score lands above 1

    monkeypatch.setattr(analysis_helpers, "itr_dr_pseudo_outcomes", shifted)
    out, recorded = rows_and_record(tmp_path, monkeypatch, frame(n=600, clusters=20), n_boot=5)
    assert out["policy_value"] > 1.0
    assert recorded["subgroup_value_parity"] == {} and out["subgroup_value_parity"] == {}
    assert recorded["subgroup_attributes_skipped"] == {
        "X1SEX": "no level of X1SEX has a value inside the range of a probability",
        "X1RACE": "no level of X1RACE has a value inside the range of a probability",
    }
    assert sorted(recorded["subgroup_levels_out_of_range"]) == ["X1RACE", "X1SEX"]


def test_an_outcome_that_is_not_zero_or_one_is_left_as_it_was(tmp_path, monkeypatch):
    df = near_one()
    df["Y"] = df["Y"] * 1.0 + 0.5 * (df["x1"] > 1.5)        # some values of 1.5: not a probability's outcome
    _out, recorded = rows_and_record(tmp_path, monkeypatch, df)
    assert recorded["subgroup_levels_interval_truncated"] == {}
    assert recorded["subgroup_levels_out_of_range"] == {}
    rows = recorded["subgroup_value_parity"]
    assert sorted(rows["X1RACE"]) == ["A", "B", "C"]
    assert max(row["ci_upper"] for levels in rows.values() for row in levels.values()) > 1.0
    assert "range of a probability" not in (recorded["subgroup_note"] or "")


def test_rows_already_inside_the_range_are_what_they_were(tmp_path, monkeypatch):
    """The earlier batch's pinned rows: nothing is cut, nothing is left out, no number moves."""
    _out, recorded = rows_and_record(tmp_path, monkeypatch, frame())
    assert recorded["subgroup_levels_interval_truncated"] == {} and recorded["subgroup_levels_out_of_range"] == {}
    assert recorded["subgroup_note"] is None
    for (attribute, level), (value, n, positive, low, high) in PINNED_ROWS.items():
        row = recorded["subgroup_value_parity"][attribute][level]
        assert row["policy_value"] == pytest.approx(value, abs=1e-12)
        assert (row["n"], row["n_positive"]) == (n, positive)
        assert row["ci_lower"] == pytest.approx(low, abs=1e-12) and row["ci_upper"] == pytest.approx(high, abs=1e-12)
    assert ADJUSTMENT and RULE
