"""The fix trial (2026-11-11): the names the policy-value helper's result answers.

Dev round 95's ho_itr_apmath_college run was blocked on a failed primary
analysis. Its analysis code stored the helper's three values, then read
result["value_gain"]; the helper's key is value_gain_vs_best_constant, the
KeyError was caught, and the gain's interval was never stored. The same read
is in 19 places of the 30 recorded analysis cycles of the ten 1j
treatment-rule runs ("gain" in 2 more, "subgroup_value_parity" in 2), and the
display contract shown to the Analyst said "value_gain and their CIs".

These tests pin:

* the result is the same dict of eight values for everything that walks it;
* it also answers "value_gain" and "gain" with the gain, and
  "subgroup_value_parity" with the call's own subgroup rows, however the
  code asks: [], get, in, pop, setdefault, and on a copy();
* round 95's lines of analysis code keep their interval;
* the display contract names the helper's keys, one shape for the rows, and
  the name under which the result hands the rows over.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from src import analysis_helpers, figure_contract
from tests.test_phase1j_trial_itr_subgroups import (
    ADJUSTMENT, PINNED, RULE, call, frame, last_call, run_folder, small,
)

ROW_KEYS = {"policy_value", "n", "n_positive", "ci_lower", "ci_upper"}
ANALYST_PROMPT = Path(__file__).resolve().parent.parent / "agent_prompts" / "analyst_causal_itr.yaml"


# --------------------------------------------------------------------------
# the result
# --------------------------------------------------------------------------
def test_the_result_is_the_same_eight_values_for_code_that_walks_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = call(frame())
    assert isinstance(out, dict)
    assert list(out) == list(PINNED) and len(out) == 8
    assert out == dict(out)
    for key, value in PINNED.items():
        assert out[key] == (value if isinstance(value, (str, int)) else pytest.approx(value, abs=1e-12))
    for name in ("value_gain", "gain", "subgroup_value_parity"):
        assert name not in list(out) and name not in out.keys()
        assert name not in dict(out) and name not in {**out}
        assert name not in [key for key, _value in out.items()]
    assert sorted(json.loads(json.dumps(out))) == sorted(PINNED)
    assert {key: float(value) for key, value in out.items() if key != "se_method"}


def test_value_gain_and_gain_give_the_gain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = call(small(), n_boot=5)
    gain = out["value_gain_vs_best_constant"]
    assert out["value_gain"] == gain and out["gain"] == gain
    assert out.get("value_gain") == gain and out.get("gain") == gain
    assert out.get("value_gain", 1.0) == gain
    assert out.get("policy_value") == out["policy_value"]


def test_the_names_answer_however_the_code_asks(tmp_path, monkeypatch):
    """The fresh review's list: in, pop, setdefault and copy() lost the names without a word."""
    run_folder(tmp_path, monkeypatch)
    out = call(small(), n_boot=5)
    gain, rows = out["value_gain_vs_best_constant"], out["subgroup_value_parity"]
    assert rows and "value_gain" in out and "gain" in out and "subgroup_value_parity" in out
    assert out.pop("value_gain") == gain and out.pop("value_gain", None) == gain
    assert out.pop("subgroup_value_parity", {}) == rows
    assert out.setdefault("subgroup_value_parity", {}) == rows and out.setdefault("gain", 0.0) == gain
    assert list(out) == list(PINNED)                 # nothing was stored or removed for them
    assert out["subgroup_value_parity"] == rows      # and nothing hides the rows afterwards
    twin = out.copy()
    assert twin == dict(out) and list(twin) == list(PINNED)
    assert twin["value_gain"] == gain and twin["subgroup_value_parity"] == rows
    assert "notes" not in round_95_lines(twin)
    value = out["policy_value"]
    assert out.pop("policy_value") == value            # an item is still popped
    assert "policy_value" not in out and out.setdefault("extra", 3) == 3 and out["extra"] == 3
    assert "nope" not in out and out.pop("nope", "absent") == "absent"
    with pytest.raises(KeyError):
        out.pop("nope")


def test_a_plain_copy_holds_the_eight_values_only(tmp_path, monkeypatch):
    """dict(), ** and update() cannot be reached: the docstring says so, and the contract finds the call."""
    run_folder(tmp_path, monkeypatch)
    out = call(small(), n_boot=5)
    other = {}
    other.update(out)
    for plain in (dict(out), {**out}, other):
        assert type(plain) is dict and sorted(plain) == sorted(PINNED)
        assert round_95_lines(plain)["notes"] == "M7 failed: 'value_gain'"


def test_any_other_name_is_still_a_key_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = call(small(), n_boot=5)
    for name in ("value_gain_ci_lower", "policy_value_ci", "mu0_term", "", 7, None):
        with pytest.raises(KeyError):
            out[name]
        assert out.get(name) is None and out.get(name, "absent") == "absent"


def round_95_lines(result) -> dict:
    """The M7 block of round 95's ho_itr analysis code, last cycle, as recorded."""
    m7 = {"policy_value": None, "value_treat_all": None, "value_treat_none": None,
          "value_gain_vs_best_constant": None, "gain_ci_lower": None, "gain_ci_upper": None}
    try:
        m7["policy_value"] = float(result["policy_value"])
        m7["value_treat_all"] = float(result["value_treat_all"])
        m7["value_treat_none"] = float(result["value_treat_none"])
        m7["value_gain_vs_best_constant"] = float(result["value_gain"])
        m7["gain_ci_lower"] = float(result["gain_ci_lower"])
        m7["gain_ci_upper"] = float(result["gain_ci_upper"])
    except Exception as exc:  # noqa: BLE001 - the recorded code caught everything
        m7["notes"] = f"M7 failed: {exc}"
    return m7


def test_round_95s_lines_keep_their_interval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = call(small(), n_boot=5)
    before = round_95_lines(dict(out))            # a plain dict: what the helper returned until now
    assert before["notes"] == "M7 failed: 'value_gain'"
    assert before["gain_ci_lower"] is None and before["gain_ci_upper"] is None
    after = round_95_lines(out)
    assert "notes" not in after
    assert after["value_gain_vs_best_constant"] == out["value_gain_vs_best_constant"]
    assert after["gain_ci_lower"] == out["gain_ci_lower"] and after["gain_ci_upper"] == out["gain_ci_upper"]


def test_a_get_with_no_default_no_longer_gives_none_for_the_gain(tmp_path, monkeypatch):
    """Round 1's ho_itr code: float(r.get("value_gain")) if r.get("value_gain") is not None else None."""
    monkeypatch.chdir(tmp_path)
    out = call(small(), n_boot=5)
    recorded = float(out.get("value_gain")) if out.get("value_gain") is not None else None
    assert recorded == out["value_gain_vs_best_constant"]
    assert dict(out).get("value_gain") is None


# --------------------------------------------------------------------------
# the rows the result hands over
# --------------------------------------------------------------------------
def test_the_result_hands_over_the_rows_of_its_own_call(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch)
    out = call(frame())
    rows = out["subgroup_value_parity"]
    assert rows == last_call(folder)["subgroup_value_parity"]
    assert sorted(rows) == ["X1RACE", "X1SEX"]
    for levels in rows.values():
        for row in levels.values():
            assert set(row) == ROW_KEYS
    weighted = sum(row["policy_value"] * row["n"] for row in rows["X1SEX"].values()) / len(frame())
    assert weighted == pytest.approx(out["policy_value"], abs=1e-12)
    assert out.get("subgroup_value_parity") == rows


def test_each_hand_over_is_a_copy(tmp_path, monkeypatch):
    run_folder(tmp_path, monkeypatch)
    out = call(small(), n_boot=5)
    first = out["subgroup_value_parity"]
    kept = copy.deepcopy(first)
    first["X1SEX"]["Female"]["policy_value"] = -1.0
    first.clear()
    assert out["subgroup_value_parity"] == kept


def test_without_a_run_folder_or_a_group_the_rows_are_an_empty_mapping(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert call(small(), n_boot=5)["subgroup_value_parity"] == {}
    folder = run_folder(tmp_path, monkeypatch, header=None)
    out = call(small(), n_boot=5)
    assert out["subgroup_value_parity"] == {} and out.get("subgroup_value_parity") == {}
    assert last_call(folder)["subgroup_value_parity"] == {}


def test_a_failed_record_does_not_take_the_rows_or_the_values_away(tmp_path, monkeypatch):
    run_folder(tmp_path, monkeypatch)

    def refuse(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(analysis_helpers, "_itr_write_policy_value_record", refuse)
    out = call(small(), n_boot=5)
    assert list(out) == list(PINNED)
    assert sorted(out["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]


def test_the_run_folders_copy_of_the_module_answers_the_same(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    (run / analysis_helpers.ITR_PROTECTED_FILE).write_text("X1SEX\nFemale\n", encoding="utf-8")
    shutil.copy2(analysis_helpers.__file__, run / "analysis_helpers.py")
    spec = importlib.util.spec_from_file_location("analysis_helpers_names_copy", run / "analysis_helpers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    df = small()
    out = module.itr_crossfit_policy_value(df, "T", "Y", ADJUSTMENT, RULE, groups=df["_school_id"].to_numpy(), n_boot=5)
    assert out["value_gain"] == out["value_gain_vs_best_constant"]
    assert sorted(out["subgroup_value_parity"]) == ["X1SEX"]
    assert "notes" not in round_95_lines(out)


def test_a_copy_made_with_the_copy_module_still_answers(tmp_path, monkeypatch):
    run_folder(tmp_path, monkeypatch)
    out = call(small(), n_boot=5)
    for twin in (copy.copy(out), copy.deepcopy(out)):
        assert twin == dict(out)
        assert twin["value_gain"] == out["value_gain_vs_best_constant"]
        assert twin["subgroup_value_parity"] == out["subgroup_value_parity"]


# --------------------------------------------------------------------------
# what the Analyst is told
# --------------------------------------------------------------------------
def contract_line(path: str) -> str:
    block = figure_contract.analyst_display_contract_block("itr")
    lines = [line for line in block.splitlines() if line.startswith("- " + path + ": ")]
    assert len(lines) == 1, lines
    return lines[0]


def test_the_contract_names_every_key_the_helper_returns_and_no_other_gain_name():
    line = contract_line("results.estimates.M7")
    for key in PINNED:
        assert re.search(r"(?<![A-Za-z_])" + re.escape(key) + r"(?![A-Za-z_])", line), key
    assert not re.search(r"(?<![A-Za-z_])value_gain(?![A-Za-z_])", line)
    assert "itr_crossfit_policy_value" in line


def test_the_contract_gives_the_rows_one_shape_and_their_source():
    line = contract_line("results.estimates.M7.subgroup_value_parity")
    assert "{policy_value, n, n_positive, ci_lower, ci_upper}" in line
    assert "value_difference" not in line
    assert 'result["' + analysis_helpers.ITR_SUBGROUP_ROWS_KEY + '"]' in line
    assert "never a difference" in line
    assert "n_positive only for a 0/1 outcome" in line
    assert "an interval only for a level in ten or more clusters" in line
    assert analysis_helpers.ITR_SUBGROUP_MIN_CLUSTERS == 10


def test_the_contract_the_output_schema_and_the_helper_agree(tmp_path, monkeypatch):
    schema = ANALYST_PROMPT.read_text(encoding="utf-8")
    for key in PINNED:
        assert '"' + key + '"' in schema, key
    assert "variable -> level -> {policy_value, n, n_positive, ci_lower, ci_upper}" in schema
    assert "variable -> level -> {policy_value, n, n_positive, ci_lower, ci_upper}" in contract_line(
        "results.estimates.M7.subgroup_value_parity")
    run_folder(tmp_path, monkeypatch)
    rows = call(small(), n_boot=5)["subgroup_value_parity"]
    assert {key for levels in rows.values() for row in levels.values() for key in row} == ROW_KEYS
    df = small()
    df["Y"] = df["Y"] + df["x1"]                       # not a 0/1 outcome: no count of positives
    rows = call(df, n_boot=5, groups=None)["subgroup_value_parity"]
    assert {key for levels in rows.values() for row in levels.values() for key in row} == ROW_KEYS - {"n_positive"}
    few = small()
    few["_school_id"] = few["_school_id"] % 8          # eight clusters: no interval
    rows = call(few, n_boot=5)["subgroup_value_parity"]
    assert {key for levels in rows.values() for row in levels.values() for key in row} == {"policy_value", "n", "n_positive"}


def test_the_contracts_paths_are_what_they_were():
    """Only the two descriptions change: the spec-lock gate reads the paths."""
    assert sorted(figure_contract.analyst_display_contract("itr")) == [
        "data_report.analytic_n",
        "data_report.class_balance",
        "data_report.n_test",
        "data_report.n_train",
        "results.analytic_n",
        "results.estimates.M6.policy_rule_text",
        "results.estimates.M7",
        "results.estimates.M7.subgroup_value_parity",
    ]
