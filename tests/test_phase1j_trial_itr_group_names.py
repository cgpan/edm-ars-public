"""The fix trial (2026-11-11): where the subgroup rows' group names come from.

Until now the policy-value helper took its group names from the header of the
run's protected-attribute file. The data-preparation code writes that file
anew in each of its cycles. In dev round 95's ho_itr_apmath_college run its
last cycle named two scores (the mathematics score and status) and neither sex
nor race, the helper had no group, and the paper's subgroup table printed the
analysis code's own rows. In x1mtheff_itr the file named sex alone, so race
had no row.

Now the host lists the dataset's protected attributes in the frame record,
which it writes itself after every data-preparation cycle. Those names are
candidates whenever the frame holds them; the file can add a name. Where the
file does not name an attribute's levels, the host's own record of the
extract's values does (data_report.json, value_labels).

These tests pin the frame record, the call that fills it, the helper's
candidates, the two sources of level names and what each refusal says.
"""
from __future__ import annotations

import ast
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers, causal_frame, itr_contract
from src.dataset_adapter import (
    ASSISTments0910Adapter, DIDPanelAdapter, ELS2002Adapter, HSLS09Adapter,
)
from src import orchestrator
from tests.test_phase1j_trial_itr_subgroups import ADJUSTMENT, RULE, call, frame, last_call, small

HSLS = HSLS09Adapter().get_protected_attributes()
ROUND_95_HEADER = "X1TXMTSCOR,X1SES"
SEX_LABELS = {"role": "adjustment", "observed": {"Male": 11973, "Female": 11524, "<NA>": 6},
              "registry_codebook_codes": {"1": "Male", "2": "Female", "-9": "Missing"}}
RACE_LABELS = {"role": "adjustment", "observed": {"A": 400, "B": 410, "C": 390, "<NA>": 31}}


def scored(df: pd.DataFrame) -> pd.DataFrame:
    """frame() with the two scores round 95's protected file named."""
    df = df.copy()
    df["X1SES"] = df["x1"] * 0.7
    df["X1TXMTSCOR"] = 50 + 10 * df["x2"]
    return df


def folder_with(tmp_path: Path, monkeypatch, listed=HSLS, header: str | None = ROUND_95_HEADER,
                first_row: str = "51.2,0.3", labels: dict | None = None) -> Path:
    record = {} if listed is None else {analysis_helpers.ITR_FRAME_ATTRIBUTES_KEY: list(listed)}
    (tmp_path / analysis_helpers.ITR_FRAME_RECORD).write_text(json.dumps(record), encoding="utf-8")
    if header is not None:
        (tmp_path / analysis_helpers.ITR_PROTECTED_FILE).write_text(header + "\n" + first_row + "\n", encoding="utf-8")
    if labels is not None:
        (tmp_path / analysis_helpers.ITR_DATA_REPORT).write_text(
            json.dumps({"value_labels": labels}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --------------------------------------------------------------------------
# the frame record and the call that fills it
# --------------------------------------------------------------------------
def write_causal_inputs(folder: Path, df: pd.DataFrame) -> None:
    features = df.drop(columns=["Y", "_school_id"])
    cut = len(df) * 3 // 4
    features.iloc[:cut].to_csv(folder / "train_X.csv", index=False)
    features.iloc[cut:].to_csv(folder / "test_X.csv", index=False)
    df[["Y"]].iloc[:cut].to_csv(folder / "train_y.csv", index=False)
    df[["Y"]].iloc[cut:].to_csv(folder / "test_y.csv", index=False)
    df[["_school_id"]].iloc[:cut].to_csv(folder / "train_school_ids.csv", index=False)
    df[["_school_id"]].iloc[cut:].to_csv(folder / "test_school_ids.csv", index=False)


def test_the_frame_record_carries_the_list_only_when_it_is_given(tmp_path):
    write_causal_inputs(tmp_path, small())
    spec = {"treatment": {"variable": "T"}}
    plain = causal_frame.build_causal_analysis_frame(str(tmp_path), spec)
    assert "protected_attributes" not in plain
    assert "protected_attributes" not in json.loads((tmp_path / "analysis_frame.json").read_text(encoding="utf-8"))
    listed = causal_frame.build_causal_analysis_frame(str(tmp_path), spec, protected_attributes=HSLS)
    on_disk = json.loads((tmp_path / "analysis_frame.json").read_text(encoding="utf-8"))
    assert listed["protected_attributes"] == HSLS == on_disk["protected_attributes"]
    assert {key: value for key, value in listed.items() if key != "protected_attributes"} == plain
    empty = causal_frame.build_causal_analysis_frame(str(tmp_path), spec, protected_attributes=[])
    assert empty["protected_attributes"] == []
    odd = causal_frame.build_causal_analysis_frame(str(tmp_path), spec, protected_attributes=["X1SEX", None, " ", 3])
    assert odd["protected_attributes"] == ["X1SEX"]


@pytest.mark.parametrize("adapter", [HSLS09Adapter(), ELS2002Adapter(), DIDPanelAdapter(), ASSISTments0910Adapter()])
def test_the_host_asks_the_dataset_adapter(adapter):
    assert orchestrator._adapter_protected_attributes(adapter) == adapter.get_protected_attributes()


def test_an_adapter_that_cannot_answer_leaves_the_record_as_it_was():
    class Broken:
        def get_protected_attributes(self):
            raise RuntimeError("no registry")

    class Odd:
        def get_protected_attributes(self):
            return "X1SEX"

    assert orchestrator._adapter_protected_attributes(Broken()) is None
    assert orchestrator._adapter_protected_attributes(Odd()) is None
    assert orchestrator._adapter_protected_attributes(None) is None


def test_the_one_call_that_writes_the_frame_passes_the_adapters_list():
    """The call sits deep in the data-preparation stage; its arguments are read from the source."""
    source = Path(orchestrator.__file__)
    calls = [
        node for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "build_causal_analysis_frame"
    ]
    assert len(calls) == 1
    keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    value = keywords["protected_attributes"]
    assert isinstance(value, ast.Call) and value.func.id == "_adapter_protected_attributes"
    assert ast.unparse(value.args[0]) == "getattr(self, 'dataset_adapter', None)"


def test_the_data_preparation_stage_writes_the_list_into_the_record(tmp_path):
    """The stage's own method, with a stand-in host: the record on disk holds the adapter's names."""
    from unittest.mock import MagicMock

    write_causal_inputs(tmp_path, small())
    host = types.SimpleNamespace(
        ctx=types.SimpleNamespace(
            research_spec={"task_type": "causal_itr", "treatment": {"variable": "T"}},
            output_dir=str(tmp_path), data_report=None),
        _log=MagicMock(), _abort=MagicMock(), data_engineer=MagicMock(),
        dataset_adapter=HSLS09Adapter(),
    )
    host._run_post_de_preflight = MagicMock(return_value=None)
    orchestrator.Orchestrator._validate_de_outputs(host, {"validation_passed": True, "analytic_n": 15000})
    record = json.loads((tmp_path / "analysis_frame.json").read_text(encoding="utf-8"))
    assert record["protected_attributes"] == HSLS
    assert host.ctx.causal_analysis_frame["protected_attributes"] == HSLS
    host.dataset_adapter = None
    orchestrator.Orchestrator._validate_de_outputs(host, {"validation_passed": True, "analytic_n": 15000})
    assert "protected_attributes" not in json.loads((tmp_path / "analysis_frame.json").read_text(encoding="utf-8"))


def test_the_helper_reads_the_record_the_host_writes(tmp_path, monkeypatch):
    """End to end: the real frame builder's record, then the helper in that folder."""
    write_causal_inputs(tmp_path, small())
    record = causal_frame.build_causal_analysis_frame(
        str(tmp_path), {"treatment": {"variable": "T"}}, protected_attributes=HSLS)
    monkeypatch.chdir(tmp_path)
    df = pd.read_csv(record["path"])
    out = analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", ADJUSTMENT, RULE, groups=df[record["group_col"]].to_numpy() if record["group_col"] in df else None,
        n_boot=5)
    assert sorted(out["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]
    assert sorted(last_call(tmp_path)["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]


# --------------------------------------------------------------------------
# the candidates
# --------------------------------------------------------------------------
def test_round_95s_file_no_longer_takes_the_groups_away(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, labels={"X1SEX": SEX_LABELS, "X1RACE": RACE_LABELS})
    df = scored(frame())
    out = call(df, n_boot=20)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]
    assert sorted(recorded["subgroup_value_parity"]["X1SEX"]) == ["Female", "Male"]
    assert sorted(recorded["subgroup_value_parity"]["X1RACE"]) == ["A", "B", "C"]
    assert itr_contract.subgroup_value_parity_problems(recorded["subgroup_value_parity"]) == []
    assert out["subgroup_value_parity"] == recorded["subgroup_value_parity"]
    skipped = recorded["subgroup_attributes_skipped"]
    assert sorted(skipped) == ["X1SES", "X1TXMTSCOR"]
    assert "distinct values" in skipped["X1TXMTSCOR"]
    assert "not whole" in skipped["X1SES"] or "distinct values" in skipped["X1SES"]


def test_the_same_folder_without_the_list_gives_no_row(tmp_path, monkeypatch):
    """What round 95 had: the file's two scores and nothing else."""
    folder = folder_with(tmp_path, monkeypatch, listed=None)
    call(scored(small()), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert sorted(recorded["subgroup_attributes_skipped"]) == ["X1SES", "X1TXMTSCOR"]


def test_a_file_that_names_sex_alone_no_longer_leaves_race_out(tmp_path, monkeypatch):
    """Round 95's x1mtheff_itr: the frame held race columns, the file named sex."""
    folder = folder_with(tmp_path, monkeypatch, header="X1SEX", first_row="Female")
    call(small(), n_boot=5)
    assert sorted(last_call(folder)["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]


def test_the_file_can_add_a_name_the_list_does_not_hold(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, listed=["X1SEX"], header="X1RACE", first_row="A")
    call(small(), n_boot=5)
    assert sorted(last_call(folder)["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]


def test_a_listed_name_the_frame_does_not_hold_is_no_candidate_and_leaves_no_reason(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, listed=["X1SEX", "X1SES_U", "X1SESQ5", "BYSEX"], header=None)
    call(small(), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1SEX"]
    assert recorded["subgroup_attributes_skipped"] == {}
    assert recorded["subgroup_note"] is None


def test_the_treatment_and_the_outcome_are_never_candidates(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, listed=["T", "Y", "X1SEX"], header=None)
    call(small(), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1SEX"]
    assert recorded["subgroup_attributes_skipped"] == {}


def test_the_columns_decide_not_the_order_of_the_list():
    names = analysis_helpers._itr_subgroup_attributes(
        "/nonexistent", columns=["x", "X1RACE_A", "X1SEX_Male", "X1SES"])
    assert names == []                         # no frame record: no list
    assert analysis_helpers._itr_subgroup_attributes("/nonexistent") == []


@pytest.mark.parametrize("text", [
    "", "not json", "[]", '"X1SEX"', '{"protected_attributes": "X1SEX"}',
    '{"protected_attributes": {"X1SEX": 1}}', '{"protected_attributes": [null, 3, "", " "]}',
])
def test_a_frame_record_without_a_usable_list_leaves_the_files_names(tmp_path, monkeypatch, text):
    folder = folder_with(tmp_path, monkeypatch, listed=None, header="X1SEX", first_row="Female")
    (folder / analysis_helpers.ITR_FRAME_RECORD).write_text(text, encoding="utf-8")
    out = call(small(), n_boot=5)
    assert sorted(last_call(folder)["subgroup_value_parity"]) == ["X1SEX"]
    assert sorted(out["subgroup_value_parity"]) == ["X1SEX"]


def test_a_protected_file_that_cannot_be_read_takes_no_listed_name_away(tmp_path, monkeypatch):
    """The fresh review: one byte that is not UTF-8 anywhere in the file left every attribute without a row."""
    folder = folder_with(tmp_path, monkeypatch, header=None, labels={"X1SEX": SEX_LABELS})
    (folder / analysis_helpers.ITR_PROTECTED_FILE).write_bytes(b"X1SEX,X1RACE\nFemale,A\n\xff\xfe broken\n")
    out = call(small(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_error"] is None
    assert sorted(recorded["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]
    assert sorted(out["subgroup_value_parity"]) == ["X1RACE", "X1SEX"]
    assert analysis_helpers._itr_protected_levels(str(folder), ["X1SEX", "X1RACE"]) == {}


def test_without_the_list_such_a_file_names_nothing_and_fails_nothing(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, listed=None, header=None)
    (folder / analysis_helpers.ITR_PROTECTED_FILE).write_bytes(b"\xff\xfeX1SEX\nFemale\n")
    out = call(small(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_error"] is None and recorded["subgroup_value_parity"] == {}
    assert out["value_gain"] == out["value_gain_vs_best_constant"]


def test_a_header_of_encoded_columns_does_not_displace_the_listed_names(tmp_path, monkeypatch):
    """The fresh review: with such a header each dummy became an attribute with levels 0 and 1."""
    header = "X1SEX_Female,X1SEX_Male,X1RACE_A,X1RACE_B,X1RACE_C"
    folder = folder_with(tmp_path, monkeypatch, header=header, first_row="1,0,1,0,0")
    call(small(), n_boot=5)
    recorded = last_call(folder)
    rows = recorded["subgroup_value_parity"]
    assert sorted(rows) == ["X1RACE", "X1SEX"]
    assert sorted(rows["X1SEX"]) == ["Female", "Male"] and sorted(rows["X1RACE"]) == ["A", "B", "C"]
    assert recorded["subgroup_attributes_skipped"] == {}
    assert analysis_helpers._itr_subgroup_attributes(
        str(folder), columns=list(small().columns)) == ["X1SEX", "X1RACE"]


def test_the_hosts_record_overrules_a_file_that_lacks_the_level(tmp_path, monkeypatch):
    """The fresh review: the test split's file held A, B, C; the host's record of the extract named D too."""
    labels = {"X1RACE": {"observed": {"A": 400, "B": 410, "C": 390, "D": 71, "<NA>": 3}}}
    folder = folder_with(tmp_path, monkeypatch, header="X1RACE", first_row="A\nB\nC", labels=labels)
    call(with_unrecorded_race(small()), n_boot=5)
    recorded = last_call(folder)
    assert "X1RACE" not in recorded["subgroup_value_parity"]
    assert recorded["subgroup_attributes_skipped"]["X1RACE"].endswith("a level of the data report has no column (D)")
    assert "X1RACE" not in recorded["subgroup_rows_without_a_level"]
    (folder / analysis_helpers.ITR_DATA_REPORT).unlink()            # the file alone: as before this batch
    call(with_unrecorded_race(small()), n_boot=5)
    assert sorted(last_call(folder)["subgroup_value_parity"]["X1RACE"]) == ["A", "B", "C"]


def test_a_listed_score_is_left_out_of_the_readers_note(tmp_path, monkeypatch):
    """Status is on the dataset's list and is a score: the record says why it has no row, the note does not."""
    folder = folder_with(tmp_path, monkeypatch, header=None, labels={"X1SEX": SEX_LABELS, "X1RACE": RACE_LABELS})
    call(scored(small()), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_attributes_skipped"]) == ["X1SES"]
    assert recorded["subgroup_note"] is None
    folder = folder_with(tmp_path, monkeypatch, labels={"X1SEX": SEX_LABELS, "X1RACE": RACE_LABELS})
    call(scored(small()), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_attributes_skipped"]) == ["X1SES", "X1TXMTSCOR"]
    assert recorded["subgroup_note"] == (
        "Not reported, because the analysis frame does not record its levels: X1TXMTSCOR.")
    assert analysis_helpers._itr_not_a_category(recorded["subgroup_attributes_skipped"]["X1SES"])
    assert not analysis_helpers._itr_not_a_category("only one indicator column of X1SEX is in the frame")


def test_a_listed_group_that_cannot_be_labelled_stays_in_the_note(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, header=None)        # no record names the race levels
    call(with_unrecorded_race(small()), n_boot=5)
    recorded = last_call(folder)
    assert "X1RACE" in recorded["subgroup_attributes_skipped"]
    assert recorded["subgroup_note"] == "Not reported, because the analysis frame does not record its levels: X1RACE."


def test_a_prefix_alone_does_not_make_a_candidate(tmp_path, monkeypatch):
    """X1SES_U is a column of its own, not a level of X1SES; X1SEXUAL is not X1SEX_."""
    folder = folder_with(tmp_path, monkeypatch, listed=["X1SES", "X1SES_U", "X1SEX"], header=None)
    df = small().rename(columns={"X1SEX_Female": "X1SEXF", "X1SEX_Male": "X1SEXM"})
    df["X1SES_U"] = df["x1"]
    adjustment = ["x1", "x2", "X1SEXM", "X1RACE_B", "X1RACE_C"]
    analysis_helpers.itr_crossfit_policy_value(
        df, "T", "Y", adjustment, RULE, groups=df["_school_id"].to_numpy(), n_boot=5)
    recorded = last_call(folder)
    assert recorded["subgroup_value_parity"] == {}
    assert sorted(recorded["subgroup_attributes_skipped"]) == ["X1SES", "X1SES_U"]


# --------------------------------------------------------------------------
# the level names: the file's, then the host's
# --------------------------------------------------------------------------
def with_unrecorded_race(df: pd.DataFrame, rows: int = 20) -> pd.DataFrame:
    df = df.copy()
    df.loc[: rows - 1, ["X1RACE_A", "X1RACE_B", "X1RACE_C"]] = 0
    return df


def test_rows_with_no_level_are_left_out_when_the_host_names_every_level(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch, labels={"X1SEX": SEX_LABELS, "X1RACE": RACE_LABELS})
    df = with_unrecorded_race(scored(frame()))
    call(df, n_boot=20)
    recorded = last_call(folder)
    assert recorded["subgroup_rows_without_a_level"]["X1RACE"] == 20
    assert sum(row["n"] for row in recorded["subgroup_value_parity"]["X1RACE"].values()) == len(df) - 20
    assert "20 of the 1,200 students have no single recorded level of X1RACE" in recorded["subgroup_note"]


def test_without_any_record_of_the_levels_such_rows_are_not_guessed(tmp_path, monkeypatch):
    folder = folder_with(tmp_path, monkeypatch)
    call(with_unrecorded_race(scored(small())), n_boot=5)
    recorded = last_call(folder)
    assert sorted(recorded["subgroup_value_parity"]) == ["X1SEX"]
    assert recorded["subgroup_attributes_skipped"]["X1RACE"].endswith("the protected file does not name its levels")


def test_a_level_the_host_names_and_the_frame_lacks_stops_the_attribute(tmp_path, monkeypatch):
    """A reference level left out of the columns: its students would be the rows with none set."""
    labels = {"X1RACE": {"observed": {"A": 400, "B": 410, "C": 390, "D": 55, "<NA>": 31}}}
    folder = folder_with(tmp_path, monkeypatch, labels=labels)
    call(with_unrecorded_race(scored(small())), n_boot=5)
    recorded = last_call(folder)
    assert "X1RACE" not in recorded["subgroup_value_parity"]
    assert recorded["subgroup_attributes_skipped"]["X1RACE"].endswith("a level of the data report has no column (D)")


def test_a_host_record_that_may_be_cut_short_is_not_used(tmp_path, monkeypatch):
    """The host keeps the ten most common values: ten entries may not be all of them."""
    observed = {"A": 400, "B": 410, "C": 390}
    observed.update({"extra%d" % i: 1 for i in range(analysis_helpers.ITR_VALUE_LABELS_KEPT - 3)})
    assert len(observed) == analysis_helpers.ITR_VALUE_LABELS_KEPT
    folder = folder_with(tmp_path, monkeypatch, labels={"X1RACE": {"observed": observed}})
    assert analysis_helpers._itr_host_levels(str(folder), ["X1RACE"]) == {}
    call(with_unrecorded_race(scored(small())), n_boot=5)
    assert "X1RACE" in last_call(folder)["subgroup_attributes_skipped"]


def test_either_source_that_names_only_levels_with_columns_is_enough(tmp_path, monkeypatch):
    """The file holds codes, the host the labels the columns are named by (or the other way round)."""
    labels = {"X1RACE": RACE_LABELS}
    folder = folder_with(tmp_path, monkeypatch, header="X1RACE", first_row="1", labels=labels)
    call(with_unrecorded_race(small()), n_boot=5)
    assert sorted(last_call(folder)["subgroup_value_parity"]["X1RACE"]) == ["A", "B", "C"]
    labels = {"X1RACE": {"observed": {"1": 400, "2": 410, "3": 390}}}
    (folder / analysis_helpers.ITR_DATA_REPORT).write_text(json.dumps({"value_labels": labels}), encoding="utf-8")
    (folder / analysis_helpers.ITR_PROTECTED_FILE).write_text("X1RACE\nA\nB\nC\n", encoding="utf-8")
    call(with_unrecorded_race(small()), n_boot=5)
    assert sorted(last_call(folder)["subgroup_value_parity"]["X1RACE"]) == ["A", "B", "C"]
    (folder / analysis_helpers.ITR_PROTECTED_FILE).write_text("X1RACE\n1\n2\n", encoding="utf-8")
    call(with_unrecorded_race(small()), n_boot=5)
    recorded = last_call(folder)
    assert "X1RACE" not in recorded["subgroup_value_parity"]
    assert recorded["subgroup_attributes_skipped"]["X1RACE"].endswith(
        "a level of the protected file has no column (1, 2)")


@pytest.mark.parametrize("text", [
    "", "not json", "[]", '{"value_labels": []}', '{"value_labels": {"X1RACE": 3}}',
    '{"value_labels": {"X1RACE": {"observed": ["A", "B"]}}}', '{"value_labels": {"X1RACE": {"observed": {"<NA>": 4}}}}',
])
def test_a_data_report_without_usable_labels_names_no_level(tmp_path, text):
    (tmp_path / analysis_helpers.ITR_DATA_REPORT).write_text(text, encoding="utf-8")
    assert analysis_helpers._itr_host_levels(str(tmp_path), ["X1RACE", "X1SEX"]) == {}
    assert analysis_helpers._itr_host_levels(str(tmp_path / "missing"), ["X1RACE"]) == {}


def test_the_hosts_levels_leave_out_the_missing_marker_and_blank_names(tmp_path):
    labels = {"X1SEX": SEX_LABELS, "X1RACE": {"observed": {" A ": 1, "": 2, "<NA>": 3}}}
    (tmp_path / analysis_helpers.ITR_DATA_REPORT).write_text(json.dumps({"value_labels": labels}), encoding="utf-8")
    assert analysis_helpers._itr_host_levels(str(tmp_path), ["X1SEX", "X1RACE", "X1SES"]) == {
        "X1SEX": {"Male", "Female"}, "X1RACE": {"A"}}


def test_the_rows_still_add_up_and_the_values_are_what_they_were(tmp_path, monkeypatch):
    """The names change which rows are formed, never a number in them or in the result."""
    folder = folder_with(tmp_path, monkeypatch, labels={"X1SEX": SEX_LABELS, "X1RACE": RACE_LABELS})
    df = scored(frame())
    out = call(df, n_boot=20)
    monkeypatch.chdir(tmp_path.parent)
    outside = call(df, n_boot=20)
    assert dict(out) == dict(outside)
    rows = last_call(folder)["subgroup_value_parity"]
    for levels in rows.values():
        assert sum(row["n"] for row in levels.values()) == len(df)
        weighted = sum(row["policy_value"] * row["n"] for row in levels.values()) / len(df)
        assert weighted == pytest.approx(out["policy_value"], abs=1e-12)
    assert np.isfinite([row["policy_value"] for levels in rows.values() for row in levels.values()]).all()
