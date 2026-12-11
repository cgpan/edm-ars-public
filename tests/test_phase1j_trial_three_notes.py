"""The fix trial, after run 8 (2026-11-13): three keys the Writer took for
something else in dev round 98.

1. ho_itr_apmath_college gave data_report.class_balance.1, the outcome's rate
   (.76), three times as the share of students who received the treatment
   (about .15). The key table called the key "class balance / 1".
2. The same paper's subgroup table had rows named 0 to 8, the analysis frame's
   own codes, and the Writer called 8 "White, the largest recorded group". The
   data report's codebook, which the Writer is also shown, numbers the levels
   another way (there 8 is White).
3. x1mtheff_itr wrote "9,578 students dropped for a missing outcome" from the
   flow record's outcome stage, which holds the Data Engineer's analytic n;
   3,410 of those rows lacked the treatment.

Each key now has a note that says what its record knows, and the subgroup
table says its numbered rows are codes. No number, key, record, check or fixed
sentence changes. The records below are round 98's own.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from src import tables
from src.fact_position import position_notes
from src.fact_sheet import code_sentences
from src.itr_contract import HELPER_SUBGROUP_SOURCE
from src.numbers import inventory, verified_numbers_block

LABEL = "ever attended any postsecondary institution by the end of February 2016"
OUTCOME_1 = "about the outcome: students in outcome class 1; not the share or number of treated students"
OUTCOME_0 = "about the outcome: students in outcome class 0; not the share or number of treated students"
STAGE_SOURCE = "data_report.analytic_n (defined on a non-missing outcome)"
STAGE_NOTE = (
    "the DataEngineer's analytic_n drops rows with a missing outcome before any other "
    "selection; no finer outcome-drop key is recorded"
)
FLOW_N = "what data preparation kept; this stage's record holds no separate count of students with an observed outcome"
FLOW_DROPPED = (
    "rows of the extract that data preparation left out, for a missing outcome or for another "
    "reason such as a missing treatment; this stage's record does not separate the reasons"
)
FLOW_DROPPED_NO_TREATMENT = (
    "rows of the extract that data preparation left out, for a missing outcome or for another "
    "reason; this stage's record does not separate the reasons"
)
CODE_TAIL = "; the frame's record gives no label for this code, and it need not be the codebook's code of the same number"
TABLE_CODES = (
    "A row named by a number is named by the analysis frame's own code for that level; "
    "the frame's record gives no label for the codes, and they need not be the codebook's codes."
)
LABELS = {"X1SEX": "Student's sex", "X1RACE": "Student's race/ethnicity"}


def _flow(extract: int, kept: int, task_type: str = "causal_itr") -> dict:
    return {
        "schema": "participant_flow/1",
        "task_type": task_type,
        "stages": {
            "extract": {"n": extract, "applicable": True, "source": "data_report.original_n"},
            "outcome_observed": {
                "n": kept, "applicable": True, "source": STAGE_SOURCE,
                "dropped": extract - kept, "note": STAGE_NOTE,
            },
            "treatment_observed": {
                "n": kept, "applicable": True,
                "source": "data_report.analytic_n (treatment assumed complete in the analytic sample; "
                "no treatment-drop key recorded)",
            },
        },
    }


#: Round 98, x1mtheff_itr (released): the data report and the parts of the result used here.
X1_REPORT = {
    "original_n": 23503, "analytic_n": 13925, "n_train": 11177, "n_test": 2748,
    "class_balance": {"1": 0.7756552962298026, "0": 0.2243447037701975},
    "treatment_variable": "X1MTHEFF",
}
X1_RESULTS = {
    "analytic_n": 13925, "estimand": "POLICY_VALUE", "participant_flow": _flow(23503, 13925),
    "estimates": {"M7": {
        "n": 13925, "subgroup_value_parity_source": HELPER_SUBGROUP_SOURCE,
        "subgroup_value_parity": {"X1SEX": {
            "Female": {"policy_value": 0.818435, "n": 7188, "n_positive": 5839, "ci_lower": 0.802925, "ci_upper": 0.83422},
            "Male": {"policy_value": 0.752302, "n": 6737, "n_positive": 4962, "ci_lower": 0.733822, "ci_upper": 0.768323},
        }},
    }},
}
#: Round 98, ho_itr_apmath_college (blocked): the same, with its eight coded race rows
#: (policy values and interval ends to six places).
HO_REPORT = {
    "original_n": 23503, "analytic_n": 16487, "n_train": 13192, "n_test": 3295,
    "class_balance": {"1": 0.7565961060229272, "0": 0.24340389397707285},
    "treatment_variable": None,
}
HO_ROWS = {
    "0": {"policy_value": 0.980898, "n": 34, "n_positive": 28, "ci_lower": 0.946546, "ci_upper": 1.0},
    "1": {"policy_value": 0.966506, "n": 1201, "n_positive": 1092, "ci_lower": 0.939647, "ci_upper": 0.991751},
    "2": {"policy_value": 0.989241, "n": 552, "n_positive": 499, "ci_lower": 0.910662, "ci_upper": 1.0},
    "3": {"policy_value": 0.950642, "n": 107, "n_positive": 77, "ci_lower": 0.880791, "ci_upper": 1.0},
    "4": {"policy_value": 0.974677, "n": 1028, "n_positive": 873, "ci_lower": 0.918818, "ci_upper": 1.0},
    "5": {"policy_value": 0.963343, "n": 846, "n_positive": 721, "ci_lower": 0.924333, "ci_upper": 1.0},
    "7": {"policy_value": 0.968699, "n": 5280, "n_positive": 4686, "ci_lower": 0.947837, "ci_upper": 0.987035},
    "8": {"policy_value": 0.982313, "n": 663, "n_positive": 477, "ci_lower": 0.972843, "ci_upper": 0.989505},
}
HO_RESULTS = {
    "analytic_n": 16487, "estimand": "POLICY_VALUE", "participant_flow": _flow(23503, 16487),
    "estimates": {"M7": {
        "n": 9753, "subgroup_value_parity_source": HELPER_SUBGROUP_SOURCE,
        "subgroup_value_parity": {"X1RACE": HO_ROWS},
        "subgroup_value_parity_interval_cut": {"X1RACE": ["0", "2", "3", "4", "5"]},
    }},
}
RATE_1 = "data_report.class_balance.1"
RATE_0 = "data_report.class_balance.0"
STAGE = "results.participant_flow.stages.outcome_observed."
ROW = "results.estimates.M7.subgroup_value_parity.X1RACE."


def _shown(results, report):
    entries = inventory(results, report)
    notes = position_notes(entries, results, report)
    block = verified_numbers_block(entries, notes=notes)
    rows = {}
    for line in block.splitlines():
        if line.startswith("| ") and not line.startswith("| key "):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows[cells[0]] = cells
    return entries, notes, block, rows


def _code_note(code: str) -> str:
    return "the row of code " + code + " of the analysis frame" + CODE_TAIL


# --------------------------------------------------------------------------
# 1. the outcome's class balance
# --------------------------------------------------------------------------
@pytest.mark.parametrize("results, report", [(X1_RESULTS, X1_REPORT), (HO_RESULTS, HO_REPORT)])
def test_round_98s_balance_keys_say_they_are_the_outcomes(results, report) -> None:
    _entries, notes, _block, rows = _shown(results, report)
    assert notes[RATE_1] == OUTCOME_1 and notes[RATE_0] == OUTCOME_0
    assert rows[RATE_1][6] == OUTCOME_1
    # One size in these runs: the column is as it was, and no word about the data report's sample.
    assert rows[RATE_1][5] == "analytic sample"
    assert "data report" not in notes[RATE_1]


def test_before_the_fix_the_row_said_nothing_about_the_outcome() -> None:
    # The defect, kept on record: the row as the key's path alone gives it.
    block = verified_numbers_block(inventory(HO_RESULTS, HO_REPORT))
    row = [line for line in block.splitlines() if line.startswith("| " + RATE_1 + " |")][0]
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    assert cells[1] == "data report / class balance / 1 [1]"
    assert cells[4:] == ["rate", "analytic sample", ""]


def test_the_contracts_key_shape_and_the_hosts_counts_get_the_same_words() -> None:
    # Round 2's own record (the Data Engineer's class_0 / class_1, and the host's two counts).
    report = {"analytic_n": 17335, "class_balance": {
        "class_0": 0.23412913727618015, "class_1": 0.7658708627238199, "n_0": 863, "n_1": 2823}}
    results = {"analytic_n": 17335, "estimand": "POLICY_VALUE"}
    _entries, notes, _block, _rows = _shown(results, report)
    assert notes["data_report.class_balance.class_1"] == OUTCOME_1
    assert notes["data_report.class_balance.n_1"] == OUTCOME_1
    assert notes["data_report.class_balance.class_0"] == OUTCOME_0
    assert notes["data_report.class_balance.n_0"] == OUTCOME_0


@pytest.mark.parametrize("leaf, which", [("Class_1", "1"), ("CLASS_0", "0"), ("N_1", "1"), (" 1 ", "1")])
def test_the_six_names_are_read_whatever_the_case(leaf: str, which: str) -> None:
    report = {"analytic_n": 100, "class_balance": {leaf: 0.4}}
    notes = position_notes(inventory({"estimand": "ATT"}, report), {"estimand": "ATT"}, report)
    assert list(notes.values()) == [
        "about the outcome: students in outcome class " + which + "; not the share or number of treated students"
    ]


@pytest.mark.parametrize(
    "balance",
    [
        {"positive": 0.4}, {"event": 0.4}, {"true": 0.4}, {"negative": 0.6}, {"minority_share": 0.2},
        {"D_1": 0.15}, {"2": 0.1},
        # Something else kept under the same name: not known to be the outcome's.
        {"outcome": {"1": 0.76}, "apmth_credit_any": {"1": 0.15}},
        {"overall": {"class_1": 0.4}},
        # A block under one of the six names is not a rate or a count of that class.
        {"1": {"rate": 0.76}},
    ],
)
def test_any_other_leaf_under_the_balance_gets_no_note(balance) -> None:
    report = {"analytic_n": 100, "class_balance": balance}
    notes = position_notes(inventory({"estimand": "ATT"}, report), {"estimand": "ATT"}, report)
    assert not any("about the outcome" in note for note in notes.values())


def test_with_two_sizes_the_outcome_note_stands_before_the_sample_note() -> None:
    results = {"analytic_n": 10267, "estimand": "POLICY_VALUE"}
    report = {"analytic_n": 17335, "class_balance": {"class_0": 0.23412913727618015, "class_1": 0.7658708627238199}}
    _entries, notes, _block, _rows = _shown(results, report)
    assert notes["data_report.class_balance.class_1"] == (
        OUTCOME_1 + "; a figure of the data report, not of the analysis's own sample (key results.analytic_n)"
    )


def test_a_run_without_a_treatment_is_not_told_about_one() -> None:
    report = {"analytic_n": 16835, "class_balance": {"0": 0.131, "1": 0.869}}
    _entries, notes, _block, _rows = _shown({"analytic_n": 16835, "all_models": {}}, report)
    assert notes[RATE_1] == "about the outcome: students in outcome class 1"
    assert notes[RATE_0] == "about the outcome: students in outcome class 0"


@pytest.mark.parametrize(
    "results, report",
    [
        ({"estimand": "ATT"}, {"analytic_n": 100, "class_balance": {"1": 0.4}}),
        ({}, {"analytic_n": 100, "class_balance": {"1": 0.4}, "treatment_variable": "T"}),
        ({"participant_flow": {"task_type": "causal_did"}}, {"analytic_n": 100, "class_balance": {"1": 0.4}}),
    ],
)
def test_each_sign_of_a_treatment_adds_the_clause(results, report) -> None:
    _entries, notes, _block, _rows = _shown(results, report)
    assert notes[RATE_1] == OUTCOME_1


def test_only_the_three_kinds_of_key_gain_a_note() -> None:
    for results, report in ((X1_RESULTS, X1_REPORT), (HO_RESULTS, HO_REPORT)):
        _entries, notes, _block, _rows = _shown(results, report)
        new = {
            key for key, note in notes.items()
            if "about the outcome" in note or "data preparation" in note or "row of code" in note
        }
        assert new
        for key in new:
            assert key.startswith(("data_report.class_balance.", STAGE, ROW)), key


def test_the_fixed_sentences_are_what_they_were() -> None:
    # The outcome-rate sentence is written for the contract's key shape only, as
    # before; round 98's keys are 1 and 0, so these two runs have none. Known and left.
    for results, report in ((X1_RESULTS, X1_REPORT), (HO_RESULTS, HO_REPORT)):
        sentences = code_sentences(results, report, inventory(results, report), LABEL)
        assert "outcome_rate" not in sentences
    report = {"analytic_n": 16487, "class_balance": {"class_0": 0.2434, "class_1": 0.7566}}
    sentences = code_sentences({"estimand": "ATT"}, report, inventory({"estimand": "ATT"}, report), LABEL)
    assert sentences["outcome_rate"].endswith("this rate describes the whole analytic sample, not either treatment group.")


# --------------------------------------------------------------------------
# 2. subgroup rows named by a code
# --------------------------------------------------------------------------
def test_round_98s_coded_rows_say_they_are_codes() -> None:
    _entries, notes, _block, rows = _shown(HO_RESULTS, HO_REPORT)
    checked = 0
    for code in HO_ROWS:
        for field in ("n", "n_positive", "policy_value", "ci_lower", "ci_upper"):
            key = ROW + code + "." + field
            assert key in rows, key
            assert notes[key].endswith(_code_note(code)), key
            checked += 1
    assert checked == 40


def test_rows_named_by_their_levels_get_no_such_note() -> None:
    _entries, notes, _block, _rows = _shown(X1_RESULTS, X1_REPORT)
    assert not any("row of code" in note for note in notes.values())


def test_rows_the_analysis_code_wrote_itself_get_no_such_note() -> None:
    results = copy.deepcopy(HO_RESULTS)
    del results["estimates"]["M7"]["subgroup_value_parity_source"]
    _entries, notes, _block, _rows = _shown(results, HO_REPORT)
    assert not any("row of code" in note for note in notes.values())
    results["estimates"]["M7"]["subgroup_value_parity_source"] = "the analysis code"
    _entries, notes, _block, _rows = _shown(results, HO_REPORT)
    assert not any("row of code" in note for note in notes.values())


@pytest.mark.parametrize(
    "name, coded",
    [("8", True), ("-9", True), ("08", True), (" 7 ", True), ("8th grade", False), ("Q5", False), ("1.5", False), ("", False)],
)
def test_what_counts_as_a_code(name: str, coded: bool) -> None:
    results = copy.deepcopy(HO_RESULTS)
    results["estimates"]["M7"]["subgroup_value_parity"] = {"X1RACE": {name: HO_ROWS["8"]}}
    notes = position_notes(inventory(results, HO_REPORT), results, HO_REPORT)
    said = [note for note in notes.values() if "row of code" in note]
    assert bool(said) is coded
    if coded:
        assert all(note.endswith(_code_note(name.strip())) for note in said)


def test_only_a_rows_own_fields_get_the_note() -> None:
    # A number written straight under a level, or a block inside a row, is not a row's field.
    results = copy.deepcopy(HO_RESULTS)
    results["estimates"]["M7"]["subgroup_value_parity"] = {"X1RACE": {
        "8": 0.98,
        "7": {"n": 5280, "detail": {"draws": 1000}},
    }}
    notes = position_notes(inventory(results, HO_REPORT), results, HO_REPORT)
    assert "row of code" not in notes.get(ROW + "8", "")
    assert notes[ROW + "7.n"].endswith(_code_note("7"))
    assert "row of code" not in notes.get(ROW + "7.detail.draws", "")


def test_the_subgroup_table_says_its_numbered_rows_are_codes() -> None:
    table = tables._build_subgroup_values(HO_RESULTS, HO_REPORT, LABELS, "itr")
    assert [row[1] for row in table["rows"]] == ["0", "1", "2", "3", "4", "5", "7", "8"]
    assert table["notes"].count(TABLE_CODES) == 1
    assert table["notes"][-1] == TABLE_CODES


def test_a_table_of_named_rows_has_no_such_sentence() -> None:
    table = tables._build_subgroup_values(X1_RESULTS, X1_REPORT, LABELS, "itr")
    assert [row[1] for row in table["rows"]] == ["Female", "Male"]
    assert TABLE_CODES not in table["notes"]


def test_the_table_says_nothing_about_codes_for_rows_the_analysis_code_wrote() -> None:
    results = copy.deepcopy(HO_RESULTS)
    del results["estimates"]["M7"]["subgroup_value_parity_source"]
    table = tables._build_subgroup_values(results, HO_REPORT, LABELS, "itr")
    assert TABLE_CODES not in table["notes"]


@pytest.mark.parametrize("name, said", [("2", True), ("-9", True), (" 2 ", True), ("Other", False), ("2nd", False)])
def test_one_numbered_row_among_named_ones_is_enough_for_the_sentence(name: str, said: bool) -> None:
    results = copy.deepcopy(X1_RESULTS)
    results["estimates"]["M7"]["subgroup_value_parity"]["X1SEX"][name] = HO_ROWS["3"]
    table = tables._build_subgroup_values(results, X1_REPORT, LABELS, "itr")
    assert table["notes"].count(TABLE_CODES) == (1 if said else 0)


def test_the_tables_rows_and_other_notes_are_what_they_were() -> None:
    table = tables._build_subgroup_values(HO_RESULTS, HO_REPORT, LABELS, "itr")
    assert table["rows"][6] == ["Student's race/ethnicity", "7", "5{,}280", "4{,}686", ".969", "[.948, .987]"]
    assert table["notes"][0].startswith("Policy values are subgroup-specific estimated probabilities")
    assert any("in no row" in note for note in table["notes"])           # 42 of the 9,753 are in no row
    assert any("printed at that limit" in note for note in table["notes"])


# --------------------------------------------------------------------------
# 3. the flow record's outcome stage
# --------------------------------------------------------------------------
@pytest.mark.parametrize("results, report, dropped", [(X1_RESULTS, X1_REPORT, "9{,}578"), (HO_RESULTS, HO_REPORT, "7{,}016")])
def test_round_98s_outcome_stage_says_what_it_holds(results, report, dropped) -> None:
    _entries, notes, _block, rows = _shown(results, report)
    assert rows[STAGE + "dropped"][2] == dropped
    assert notes[STAGE + "dropped"] == FLOW_DROPPED
    assert notes[STAGE + "n"] == FLOW_N


def test_a_run_without_a_treatment_is_not_told_of_a_missing_treatment() -> None:
    results = {"analytic_n": 16835, "participant_flow": _flow(23503, 16835, task_type="prediction")}
    report = {"original_n": 23503, "analytic_n": 16835}
    _entries, notes, _block, _rows = _shown(results, report)
    assert notes[STAGE + "dropped"] == FLOW_DROPPED_NO_TREATMENT
    assert notes[STAGE + "n"] == FLOW_N


def test_the_other_stages_get_no_such_note() -> None:
    _entries, notes, _block, _rows = _shown(X1_RESULTS, X1_REPORT)
    for key, note in notes.items():
        if "data preparation" in note:
            assert key in (STAGE + "n", STAGE + "dropped"), key
    assert "data preparation" not in notes.get("results.participant_flow.stages.treatment_observed.n", "")
    assert "data preparation" not in notes.get("results.participant_flow.stages.extract.n", "")


def test_a_recorded_outcome_count_gets_no_such_note() -> None:
    results = copy.deepcopy(X1_RESULTS)
    stage = results["participant_flow"]["stages"]["outcome_observed"]
    stage.update({"n": 17335, "source": "data_report.outcome_observed_n", "dropped": 6168})
    stage.pop("note")
    _entries, notes, _block, _rows = _shown(results, X1_REPORT)
    assert "data preparation" not in notes.get(STAGE + "n", "")
    assert "data preparation" not in notes.get(STAGE + "dropped", "")


@pytest.mark.parametrize("stage", [None, "text", {}, {"n": 13925}, {"n": 13925, "source": 5}])
def test_a_stage_that_is_not_the_analytic_n_stage_gets_no_note(stage) -> None:
    results = copy.deepcopy(X1_RESULTS)
    results["participant_flow"]["stages"]["outcome_observed"] = stage
    notes = position_notes(inventory(results, X1_REPORT), results, X1_REPORT)
    assert not any("data preparation" in note for note in notes.values())


def test_other_fields_of_the_stage_get_no_note() -> None:
    results = copy.deepcopy(X1_RESULTS)
    results["participant_flow"]["stages"]["outcome_observed"]["n_weighted"] = 13925.5
    notes = position_notes(inventory(results, X1_REPORT), results, X1_REPORT)
    assert "data preparation" not in notes.get(STAGE + "n_weighted", "")


# --------------------------------------------------------------------------
# the Writer shows them
# --------------------------------------------------------------------------
def test_the_writers_table_carries_all_three(tmp_path) -> None:
    from src.agents.writer import Writer

    stub = SimpleNamespace(
        ctx=SimpleNamespace(
            output_dir=str(tmp_path), log=[], errors=[],
            research_spec={"outcome": {"variable": "X4EVRATNDCLG", "definition": LABEL}},
            locked_research_spec={},
        ),
        agent_name="writer",
    )
    block = Writer._write_numbers_tex(stub, HO_REPORT, HO_RESULTS)
    assert stub.ctx.errors == []

    def cells(key: str):
        row = [line for line in block.splitlines() if line.startswith("| " + key + " |")][0]
        return [cell.strip() for cell in row.strip().strip("|").split("|")]

    assert cells(RATE_1)[6] == OUTCOME_1
    assert cells(STAGE + "dropped")[6] == FLOW_DROPPED
    assert cells(ROW + "8.n")[6].endswith(_code_note("8"))
    assert "A note is computed from the record." in block
