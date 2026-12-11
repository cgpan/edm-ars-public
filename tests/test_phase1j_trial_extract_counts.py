"""The fix trial (2026-11-14, after run 11): the data report's value-label
counts say that they count rows of the extract.

The host writes data_report.value_labels from the extract's own columns,
before any exclusion. The key table called them "analytic sample". Dev round
100's ho_itr_apmath_college gave the treatment's three counts (3,348, 18,580
and 1,575, the extract's 23,503) as the analytic sample's 17,335; its sister
paper gave the 6,168 rows without the outcome as what the analytic sample
leaves out, where it leaves out 7,985. The counts below are those two runs'.
"""
from __future__ import annotations

import copy

import pytest

from src import fact_position as fp
from src.numbers import inventory, verified_numbers_block

VL = "data_report.value_labels."
OUTCOME_LABELS = {
    "role": "outcome",
    "observed": {"Yes": 13054, "<NA>": 6168, "No": 4281},
    "registry_codebook_codes": {"1": "Yes", "0": "No"},
}
HO_REPORT = {
    "original_n": 23503,
    "analytic_n": 17335,
    "class_balance": {"1": 13054 / 17335, "0": 4281 / 17335},
    "treatment_variable": "X3TCREDAPMTH",
    "value_labels": {
        "X4EVRATNDCLG": copy.deepcopy(OUTCOME_LABELS),
        "apmth_credit_any_derived": {
            "role": "treatment",
            "observed": {"0.0": 18580, "1.0": 3348, "<NA>": 1575},
            "registry_codebook_codes": {},
        },
        "X1SEX": {"role": "adjustment", "observed": {"Male": 11973, "Female": 11524, "<NA>": 6}},
    },
}
X1_REPORT = {
    "original_n": 23503,
    "analytic_n": 15518,
    "class_balance": {"1": 0.7606256375382523, "0": 0.2393743624617477},
    "n_train": 12577,
    "n_test": 2941,
    "treatment_variable": "X1MTHEFF",
    "value_labels": {
        "X4EVRATNDCLG": copy.deepcopy(OUTCOME_LABELS),
        # The ten most common values of a column with more: not the whole column.
        "X1MTHEFF": {"role": "treatment", "observed": {"0.1": 1403, "<NA>": 2059, "-7.0": 1351}},
    },
}
RESULTS = {"analytic_n": 17335, "estimand": "ATE", "participant_flow": {"task_type": "causal_itr", "stages": {}}}
#: Round 100's x1mtheff_itr: the flow record's count of the rows data preparation left out.
X1_RESULTS = {
    "analytic_n": 15518,
    "estimand": "ATE",
    "participant_flow": {
        "task_type": "causal_itr",
        "stages": {
            "extract": {"n": 23503},
            "outcome_observed": {
                "n": 15518, "dropped": 7985,
                "source": "data_report.analytic_n (defined on a non-missing outcome)",
            },
        },
        "keys": {"participant_flow.extract.n": 23503, "participant_flow.outcome_observed.dropped": 7985},
    },
}
FLOW_KEY = "results.participant_flow.stages.outcome_observed.dropped"
TAIL = ", counted before any exclusion; not a count of the analytic sample"
# Batch 30 (class B: the sentence is reworded). It said "a reserved missing
# code counts as a value, not as empty", which is false since the extraction
# sets a variable's own reserved codes to empty, and it must stay true of a
# variable whose reserved code the extraction does not know. No code is named
# in it: a note holds no numeral (the test below).
EMPTY = (
    "rows of the extract where %s is empty (a reserved code that the extraction set to empty "
    "counts here; a reserved code it left as a number counts as a value, not as empty)"
)
VALUE = "rows of the extract with this value of %s"
MORE = "; the analytic sample leaves out more rows than this count"
EXACT = (
    "; the analytic sample is the extract less exactly this many rows, so no row is "
    "left out of it for a missing covariate or a missing treatment"
)


def _shown(report: dict, results: dict | None = None):
    results = copy.deepcopy(RESULTS if results is None else results)
    report = copy.deepcopy(report)
    entries = inventory(results, report)
    return entries, fp.position_notes(entries, results, report), fp.describes_overrides(entries, results, report)


def _key(entries, variable: str, value: str) -> str:
    """The key the inventory gives a value's count (a value's name is made safe for a key)."""
    wanted = [e.key for e in entries if e.key.startswith(VL + variable + ".observed.")]
    for key in wanted:
        if key.rsplit("observed.", 1)[1] in (value, value.replace("<", "-").replace(">", "").strip("-"), "-NA"):
            if value == "<NA>" or key.endswith("." + value):
                return key
    raise AssertionError((variable, value, wanted))


def _outcome_note(report: dict, results: dict) -> str:
    entries, notes, _ = _shown(report, results)
    return notes[_key(entries, "X4EVRATNDCLG", "<NA>")]


def test_the_three_treatment_counts_of_round_100_say_they_are_the_extracts() -> None:
    entries, notes, describes = _shown(HO_REPORT)
    counted = {e.key: e for e in entries if e.key.startswith(VL + "apmth_credit_any_derived.observed.")}
    assert len(counted) == 3
    for key in counted:
        assert notes[key].endswith(TAIL), key
        assert describes[key] == fp.EXTRACT_WORDS
    said = sorted(notes[key] for key in counted)
    assert said.count(VALUE % "apmth_credit_any_derived" + TAIL) == 2
    assert said.count(EMPTY % "apmth_credit_any_derived" + TAIL) == 1


def test_an_empty_row_is_not_called_a_row_with_no_value() -> None:
    # Round 100's x1mtheff_itr lists the treatment's reserved code -7.0 beside
    # its empty rows: both are rows without a usable answer, and only one of
    # the two is "empty". The note says which it counts.
    entries, notes, _ = _shown(X1_REPORT, X1_RESULTS)
    assert notes[_key(entries, "X1MTHEFF", "<NA>")] == EMPTY % "X1MTHEFF" + TAIL
    reserved = next(e.key for e in entries if e.key.startswith(VL + "X1MTHEFF.observed.") and "7" in e.key)
    assert notes[reserved] == VALUE % "X1MTHEFF" + TAIL
    assert "no value" not in " ".join(notes.values())


def test_the_outcomes_empty_rows_say_that_the_sample_leaves_out_more_and_name_the_key() -> None:
    entries, notes, _ = _shown(X1_REPORT, X1_RESULTS)
    key = _key(entries, "X4EVRATNDCLG", "<NA>")
    assert notes[key] == EMPTY % "X4EVRATNDCLG" + TAIL + MORE + ": 7,985 in all (key " + FLOW_KEY + ")"
    assert FLOW_KEY in {e.key for e in entries}
    # The two classes of the outcome take the plain note.
    assert notes[_key(entries, "X4EVRATNDCLG", "Yes")] == VALUE % "X4EVRATNDCLG" + TAIL


@pytest.mark.parametrize("stages", [{}, {"outcome_observed": {"n": 15518}}, {"outcome_observed": {"dropped": 7000}},
                                     {"outcome_observed": {"dropped": "7985"}}])
def test_no_number_is_given_without_a_key_that_holds_it(stages: dict) -> None:
    # The Writer's rule is that every numeral is a key: the rows left out in
    # all are given only with the flow record's own count, when it is that number.
    results = copy.deepcopy(X1_RESULTS)
    results["participant_flow"]["stages"] = stages
    note = _outcome_note(X1_REPORT, results)
    assert note == EMPTY % "X4EVRATNDCLG" + TAIL + MORE
    assert not any(character.isdigit() for character in note.replace("X4EVRATNDCLG", ""))


def test_where_the_sample_is_the_extract_less_exactly_those_rows_the_note_says_so() -> None:
    # Round 100's ho_itr and round 101's x1mtheff_itr: 23,503 - 17,335 = 6,168,
    # the rows with an empty outcome and no other. Round 101's paper said three
    # times that two covariates were "listwise-deleted".
    assert _outcome_note(HO_REPORT, RESULTS) == EMPTY % "X4EVRATNDCLG" + TAIL + EXACT
    assert fp._outcome_rows_left_out({"results": RESULTS, "data_report": HO_REPORT}) == ("X4EVRATNDCLG", 6168, 6168)
    # One row fewer or one more kept, and it is not said.
    for kept in (17334, 17336):
        report = copy.deepcopy(HO_REPORT)
        report["analytic_n"] = kept
        assert EXACT not in _outcome_note(report, {**RESULTS, "analytic_n": kept})


MISSINGNESS = {
    "X1PAREDU": {"pct_missing": 24.2},
    "X1STUEDEXPCT": {"pct_missing": 27.4, "n_missing": 6440},
    "X1SES": {"pct_missing": 0.0},
    "X1TXMTSCOR": {"pct_missing": "n/a"},
    "X4EVRATNDCLG": {"pct_missing": 26.24},
}
MISSING_KEY = "data_report.missingness_summary.%s.pct_missing"


def _with_missingness(report: dict) -> dict:
    report = copy.deepcopy(report)
    report["missingness_summary"] = copy.deepcopy(MISSINGNESS)
    # The host lists every variable of the spec with its role.
    report["value_labels"]["X1PAREDU"] = {"role": "adjustment", "observed": {"Bachelor's degree": 17814, "<NA>": 5689}}
    report["value_labels"]["X1STUEDEXPCT"] = {"role": "adjustment", "observed": {"Bachelor's degree": 17063, "<NA>": 6440}}
    report["value_labels"]["X1SES"] = {"role": "adjustment", "observed": {"0.1": 1403, "<NA>": 2059, "-0.2": 1351}}
    return report


def test_no_row_is_left_out_for_a_missing_covariate_where_the_arithmetic_shows_it() -> None:
    entries, notes, describes = _shown(_with_missingness(HO_REPORT))
    keys = {e.key for e in entries}
    for variable in ("X1PAREDU", "X1STUEDEXPCT"):
        assert MISSING_KEY % variable in keys
        assert notes[MISSING_KEY % variable] == fp.NO_ROW_LEFT_OUT_NOTE
    # A variable with nothing missing, a figure that is no number, another
    # field of the record and the outcome itself (its empty rows ARE the rows
    # left out) take no such note.
    for key in (MISSING_KEY % "X1SES", MISSING_KEY % "X1TXMTSCOR", MISSING_KEY % "X4EVRATNDCLG",
                "data_report.missingness_summary.X1STUEDEXPCT.n_missing"):
        assert fp.NO_ROW_LEFT_OUT_NOTE not in notes.get(key, ""), key
    # The "describes" cell of a missingness figure is not touched.
    assert not any(key.startswith("data_report.missingness_summary.") for key in describes)


@pytest.mark.parametrize("case", ["more", "fewer", "gap", "unconfirmed", "no labels", "two outcomes", "cut list"])
def test_the_missingness_note_is_written_only_where_it_is_certain(case: str) -> None:
    report, results = _with_missingness(HO_REPORT), copy.deepcopy(RESULTS)
    if case == "more":
        report["analytic_n"] = results["analytic_n"] = 15518      # 7,985 left out, 6,168 of them empty
    elif case == "fewer":
        report["analytic_n"] = results["analytic_n"] = 17400
    elif case == "gap":
        results["analytic_n"] = 10560
    elif case == "unconfirmed":
        report["original_n"] = 21000
    elif case == "no labels":
        report.pop("value_labels")
    elif case == "two outcomes":
        report["value_labels"]["X1SEX"]["role"] = "outcome"
    else:
        report["value_labels"]["X4EVRATNDCLG"]["observed"] = {
            "Yes": 13054, "<NA>": 6168, "No": 4273, "a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 2,
        }
    _, notes, _ = _shown(report, results)
    assert not any(fp.NO_ROW_LEFT_OUT_NOTE in note for note in notes.values()), case
    assert not any(EXACT in note for note in notes.values()), case


def test_only_a_variable_the_host_lists_with_a_role_of_its_own_takes_the_note() -> None:
    # A column the host does not know could be the outcome under another name
    # or the source of a derived outcome: its missing rows ARE left out.
    report = _with_missingness(HO_REPORT)
    report["missingness_summary"]["college_source_column"] = {"pct_missing": 26.24}
    report["missingness_summary"]["X1PAREDU_Bachelor's degree"] = {"pct_missing": 3.1}
    report["missingness_summary"]["X4EVRATNDCLG_alias"] = {"pct_missing": 26.24}
    report["value_labels"]["X4EVRATNDCLG_alias"] = {"role": "", "observed": {"Yes": 1}}
    entries, notes, _ = _shown(report)
    with_note = sorted(key for key, note in notes.items() if fp.NO_ROW_LEFT_OUT_NOTE in note)
    assert with_note == [MISSING_KEY % "X1PAREDU", MISSING_KEY % "X1STUEDEXPCT"]
    assert len([e for e in entries if e.key.startswith("data_report.missingness_summary.")]) >= 6


# An earlier treatment-rule run (the repo's own fixture of it): the data
# report's analytic n is the extract less the outcome's empty rows, and 3,410
# rows were dropped for a missing treatment AFTER it. The splits add up to
# 13,925 and the flow record says so.
@pytest.mark.parametrize(
    "case",
    ["splits do not add up", "treatment stage dropped rows", "treatment stage holds another n",
     "covariates stage dropped rows", "covariates stage holds another n"],
)
def test_nothing_is_said_where_rows_were_left_out_after_the_analytic_n(case: str) -> None:
    report, results = _with_missingness(HO_REPORT), copy.deepcopy(RESULTS)
    report["n_train"], report["n_test"] = 13964, 3371            # 17,335: the notes hold
    results["participant_flow"]["stages"] = {
        "treatment_observed": {"n": 17335}, "covariates_complete": {"n": 17335, "dropped": 0},
    }
    _, notes, _ = _shown(report, results)
    assert sum(fp.NO_ROW_LEFT_OUT_NOTE in note for note in notes.values()) == 2
    assert sum(EXACT in note for note in notes.values()) == 1
    stages = results["participant_flow"]["stages"]
    if case == "splits do not add up":
        report["n_train"], report["n_test"] = 11140, 2785         # 13,925
    elif case == "treatment stage dropped rows":
        stages["treatment_observed"] = {"n": 17335, "dropped": 3410}
    elif case == "treatment stage holds another n":
        stages["treatment_observed"] = {"n": 13925}
    elif case == "covariates stage dropped rows":
        stages["covariates_complete"] = {"n": 17335, "dropped": 12}
    else:
        stages["covariates_complete"] = {"n": 17000}
    _, notes, _ = _shown(report, results)
    assert not any(fp.NO_ROW_LEFT_OUT_NOTE in note for note in notes.values()), case
    assert not any(EXACT in note for note in notes.values()), case
    assert fp._outcome_rows_left_out({"results": results, "data_report": report}) == ("", None, None)


@pytest.mark.parametrize(
    "extra, said",
    [
        ({"treatment_missing_dropped": 3410}, False),
        ({"n_dropped_missing_treatment": 1817}, False),
        ({"rows_dropped_missing_covariates": 12}, False),
        ({"treatment_missing_handling": {"train_rows_dropped_missing_treatment": 2626, "method": "median"}}, False),
        ({"treatment_missing_handling": {"rows_dropped": 5}}, False),
        # The outcome's own drop count is what the note is about; zero and
        # what is no count say nothing; a list of dropped columns is no row.
        ({"n_dropped_missing_outcome": 6168}, True),
        ({"treatment_missing_dropped": 0, "rows_dropped_missing_covariates": 0}, True),
        ({"treatment_missing_dropped": "none", "constant_columns_dropped": ["X1SEX_MISSING"]}, True),
        ({"treatment_missing_handling": {"method": "median_computed_on_train_only", "median_value": 0.1}}, True),
    ],
)
def test_a_drop_count_of_the_data_reports_own_for_a_treatment_or_a_covariate_stops_the_notes(extra: dict, said: bool) -> None:
    report = _with_missingness(HO_REPORT)
    report.update(copy.deepcopy(extra))
    _, notes, _ = _shown(report)
    assert any(EXACT in note for note in notes.values()) is said
    assert any(fp.NO_ROW_LEFT_OUT_NOTE in note for note in notes.values()) is said


def test_the_leaves_out_more_sentence_does_not_mind_a_recorded_treatment_drop() -> None:
    # Round 100's x1mtheff_itr: 7,985 rows left out, 6,168 with an empty
    # outcome and 1,817 for a missing treatment, which its data report counts.
    report = copy.deepcopy(X1_REPORT)
    report["n_dropped_missing_treatment"] = 1817
    assert _outcome_note(report, X1_RESULTS) == (
        EMPTY % "X4EVRATNDCLG" + TAIL + MORE + ": 7,985 in all (key " + FLOW_KEY + ")"
    )


def test_a_sample_that_is_the_whole_extract_leaves_out_no_row_either() -> None:
    report = _with_missingness(HO_REPORT)
    report["value_labels"]["X4EVRATNDCLG"]["observed"] = {"Yes": 17335, "No": 6168}
    report["analytic_n"] = 23503
    results = {**RESULTS, "analytic_n": 23503}
    assert fp._outcome_rows_left_out({"results": results, "data_report": report}) == ("X4EVRATNDCLG", 0, 0)
    _, notes, _ = _shown(report, results)
    assert notes[MISSING_KEY % "X1PAREDU"] == fp.NO_ROW_LEFT_OUT_NOTE


def test_the_arithmetic_is_only_the_outcomes() -> None:
    entries, notes, _ = _shown(X1_REPORT, X1_RESULTS)
    assert notes[_key(entries, "X1MTHEFF", "<NA>")] == EMPTY % "X1MTHEFF" + TAIL
    report = copy.deepcopy(X1_REPORT)
    report["value_labels"]["X4EVRATNDCLG"]["role"] = "adjustment"
    assert "leaves out" not in _outcome_note(report, X1_RESULTS)


@pytest.mark.parametrize("sizes", [{"original_n": None}, {"analytic_n": None}, {"original_n": 23503.5},
                                    {"analytic_n": 23503}, {"analytic_n": 17400}, {"original_n": "23503"}])
def test_no_arithmetic_without_two_whole_sizes_that_leave_out_more(sizes: dict) -> None:
    report = copy.deepcopy(X1_REPORT)
    report.update(sizes)
    assert _outcome_note(report, X1_RESULTS) == EMPTY % "X4EVRATNDCLG" + TAIL


def test_no_arithmetic_when_the_analysis_records_another_analytic_n() -> None:
    # With two analytic sizes "the analytic sample" is the analysis's, and the
    # data report's two sizes say nothing about what that one leaves out.
    results = copy.deepcopy(X1_RESULTS)
    results["analytic_n"] = 13925
    assert fp.report_sample_gap(results, X1_REPORT) is not None
    assert _outcome_note(X1_REPORT, results) == EMPTY % "X4EVRATNDCLG" + TAIL


def test_no_arithmetic_when_the_counts_do_not_confirm_the_extracts_size() -> None:
    # original_n is the Data Engineer's figure. With 21,000 there, the
    # outcome's own counts (23,503) do not add up to it, and nothing is said
    # about what the sample leaves out.
    report = copy.deepcopy(X1_REPORT)
    report["original_n"] = 21000
    entries, notes, describes = _shown(report, X1_RESULTS)
    assert notes[_key(entries, "X4EVRATNDCLG", "<NA>")] == EMPTY % "X4EVRATNDCLG" + TAIL
    assert "data_report.original_n" not in describes
    assert fp._extract_size({"results": X1_RESULTS, "data_report": report}) is None
    # Nor when the outcome's list is cut at the ten most common values: a
    # list of ten may not be the whole column.
    report = copy.deepcopy(X1_REPORT)
    report["value_labels"]["X4EVRATNDCLG"]["observed"] = {
        "Yes": 13054, "<NA>": 6168, "No": 4273, "a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 2,
    }
    assert sum(report["value_labels"]["X4EVRATNDCLG"]["observed"].values()) == 23503
    assert _outcome_note(report, X1_RESULTS) == EMPTY % "X4EVRATNDCLG" + TAIL
    # And a list that holds something that is not a whole count confirms nothing.
    report = copy.deepcopy(X1_REPORT)
    report["value_labels"]["X4EVRATNDCLG"]["observed"]["Yes"] = 13054.5
    assert _outcome_note(report, X1_RESULTS) == EMPTY % "X4EVRATNDCLG" + TAIL


def test_the_extracts_size_is_called_the_extracts_where_the_counts_confirm_it() -> None:
    entries, _, describes = _shown(X1_REPORT, X1_RESULTS)
    keys = {e.key for e in entries}
    for key in ("data_report.original_n", "results.participant_flow.stages.extract.n"):
        assert key in keys and describes[key] == fp.EXTRACT_WORDS, key
    mirrored = [key for key in keys if key.startswith("results.participant_flow.keys.") and key.endswith("extract.n")]
    assert len(mirrored) == 1 and describes[mirrored[0]] == fp.EXTRACT_WORDS
    # A flow figure that is not the confirmed size keeps the column's own word.
    results = copy.deepcopy(X1_RESULTS)
    results["participant_flow"]["stages"]["extract"]["n"] = 23000
    _, _, describes = _shown(X1_REPORT, results)
    assert "results.participant_flow.stages.extract.n" not in describes
    assert describes["data_report.original_n"] == fp.EXTRACT_WORDS
    # The analytic n is never the extract's.
    assert "data_report.analytic_n" not in describes


def test_the_rows_left_out_are_called_rows_of_the_extract_in_both_cells() -> None:
    # The key the outcome's note names: its own note calls its rows "rows of
    # the extract that data preparation left out", and its "describes" cell
    # said "analytic sample". Both cells now say the same.
    entries, notes, describes = _shown(X1_REPORT, X1_RESULTS)
    assert notes[FLOW_KEY].startswith("rows of the extract that data preparation left out")
    assert describes[FLOW_KEY] == fp.EXTRACT_WORDS
    assert describes["results.participant_flow.keys.participant_flow.outcome_observed.dropped"] == fp.EXTRACT_WORDS
    # What the stage kept is not the extract's.
    assert "results.participant_flow.stages.outcome_observed.n" not in describes
    # Without the flow record's own word that this stage holds the data
    # report's n, the count has no such note, and nothing is said of it here.
    results = copy.deepcopy(X1_RESULTS)
    results["participant_flow"]["stages"]["outcome_observed"].pop("source")
    _, notes, describes = _shown(X1_REPORT, results)
    assert FLOW_KEY not in notes and FLOW_KEY not in describes
    # Nor for a copy that holds another number.
    results = copy.deepcopy(X1_RESULTS)
    results["participant_flow"]["keys"]["participant_flow.outcome_observed.dropped"] = 7000
    _, _, describes = _shown(X1_REPORT, results)
    assert "results.participant_flow.keys.participant_flow.outcome_observed.dropped" not in describes
    assert describes[FLOW_KEY] == fp.EXTRACT_WORDS


def test_only_a_whole_count_under_observed_takes_the_note() -> None:
    report = copy.deepcopy(HO_REPORT)
    report["value_labels"]["X1SEX"]["observed"]["Male"] = 0.51
    report["value_labels"]["X1SEX"]["n_levels"] = 3
    report["value_labels"]["X1SEX"]["registry_codebook_codes"] = {"1": 2}
    entries, notes, describes = _shown(report)
    by_key = {e.key: e for e in entries}
    assert notes.get(VL + "X1SEX.observed.Male") is None
    assert VL + "X1SEX.observed.Male" not in describes
    assert VL + "X1SEX.n_levels" not in notes and VL + "X1SEX.n_levels" not in describes
    assert VL + "X1SEX.observed.Female" in by_key and notes[VL + "X1SEX.observed.Female"].endswith(TAIL)


def test_no_other_key_of_the_data_report_is_called_the_extracts() -> None:
    entries, notes, describes = _shown(HO_REPORT)
    for key, words in describes.items():
        assert key == "data_report.original_n" or (key.startswith(VL) and ".observed." in key), key
        assert words == fp.EXTRACT_WORDS
    assert not any(TAIL in note for key, note in notes.items() if not key.startswith(VL))
    # A run without value labels gets none of it.
    report = copy.deepcopy(HO_REPORT)
    report.pop("value_labels")
    entries, notes, describes = _shown(report)
    assert describes == {} and not any(TAIL in note for note in notes.values())


def test_the_rows_of_the_key_table() -> None:
    entries, notes, describes = _shown(HO_REPORT)
    block = verified_numbers_block(entries, notes=notes, describes=describes)
    rows = [line for line in block.splitlines() if line.startswith("| " + VL + "apmth_credit_any_derived.observed.")]
    assert len(rows) == 3
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert cells[5] == "the extract"
        assert cells[6].endswith("not a count of the analytic sample")
    # The values are what they were: the notes change no number.
    plain = verified_numbers_block(entries)
    value = lambda text, key: next(line for line in text.splitlines() if line.startswith("| " + key + " |")).split("|")[3]
    for row in rows:
        key = row.split("|")[1].strip()
        assert value(block, key) == value(plain, key)
    size = next(line for line in block.splitlines() if line.startswith("| data_report.original_n |"))
    assert [cell.strip() for cell in size.strip("|").split("|")][5] == "the extract"
    assert value(block, "data_report.original_n") == value(plain, "data_report.original_n")


def test_the_built_notes_are_plain_words() -> None:
    # Every note as built for round 100's two reports, not the constants alone.
    built = []
    for report, results in ((HO_REPORT, RESULTS), (X1_REPORT, X1_RESULTS)):
        entries, notes, _ = _shown(report, results)
        built.extend(note for key, note in notes.items() if key.startswith(VL))
    assert len(built) == 15
    for note in built:
        assert "src." not in note and "|" not in note and "`" not in note and "<" not in note
        assert note.startswith("rows of the extract ")
        # The only key a note names is the flow record's count.
        assert note.count("(key ") == (1 if "in all" in note else 0)
    assert sum("in all (key " + FLOW_KEY + ")" in note for note in built) == 1
