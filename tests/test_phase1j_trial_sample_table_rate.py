"""The fix trial (2026-11-13): the outcome rate and the sample it describes.

The data report's class balance is the outcome rate of the data report's
sample. When the analysis records another analytic n (the sample after a
restriction), the pipeline still told the Writer that rate was the analytic
sample's, three ways:

* the sample table printed it beside the analysis's n (dev round 97,
  ho_itr_apmath_college: "Analytic sample 10,314 .753"; the 10,314 have .868);
* a fixed sentence said "In the analytic sample the outcome rate was ...; this
  rate describes the whole analytic sample" (rounds 1, 2 and 94);
* the key table's "describes" column said "analytic sample" (round 97).

All four recorded papers with two different sizes state the data report's rate
as the analytic sample's. One test, src.fact_position.report_sample_gap, now
decides all three: the table's rate, the fixed sentence, and the key table's
column and note. What the key table says is true by construction and no more:
the balance is "a figure of the data report" (in round 2 it is the test
split's rate, in round 94 the training split's), and no size is put beside it.
"""
from __future__ import annotations

import pytest

from src import fact_position
from src.fact_position import describes_overrides, position_notes, report_sample_gap
from src.fact_sheet import code_sentences
from src.numbers import inventory, verified_numbers_block
from src.tables import _analytic_row_rate, _build_sample_table, _split_rows_note


def _table(results, data_report, family="itr"):
    return _build_sample_table(results, data_report, {}, family)


def _analytic_row(table):
    rows = [row for row in table["rows"] if row[0] == "Analytic sample"]
    assert len(rows) == 1
    return rows[0]


ROUND_97_RESULTS = {
    "analytic_n": 10314,
    "data_report": {"analytic_n": 10314, "class_balance": {"1": 0.8679464805119256, "0": 0.13205351948807442}},
    "positivity_diagnostics": {"n_after_trim": 10314},
}
ROUND_97_REPORT = {
    "analytic_n": 17335,
    "class_balance": {"1": 0.7530429766368618, "0": 0.24695702336313816},
    "n_train": 13744,
    "n_test": 3591,
}


def test_round_97s_row_no_longer_mixes_two_samples() -> None:
    table = _table(ROUND_97_RESULTS, ROUND_97_REPORT)
    assert _analytic_row(table) == ["Analytic sample", "10{,}314", ".868"]
    assert ".753" not in str(table["rows"])
    assert table["header"] == ["Sample", "n", "Outcome rate"]


def test_before_the_fix_the_row_took_the_data_reports_rate() -> None:
    # The defect, kept on record: the old source of the rate for this row.
    from src.tables import _fmt_rate, _outcome_rate

    assert _fmt_rate(_outcome_rate(ROUND_97_REPORT)) == ".753"


def test_the_same_sample_keeps_the_data_reports_rate() -> None:
    # Round 95's shape: the Analyst's n is the data report's n.
    results = {"analytic_n": 16487}
    report = {"analytic_n": 16487, "class_balance": {"1": 0.7565961060229272, "0": 0.2434}}
    assert _analytic_row(_table(results, report)) == ["Analytic sample", "16{,}487", ".757"]


def test_no_n_in_the_results_keeps_the_data_reports_row() -> None:
    report = {"analytic_n": 17335, "class_balance": {"1": 0.044, "0": 0.956}}
    assert _analytic_row(_table({}, report, family="pred")) == ["Analytic sample", "17{,}335", ".044"]


def test_no_n_in_the_data_report_prints_the_rate_as_before() -> None:
    # Nothing to compare: the row is as it was before the fix.
    results = {"analytic_n": 10314}
    report = {"class_balance": {"1": 0.753, "0": 0.247}}
    assert _analytic_row(_table(results, report)) == ["Analytic sample", "10{,}314", ".753"]


def test_two_sizes_and_no_record_of_its_own_gives_no_rate() -> None:
    results = {"analytic_n": 10871}
    report = {"analytic_n": 17335, "class_balance": {"1": 0.753, "0": 0.247}}
    table = _table(results, report)
    # No rate anywhere: the column is not printed and the note says so.
    assert table["header"] == ["Sample", "n"]
    assert _analytic_row(table) == ["Analytic sample", "10{,}871"]
    assert any("reports sample sizes only" in note for note in table["notes"])
    assert ".753" not in str(table)


def test_a_nested_record_for_another_n_is_not_used() -> None:
    results = {
        "analytic_n": 10314,
        "data_report": {"analytic_n": 9999, "class_balance": {"1": 0.9, "0": 0.1}},
    }
    assert _analytic_row_rate(results, ROUND_97_REPORT) is None


def test_a_nested_record_without_an_n_is_not_used() -> None:
    results = {"analytic_n": 10314, "data_report": {"class_balance": {"1": 0.9, "0": 0.1}}}
    assert _analytic_row_rate(results, ROUND_97_REPORT) is None


def test_a_nested_balance_in_a_shape_the_builder_does_not_read_gives_no_rate() -> None:
    # Rounds 1 and 2 wrote class_0 / class_1; the builder never read those.
    results = {
        "analytic_n": 11277,
        "data_report": {"analytic_n": 11277, "class_balance": {"class_1": 0.86, "class_0": 0.14}},
    }
    assert _analytic_row_rate(results, ROUND_97_REPORT) is None


@pytest.mark.parametrize("rate", [1.7, -0.2, "0.868", None, True, float("nan")])
def test_a_nested_rate_that_is_not_a_proportion_is_not_used(rate) -> None:
    results = {
        "analytic_n": 10314,
        "data_report": {"analytic_n": 10314, "class_balance": {"1": rate}},
    }
    assert _analytic_row_rate(results, ROUND_97_REPORT) is None


@pytest.mark.parametrize("value", ["10,314", None, True, float("nan"), float("inf"), [10314]])
def test_an_n_that_is_not_a_number_leaves_the_rate_as_before(value) -> None:
    assert _analytic_row_rate({"analytic_n": value}, ROUND_97_REPORT) == ROUND_97_REPORT["class_balance"]["1"]
    report = dict(ROUND_97_REPORT, analytic_n=value)
    assert _analytic_row_rate({"analytic_n": 10314}, report) == ROUND_97_REPORT["class_balance"]["1"]


def test_whole_numbers_recorded_as_floats_are_the_same_sample() -> None:
    results = {"analytic_n": 17335.0}
    assert _analytic_row_rate(results, ROUND_97_REPORT) == ROUND_97_REPORT["class_balance"]["1"]


def test_with_split_rates_the_row_shows_a_dash_and_the_column_stays() -> None:
    results = {
        "analytic_n": 10871,
        "imbalance_handling": {"models": {"m": {"n_positive": 800, "n_negative": 200}}},
    }
    report = {"analytic_n": 17335, "class_balance": {"1": 0.753}, "n_train": 13744, "n_test": 3591}
    table = _table(results, report, family="pred")
    row = _analytic_row(table)
    if table["header"] == ["Sample", "n", "Outcome rate"]:
        assert row == ["Analytic sample", "10{,}871", "--"]
    else:
        assert row == ["Analytic sample", "10{,}871"]
    assert ".753" not in str(table["rows"])


def test_the_other_rows_are_unchanged() -> None:
    table = _table(ROUND_97_RESULTS, ROUND_97_REPORT)
    names = [row[0] for row in table["rows"]]
    assert names == ["Analytic sample", "Training split", "Test split", "Retained after trimming"]
    by_name = {row[0]: row for row in table["rows"]}
    assert by_name["Training split"][:2] == ["Training split", "13{,}744"]
    assert by_name["Test split"][:2] == ["Test split", "3{,}591"]
    assert by_name["Retained after trimming"][:2] == ["Retained after trimming", "10{,}314"]


@pytest.mark.parametrize("rate", [0.0, 1.0, 0, 1])
def test_a_nested_rate_at_either_end_of_the_range_is_used(rate) -> None:
    results = {
        "analytic_n": 10314,
        "data_report": {"analytic_n": 10314, "class_balance": {"1": rate}},
    }
    assert _analytic_row_rate(results, ROUND_97_REPORT) == rate


# --------------------------------------------------------------------------
# the one test all three places use
# --------------------------------------------------------------------------
def test_the_gap_is_the_two_sizes_when_they_differ() -> None:
    assert report_sample_gap({"analytic_n": 10314}, {"analytic_n": 17335}) == (17335, 10314)
    assert report_sample_gap({"analytic_n": 10314.0}, {"analytic_n": 17335}) == (17335, 10314)
    assert report_sample_gap({"analytic_n": 20000}, {"analytic_n": 17335}) == (17335, 20000)


@pytest.mark.parametrize(
    "results_n, report_n",
    [
        (17335, 17335), (17335.0, 17335), (None, 17335), (10314, None), ("10314", 17335),
        (10314, "17335"), (True, 17335), (10314, False), (10314.5, 17335), (float("nan"), 17335),
        (float("inf"), 17335), (0, 17335), (-5, 17335), (10314, 0), ([10314], 17335),
    ],
)
def test_no_gap_when_the_sizes_agree_or_one_is_not_a_whole_number(results_n, report_n) -> None:
    assert report_sample_gap({"analytic_n": results_n}, {"analytic_n": report_n}) is None


def test_no_gap_without_the_records() -> None:
    assert report_sample_gap(None, None) is None
    assert report_sample_gap({}, {}) is None
    assert report_sample_gap("x", ["y"]) is None


# --------------------------------------------------------------------------
# the table's split rows
# --------------------------------------------------------------------------
SPLIT_NOTE = (
    "The sizes in the training-split and test-split rows are the split of the 17{,}335 students "
    "in the data report, not of the analytic sample in the first row."
)


def test_round_97s_table_says_whose_split_its_split_sizes_are() -> None:
    table = _table(ROUND_97_RESULTS, ROUND_97_REPORT)
    assert table["notes"][-1] == SPLIT_NOTE
    assert sum(1 for line in table["notes"] if "in the data report" in line) == 1


def test_no_split_note_when_the_sizes_agree() -> None:
    results = {"analytic_n": 17335}
    assert _split_rows_note(results, ROUND_97_REPORT) == ""
    assert not any("in the data report" in line for line in _table(results, ROUND_97_REPORT)["notes"])


def test_no_split_note_when_the_split_does_not_add_up_to_the_data_reports_n() -> None:
    report = dict(ROUND_97_REPORT, n_test=3000)
    assert _split_rows_note(ROUND_97_RESULTS, report) == ""


@pytest.mark.parametrize("missing", ["n_train", "n_test"])
def test_no_split_note_without_both_split_sizes(missing: str) -> None:
    report = {key: value for key, value in ROUND_97_REPORT.items() if key != missing}
    assert _split_rows_note(ROUND_97_RESULTS, report) == ""
    assert not any("in the data report" in line for line in _table(ROUND_97_RESULTS, report)["notes"])


@pytest.mark.parametrize("bad", ["13744", 13744.5, True, None, [13744]])
def test_no_split_note_when_a_split_size_is_not_a_whole_number(bad) -> None:
    report = dict(ROUND_97_REPORT, n_train=bad)
    assert _split_rows_note(ROUND_97_RESULTS, report) == ""


def test_the_split_note_stands_with_and_without_a_rate_column() -> None:
    results = {"analytic_n": 10871}
    table = _table(results, ROUND_97_REPORT)
    assert table["header"] == ["Sample", "n"]
    assert table["notes"][-1] == SPLIT_NOTE


# --------------------------------------------------------------------------
# what the Writer is shown: the key table
# --------------------------------------------------------------------------
REPORT_N = "data_report.analytic_n"
RESULTS_N = "results.analytic_n"
BALANCE_NOTE = "a figure of the data report, not of the analysis's own sample (key " + RESULTS_N + ")"
REPORT_N_NOTE = "the size of the data report's sample; the analysis's own sample is another one (key " + RESULTS_N + ")"
RESULTS_N_NOTE = "the size of the analysis's own sample; the data report's sample is another one (key " + REPORT_N + ")"
#: The four recorded runs with two sizes, as their records hold them
#: (ho_itr_apmath_college; the reviewer's export of 2026-11-13).
ROUND_1 = ({"analytic_n": 11277}, {"analytic_n": 17335, "class_balance": {
    "class_0": 0.24695702336313816, "class_1": 0.7530429766368618}})
ROUND_2 = ({"analytic_n": 10267}, {"analytic_n": 17335, "class_balance": {
    "class_0": 0.23412913727618015, "class_1": 0.7658708627238199, "n_0": 863, "n_1": 2823}})
ROUND_94 = ({"analytic_n": 10871}, {"analytic_n": 17335, "class_balance": {
    "class_0": 0.25042127628397687, "class_1": 0.7495787237160232}})
ROUND_97 = (ROUND_97_RESULTS, ROUND_97_REPORT)


def _shown(results, report):
    entries = inventory(results, report)
    notes = position_notes(entries, results, report)
    overrides = describes_overrides(entries, results, report)
    block = verified_numbers_block(entries, notes=notes, describes=overrides)
    rows = {}
    for line in block.splitlines():
        if line.startswith("| ") and not line.startswith("| key ") and not line.startswith("|---"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows[cells[0]] = cells
    return entries, notes, overrides, block, rows


@pytest.mark.parametrize("results, report", [ROUND_1, ROUND_2, ROUND_94, ROUND_97])
def test_the_four_recorded_runs_no_longer_call_the_balance_the_analytic_samples(results, report) -> None:
    _entries, notes, overrides, _block, rows = _shown(results, report)
    balance_keys = sorted(key for key in rows if key.startswith("data_report.class_balance."))
    assert len(balance_keys) == len(report["class_balance"])
    for key in balance_keys:
        assert rows[key][5] == "the data report (not the analysis's sample)"
        assert rows[key][6].endswith(BALANCE_NOTE)
        assert overrides[key] == "the data report (not the analysis's sample)"
    assert rows[REPORT_N][5] == "the data report's sample"
    assert rows[REPORT_N][6].endswith(REPORT_N_NOTE)
    assert rows[RESULTS_N][5] == "analytic sample"
    assert rows[RESULTS_N][6].endswith(RESULTS_N_NOTE)
    assert RESULTS_N not in overrides


def test_no_size_is_put_beside_the_balance() -> None:
    # Round 2's balance is its test split's (863 + 2,823 = 3,686 students, and
    # .7659 is 2,823 of them), not the 17,335's: a size in the note would
    # invite "2,823 of 17,335". The note names a key and gives no number.
    import re

    results, report = ROUND_2
    assert report["class_balance"]["n_0"] + report["class_balance"]["n_1"] == 3686
    assert round(2823 / 3686, 6) == round(report["class_balance"]["class_1"], 6)
    _entries, notes, _overrides, _block, rows = _shown(results, report)
    for key in ("data_report.class_balance.n_0", "data_report.class_balance.n_1", "data_report.class_balance.class_1"):
        assert notes[key].endswith(BALANCE_NOTE)
        # (After run 8 the note also names the outcome class, "outcome class 0"
        # or "outcome class 1": a class's name, not a size. It is taken out
        # before the digits are counted.)
        shown = re.sub(r"outcome class [01]\b", "outcome class", rows[key][6].replace(RESULTS_N, ""))
        assert re.findall(r"\d", shown) == []
    for text in (BALANCE_NOTE, REPORT_N_NOTE, RESULTS_N_NOTE):
        assert re.findall(r"\d", text) == []
        assert " rate" not in text


def test_before_the_fix_the_column_said_analytic_sample_for_all_three() -> None:
    # The defect, kept on record: the column as the key's path alone gives it.
    results, report = ROUND_97
    entries = inventory(results, report)
    block = verified_numbers_block(entries)
    for key in ("data_report.class_balance.1", REPORT_N, RESULTS_N):
        row = [line for line in block.splitlines() if line.startswith("| " + key + " |")][0]
        assert [cell.strip() for cell in row.strip("|").split("|")][5] == "analytic sample"


def test_nothing_else_in_the_table_changes() -> None:
    results, report = ROUND_97
    entries, notes, overrides, block, rows = _shown(results, report)
    plain = verified_numbers_block(entries, notes=position_notes(entries, {"analytic_n": 17335}, report))
    plain_rows = {line.split(" | ")[0].lstrip("| "): line for line in plain.splitlines() if line.startswith("| ")}
    touched = {"data_report.class_balance.0", "data_report.class_balance.1", REPORT_N, RESULTS_N}
    assert set(overrides) == {"data_report.class_balance.0", "data_report.class_balance.1", REPORT_N}
    for line in block.splitlines():
        key = line.split(" | ")[0].lstrip("| ") if line.startswith("| ") else None
        if key in touched:
            continue
        if key is None:
            # The one line a table gains with its first note is the standing
            # paragraph that explains notes; this small table had none before.
            assert line in plain.splitlines() or line.startswith("A note is computed from the record."), line[:80]
        else:
            assert line == plain_rows[key], key


def test_a_balance_key_with_a_population_of_its_own_keeps_it() -> None:
    report = {"analytic_n": 17335, "class_balance": {
        "class_1": 0.75, "train": {"class_1": 0.74}, "test": {"class_1": 0.77}, "n_treated": 2238}}
    _entries, notes, overrides, _block, rows = _shown({"analytic_n": 10314}, report)
    assert rows["data_report.class_balance.train.class_1"][5] == "train"
    assert rows["data_report.class_balance.test.class_1"][5] == "test"
    assert rows["data_report.class_balance.n_treated"][5] == "treated"
    for key in ("data_report.class_balance.train.class_1", "data_report.class_balance.test.class_1",
                "data_report.class_balance.n_treated"):
        assert key not in overrides
        assert "figure of the data report" not in notes.get(key, "")
    assert overrides["data_report.class_balance.class_1"] == "the data report (not the analysis's sample)"


def test_a_key_that_only_starts_like_the_balance_is_not_touched() -> None:
    report = {"analytic_n": 17335, "class_balance": {"class_1": 0.75}, "class_balance_weighted": {"class_1": 0.7}}
    _entries, notes, overrides, _block, rows = _shown({"analytic_n": 10314}, report)
    key = "data_report.class_balance_weighted.class_1"
    assert key in rows and key not in overrides
    assert rows[key][5] == "analytic sample"
    assert "figure of the data report" not in notes.get(key, "")


def test_a_deeper_balance_key_gets_the_column_and_the_note_together() -> None:
    report = {"analytic_n": 17335, "class_balance": {"overall": {"class_1": 0.75}}}
    _entries, notes, overrides, _block, rows = _shown({"analytic_n": 10314}, report)
    key = "data_report.class_balance.overall.class_1"
    assert overrides[key] == "the data report (not the analysis's sample)"
    assert notes[key].endswith(BALANCE_NOTE)


@pytest.mark.parametrize(
    "results",
    [{"analytic_n": 17335}, {}, {"analytic_n": "10314"}, {"analytic_n": 17335.0}],
)
def test_without_a_gap_the_key_table_is_what_it_was(results) -> None:
    entries, notes, overrides, block, _rows = _shown(results, ROUND_97_REPORT)
    assert overrides == {}
    assert not any("data report" in note for note in notes.values())
    assert block == verified_numbers_block(entries, notes=notes)


def test_the_block_without_overrides_is_byte_identical() -> None:
    entries = inventory(ROUND_97_RESULTS, ROUND_97_REPORT)
    notes = position_notes(entries, {"analytic_n": 17335}, ROUND_97_REPORT)
    plain = verified_numbers_block(entries, notes=notes)
    assert verified_numbers_block(entries, notes=notes, describes=None) == plain
    assert verified_numbers_block(entries, notes=notes, describes={}) == plain
    assert verified_numbers_block(entries, notes=notes, describes={"no.such.key": "x"}) == plain
    assert verified_numbers_block(entries, notes=notes, describes={"data_report.class_balance.1": "  "}) == plain


def test_the_other_sizes_key_is_named_only_when_the_table_lists_it() -> None:
    results, report = ROUND_97
    entries = [entry for entry in inventory(results, report) if entry.key != RESULTS_N]
    notes = position_notes(entries, results, report)
    assert notes["data_report.class_balance.1"].endswith("a figure of the data report, not of the analysis's own sample")
    assert notes[REPORT_N].endswith("the analysis's own sample is another one")
    entries = [entry for entry in inventory(results, report) if entry.key != REPORT_N]
    notes = position_notes(entries, results, report)
    assert notes[RESULTS_N].endswith("the data report's sample is another one")
    assert REPORT_N not in describes_overrides(entries, results, report)


def test_the_results_own_nested_balance_is_not_touched() -> None:
    _entries, notes, overrides, _block, rows = _shown(ROUND_97_RESULTS, ROUND_97_REPORT)
    nested = [key for key in rows if key.startswith("results.data_report.")]
    assert nested
    for key in nested:
        assert key not in overrides
        assert "figure of the data report" not in notes.get(key, "")
        assert "another one" not in notes.get(key, "")


# --------------------------------------------------------------------------
# what the Writer is shown: the fixed sentence
# --------------------------------------------------------------------------
LABEL = "attended college by 2016"


def _sentences(results, report):
    return code_sentences(results, report, inventory(results, report), LABEL)


def test_the_fixed_sentence_is_written_when_the_sample_is_the_data_reports() -> None:
    report = ROUND_1[1]
    sentences = _sentences({"analytic_n": 17335}, report)
    assert sentences["outcome_rate"].startswith("In the analytic sample the outcome rate (" + LABEL + ") was ")
    assert "data_report.class_balance.class_1" in sentences["outcome_rate"]
    assert "outcome_rate" in _sentences({}, report)


@pytest.mark.parametrize("results, report", [ROUND_1, ROUND_2, ROUND_94])
def test_the_fixed_sentence_is_not_written_for_another_sample(results, report) -> None:
    # Rounds 1, 2 and 94: the Analyst's n is the sample after the restriction,
    # and all three papers carry the sentence.
    assert "outcome_rate" in _sentences({"analytic_n": report["analytic_n"]}, report)
    sentences = _sentences(results, report)
    assert "outcome_rate" not in sentences
    assert not any("analytic sample the outcome rate" in text for text in sentences.values())


def test_the_other_fixed_sentences_do_not_depend_on_the_gap() -> None:
    results, report = ROUND_1
    with_gap = _sentences(results, report)
    without = _sentences({"analytic_n": 17335}, report)
    assert {key: text for key, text in without.items() if key != "outcome_rate"} == with_gap


# --------------------------------------------------------------------------
# the Writer computes the column's words once per cycle and both tables carry them
# --------------------------------------------------------------------------
def _writer_stub(tmp_path):
    from types import SimpleNamespace

    return SimpleNamespace(
        ctx=SimpleNamespace(
            output_dir=str(tmp_path), log=[], errors=[],
            research_spec={}, locked_research_spec={},
        ),
        agent_name="writer",
    )


def _cells(block: str, key: str):
    row = [line for line in block.splitlines() if line.startswith("| " + key + " |")][0]
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def test_the_writers_table_carries_the_column_and_the_notes(tmp_path) -> None:
    from src.agents.writer import Writer

    results, report = ROUND_97
    stub = _writer_stub(tmp_path)
    block = Writer._write_numbers_tex(stub, report, results)
    assert stub.ctx.errors == []
    assert stub._describes == {
        "data_report.class_balance.0": "the data report (not the analysis's sample)",
        "data_report.class_balance.1": "the data report (not the analysis's sample)",
        REPORT_N: "the data report's sample",
    }
    assert _cells(block, "data_report.class_balance.1")[5] == "the data report (not the analysis's sample)"
    assert _cells(block, "data_report.class_balance.1")[6].endswith(BALANCE_NOTE)
    assert _cells(block, REPORT_N)[5] == "the data report's sample"
    assert _cells(block, RESULTS_N)[6].endswith(RESULTS_N_NOTE)
    assert "this rate describes the whole analytic sample" not in block


def test_a_sections_table_carries_them_too(tmp_path) -> None:
    from src.agents.writer import Writer

    results, report = ROUND_97
    stub = _writer_stub(tmp_path)
    Writer._write_numbers_tex(stub, report, results)
    one = [entry for entry in stub._numbers_entries if entry.key == "data_report.class_balance.1"]
    stub._section_key_filter = lambda name, entries: one
    stub._code_sentences = {}
    block, selected = Writer._section_numbers_block(stub, "Results", stub._numbers_entries)
    assert selected == one
    assert _cells(block, "data_report.class_balance.1")[5] == "the data report (not the analysis's sample)"
    # The note names the other size's key although this section's table does not list it:
    # the notes are built from the whole list.
    assert _cells(block, "data_report.class_balance.1")[6].endswith(BALANCE_NOTE)


def test_a_later_cycle_without_a_gap_drops_the_words(tmp_path) -> None:
    from src.agents.writer import Writer

    results, report = ROUND_97
    stub = _writer_stub(tmp_path)
    Writer._write_numbers_tex(stub, report, results)
    assert stub._describes
    block = Writer._write_numbers_tex(stub, report, {"analytic_n": 17335})
    assert stub._describes == {}
    assert _cells(block, "data_report.class_balance.1")[5] == "analytic sample"
    assert _cells(block, REPORT_N)[5] == "analytic sample"


def test_a_failure_to_build_the_notes_leaves_no_stale_words(tmp_path, monkeypatch) -> None:
    from src.agents.writer import Writer

    results, report = ROUND_97
    stub = _writer_stub(tmp_path)
    Writer._write_numbers_tex(stub, report, results)
    assert stub._describes

    def _boom(*args, **kwargs):
        raise RuntimeError("no notes today")

    monkeypatch.setattr(fact_position, "position_notes", _boom)
    block = Writer._write_numbers_tex(stub, report, results)
    assert stub._describes == {} and stub._position_notes == {}
    assert _cells(block, "data_report.class_balance.1")[5] == "analytic sample"


def test_a_failure_to_build_the_words_alone_leaves_none(tmp_path, monkeypatch) -> None:
    from src.agents.writer import Writer

    results, report = ROUND_97
    stub = _writer_stub(tmp_path)

    def _boom(*args, **kwargs):
        raise RuntimeError("no words today")

    monkeypatch.setattr(fact_position, "describes_overrides", _boom)
    block = Writer._write_numbers_tex(stub, report, results)
    assert stub._describes == {}
    assert any("could not build the position notes" in error for error in stub.ctx.errors)
    assert _cells(block, "data_report.class_balance.1")[5] == "analytic sample"
