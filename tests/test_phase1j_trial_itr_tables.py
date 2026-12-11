"""The fix trial (2026-11-11): the sentence that introduces Table 1 of a
treatment-rule paper.

In all eight recorded 1j treatment-rule papers code writes "Table 1 reports
the analytic sample, the training and evaluation splits, and the outcome
rate" above a table whose own note, also written by code, says "The analysis
did not record an outcome rate for these samples, so the table reports sample
sizes only." The sentence now follows the table's record: a sample table
without an outcome-rate column is introduced for the sizes it holds.

The table itself does not change. The rate the data report holds
(class_balance.class_1) is not printed in its place: in the recorded runs it
is the whole sample's rate in some and one split's in others.

2026-11-15: such a rate is now printed where the report's own arithmetic
says whose it is (tests/test_phase1j_trial_class_one_rate.py). The report
these tests use therefore holds a rounded rate, which fits no sample for
certain and is not printed, as before; what is asserted here is unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

from src import assembler, display_text, tables

SIZES_NOTE = "The analysis did not record an outcome rate for these samples"
PROMISE = "the analytic sample, the training and evaluation splits, and the outcome rate"
SIZES_PHRASE = "the analytic sample and the training and evaluation splits"


def sample_table(data_report: dict, results: dict | None = None) -> dict:
    table = tables._build_sample_table(results or {}, data_report, {}, "itr")
    assert table is not None
    return table


def report(**changes) -> dict:
    base = {"analytic_n": 13925, "n_train": 11166, "n_test": 2759,
            "class_balance": {"class_0": 0.224, "class_1": 0.776}}
    base.update(changes)
    return base


def test_the_table_is_what_it_was():
    """A rounded class_balance.class_1 is not read: it is not known to be this sample's rate."""
    table = sample_table(report(), {"analytic_n": 13925})
    assert table["header"] == ["Sample", "n"]
    assert SIZES_NOTE in " ".join(table["notes"])
    assert [row[0] for row in table["rows"]] == ["Analytic sample", "Training split", "Test split"]
    with_rate = sample_table(report(class_balance={"0": 0.25, "1": 0.75}))
    assert with_rate["header"] == ["Sample", "n", "Outcome rate"]


def test_the_registry_still_holds_the_promise_this_fix_is_about():
    assert display_text.CITATION_BY_DISPLAY_ID["itr_tab1_sample"] == PROMISE


def test_the_phrase_follows_the_records_columns_and_rows():
    sizes = sample_table(report())
    assert tables.sizes_only_citation("itr_tab1_sample", sizes) == SIZES_PHRASE
    with_rate = sample_table(report(class_balance={"0": 0.25, "1": 0.75}))
    assert tables.sizes_only_citation("itr_tab1_sample", with_rate) is None
    no_splits = sample_table({"analytic_n": 13925})
    assert [row[0] for row in no_splits["rows"]] == ["Analytic sample"]
    assert tables.sizes_only_citation("itr_tab1_sample", no_splits) == "the analytic sample"
    # the record file holds cells as mappings with a text
    as_cells = {"header": [{"text": "Sample"}, {"text": "n"}],
                "rows": [[{"text": "Analytic sample"}, {"text": "13,925"}], [{"text": "Test split"}, {"text": "2,759"}]]}
    assert tables.sizes_only_citation("itr_tab1_sample", as_cells) == SIZES_PHRASE
    assert tables.sizes_only_citation(
        "itr_tab1_sample", {"header": [{"text": "Sample"}, {"text": "Outcome rate"}], "rows": []}) is None


def test_other_displays_and_unreadable_records_get_no_phrase():
    sizes = sample_table(report())
    for display_id in ("itr_tab2_policy_values", "pred_tab1_sample", "", None):
        assert tables.sizes_only_citation(display_id, sizes) is None
    for record in (None, {}, {"header": []}, {"header": "Sample"}, [], "text"):
        assert tables.sizes_only_citation("itr_tab1_sample", record) is None


def write_table(run_dir: Path, table: dict, stem: str = "itr_tab1_sample") -> None:
    folder = run_dir / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (stem + ".tex")).write_text(
        "\\begin{table}\n\\caption{\\textit{" + table["caption"] + "}}\n\\end{table}\n", encoding="utf-8")
    record = dict(table, note=" ".join(table["notes"]))
    (folder / (stem + ".json")).write_text(json.dumps(record), encoding="utf-8")


def citing_sentence(run_dir: Path) -> str:
    entries = assembler.table_display_entries(str(run_dir), required_ids=["itr_tab1_sample"], plan={})
    assert [entry["id"] for entry in entries] == ["itr_tab1_sample"]
    return assembler._display_citation_sentence(entries[0])


def test_a_sizes_only_table_is_not_introduced_as_reporting_the_rate(tmp_path):
    write_table(tmp_path, sample_table(report()))
    sentence = citing_sentence(tmp_path)
    assert sentence == "Table~\\ref{tab:itr_tab1_sample} reports " + SIZES_PHRASE + "."
    assert "outcome rate" not in sentence


def test_a_table_with_the_rate_keeps_the_registry_sentence(tmp_path):
    write_table(tmp_path, sample_table(report(class_balance={"0": 0.25, "1": 0.75})))
    assert citing_sentence(tmp_path) == "Table~\\ref{tab:itr_tab1_sample} reports " + PROMISE + "."


def test_a_table_through_the_production_writer_is_cited_for_what_it_holds(tmp_path):
    """The record file as tables.write_apa_tables writes it, not a hand-made one."""
    spec = {"task_type": "causal_itr", "required_displays": [
        {"id": "itr_tab1_sample", "kind": "table", "title": "Sample and Evaluation Split", "required": True}]}
    tables.write_apa_tables(spec, {"analytic_n": 13925}, str(tmp_path), data_report=report())
    record = json.loads((tmp_path / "tables" / "itr_tab1_sample.json").read_text(encoding="utf-8"))
    assert record["header"] == ["Sample", "n"]
    assert citing_sentence(tmp_path) == "Table~\\ref{tab:itr_tab1_sample} reports " + SIZES_PHRASE + "."


def test_another_tables_entry_gets_no_phrase(tmp_path):
    write_table(tmp_path, {"caption": "X", "header": ["Policy"], "rows": [["a"]], "notes": []},
                stem="itr_tab2_policy_values")
    entries = assembler.table_display_entries(str(tmp_path), required_ids=[], plan={})
    assert "citation" not in entries[0]
