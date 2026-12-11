"""The fix trial (2026-11-14, after run 12): fact_sheet.json, the file the
falsifier reads, says for each key what the Writer's key table says the key
describes.

Run 12 told the Writer that a class balance was the training split's and
that the value-label counts were the extract's; the fact sheet still said
"analytic_sample" for both. Dev round 101's x1mtheff_itr wrote, truly, "The
training split carries an outcome rate of .75", and the falsifier answered
that the balance "belongs to the analytic sample". The sizes and counts below
are that run's.

The file is written twice in a run: by the Writer's host, and again by the
fact-role page check at the end. The second writing must keep what the first
one said.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from src import fact_position as fp
from src.fact_sheet import (
    POP_ANALYTIC,
    POPULATION_FROM_PATH,
    collect_fact_role_findings,
    fact_sheet_populations_from_key_table,
    facts_from_entries,
    key_table_populations,
    write_fact_sheet,
)
from src.numbers import inventory

REPORT = {
    "original_n": 23503,
    "analytic_n": 17335,
    "n_train": 13850,
    "n_test": 3485,
    # 10,420 of the 13,850 students of the training split.
    "class_balance": {"class_0": 3430 / 13850, "class_1": 10420 / 13850},
    "treatment_variable": "X1MTHEFF",
    "value_labels": {
        "X4EVRATNDCLG": {"role": "outcome", "observed": {"Yes": 13054, "<NA>": 6168, "No": 4281}},
    },
}
RESULTS = {
    "analytic_n": 17335,
    "estimand": "ATE",
    "estimates": {"M1": {"att": 0.0366, "n": 17335}},
    "participant_flow": {"task_type": "causal_itr", "stages": {"extract": {"n": 23503}}},
}
BALANCE = "data_report.class_balance.class_1"
EMPTY_ROWS = "data_report.value_labels.X4EVRATNDCLG.observed.-NA"
TEX = (
    "\\documentclass{article}\\begin{document}\n"
    "The training split carries an outcome rate of \\val{data_report.class_balance.class_1}.\n"
    "\\end{document}\n"
)
PAGE_CHECKS = {"verification": {"finalize": {"page_checks": ["fact_roles"]}}}


def _sheet(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "fact_sheet.json").read_text(encoding="utf-8"))


def _facts(tmp_path: Path) -> dict:
    return {fact["id"]: fact for fact in _sheet(tmp_path)["facts"]}


def _fresh(tmp_path: Path) -> list:
    """The file as the Writer's host first writes it; returns its facts."""
    entries = inventory(copy.deepcopy(RESULTS), copy.deepcopy(REPORT))
    write_fact_sheet(tmp_path, facts_from_entries(entries))
    return _sheet(tmp_path)["facts"]


def _describes() -> dict:
    results, report = copy.deepcopy(RESULTS), copy.deepcopy(REPORT)
    return fp.describes_overrides(inventory(results, report), results, report)


def _writer_step(tmp_path: Path) -> SimpleNamespace:
    from src.agents.writer import Writer

    stub = SimpleNamespace(
        ctx=SimpleNamespace(output_dir=str(tmp_path), log=[], errors=[], research_spec={}, locked_research_spec={}),
        agent_name="writer",
    )
    stub.block = Writer._write_numbers_tex(stub, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    return stub


def test_the_key_table_calls_the_balance_the_training_splits() -> None:
    describes = _describes()
    assert describes[BALANCE] == "training split" and describes[EMPTY_ROWS] == fp.EXTRACT_WORDS


def test_round_101s_balance_and_counts_are_no_longer_called_the_analytic_samples(tmp_path: Path) -> None:
    before = {fact["id"]: fact for fact in _fresh(tmp_path)}
    describes = _describes()
    count = fact_sheet_populations_from_key_table(tmp_path, describes)
    sheet, facts = _sheet(tmp_path), _facts(tmp_path)
    assert facts[BALANCE]["population"] == "training split"
    assert facts[BALANCE][POPULATION_FROM_PATH] == POP_ANALYTIC
    assert facts[EMPTY_ROWS]["population"] == "the extract"
    assert facts["data_report.original_n"]["population"] == "the extract"
    assert count == sheet["n_population_from_key_table"] == len(describes) > 0
    for key, fact in facts.items():
        # The path's word is kept for every fact, and nothing else changes.
        assert fact[POPULATION_FROM_PATH] == before[key]["population"]
        assert fact["population"] == describes.get(key, before[key]["population"])
        assert {k: v for k, v in fact.items() if k not in ("population", POPULATION_FROM_PATH)} == {
            k: v for k, v in before[key].items() if k != "population"
        }
    assert facts["results.estimates.M1.att"]["population"] == POP_ANALYTIC
    assert sheet["schema"] == "phase1j-fact-sheet/1" and sheet["n_facts"] == len(facts)


def test_every_fact_keeps_one_list_of_fields(tmp_path: Path) -> None:
    # The falsifier's request writes the field names once when all facts
    # share them; a field on some facts only would make every paid read longer.
    _fresh(tmp_path)
    for describes in (_describes(), {}, None, {BALANCE: "test split"}):
        fact_sheet_populations_from_key_table(tmp_path, describes)
        field_lists = {tuple(fact) for fact in _sheet(tmp_path)["facts"]}
        assert len(field_lists) == 1
        assert next(iter(field_lists))[-1] == POPULATION_FROM_PATH


def test_without_a_map_every_population_is_the_paths(tmp_path: Path) -> None:
    for describes in (None, {}, {"a.key.the.run.has.not": "the extract"}, {BALANCE: ""}, {BALANCE: POP_ANALYTIC}):
        before = _fresh(tmp_path)
        assert fact_sheet_populations_from_key_table(tmp_path, describes) == 0
        sheet = _sheet(tmp_path)
        assert sheet["n_population_from_key_table"] == 0
        for old, new in zip(before, sheet["facts"]):
            assert new == {**old, POPULATION_FROM_PATH: old["population"]}


def test_the_call_sets_the_populations_and_is_idempotent(tmp_path: Path) -> None:
    _fresh(tmp_path)
    describes = _describes()
    first = fact_sheet_populations_from_key_table(tmp_path, describes)
    text = (tmp_path / "fact_sheet.json").read_text(encoding="utf-8")
    # The same map again: the same file and the same count (not zero).
    assert fact_sheet_populations_from_key_table(tmp_path, describes) == first
    assert (tmp_path / "fact_sheet.json").read_text(encoding="utf-8") == text
    # Another word for one key: the path's word is still the one kept.
    assert fact_sheet_populations_from_key_table(tmp_path, {BALANCE: "test split"}) == 1
    fact = _facts(tmp_path)[BALANCE]
    assert fact["population"] == "test split" and fact[POPULATION_FROM_PATH] == POP_ANALYTIC
    assert _facts(tmp_path)[EMPTY_ROWS]["population"] == POP_ANALYTIC
    # An empty map: every population is the path's again.
    assert fact_sheet_populations_from_key_table(tmp_path, {}) == 0
    assert all(f["population"] == f[POPULATION_FROM_PATH] for f in _sheet(tmp_path)["facts"])


def test_the_map_can_be_read_back_from_the_file(tmp_path: Path) -> None:
    assert key_table_populations(tmp_path) == {}                  # no file
    _fresh(tmp_path)
    assert key_table_populations(tmp_path) == {}                  # never aligned
    describes = _describes()
    fact_sheet_populations_from_key_table(tmp_path, describes)
    assert key_table_populations(tmp_path) == describes
    fact_sheet_populations_from_key_table(tmp_path, {})
    assert key_table_populations(tmp_path) == {}
    (tmp_path / "fact_sheet.json").write_text("not json", encoding="utf-8")
    assert key_table_populations(tmp_path) == {}


def test_a_missing_or_foreign_file_is_left_alone(tmp_path: Path) -> None:
    assert fact_sheet_populations_from_key_table(tmp_path, {BALANCE: "training split"}) == 0
    assert not (tmp_path / "fact_sheet.json").exists()
    for text in ("not json", "[1, 2]", '{"facts": "none"}', '{"facts": [{"id": "a", "population": "x"}, 3]}'):
        (tmp_path / "fact_sheet.json").write_text(text, encoding="utf-8")
        assert fact_sheet_populations_from_key_table(tmp_path, {BALANCE: "training split"}) == 0
        assert (tmp_path / "fact_sheet.json").read_text(encoding="utf-8") == text


def test_the_facts_in_memory_are_not_touched(tmp_path: Path) -> None:
    entries = inventory(copy.deepcopy(RESULTS), copy.deepcopy(REPORT))
    facts = facts_from_entries(entries)
    write_fact_sheet(tmp_path, facts)
    fact_sheet_populations_from_key_table(tmp_path, _describes())
    assert next(f for f in facts if f.id == BALANCE).population == POP_ANALYTIC
    assert facts == facts_from_entries(entries)


def test_the_writers_step_writes_the_aligned_file(tmp_path: Path) -> None:
    stub = _writer_step(tmp_path)
    assert stub.ctx.errors == []
    sheet, facts = _sheet(tmp_path), _facts(tmp_path)
    assert facts[BALANCE]["population"] == "training split"
    assert facts[EMPTY_ROWS]["population"] == "the extract"
    assert sheet["n_population_from_key_table"] == len(stub._describes) > 0
    # The same words are in the key table the Writer was shown.
    row = next(line for line in stub.block.splitlines() if line.startswith("| " + BALANCE + " |"))
    assert "| training split |" in row


def _to_disk(tmp_path: Path, report: dict) -> None:
    (tmp_path / "results.json").write_text(json.dumps(RESULTS), encoding="utf-8")
    (tmp_path / "data_report.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "paper.tex").write_text(TEX, encoding="utf-8")


def test_the_page_check_at_the_end_keeps_what_the_writers_key_table_said(tmp_path: Path) -> None:
    # The order of a run: the Writer's host writes and aligns the file; the
    # final battery's fact-role check then writes it again from the paths.
    from src.finalize import _collect_page_checks

    stub = _writer_step(tmp_path)
    _to_disk(tmp_path, REPORT)
    _findings, unavailable, errors = _collect_page_checks(str(tmp_path), PAGE_CHECKS, TEX, copy.deepcopy(RESULTS))
    assert not unavailable and not errors
    sheet, facts = _sheet(tmp_path), _facts(tmp_path)
    assert facts[BALANCE]["population"] == "training split"
    assert facts[BALANCE][POPULATION_FROM_PATH] == POP_ANALYTIC
    assert facts[EMPTY_ROWS]["population"] == "the extract"
    assert sheet["n_population_from_key_table"] == len(stub._describes)
    assert len({tuple(fact) for fact in sheet["facts"]}) == 1


def test_the_page_check_keeps_it_when_the_report_on_disk_is_shorter(tmp_path: Path) -> None:
    # The report on disk may not hold everything the Writer's host had in
    # memory (the host's value labels). The keys both have keep their words;
    # a key the second writing does not have is simply not there.
    _writer_step(tmp_path)
    on_disk = {k: v for k, v in REPORT.items() if k != "value_labels"}
    _to_disk(tmp_path, on_disk)
    collect_fact_role_findings(str(tmp_path), tex=TEX, results=copy.deepcopy(RESULTS))
    facts = _facts(tmp_path)
    assert facts[BALANCE]["population"] == "training split"
    assert EMPTY_ROWS not in facts
    assert _sheet(tmp_path)["n_population_from_key_table"] >= 1


def test_the_words_are_not_carried_over_to_another_number(tmp_path: Path) -> None:
    # The words were said of a number. A report on disk with another balance
    # (here the analytic sample's own rate) gets the path's word, not the
    # Writer's words about the training split's rate.
    _writer_step(tmp_path)
    on_disk = copy.deepcopy(REPORT)
    on_disk["class_balance"] = {"class_0": 4281 / 17335, "class_1": 13054 / 17335}
    _to_disk(tmp_path, on_disk)
    collect_fact_role_findings(str(tmp_path), tex=TEX, results=copy.deepcopy(RESULTS))
    facts = _facts(tmp_path)
    assert facts[BALANCE]["value"] == 13054 / 17335
    assert facts[BALANCE]["population"] == facts[BALANCE][POPULATION_FROM_PATH] == POP_ANALYTIC
    # The keys whose numbers are the same keep their words.
    assert facts[EMPTY_ROWS]["population"] == "the extract"
    assert facts["data_report.original_n"]["population"] == "the extract"


def test_reading_the_map_back_with_the_values_about_to_be_written(tmp_path: Path) -> None:
    _fresh(tmp_path)
    describes = _describes()
    fact_sheet_populations_from_key_table(tmp_path, describes)
    values = {fact["id"]: fact["value"] for fact in _sheet(tmp_path)["facts"]}
    assert key_table_populations(tmp_path, values=values) == describes
    values[BALANCE] = 0.5
    values.pop(EMPTY_ROWS)
    kept = key_table_populations(tmp_path, values=values)
    assert BALANCE not in kept and EMPTY_ROWS not in kept
    assert kept == {k: v for k, v in describes.items() if k not in (BALANCE, EMPTY_ROWS)}
    assert key_table_populations(tmp_path, values={}) == {}


def test_the_page_check_alone_and_a_replay_are_as_before(tmp_path: Path) -> None:
    # Without a Writer's file there is no map: every population is the path's.
    _to_disk(tmp_path, REPORT)
    collect_fact_role_findings(str(tmp_path), tex=TEX, results=copy.deepcopy(RESULTS))
    sheet = _sheet(tmp_path)
    assert sheet["n_population_from_key_table"] == 0
    assert all(f["population"] == f[POPULATION_FROM_PATH] for f in sheet["facts"])
    # A replay over a recorded run writes nothing.
    text = (tmp_path / "fact_sheet.json").read_text(encoding="utf-8")
    (tmp_path / "fact_sheet.json").write_text(text + " ", encoding="utf-8")
    collect_fact_role_findings(str(tmp_path), tex=TEX, results=copy.deepcopy(RESULTS), write_sheet=False)
    assert (tmp_path / "fact_sheet.json").read_text(encoding="utf-8") == text + " "


def test_a_failure_to_align_costs_no_paper_and_leaves_the_file_as_written(tmp_path: Path, monkeypatch) -> None:
    from src import fact_sheet

    def boom(*_args, **_kwargs):
        raise RuntimeError("no alignment today")

    monkeypatch.setattr(fact_sheet, "fact_sheet_populations_from_key_table", boom)
    stub = _writer_step(tmp_path)
    assert "## Verified numbers" in stub.block
    assert any("could not align the fact sheet" in error for error in stub.ctx.errors)
    fact = _facts(tmp_path)[BALANCE]
    assert fact["population"] == POP_ANALYTIC and POPULATION_FROM_PATH not in fact
    assert (tmp_path / "code_sentences.json").is_file()
    # And the page check at the end still gives its findings and its file.
    _to_disk(tmp_path, REPORT)
    assert isinstance(collect_fact_role_findings(str(tmp_path), tex=TEX, results=copy.deepcopy(RESULTS)), list)
    assert _facts(tmp_path)[BALANCE]["population"] == POP_ANALYTIC
