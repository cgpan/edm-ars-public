"""The trial, after run 6: the result's positivity record says which sample its
two arm counts were counted in, and the Writer's key table says it beside them.

Dev rounds 95 and 96, ho_itr_apmath_college: the result record
positivity_diagnostics holds the analysis's own trimming counts (n_after_trim
10,535) and, copied in by the host, the positivity guard's two arm counts
(n_treated_used 2,257 and n_control_used 10,838). The guard measures on the
training split (13,095 rows). No field said which sample the two counts
describe, and the papers printed them as "the retained overlap population":
three error-level findings in two rounds, two of them in a released paper.

Two things change. The host's overlay writes the size of the guard's sample
beside the two counts (n_training_split). The note column of the Writer's key
table says of each count "counted in the training split, which has N
students". The note is built from the result record alone, because the data
report a run holds in memory often lacks the guard's record (round 96's did).
It gives no second number: what the guard's own model keeps inside declared
overlap bounds is not what the analysis kept.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import fact_position  # noqa: E402
from src.fact_position import position_notes  # noqa: E402
from src.numbers import inventory, verified_numbers_block  # noqa: E402
from src.orchestrator import _reconcile_positivity_diagnostics  # noqa: E402

TREATED = "results.positivity_diagnostics.n_treated_used"
CONTROL = "results.positivity_diagnostics.n_control_used"
SPLIT = "results.positivity_diagnostics.n_training_split"
NOTE_96 = "counted in the training split, which has 13,095 students (key " + SPLIT + ")"


def _guard(**overrides: Any) -> dict:
    """Round 96's guard record for ho_itr_apmath_college, in shape and numbers."""
    record = {
        "schema": "causal-positivity-record",
        "estimand": "CATE",
        "overlap_population": {"propensity_min": 0.05, "propensity_max": 0.95},
        "overlap_population_source": "spec.overlap_population",
        "n_rows": 13095,
        "n_treated": 2257,
        "n_control": 10838,
        "retained_by_arm": {"treated": 2109, "control": 6131},
        "excluded_by_arm": {"treated": 148, "control": 4707},
        "n_treated_used": 2257,
        "n_control_used": 10838,
        "n_rows_restricted": 13095,
        "n_discarded_outside_control_support": 0,
        "tail_fraction_measured": 0.0,
        "restricted_population": None,
        "decision": "pass",
        "abort_reason": None,
    }
    record.update(overrides)
    return record


def _memory_report() -> dict:
    """The data report as round 96's run held it in memory: no guard record in it."""
    return {"analytic_n": 16487, "n_train": 13095, "n_test": 3392}


def _results(guard: dict | None = None, analyst: dict | None = None) -> dict:
    """A result as the host leaves it after its own overlay of the guard's record."""
    results = {
        "estimates": {"M7": {"policy_value": 0.96, "n": 10535}},
        "positivity_diagnostics": (
            {"n_trimmed": 5952, "n_after_trim": 10535} if analyst is None else analyst
        ),
    }
    return _reconcile_positivity_diagnostics(results, copy.deepcopy(_guard() if guard is None else guard))


def _notes(results: dict, report: dict | None = None) -> dict[str, str]:
    report = _memory_report() if report is None else report
    return position_notes(inventory(results, report), results, report)


# ---------------------------------------------------------------- the record


def test_the_overlay_writes_the_size_of_the_guards_sample_beside_the_counts() -> None:
    record = _results()["positivity_diagnostics"]
    assert (record["n_treated_used"], record["n_control_used"], record["n_training_split"]) == (2257, 10838, 13095)
    assert record["n_after_trim"] == 10535 and record["n_trimmed"] == 5952   # the analysis's own, untouched


def test_the_overlay_adds_that_one_field_and_stays_idempotent() -> None:
    guard = _guard()
    once = _results(guard)
    twice = _reconcile_positivity_diagnostics(copy.deepcopy(once), copy.deepcopy(guard))
    assert twice == once
    without = _results(_guard(n_rows=None))
    with_keys = set(once["positivity_diagnostics"])
    assert with_keys - set(without["positivity_diagnostics"]) == {"n_training_split"}
    for key in with_keys - {"n_training_split"}:
        assert once["positivity_diagnostics"][key] == without["positivity_diagnostics"][key]


@pytest.mark.parametrize("rows", [None, 0, -3, 13095.0, "13095", True])
def test_a_guard_record_without_a_whole_number_of_rows_leaves_the_field_out(rows: Any) -> None:
    record = _results(_guard(n_rows=rows))["positivity_diagnostics"]
    assert "n_training_split" not in record
    assert record["n_treated_used"] == 2257


def test_a_field_of_that_name_from_the_analysis_code_does_not_survive() -> None:
    analyst = {"n_trimmed": 5952, "n_after_trim": 10535, "n_training_split": 99}
    assert _results(analyst=analyst)["positivity_diagnostics"]["n_training_split"] == 13095
    assert "n_training_split" not in _results(_guard(n_rows=None), analyst=analyst)["positivity_diagnostics"]


def test_a_guard_that_did_not_pass_writes_nothing() -> None:
    results = {"positivity_diagnostics": {"n_after_trim": 10535}}
    out = _reconcile_positivity_diagnostics(results, _guard(decision="abort", abort_reason="no overlap"))
    assert out["positivity_diagnostics"] == {"n_after_trim": 10535}


# ---------------------------------------------------------------- the note


def test_round_96s_two_counts_say_their_sample_without_the_guards_record_in_memory() -> None:
    results = _results()
    report = _memory_report()
    assert "positivity_guard" not in report
    notes = _notes(results, report)
    assert notes[TREATED] == NOTE_96
    assert notes[CONTROL] == NOTE_96
    assert SPLIT in {entry.key for entry in inventory(results, report)}


def test_the_note_reaches_the_writers_key_table() -> None:
    results, report = _results(), _memory_report()
    entries = inventory(results, report)
    block = verified_numbers_block(entries, notes=position_notes(entries, results, report))
    rows = [line for line in block.splitlines() if "positivity_diagnostics.n_treated_used" in line]
    assert len(rows) == 1
    assert "counted in the training split, which has 13,095 students" in rows[0]


def test_the_note_gives_one_number_and_nothing_about_what_a_restriction_keeps() -> None:
    """The guard's retained counts (2,109 and 6,131) are its own model's, not the analysis's."""
    notes = _notes(_results())
    for text in (notes[TREATED], notes[CONTROL]):
        assert "2,109" not in text and "6,131" not in text and "10,535" not in text
        assert "restriction" not in text and "retain" not in text and "keeps" not in text


def test_other_designs_get_the_same_plain_note() -> None:
    """Round 96's x1mtheff_itr (no declared population) and an ATT after its discard."""
    whole = _guard(
        overlap_population=None, overlap_population_source="absent", n_rows=11177,
        n_treated=6639, n_control=4538, n_treated_used=6639, n_control_used=4538,
        retained_by_arm={"treated": 6639, "control": 4538},
    )
    notes = _notes(_results(whole))
    assert notes[TREATED] == notes[CONTROL] == NOTE_96.replace("13,095", "11,177")
    att = _guard(
        estimand="ATT", n_rows=13084, n_treated=2239, n_control=10845,
        n_treated_used=2169, n_control_used=10845, n_rows_restricted=13014,
        n_discarded_outside_control_support=70, overlap_population_source="absent",
    )
    notes = _notes(_results(att))
    assert notes[TREATED] == notes[CONTROL] == NOTE_96.replace("13,095", "13,084")


def test_the_analysis_codes_own_record_gets_no_note() -> None:
    """Without the host's overlay the counts are the generated code's: their sample is not known."""
    own = {"n_treated_used": 2257, "n_control_used": 10838, "n_after_trim": 10535}
    results = {"positivity_diagnostics": dict(own)}
    notes = _notes(results)
    assert TREATED not in notes and CONTROL not in notes
    # the generated code is told to name the guard as its source; that alone is not the overlay
    results = {"positivity_diagnostics": dict(own, source="q46_estimand_aware_guard")}
    notes = _notes(results)
    assert TREATED not in notes and CONTROL not in notes
    # and the size alone, without the source, is not it either
    results = {"positivity_diagnostics": dict(own, n_training_split=13095)}
    notes = _notes(results)
    assert TREATED not in notes and CONTROL not in notes


@pytest.mark.parametrize(
    "field, value",
    [
        ("n_training_split", None), ("n_training_split", 0), ("n_training_split", 13095.0),
        ("n_training_split", True), ("n_training_split", 100), ("n_training_split", 13094),
        ("n_treated_used", 2257.5), ("n_treated_used", -1), ("n_treated_used", None),
        ("n_control_used", "10838"), ("n_control_used", None),
        ("source", "analyst"), ("source", None),
    ],
)
def test_a_record_that_is_not_plainly_the_overlays_gets_no_note(field: str, value: Any) -> None:
    results = _results()
    results["positivity_diagnostics"][field] = value
    notes = _notes(results)
    assert TREATED not in notes and CONTROL not in notes


def test_no_other_key_takes_the_note() -> None:
    results = _results()
    results["estimates"]["M1"] = {"n_treated_used": 2257, "n_control_used": 10838}
    results["positivity_diagnostics"]["restricted_population"] = {"n_treated_used": 2257, "n_control_used": 10838}
    notes = _notes(results)
    # 2026-11-15: the other figures the host copies from the guard into this
    # record take the note too (tests/test_phase1j_trial_guard_record_keys.py):
    # its count of discarded treated students and its restricted population.
    # A record of the same names elsewhere (M1 above) still takes none.
    base = "results.positivity_diagnostics."
    assert sorted(key for key, text in notes.items() if "training split" in text) == sorted([
        CONTROL, TREATED, base + "n_discarded_outside_control_support",
        base + "restricted_population.n_treated_used", base + "restricted_population.n_control_used",
    ])


def test_the_note_changes_no_number_and_no_key() -> None:
    results, report = _results(), _memory_report()
    before = copy.deepcopy((results, report))
    entries = inventory(results, report)
    listed = [(entry.key, entry.value) for entry in entries]
    position_notes(entries, results, report)
    assert (results, report) == before
    assert [(entry.key, entry.value) for entry in inventory(results, report)] == listed


def test_the_notes_wording_names_no_pipeline_part() -> None:
    text = _notes(_results())[TREATED].split(" (key ")[0].lower()
    for word in ("guard", "q46", "pipeline", "host", "record", "overlay", "train_x"):
        assert word not in text


# ---------------------------------------------------------------- the guard's own record, where a report holds it


GUARD_KEYS = (
    "data_report.positivity_guard.n_treated_used",
    "data_report.positivity_guard.n_control_used",
    "data_report.positivity_guard.retained_by_arm.treated",
    "data_report.positivity_guard.retained_by_arm.control",
)
GUARD_NOTE = "counted in the training split, which has 13,095 students (key data_report.positivity_guard.n_rows)"


def test_a_report_that_holds_the_guards_record_gets_the_note_on_its_counts_too() -> None:
    report = dict(_memory_report(), positivity_guard=_guard())
    notes = _notes(_results(), report)
    for key in GUARD_KEYS:
        assert notes[key] == GUARD_NOTE, key
    assert notes[TREATED] == NOTE_96
    # 2026-11-15: every figure of the guard's own record says "training split"
    # (tests/test_phase1j_trial_guard_record_keys.py), not these four alone, and
    # so does what the host copied from it into the results. 2026-11-16: the
    # exact set again. The audit of run 14 found that a test of two key
    # prefixes had replaced the exact list of 2026-11-13 here, and that two
    # negative assertions passed when their key was absent. Nothing but these
    # fourteen keys takes the words.
    assert sorted(key for key, text in notes.items() if "training split" in text) == sorted(GUARD_KEYS + (
        "data_report.positivity_guard.excluded_by_arm.control",
        "data_report.positivity_guard.excluded_by_arm.treated",
        "data_report.positivity_guard.n_control",
        "data_report.positivity_guard.n_discarded_outside_control_support",
        "data_report.positivity_guard.n_rows",
        "data_report.positivity_guard.n_rows_restricted",
        "data_report.positivity_guard.n_treated",
        "results.positivity_diagnostics.n_discarded_outside_control_support",
        TREATED,
        CONTROL,
    ))
    # The sample after trimming is the analytic sample's figure, not the
    # split's: the results hold it, and it takes no note.
    assert "n_after_trim" in _results()["positivity_diagnostics"]
    assert "results.positivity_diagnostics.n_after_trim" not in notes


@pytest.mark.parametrize(
    "change",
    [
        lambda guard: guard.pop("schema"),
        lambda guard: guard.__setitem__("schema", "something-else"),
        lambda guard: guard.pop("n_rows"),
        lambda guard: guard.__setitem__("n_rows", 100),
        lambda guard: guard.__setitem__("n_rows", 13095.0),
    ],
)
def test_a_guard_record_that_is_not_whole_gets_no_note(change: Any) -> None:
    guard = _guard()
    change(guard)
    notes = position_notes(
        inventory({}, {"positivity_guard": guard}), {}, {"positivity_guard": guard}
    )
    assert not any("training split" in text for text in notes.values())


def test_a_broken_block_of_the_guards_record_loses_only_its_own_note() -> None:
    guard = _guard(retained_by_arm={"treated": 2109, "control": 20000})     # more than the split holds
    report = {"positivity_guard": guard}
    notes = position_notes(inventory({}, report), {}, report)
    assert GUARD_KEYS[0] in notes and GUARD_KEYS[1] in notes
    assert GUARD_KEYS[2] not in notes and GUARD_KEYS[3] not in notes


def test_the_helper_reads_only_the_named_paths() -> None:
    roots = {"results": _results(), "data_report": {"positivity_guard": _guard()}}
    assert fact_position._guard_sample_note(roots, ("results", "positivity_diagnostics", "n_treated_used"))[0]
    assert fact_position._guard_sample_note(roots, ("data_report", "positivity_guard", "retained_by_arm", "control"))[0]
    for path in (
        ("results", "positivity_diagnostics"),
        ("results", "positivity_diagnostics", "n_after_trim"),
        ("results", "positivity_diagnostics", "n_training_split"),
        ("results", "positivity_diagnostics", "restricted_population", "n_treated_used"),  # None in this record
        ("data_report", "positivity_guard"),
        ("data_report", "positivity_guard", "tail_fraction_measured"),
        (),
    ):
        assert fact_position._guard_sample_note(roots, path) == ("", ())
    # 2026-11-15: the other counts of the guard's own record take the same note
    # (they were in the list above until then), and a declared bound says that
    # it is a limit.
    for path in (
        ("data_report", "positivity_guard", "n_treated"),
        ("data_report", "positivity_guard", "excluded_by_arm", "treated"),
    ):
        assert fact_position._guard_sample_note(roots, path) == (
            "counted in the training split, which has 13,095 students",
            ("data_report", "positivity_guard", "n_rows"),
        )
    assert fact_position._guard_sample_note(
        roots, ("data_report", "positivity_guard", "overlap_population", "propensity_min")
    ) == (fact_position.GUARD_DECLARED_NOTE, ())
