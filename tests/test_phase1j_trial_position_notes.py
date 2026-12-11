"""The fix trial, class B (the owner's choice of 2026-11-10): position notes.

Round 92's calibration paper put information values on the wrong grid points
("1.43 two units above the bottom"; it is at theta = -2.25) and called the low
end of the curve the weaker one (.09 at -3, .04 at +3). The key table gave
each value an index and no more: the grid was another twenty-five rows.

src/fact_position.py writes, by code and from the artifacts alone, the record
a value is a field of and, for a list computed on a listed grid, its grid
point and the list's two ends. A note is read as a fact. Two fresh-context
reviews of wider versions each found a dozen ways in which a rank inferred
from the record's shape compared values that are not one quantity, so what
these tests hold is mostly what gets NO note:

- the notes for the recorded shapes are exactly what the record says;
- nothing is ranked but the values of a grid-valued list: not the records of
  a list, not the variables or levels of a block, not a matrix, not a block of
  statistics, not values the record marks as not estimable;
- a grid point is given only for the listed pairs, never on equal length;
- a record names only its own fields; the figure records get no note;
- a key never takes the note of another leaf that sanitises to the same key,
  and a grid point's key is named only when that key is that grid point's;
- the Writer's table is unchanged, byte for byte, without notes;
- the Writer builds the notes once per cycle from the whole list, and the file
  beside the paper says what this cycle's Writer was shown on every path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import fact_position  # noqa: E402
from src.fact_position import position_notes  # noqa: E402
from src.numbers import inventory, verified_numbers_block  # noqa: E402

ITEMS = ["BYS89A", "BYS89B", "BYS89L", "BYS89R", "BYS89U"]
N_USED = [11391, 11432, 11047, 10823, 10661]
MISSING = [2.33, 1.98, 5.28, 7.20, 8.59]
#: The recorded discriminations: two of them print alike at two decimals.
A = [3.36723118, 3.48379317, 4.36553147, 4.37287851, 4.3376672]
GRID = [-3 + 0.25 * step for step in range(25)]
#: The recorded information curve's shape: two near-equal peaks, low at both ends.
INFORMATION = [
    0.0902, 0.2261, 0.5694, 1.4268, 3.4714, 7.7536, 13.21, 16.9, 15.02, 12.16,
    11.43, 15.80, 19.68, 18.60, 17.67, 19.76, 18.66, 12.71, 6.80, 3.16,
    1.36, 0.57, 0.24, 0.10, 0.0381,
]
MR = "results.measurement_results."
GRID_KEY = MR + "P4_grm.theta_grid."
INFO_KEY = MR + "P4_grm.test_information."
RANK_WORDS = ("highest", "lowest")


def _results() -> dict:
    return {
        "items_missingness": dict(zip(ITEMS, MISSING)),
        "measurement_results": {
            "P1_ctt": {
                "cronbach_alpha": 0.93,
                "items": [
                    {"item": item, "n_used": n_used, "mean": 2.5 + 0.1 * index}
                    for index, (item, n_used) in enumerate(zip(ITEMS, N_USED))
                ],
            },
            "P3_cfa": {
                "fit": {"cfi": 0.991, "tli": 0.982, "rmsea": 0.071, "srmr": 0.016},
                # The recorded shape: two unit variances and one correlation.
                "factor_cor": [
                    {"f1": "EFF", "f2": "EFF", "est_std": 1},
                    {"f1": "UTI", "f2": "UTI", "est_std": 1},
                    {"f1": "EFF", "f2": "UTI", "est_std": 0.42482862},
                ],
                "loadings": [
                    {"factor": "EFF", "item": item, "est_std": 0.8 + 0.01 * index, "se": 0.004}
                    for index, item in enumerate(ITEMS)
                ],
            },
            "P4_grm": {
                "theta_grid": list(GRID),
                "test_information": list(INFORMATION),
                "params": [
                    {"item": item, "a": a, "b": [-1.4 + 0.1 * index, 0.13, 0.91]}
                    for index, (item, a) in enumerate(zip(ITEMS, A))
                ],
            },
            "P6_invariance": {"BYSEX": {"steps": [
                {"step": "configural", "status": "ok", "fit": {"chisq": 118.1, "cfi": 0.991}},
                {"step": "metric", "status": "ok", "fit": {"chisq": 131.4, "cfi": 0.990},
                 "delta_cfi": -0.001},
                {"step": "scalar", "status": "ok", "fit": {"chisq": 190.2, "cfi": 0.984},
                 "delta_cfi": -0.006},
            ]}},
        },
        "all_models": {
            "LogisticRegression": {"auc": 0.79, "accuracy": 0.71},
            "RandomForest": {"auc": 0.81, "accuracy": 0.72},
            "XGBoost": {"auc": 0.82, "accuracy": 0.74},
        },
        # The recorded shape: the extreme values are the ones marked not estimable.
        "subgroup_performance": {"BYRACE": {
            "White": {"auc": 0.81, "n": 6100, "estimable": True},
            "Black": {"auc": 0.78, "n": 1400, "estimable": True},
            "Asian": {"auc": 0.6874, "n": 40, "estimable": False},
            "Pacific Islander": {"auc": 0.8929, "n": 16, "estimable": False},
        }},
        "item_correlations": {
            "BYS89A": {"BYS89A": 1.0, "BYS89B": 0.71, "BYS89L": 0.64},
            "BYS89B": {"BYS89A": 0.71, "BYS89B": 1.0, "BYS89L": 0.69},
            "BYS89L": {"BYS89A": 0.64, "BYS89B": 0.69, "BYS89L": 1.0},
        },
        "figures_metadata": [
            {"label": "fig:one", "model": "XGBoost", "base_rate": 0.87,
             "values": {"LogisticRegression": 0.79, "XGBoost": 0.82}},
            {"label": "fig:two", "model": "XGBoost", "base_rate": 0.87,
             "values": {"LogisticRegression": 0.79, "XGBoost": 0.82}},
        ],
    }


def _data_report() -> dict:
    return {
        "analytic_n": 11600,
        "missingness_summary": {
            item: {"pct_missing": pct, "n_missing": int(pct * 116)}
            for item, pct in zip(ITEMS, MISSING)
        },
        "category_counts": {"BYS89A": {"1": 1122, "2": 5216, "3": 2709, "4": 2344}},
        "value_labels": {
            "BYRACE": {"observed": {"White": 6100, "Black": 1400, "Asian": 40,
                                    "Pacific Islander": 16}},
            "BYS89A": {"observed": {"1": 900, "2": 3100, "3": 5200, "4": 2191}},
        },
    }


def _notes_of(results: dict, report: dict | None = None) -> dict[str, str]:
    report = _data_report() if report is None else report
    return position_notes(inventory(results, report), results, report)


def _notes() -> tuple[list, dict[str, str]]:
    results, report = _results(), _data_report()
    entries = inventory(results, report)
    return entries, position_notes(entries, results, report)


def _ranked(notes: dict[str, str]) -> list[str]:
    return sorted(key for key, note in notes.items() if any(w in note for w in RANK_WORDS))


# --- the notes say what the record says ---------------------------------------------

def test_a_field_of_a_record_names_its_record() -> None:
    _, notes = _notes()
    for index, item in enumerate(ITEMS):
        assert notes[MR + "P1_ctt.items." + str(index) + ".n_used"] == "item " + item
        assert notes[MR + "P4_grm.params." + str(index) + ".a"] == "item " + item
        assert notes[MR + "P3_cfa.loadings." + str(index) + ".est_std"] == (
            "factor EFF, item " + item
        )
    assert notes[MR + "P3_cfa.factor_cor.2.est_std"] == "f1 EFF, f2 UTI"
    assert notes[MR + "P3_cfa.factor_cor.0.est_std"] == "f1 EFF, f2 EFF"


def test_an_information_value_carries_its_grid_point_and_the_grid_points_key() -> None:
    _, notes = _notes()
    assert notes[INFO_KEY + "3"] == "at theta grid = -2.25 (key " + GRID_KEY + "3)"    # 1.43
    assert notes[INFO_KEY + "18"] == "at theta grid = 1.5 (key " + GRID_KEY + "18)"    # 6.80
    assert notes[INFO_KEY + "12"] == "at theta grid = 0 (key " + GRID_KEY + "12)"
    assert notes[INFO_KEY + "0"] == "at theta grid = -3 (key " + GRID_KEY + "0)"       # .09
    assert notes[INFO_KEY + "15"] == (
        "at theta grid = 0.75 (key " + GRID_KEY + "15); "
        "highest of the 25 test information values"
    )
    assert notes[INFO_KEY + "24"] == (                                                # .04
        "at theta grid = 3 (key " + GRID_KEY + "24); "
        "lowest of the 25 test information values"
    )


def test_the_two_ends_of_the_grid_valued_list_are_all_that_is_ranked() -> None:
    _, notes = _notes()
    assert _ranked(notes) == [INFO_KEY + "15", INFO_KEY + "24"]


def test_a_grid_point_says_which_point_it_is() -> None:
    _, notes = _notes()
    assert notes[GRID_KEY + "3"] == "grid point 4 of 25"
    assert notes[GRID_KEY + "0"] == "grid point 1 of 25"
    assert notes[GRID_KEY + "24"] == "grid point 25 of 25"


def test_the_grid_key_is_named_only_when_the_writer_has_it() -> None:
    results, report = _results(), _data_report()
    entries = [e for e in inventory(results, report) if not e.key.startswith(GRID_KEY)]
    notes = position_notes(entries, results, report)
    assert notes[INFO_KEY + "3"] == "at theta grid = -2.25"
    assert not any(key.startswith(GRID_KEY) for key in notes)


@pytest.mark.parametrize("value, text", [
    (-2.25, "-2.25"), (0.0, "0"), (-0.0, "0"), (3, "3"), (0.125, "0.125"),
    (1234567.0, "1234567"), (0.1 + 0.2, "0.3"), (-0.75, "-0.75"),
])
def test_a_grid_value_is_written_plainly(value, text) -> None:
    assert fact_position._format_plain(value) == text


@pytest.mark.parametrize("values, expected", [
    ([0.2, 0.9, 0.4], ["lowest", "highest", ""]),
    ([0.9, 0.9, 0.4], ["tied highest", "tied highest", "lowest"]),
    ([0.5, 0.5, 0.5], ["", "", ""]),
    ([0.2, 0.9], ["", ""]),                       # two points have no peak to name
    ([-0.2, 0.9, 0.4], ["", "", ""]),             # by value and by size would differ
])
def test_the_ends_of_a_list(values, expected) -> None:
    assert [fact_position._extreme(i, values) for i in range(len(values))] == expected


def test_a_field_of_a_same_shape_block_is_named_by_the_record() -> None:
    _, notes = _notes()
    steps = MR + "P6_invariance.BYSEX.steps."
    assert notes[steps + "0.fit.chisq"] == "step configural"
    assert notes[steps + "2.fit.cfi"] == "step scalar"
    assert notes[steps + "1.delta_cfi"] == "step metric"
    assert notes[MR + "P4_grm.params.2.b.0"] == "item BYS89L"


# --- nothing else is ranked, and nothing else gets a grid point --------------------------

def test_the_recorded_shapes_two_reviews_found_get_no_rank() -> None:
    entries, notes = _notes()
    keys = {entry.key for entry in entries}
    unranked = [
        MR + "P1_ctt.items.1.n_used",                     # the records of a list
        MR + "P3_cfa.factor_cor.2.est_std",               # a correlation among unit variances
        MR + "P3_cfa.loadings.4.est_std",
        MR + "P4_grm.params.3.a",                         # 4.3729 and 4.3655 both print 4.37
        MR + "P6_invariance.BYSEX.steps.0.fit.chisq",
    ]
    absent = [
        "results.items_missingness.BYS89B",               # a leaf under several variables
        "data_report.missingness_summary.BYS89B.pct_missing",
        "results.subgroup_performance.BYRACE.Pacific-Islander.auc",   # not estimable
        "results.subgroup_performance.BYRACE.Asian.auc",
        "results.item_correlations.BYS89A.BYS89A",        # a matrix diagonal
        "results.item_correlations.BYS89A.BYS89B",
        "data_report.category_counts.BYS89A.2",           # a frequency table
        "results.all_models.XGBoost.auc",                 # a model-keyed block
        MR + "P3_cfa.fit.cfi", MR + "P3_cfa.fit.rmsea",   # different statistics
        MR + "P1_ctt.cronbach_alpha", "data_report.analytic_n",
    ]
    for key in unranked:
        assert key in keys and key in notes
        assert not any(word in notes[key] for word in RANK_WORDS), notes[key]
    for key in absent:
        assert key in keys, key
        assert key not in notes, (key, notes.get(key))


def test_a_block_of_statistics_under_the_missingness_summary_gets_no_note() -> None:
    report = {"missingness_summary": {"n_missing_any": 120, "pct_missing_any": 1.0,
                                      "n_complete": 11480}}
    assert position_notes(inventory({}, report), {}, report) == {}


def test_name_value_records_are_named_and_not_ranked() -> None:
    results = {"fit": [
        {"label": "CFI", "observed": 0.95, "cutoff": 0.95, "value": 0.95},
        {"label": "RMSEA", "observed": 0.04, "cutoff": 0.06, "value": 0.04},
        {"label": "SRMR", "observed": 0.03, "cutoff": 0.08, "value": 0.03},
    ]}
    notes = _notes_of(results, {})
    assert set(notes.values()) == {"label CFI", "label RMSEA", "label SRMR"}
    assert len(notes) == 9


def test_a_numeric_naming_field_is_neither_a_name_nor_ranked() -> None:
    results = {"loadings": [
        {"item": "x1", "factor": 1, "est_std": 0.8}, {"item": "x2", "factor": 1, "est_std": 0.7},
        {"item": "x3", "factor": 2, "est_std": 0.6},
    ]}
    notes = _notes_of(results, {})
    assert notes["results.loadings.2.factor"] == "item x3"
    assert notes["results.loadings.2.est_std"] == "item x3"


def test_a_list_gets_a_grid_point_only_for_a_listed_pair() -> None:
    # Equal length alone does not make a list a function of a grid.
    results = {"tuning": {
        "C_grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "cv_auc": [0.70, 0.74, 0.78, 0.77, 0.75],
        "fold_auc": [0.77, 0.79, 0.78, 0.76, 0.80],
    }}
    assert _notes_of(results, {}) == {}
    # The listed grid beside a list that is not listed with it.
    results = {"block": {"theta_grid": [0, 1, 2], "item_means": [0.2, 0.9, 0.4]}}
    assert _notes_of(results, {}) == {
        "results.block.theta_grid.0": "grid point 1 of 3",
        "results.block.theta_grid.1": "grid point 2 of 3",
        "results.block.theta_grid.2": "grid point 3 of 3",
    }
    # The listed pair with a grid of another length: no point and no rank.
    results = {"block": {"theta_grid": [0, 1, 2, 3], "test_information": [0.2, 0.9, 0.4]}}
    notes = _notes_of(results, {})
    assert not any(key.startswith("results.block.test_information") for key in notes)


def test_a_plain_list_or_a_digit_keyed_block_gets_no_note() -> None:
    results = {
        "coefficients": {"x1": [0.31, 0.05, 6.2, 0.001]},     # est, se, t, p
        "corr": [[1.0, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]],
        "from_loadings": [0.88, 0.89, 0.90, 0.92],
        "lca": {"1": {"bic": 5.0}, "2": {"bic": 4.0}, "3": {"bic": 6.0}},
        "odd": {"a": [True, False, True], "b": [float("nan"), 1.0, 2.0]},
    }
    assert _notes_of(results) == {
        key: note for key, note in _notes_of({}).items()
    }                                             # nothing from the results at all


def test_the_figure_records_and_the_frequency_tables_get_no_note() -> None:
    entries, notes = _notes()
    keys = {entry.key for entry in entries}
    assert "results.figures_metadata.0.base_rate" in keys
    assert "results.figures_metadata.0.values.LogisticRegression" in keys
    assert not any(key.startswith("results.figures_metadata.") for key in notes)
    # The fix trial (2026-11-14): a count of the host's value labels now says
    # whose rows it counts, and nothing of the kinds this file is about (no
    # record name, no grid point). What this test expects of those keys
    # changes with that; tests/test_phase1j_trial_extract_counts.py has the note.
    labelled = {key: note for key, note in notes.items() if key.startswith("data_report.value_labels.")}
    assert labelled
    for key, note in labelled.items():
        assert ".observed." in key
        assert note.startswith("rows of the extract with ")
        assert note.endswith("not a count of the analytic sample") or "fewer rows than the extract" in note


def test_a_field_that_describes_a_record_does_not_name_it() -> None:
    results = {"rows": [
        {"model": "XGBoost", "method": "bootstrap", "status": "ok", "name": "CFI",
         "score": float(index)}
        for index in range(3)
    ]}
    assert _notes_of(results, {}) == {}


def test_a_value_under_a_block_that_differs_between_records_is_not_named() -> None:
    results = {"items": [
        {"item": "A", "n": 5, "correlations": {"B": 0.4, "C": 0.5}},
        {"item": "B", "n": 6, "correlations": {"A": 0.4, "C": 0.6}},
        {"item": "C", "n": 7, "correlations": {"A": 0.5, "B": 0.6}},
    ]}
    notes = _notes_of(results, {})
    assert notes == {"results.items.0.n": "item A", "results.items.1.n": "item B",
                     "results.items.2.n": "item C"}
    # A single record's block cannot be compared with another's: not named.
    assert _notes_of({"items": [{"item": "A", "fit": {"chisq": 1.0}}]}, {}) == {}
    # Three blocks below the record: the value has its own name in its path.
    deep = {"items": [{"item": "A", "x": {"y": {"z": 1.0}}}, {"item": "B", "x": {"y": {"z": 2.0}}}]}
    assert _notes_of(deep, {}) == {}


# --- a key keeps to its own leaf --------------------------------------------------------

def test_a_key_never_takes_the_note_of_another_leaf() -> None:
    # Two paths can sanitise to one key ("rows a" and "rows-a" both print as
    # rows-a); the inventory keeps the first leaf, and so must the notes.
    results = {"x": {
        "rows a": {"0": {"score": 9.0}},
        "rows-a": [{"item": "A", "score": 1.0}, {"item": "B", "score": 2.0},
                   {"item": "C", "score": 3.0}],
    }}
    entries = inventory(results, {})
    by_key = {entry.key: entry for entry in entries}
    collided = "results.x.rows-a.0.score"
    assert by_key[collided].value == 9.0         # the first leaf: not item A's 1.0
    notes = position_notes(entries, results, {})
    assert collided not in notes                 # 9.0 is not item A's score
    assert notes["results.x.rows-a.2.score"] == "item C"


def test_a_grid_points_key_is_not_named_when_the_key_is_another_leafs() -> None:
    results = {"m": {
        "P4 grm": {"theta_grid": [9.0, 9.5, 9.9]},
        "P4-grm": {"theta_grid": [-1.0, 0.0, 1.0], "test_information": [0.5, 2.0, 0.7]},
    }}
    entries = inventory(results, {})
    by_key = {entry.key: entry for entry in entries}
    assert by_key["results.m.P4-grm.theta_grid.1"].value == 9.5   # the other block's
    notes = position_notes(entries, results, {})
    # The point is stated; the key, which would print 9.50, is not named.
    assert notes["results.m.P4-grm.test_information.1"] == (
        "at theta grid = 0; highest of the 3 test information values"
    )
    # The key itself holds the other block's 9.5, which is point 2 of ITS grid.
    assert notes["results.m.P4-grm.theta_grid.1"] == "grid point 2 of 3"


def test_a_note_is_one_clean_table_cell() -> None:
    results = {"rows": [
        {"item": "A|B\r\nC\tD", "score": 1.0}, {"item": "E", "score": 2.0},
    ]}
    entries = inventory(results, {})
    notes = position_notes(entries, results, {})
    assert notes["results.rows.0.score"] == "item A B C D"
    block = verified_numbers_block(entries, notes=notes)
    row = next(line for line in block.splitlines() if line.startswith("| results.rows.0.score |"))
    assert row.endswith("| item A B C D |")
    assert "\r" not in block
    plain_row = next(line for line in verified_numbers_block(entries).splitlines()
                     if line.startswith("| results.rows.0.score |"))
    assert row.count("|") == plain_row.count("|")


def test_a_long_list_of_records_is_named_cheaply_and_its_blocks_are_not() -> None:
    size = fact_position.MAX_RECORDS + 50
    results = {"units": [{"item": "u" + str(index), "score": float(index),
                          "fit": {"chisq": float(index)}} for index in range(size)]}
    entries = inventory(results, {}, max_macros=4 * size)
    notes = position_notes(entries, results, {})
    assert notes["results.units.0.score"] == "item u0"
    assert not any(".fit." in key for key in notes)     # per-unit data: blocks are not compared
    assert len(notes) == size


# --- the Writer's table -----------------------------------------------------------------

#: The line the table ended with before this change, pinned as text.
LAST_LINE_BEFORE = (
    "it judges; a confidence interval binds interval_bound keys."
)


def test_without_notes_the_table_is_what_it_was() -> None:
    entries, _ = _notes()
    plain = verified_numbers_block(entries)
    assert verified_numbers_block(entries, notes=None) == plain
    assert verified_numbers_block(entries, notes={}) == plain
    assert verified_numbers_block(entries, notes={"no.such.key": "x"}) == plain
    assert "A note is computed from the record" not in plain
    assert plain.splitlines()[-1].endswith(LAST_LINE_BEFORE)
    assert "| key | meaning | value | type | role | describes | note |" in plain.splitlines()
    row = next(line for line in plain.splitlines()
               if line.startswith("| " + MR + "P1_ctt.items.1.n_used |"))
    assert row.endswith("|  |")                     # the empty note column, as before


def test_with_notes_each_row_carries_its_note_and_one_rule_is_added() -> None:
    entries, notes = _notes()
    plain = verified_numbers_block(entries)
    noted = verified_numbers_block(entries, notes=notes)
    row = next(line for line in noted.splitlines()
               if line.startswith("| " + MR + "P1_ctt.items.1.n_used |"))
    assert row.endswith("| item BYS89B |")
    info = next(line for line in noted.splitlines()
                if line.startswith("| " + INFO_KEY + "3 |"))
    assert info.endswith("| at theta grid = -2.25 (key " + GRID_KEY + "3) |")
    # Same rows, same order, same columns; only the note column and one rule differ.
    plain_lines, noted_lines = plain.splitlines(), noted.splitlines()
    assert len(noted_lines) == len(plain_lines) + 1
    rule = noted_lines[-1]
    assert rule.startswith("A note is computed from the record.")
    assert rule.endswith("print a number only through its key.")
    # The rule says what the notes give and no more: it promises no range and
    # no ordering, and forbids no statement the notes do not cover.
    for absent in ("range", "ordering", "do not state", "2nd"):
        assert absent not in rule.lower()
    for before, after in zip(plain_lines, noted_lines):
        assert before.count("|") == after.count("|")
        assert after.startswith(before[: before.rfind("|", 0, len(before) - 1)])


def test_a_caveat_is_kept_in_front_of_the_note() -> None:
    entries, _ = _notes()
    first = entries[0]
    marked = [first.__class__(**{**first.__dict__, "caveat": "UNVALIDATED: x"})] + entries[1:]
    noted = verified_numbers_block(marked, notes={first.key: "item Y"})
    row = next(line for line in noted.splitlines() if line.startswith("| " + first.key + " |"))
    assert row.endswith("| UNVALIDATED: x; item Y |")


def test_the_notes_are_only_for_keys_in_the_list() -> None:
    results, report = _results(), _data_report()
    entries = inventory(results, report)
    kept = [e for e in entries if not e.key.endswith("items.1.n_used")]
    notes = position_notes(kept, results, report)
    assert MR + "P1_ctt.items.1.n_used" not in notes
    assert notes[MR + "P1_ctt.items.0.n_used"] == "item BYS89A"
    assert position_notes([], results, report) == {}
    assert position_notes(inventory({}, {}), {}, {}) == {}
    assert position_notes(inventory({"a": 1.0}, None), {"a": 1.0}, None) == {}


# --- the Writer builds them once per cycle; every section's table carries them ---------

def _writer_stub(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        ctx=SimpleNamespace(
            output_dir=str(tmp_path), log=[], errors=[],
            research_spec={}, locked_research_spec={},
        ),
        agent_name="writer",
    )


def _record(tmp_path: Path) -> dict:
    return json.loads((tmp_path / fact_position.FILE_NAME).read_text(encoding="utf-8"))


def test_the_writer_writes_the_notes_beside_the_paper(tmp_path: Path) -> None:
    from src.agents.writer import Writer

    stub = _writer_stub(tmp_path)
    block = Writer._write_numbers_tex(stub, _data_report(), _results())
    assert stub.ctx.errors == []
    record = _record(tmp_path)
    assert record["schema"] == fact_position.SCHEMA
    assert record["n_notes"] == len(record["notes"]) == len(stub._position_notes) > 60
    assert "error" not in record
    assert record["notes"][MR + "P1_ctt.items.1.n_used"] == "item BYS89B"
    assert "| item BYS89B |" in block
    assert "A note is computed from the record." in block
    # numbers.tex and the fact sheet are what they were: the notes change no number.
    assert (tmp_path / "numbers.tex").is_file()
    sheet = json.loads((tmp_path / "fact_sheet.json").read_text(encoding="utf-8"))
    assert not any("theta grid =" in json.dumps(fact) for fact in sheet["facts"])


def test_a_sections_table_carries_the_notes_of_the_whole_list(tmp_path: Path) -> None:
    from src.agents.writer import Writer

    stub = _writer_stub(tmp_path)
    Writer._write_numbers_tex(stub, _data_report(), _results())
    # One section sees the information value without its grid row; the note,
    # built from the whole list, still gives the point and names its key.
    one = [e for e in stub._numbers_entries if e.key == INFO_KEY + "3"]
    stub._section_key_filter = lambda name, entries: one
    stub._code_sentences = {}
    block, selected = Writer._section_numbers_block(stub, "Results", stub._numbers_entries)
    assert selected == one
    assert "| at theta grid = -2.25 (key " + GRID_KEY + "3) |" in block


def test_a_failure_to_build_the_notes_costs_no_paper_and_leaves_no_stale_file(
    tmp_path: Path, monkeypatch,
) -> None:
    from src.agents.writer import Writer

    stub = _writer_stub(tmp_path)
    Writer._write_numbers_tex(stub, _data_report(), _results())      # an earlier cycle
    assert _record(tmp_path)["n_notes"] > 60

    def _boom(*args, **kwargs):
        raise RuntimeError("no notes today")

    monkeypatch.setattr(fact_position, "position_notes", _boom)
    block = Writer._write_numbers_tex(stub, _data_report(), _results())
    assert stub._position_notes == {}
    assert any("could not build the position notes" in error for error in stub.ctx.errors)
    assert block.startswith("## Verified numbers")
    assert "A note is computed from the record" not in block
    # The file says what THIS cycle's Writer was shown: nothing, and why.
    record = _record(tmp_path)
    assert record["n_notes"] == 0 and record["notes"] == {}
    assert "no notes today" in record["error"]


def test_an_earlier_cycles_notes_do_not_outlive_a_failed_numbers_step(
    tmp_path: Path, monkeypatch,
) -> None:
    # The second fresh review: the Writer object lives for the whole run. If
    # the inventory raises in a later cycle, that cycle's section tables must
    # not carry the earlier cycle's notes, and the file must not keep them.
    from src import numbers as numbers_mod
    from src.agents.writer import Writer

    stub = _writer_stub(tmp_path)
    Writer._write_numbers_tex(stub, _data_report(), _results())
    assert len(stub._position_notes) > 60

    def _boom(*args, **kwargs):
        raise RuntimeError("inventory failed")

    monkeypatch.setattr(numbers_mod, "inventory", _boom)
    assert Writer._write_numbers_tex(stub, _data_report(), _results()) == ""
    assert stub._position_notes == {}
    record = _record(tmp_path)
    assert record["n_notes"] == 0 and "numbers.tex was not generated" in record["error"]


def test_notes_that_were_shown_stay_when_only_the_file_cannot_be_written(
    tmp_path: Path, monkeypatch,
) -> None:
    from src.agents.writer import Writer

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(fact_position, "write_position_notes", _boom)
    stub = _writer_stub(tmp_path)
    block = Writer._write_numbers_tex(stub, _data_report(), _results())
    assert len(stub._position_notes) > 60 and "| item BYS89B |" in block
    assert any("could not write position_notes.json" in error for error in stub.ctx.errors)
    assert not any("could not build" in error for error in stub.ctx.errors)
