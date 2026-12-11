"""Phase 1j, the fix trial (class B, the owner's choice of 2026-11-10): which
record and which grid point a number belongs to, written by code beside it.

The Writer's key table (src/numbers.verified_numbers_block) gives each key a
value, a role and the group it describes. It did not say WHERE a value sits:

- a value of a list had only its index. ``test_information.3`` printed 1.43
  with the meaning "test information / 3"; the grid point it belongs to
  (theta = -2.25) was another row, ``theta_grid.3``, twenty-five rows away.
  Round 92's calibration paper placed 1.43 "two units above the bottom" and
  6.80 "two standard deviations above the mean" (it is at +1.5), and called
  the low end of the curve the weaker one (.09 at -3, .04 at +3);
- a value of a list of records had only the record's index:
  ``items.1.n_used`` did not name its item.

This module writes, from the artifacts alone, a short note for such a key:

- the record a value is a field of ("item BYS89B"), from the record's own
  naming fields;
- for a list that the analysis computes on a grid (the pairs listed in
  GRID_VALUE_LISTS and no other): the grid point of each value ("at theta
  grid = -2.25 (key ...theta_grid.3)"), and which value of that one list is
  the highest and which the lowest.

A note is read as a fact, so it is written only where it is true by
construction. Two fresh-context reviews of wider versions found, each time, a
dozen ways in which a rank inferred from the shape of the record compared
values that are not one quantity (a factor correlation with unit variances,
CFI with RMSEA, a matrix diagonal, subgroup values the record marks as not
estimable). So nothing is ranked here except the values of a grid-valued
list, which are one function at different points. In particular:

- no family of records, variables, groups or models is ranked;
- equal length does not make a list a function of a grid;
- a record names only its own fields, or those of a block that every record
  of the list has in the same shape; a field that describes a record (model,
  method, status) is not a name;
- the figure records and the data report's frequency tables get no note of
  these kinds (a count of the host's value labels says only that it counts
  rows of the extract: see _extract_count_note);
- a key takes a note, and a grid point's key is named, only for the leaf the
  inventory itself keeps under that key.

Nothing here changes a number, a key, a check or the fact sheet. The notes go
into the note column of the Writer's key table and into position_notes.json
beside the paper, so a reviewer can see what the Writer was shown.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCHEMA = "phase1j-position-notes/1"
FILE_NAME = "position_notes.json"

#: A longer list of records is per-unit data, not a table a paper describes.
MAX_RECORDS = 200
#: A record's text field longer than this is prose, not a name.
MAX_NAME_CHARS = 60
#: At most this many text fields name a record.
MAX_NAME_FIELDS = 3
#: The text fields that IDENTIFY a record: the item of a loading, the variable
#: and level of a balance row, the step of an invariance test. A field that
#: describes a record (its model, method, status, direction, an internal id)
#: is not copied: the figure record that says "model XGBoost" also holds the
#: sample's base rate and the other models' numbers.
NAME_FIELDS = frozenset({
    "item", "variable", "level", "factor", "group", "step", "feature", "parent",
    "term", "f1", "f2", "label",
})
#: Blocks that get no note at all: the frequency tables of raw values, and the
#: figure records (plot geometry, and values that belong to several models).
SKIPPED_BLOCKS = (
    ("data_report", "value_labels"),
    ("results", "figures_metadata"),
)
#: The lists the analysis computes ON a grid: grid name -> the sibling lists
#: whose i-th value is the value at the grid's i-th point. Equal length alone
#: does not make a list a function of a grid (a list of five fold scores beside
#: a five-point tuning grid is not), so only pairs named here are joined.
GRID_VALUE_LISTS: dict[str, frozenset[str]] = {
    "theta_grid": frozenset({"test_information"}),
}
#: The positivity record's two arm counts (the fix trial, after run 6). The
#: host copies them from the positivity guard, which always measures on the
#: training split (src/causal_data_contract.assert_causal_soo_matrix_contract
#: reads train_X), and writes that split's size beside them as
#: n_training_split (src/orchestrator._reconcile_positivity_diagnostics). The
#: result record they sit in also holds the analysis's own trimming counts,
#: which describe another sample: dev rounds 95 and 96 printed the two counts
#: as "the retained overlap population" beside a retained n they exceed.
GUARD_RECORD_PATH = ("results", "positivity_diagnostics")
GUARD_COUNT_KEYS = ("n_treated_used", "n_control_used")
GUARD_SPLIT_KEY = "n_training_split"
GUARD_SOURCE = "q46_estimand_aware_guard"
#: The guard's own record, where the data report the Writer is given holds it
#: (the run's in-memory report often does not): the same counts, and the two
#: the declared overlap bounds keep in that split.
GUARD_REPORT_PATH = ("data_report", "positivity_guard")
GUARD_REPORT_KEYS = (
    ("n_treated_used",), ("n_control_used",),
    ("retained_by_arm", "treated"), ("retained_by_arm", "control"),
)
GUARD_REPORT_SCHEMA = "causal-positivity-record"
#: The fix trial (2026-11-15). Every figure of the guard's own record is the
#: training split's: src.causal_data_contract.assess_causal_positivity counts
#: and measures on train_X and nothing else. The key table took the
#: "describes" word of each from its path, "analytic sample", and only the
#: four keys above had a note. Dev round 102's x1mtheff_itr: n_rows 11,175
#: would read "analytic sample" beside an analytic sample of 13,925. Since
#: the same day the run's data report keeps the guard's record after a
#: DataEngineer revision too (src.orchestrator._run_agent), so its keys
#: reach the key table in most causal runs, not in a few.
#:
#: Not figures of the split: the record's declared constants (the two tail
#: bounds, the abort limit, the floor per arm, the declared overlap bounds).
GUARD_REPORT_DECLARED = frozenset({
    "tail_low", "tail_high", "tail_fraction_limit", "population_arm_floor", "overlap_population",
})
GUARD_ROWS_KEY = "n_rows"
GUARD_ROWS_NOTE = (
    "the number of students in the training split, on which the positivity guard was "
    "measured; not the analytic sample's size"
)
GUARD_COUNTED_NOTE = "counted in the training split, which has "
GUARD_DECLARED_NOTE = "a limit set for the positivity guard, not a count or a share of any sample"
#: The host copies some of the guard's figures into the result record
#: (src.orchestrator._reconcile_positivity_diagnostics): the two arm counts
#: above, and these. They are the same numbers as in the guard's own record
#: and take the same word and note there, under the same test as the two
#: counts (the record's source names the guard and it holds
#: n_training_split). The generated code's own figures in that record
#: (n_trimmed, n_after_trim, the propensity range) describe another sample
#: and are not in this list.
GUARD_RESULT_FIGURES = frozenset({
    "n_discarded_outside_control_support", "extreme_tail_fraction", "tail_fraction_measured",
    "restricted_population",
})
#: The "describes" words of a figure of the guard, by what its path alone says.
GUARD_FIGURE_WORDS = {
    "analytic_sample": "training split",
    "treated": "the training split's treated students",
    "control": "the training split's control students",
}

Path_ = tuple  # a path of artifact keys, root name first


def _words(segment: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(segment)).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not (isinstance(value, float) and (math.isnan(value) or math.isinf(value)))
    )


def _is_index(segment: str) -> bool:
    return re.fullmatch(r"\d+", str(segment)) is not None


def _skipped(path: Sequence[str]) -> bool:
    return any(tuple(path[: len(block)]) == block for block in SKIPPED_BLOCKS)


def _resolve(roots: Mapping[str, Any], path: Sequence[str]) -> Any:
    """The artifact node at a path, or None. List positions are decimal strings."""
    if not path or path[0] not in roots:
        return None
    node: Any = roots[path[0]]
    for segment in path[1:]:
        if isinstance(node, dict):
            if segment in node:
                node = node[segment]
                continue
            # _walk turns every key into str; find the key that prints so.
            match = [key for key in node if str(key) == segment]
            if not match:
                return None
            node = node[match[0]]
        elif isinstance(node, list):
            if not _is_index(segment) or int(segment) >= len(node):
                return None
            node = node[int(segment)]
        else:
            return None
    return node


def _format_plain(value: float) -> str:
    """A grid value as a reader writes it: no exponent, no trailing zeros."""
    number = float(value)
    if number == 0:
        return "0"
    if abs(number) >= 1e15 or abs(number) < 1e-6:
        return repr(number)
    text = ("%.6f" % number).rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _clean(text: str) -> str:
    """A note sits in one cell of a Markdown table row of the prompt."""
    return re.sub(r"\s+", " ", re.sub(r"[|\x00-\x1f\x7f]", " ", str(text))).strip()


def _name_fields(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return []
    return [
        _words(key) + " " + _clean(value)
        for key, value in record.items()
        if str(key) in NAME_FIELDS
        and isinstance(value, str)
        and 0 < len(value.strip()) <= MAX_NAME_CHARS
    ]


def _same_shape_block(container: Sequence[Any], block: str) -> bool:
    """True when every record of the list has ``block`` in the same shape."""
    if not 2 <= len(container) <= MAX_RECORDS:
        return False
    shapes = set()
    for record in container:
        if not isinstance(record, dict):
            return False
        match = [key for key in record if str(key) == block]
        if not match:
            return False
        node = record[match[0]]
        if isinstance(node, dict):
            shapes.add(("dict", tuple(sorted(str(key) for key in node))))
        elif isinstance(node, list):
            shapes.add(("list", len(node)))
        else:
            return False
    return len(shapes) == 1


def _record_name(
    roots: Mapping[str, Any], path: Sequence[str], same_shape: dict
) -> str:
    """The record of a list this value is a field of, by its naming fields.

    Only a value that is a field of the record itself is named by it
    (items.1.n_used), or a field of a block that every record of the list has
    in the same shape (steps.0.fit.chisq, params.2.b.1). Anything deeper, or
    under a block whose keys differ from record to record, has its own name in
    its path and is left alone.
    """
    for cut in range(len(path) - 1, 1, -1):
        if not _is_index(path[cut - 1]):
            continue
        head = tuple(path[: cut - 1])
        container = _resolve(roots, head)
        record = _resolve(roots, path[:cut])
        if not isinstance(container, list) or not isinstance(record, dict):
            continue
        below = path[cut:]
        if len(below) > 2:
            return ""
        if len(below) == 2:
            asked = (head, str(below[0]))
            if asked not in same_shape:
                same_shape[asked] = _same_shape_block(container, str(below[0]))
            if not same_shape[asked]:
                return ""
        fields = _name_fields(record)
        return ", ".join(fields[:MAX_NAME_FIELDS]) if fields else ""
    return ""


def _grid_of(roots: Mapping[str, Any], list_path: Sequence[str]) -> Optional[tuple[str, list]]:
    """(grid name, grid values) for a list that is computed on a listed grid."""
    if len(list_path) < 2:
        return None
    values = _resolve(roots, list_path)
    parent = _resolve(roots, list_path[:-1])
    if not isinstance(values, list) or not isinstance(parent, dict):
        return None
    name = str(list_path[-1])
    found = []
    for grid_name, value_lists in GRID_VALUE_LISTS.items():
        grid = parent.get(grid_name)
        if (
            name in value_lists
            and isinstance(grid, list)
            and len(grid) == len(values)
            and all(_is_number(item) for item in grid)
            and all(_is_number(item) for item in values)
        ):
            found.append((grid_name, grid))
    return found[0] if len(found) == 1 else None


def _extreme(index: int, values: Sequence[float]) -> str:
    """"highest" / "lowest" (or "tied ...") for the ends of one list; else ""."""
    if len(values) < 3 or any(value < 0 for value in values):
        return ""  # with a negative value, by value and by size would differ
    top, bottom = max(values), min(values)
    if top == bottom:
        return ""
    value = values[index]
    if value == top:
        return ("tied " if list(values).count(top) > 1 else "") + "highest"
    if value == bottom:
        return ("tied " if list(values).count(bottom) > 1 else "") + "lowest"
    return ""


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


#: The fix trial (2026-11-13). The data report's class balance is a figure of
#: the data report. In the recorded runs it is the outcome rate of the data
#: report's whole sample in some (rounds 1 and 97 of ho_itr_apmath_college),
#: of its test split in one (round 2: src/derived_metrics.py fills the balance
#: from the test outcome when the Data Engineer recorded none) and, by its
#: value, of its training split in one (round 94). It is never the rate of the
#: sample an analysis keeps after a restriction. But when the analysis records
#: such a sample (another analytic n than the data report's), the Writer was
#: told the balance was the analytic sample's, three ways: the sample table
#: printed it beside the analysis's n, a fixed sentence said "In the analytic
#: sample the outcome rate was ...", and the key table's "describes" column
#: said "analytic sample" for the balance and for both sizes. All four recorded
#: 1j papers with two different sizes state the data report's rate as the
#: analytic sample's.
#:
#: What is said here is true by construction and no more: which record a
#: figure is from, that the two samples are two, and which key holds the other
#: size. No size is put beside the balance, because the records do not say
#: which part of the data report's sample it was computed on.
REPORT_BALANCE_PATH = ("data_report", "class_balance")
REPORT_SIZE_PATH = ("data_report", "analytic_n")
RESULTS_SIZE_PATH = ("results", "analytic_n")
REPORT_SAMPLE_WORDS = "the data report's sample"
REPORT_FIGURE_WORDS = "the data report (not the analysis's sample)"
GAP_NOTES = {
    "report_size": "the size of the data report's sample; the analysis's own sample is another one",
    "results_size": "the size of the analysis's own sample; the data report's sample is another one",
    "balance": "a figure of the data report, not of the analysis's own sample",
}


def _whole_size(value: Any) -> Optional[int]:
    """A recorded sample size as a whole number of at least 1, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not (value == value and value.is_integer()):
        return None
    return int(value) if value >= 1 else None


def report_sample_gap(
    results: Optional[Mapping[str, Any]], data_report: Optional[Mapping[str, Any]]
) -> Optional[tuple[int, int]]:
    """(the data report's analytic n, the results' analytic n) when they differ.

    None when the two agree or when either is not recorded as a whole number:
    with nothing to compare, nothing is said.
    """
    report_n = _whole_size((data_report or {}).get("analytic_n")) if isinstance(data_report, Mapping) else None
    results_n = _whole_size((results or {}).get("analytic_n")) if isinstance(results, Mapping) else None
    if report_n is None or results_n is None or report_n == results_n:
        return None
    return report_n, results_n


#: The fix trial (2026-11-14, after run 11): which sample the data report's
#: class balance is a rate of.
#:
#: The Data Engineer's contract asks for the balance and does not fix the
#: sample. Of the 30 recorded 1j runs with a balance, its rate is a whole
#: number of students of the analytic sample in 14, of the training split in
#: 7 and of the test split in 4 (to nine decimals; in 5 the rate is rounded
#: and fits none). The host printed every one of them as the analytic
#: sample's: the sample table's first row, the fixed sentence "this rate
#: describes the whole analytic sample", the key table's "describes" column.
#: Dev round 100's x1mtheff_itr printed .761, its test split's rate, beside
#: the analytic sample's n (.762 by another key of the same report); round 2's
#: ho_itr and round 91's ho_pred had the same error from the same cause.
#:
#: The arithmetic decides, and only when it is certain: a rate recorded to at
#: least six decimals that is a whole number of students of exactly one of
#: the report's three sizes, or two class counts that add up to one of them.
#: The analytic sample comes first: a rate that fits it is its rate, as
#: before. Anything else is unknown, and everything stays as it was.
BALANCE_TOLERANCE = 1e-9
BALANCE_MIN_DECIMALS = 6
BALANCE_SPLIT_SIZES = {"train": "n_train", "test": "n_test"}
BALANCE_SPLIT_WORDS = {"train": "training split", "test": "test split"}


def _class_one(balance: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name, value in balance.items():
        if str(name).strip().lower() in names:
            return value
    return None


def balance_rate(data_report: Optional[Mapping[str, Any]]) -> Any:
    """The rate leaf balance_sample judges (under "1" or "class_1"), or None.

    A verdict of balance_sample is about this leaf and about the two class
    counts. A rate under another name ("positive", "event") is not judged:
    nothing may be moved or withheld on its account.
    """
    balance = data_report.get("class_balance") if isinstance(data_report, Mapping) else None
    return _class_one(balance, ("1", "class_1")) if isinstance(balance, Mapping) else None


def balance_sample(data_report: Optional[Mapping[str, Any]]) -> str:
    """"analytic", "train" or "test": the sample the class balance is of; "" when unknown.

    See the comment above. Never a guess: "" for a balance that is not a
    mapping, a rate that is rounded, a rate that fits two splits, sizes that
    are not whole numbers.
    """
    if not isinstance(data_report, Mapping):
        return ""
    balance = data_report.get("class_balance")
    if not isinstance(balance, Mapping):
        return ""
    sizes = {"analytic": _whole_size(data_report.get("analytic_n"))}
    for split, key in BALANCE_SPLIT_SIZES.items():
        sizes[split] = _whole_size(data_report.get(key))
    ones, zeros = _class_one(balance, ("n_1",)), _class_one(balance, ("n_0",))
    rate = _class_one(balance, ("1", "class_1"))
    if _is_count(ones) and _is_count(zeros) and ones + zeros >= 1:
        total = ones + zeros
        # The host adds the test split's two counts beside a rate the Data
        # Engineer recorded (src.derived_metrics.enrich_artifacts keeps the
        # recorded rate and sets only what is missing). Counts beside a rate
        # that is not theirs say nothing about that rate: no verdict.
        if rate is not None and not (
            _is_number(rate) and not isinstance(rate, int)
            and abs(float(rate) - ones / total) <= BALANCE_TOLERANCE
        ):
            return ""
        if sizes["analytic"] == total:
            return "analytic"
        splits = [name for name in ("train", "test") if sizes[name] == total]
        return splits[0] if len(splits) == 1 else ""
    if not _is_number(rate) or isinstance(rate, int) or not 0.0 < rate < 1.0:
        return ""
    decimals = repr(float(rate)).partition(".")[2]
    if "e" in decimals.lower() or len(decimals) < BALANCE_MIN_DECIMALS:
        return ""

    def fits(size: Optional[int]) -> bool:
        return size is not None and abs(round(rate * size) / size - rate) <= BALANCE_TOLERANCE

    if fits(sizes["analytic"]):
        return "analytic"
    splits = [name for name in ("train", "test") if fits(sizes[name])]
    return splits[0] if len(splits) == 1 else ""


#: The fix trial (2026-11-14, after run 11): the data report's value labels
#: are counts of the extract.
#:
#: The host writes data_report.value_labels itself (src.agents.data_engineer.
#: _value_label_report): for each variable of the spec, the ten most common
#: values of the extract's column with the number of extract rows that have
#: each, "<NA>" for no value. They are counted before any exclusion. The key
#: table called them "analytic sample" like every other key of the data
#: report, and dev round 100's ho_itr gave three of them (3,348, 18,580 and
#: 1,575, which add up to the extract's 23,503) as counts of the analytic
#: sample of 17,335. Its sister paper gave the outcome's count of rows with
#: no value (6,168) as what the analytic sample leaves out; it leaves out
#: 7,985, and the paper's account of the exclusions was wrong for the fourth
#: round running. The note says what the count is, and for the outcome's
#: empty rows it says when the analytic sample leaves out more, with the
#: number of rows left out in all where a key of the table holds it.
VALUE_LABELS_PATH = ("data_report", "value_labels")
VALUE_LABELS_COUNTS = "observed"
VALUE_LABELS_NO_VALUE = "<NA>"
EXTRACT_WORDS = "the extract"
#: The keys that hold the extract's own size: the data report's figure and
#: the flow record's two copies of it. Each is called "the extract" in the
#: key table's "describes" column only when its value is the size the host's
#: own counts confirm (_extract_size).
EXTRACT_SIZE_PATH = ("data_report", "original_n")
EXTRACT_SIZE_PATHS = (
    EXTRACT_SIZE_PATH,
    ("results", "participant_flow", "stages", "extract", "n"),
    ("results", "participant_flow", "keys", "participant_flow.extract.n"),
)


#: The host lists at most this many values of a column; a shorter list is the
#: whole column, and its counts add up to the extract's rows.
VALUE_LABELS_LISTED = 10
FLOW_LEFT_OUT_PATH = ("results", "participant_flow", "stages", "outcome_observed", "dropped")
#: That count and the flow record's copy of it under its key list.
FLOW_LEFT_OUT_PATHS = (
    FLOW_LEFT_OUT_PATH,
    ("results", "participant_flow", "keys", "participant_flow.outcome_observed.dropped"),
)


def _extract_size(roots: Mapping[str, Any]) -> Optional[int]:
    """The extract's number of rows, when the host's own counts confirm it.

    data_report.original_n is the Data Engineer's figure. It is taken for the
    extract's size only when some variable's value list is complete (fewer
    than the listed maximum, every count a whole number) and adds up to it.
    """
    report = roots.get("data_report") if isinstance(roots.get("data_report"), Mapping) else {}
    size = _whole_size(report.get("original_n"))
    labels = report.get("value_labels")
    if size is None or not isinstance(labels, Mapping):
        return None
    for entry in labels.values():
        observed = entry.get(VALUE_LABELS_COUNTS) if isinstance(entry, Mapping) else None
        if not isinstance(observed, Mapping) or not 0 < len(observed) < VALUE_LABELS_LISTED:
            continue
        if all(_is_count(count) for count in observed.values()) and sum(observed.values()) == size:
            return size
    return None


def _extract_count_note(roots: Mapping[str, Any], path: Sequence[str]) -> tuple[str, Optional[int]]:
    """For a count of data_report.value_labels.<variable>.observed.<value>.

    Returns the note and, for the outcome's empty rows only, the number of
    rows the analytic sample leaves out in all when that is more than this
    count (None otherwise). ("", None) for any other leaf, and for a count
    that is not a whole number.

    "Leaves out more" is said only where it is certain: the outcome's own
    list is complete and adds up to the extract's size (so the Data
    Engineer's original_n is the extract's), and the analysis records no
    other analytic n than the data report's (with two, "the analytic sample"
    is the analysis's, and this arithmetic is the data report's).
    """
    path = tuple(path)
    if len(path) != 5 or path[:2] != VALUE_LABELS_PATH or path[3] != VALUE_LABELS_COUNTS:
        return "", None
    entry = _resolve(roots, path[:3])
    count = _resolve(roots, path)
    if not isinstance(entry, Mapping) or not _is_count(count):
        return "", None
    variable, value = str(path[2]), str(path[4])
    if value == VALUE_LABELS_NO_VALUE:
        text = (
            "rows of the extract where " + variable
            + " is empty (a reserved code that the extraction set to empty "
            "counts here; a reserved code it left as a number counts as a value, "
            "not as empty)"
        )
    else:
        text = "rows of the extract with this value of " + variable
    text += ", counted before any exclusion; not a count of the analytic sample"
    if value != VALUE_LABELS_NO_VALUE or str(entry.get("role") or "") != "outcome":
        return text, None
    outcome, empty, left_out = _outcome_rows_left_out(roots)
    if outcome != variable or left_out is None or empty != count:
        return text, None
    if left_out == count:
        return text + EXACT_ROWS_CLAUSE, None
    if left_out < count:
        return text, None
    return text, left_out


#: The fix trial (2026-11-14, after run 12). Dev round 101's x1mtheff_itr said
#: three times that two covariates with more than 20% missing were
#: "listwise-deleted"; its analytic sample is the extract's 23,503 rows less
#: exactly the 6,168 rows with an empty outcome, so no row was left out for
#: any other reason. Five error-level findings in four reads speak of listwise
#: or complete-case deletion. Where the same arithmetic holds, the outcome's
#: empty-rows count and each missingness figure say so.
EXACT_ROWS_CLAUSE = (
    "; the analytic sample is the extract less exactly this many rows, so no row is "
    "left out of it for a missing covariate or a missing treatment"
)
MISSINGNESS_PATH = ("data_report", "missingness_summary")
MISSINGNESS_LEAF = "pct_missing"
NO_ROW_LEFT_OUT_NOTE = (
    "no row is left out of the analytic sample for a missing value of this variable: the "
    "sample is the extract less exactly as many rows as have an empty outcome"
)


def _outcome_rows_left_out(roots: Mapping[str, Any]) -> tuple[str, Optional[int], Optional[int]]:
    """(outcome variable, its empty rows in the extract, rows the sample leaves out).

    ("", None, None) unless all of this holds: the host's value labels name
    exactly one variable with the role "outcome"; its list of values is
    complete (fewer than the listed maximum, every count a whole number) and
    adds up to the extract's size as the host's own counts confirm it
    (_extract_size); the data report's analytic n is a whole number no larger
    than that size; and the analysis records no other analytic n than the data
    report's (with two, "the analytic sample" is the analysis's, and this
    arithmetic is the data report's).
    """
    report = roots.get("data_report") if isinstance(roots.get("data_report"), Mapping) else {}
    labels = report.get("value_labels")
    if not isinstance(labels, Mapping):
        return "", None, None
    outcomes = [
        (str(name), entry) for name, entry in labels.items()
        if isinstance(entry, Mapping) and str(entry.get("role") or "") == "outcome"
    ]
    if len(outcomes) != 1:
        return "", None, None
    variable, entry = outcomes[0]
    observed = entry.get(VALUE_LABELS_COUNTS)
    extract = _extract_size(roots)
    kept = _whole_size(report.get("analytic_n"))
    if (
        not isinstance(observed, Mapping)
        or not 0 < len(observed) < VALUE_LABELS_LISTED
        or not all(_is_count(each) for each in observed.values())
        or extract is None
        or sum(observed.values()) != extract
        or kept is None
        or kept > extract
        or report_sample_gap(roots.get("results"), report) is not None
        or _rows_left_out_after(roots, report, kept)
    ):
        return "", None, None
    empty = observed.get(VALUE_LABELS_NO_VALUE, 0)
    if extract - kept == empty and _report_drops_for_another_reason(report):
        # "Exactly the outcome's empty rows" and a recorded count of rows
        # dropped for a missing treatment or covariate cannot both be told.
        return "", None, None
    return variable, empty, extract - kept


def _report_drops_for_another_reason(report: Mapping[str, Any]) -> bool:
    """Whether the data report itself counts rows dropped for a treatment or a covariate.

    A key at the report's top level, or one level down, whose name holds
    "drop" together with "treatment" or "covariat" and whose value is a whole
    number above zero (treatment_missing_dropped, n_dropped_missing_treatment,
    rows_dropped_missing_covariates, treatment_missing_handling.
    train_rows_dropped_missing_treatment). The value labels and the
    missingness summary are not read: their keys are variable names.
    """
    def counts(node: Mapping[str, Any]) -> bool:
        for name, value in node.items():
            lowered = str(name).lower()
            if "drop" in lowered and ("treatment" in lowered or "covariat" in lowered):
                if _is_count(value) and value > 0:
                    return True
        return False

    if counts(report):
        return True
    for name, value in report.items():
        if name in ("value_labels", "missingness_summary") or not isinstance(value, Mapping):
            continue
        lowered = str(name).lower()
        if counts(value):
            return True
        if "treatment" in lowered or "covariat" in lowered:
            # treatment_missing_handling.rows_dropped: the name is one level up.
            if any("drop" in str(k).lower() and _is_count(v) and v > 0 for k, v in value.items()):
                return True
    return False


#: The flow record's stages that follow the outcome stage and can leave rows
#: out for a missing value.
FLOW_STAGES_AFTER_OUTCOME = ("treatment_observed", "covariates_complete")


def _rows_left_out_after(roots: Mapping[str, Any], report: Mapping[str, Any], kept: int) -> bool:
    """Whether the records show rows left out AFTER the data report's analytic n.

    An earlier treatment-rule run recorded analytic_n 17,335 (the extract less
    the outcome's empty rows), a training and a test split that add up to
    13,925, and a flow record with 3,410 rows dropped for a missing treatment.
    There "the analytic sample" of the arithmetic is not the sample analysed,
    and nothing may be said about what was left out for a missing treatment or
    covariate. True when:

    * n_train and n_test are whole numbers and do not add up to analytic_n; or
    * the flow record's treatment stage or covariates stage holds an n that is
      a whole number other than analytic_n, or a dropped count above zero.
    """
    train, test = _whole_size(report.get("n_train")), _whole_size(report.get("n_test"))
    if train is not None and test is not None and train + test != kept:
        return True
    for stage in FLOW_STAGES_AFTER_OUTCOME:
        record = _resolve(roots, ("results", "participant_flow", "stages", stage))
        if not isinstance(record, Mapping):
            continue
        size = record.get("n")
        if _is_count(size) and size != kept:
            return True
        dropped = record.get("dropped")
        if _is_count(dropped) and dropped > 0:
            return True
    return False


def _missing_rows_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """For data_report.missingness_summary.<variable>.pct_missing above zero.

    Only where the analytic sample is the extract less exactly as many rows as
    have an empty outcome (_outcome_rows_left_out), and never for the outcome
    itself: its empty rows are the rows left out.
    """
    path = tuple(path)
    if len(path) != 4 or path[:2] != MISSINGNESS_PATH or path[3] != MISSINGNESS_LEAF:
        return ""
    value = _resolve(roots, path)
    if not _is_number(value) or isinstance(value, bool) or not value > 0:
        return ""
    outcome, empty, left_out = _outcome_rows_left_out(roots)
    if not outcome or left_out is None or left_out != empty or str(path[2]) == outcome:
        return ""
    # Only for a variable the host's value labels list with a role of its
    # own: a column the host does not know could be the outcome under another
    # name, or the source of a derived outcome, whose missing rows ARE left out.
    listed = _resolve(roots, VALUE_LABELS_PATH + (str(path[2]),))
    role = str(listed.get("role") or "").strip().lower() if isinstance(listed, Mapping) else ""
    if not role or role == "outcome":
        return ""
    return NO_ROW_LEFT_OUT_NOTE


def _left_out_clause(roots: Mapping[str, Any], left_out: int, listed: bool) -> str:
    """What the outcome's empty-rows note adds when the sample leaves out more.

    The number of rows left out in all is given only with a key that holds
    it (the flow record's count of rows data preparation left out, when it is
    in the key table and equals extract minus analytic n): the Writer's rule
    is that every numeral is a key. Without that key the note says "more" and
    gives no number.
    """
    text = "; the analytic sample leaves out more rows than this count"
    if listed and _resolve(roots, FLOW_LEFT_OUT_PATH) == left_out:
        from src import numbers as numbers_mod

        text += ": " + format(left_out, ",") + " in all (key " + numbers_mod._safe_key(".".join(FLOW_LEFT_OUT_PATH)) + ")"
    return text


def _gap_role(path: Sequence[str]) -> str:
    """What a leaf is when the two sample sizes differ: one of the GAP_NOTES names, or "".

    A leaf under data_report.class_balance counts only when its path gives it
    no population of its own: a key such as class_balance.train.class_1
    already says "train" in the table, which is better than anything said
    here, and it is left alone.
    """
    from src.fact_sheet import POP_ANALYTIC, fact_population

    path = tuple(path)
    if path == REPORT_SIZE_PATH:
        return "report_size"
    if path == RESULTS_SIZE_PATH:
        return "results_size"
    if len(path) >= 3 and path[:2] == REPORT_BALANCE_PATH:
        if fact_population(".".join(str(part) for part in path)) == POP_ANALYTIC:
            return "balance"
    return ""


def _gap_note(roots: Mapping[str, Any], path: Sequence[str]) -> tuple[str, Path_]:
    """The note of a leaf when the two sample sizes differ, and the other size's path.

    ("", ()) without a gap or for any other leaf. The caller names the other
    size's key after the note when the table lists it.
    """
    if report_sample_gap(roots.get("results"), roots.get("data_report")) is None:
        return "", ()
    role = _gap_role(path)
    if not role:
        return "", ()
    return GAP_NOTES[role], (REPORT_SIZE_PATH if role == "results_size" else RESULTS_SIZE_PATH)


def describes_overrides(
    entries: Sequence[Any],
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """{key: words} for the key table's "describes" column, where the path alone misleads.

    The column comes from the key's path, and every key of the data report
    without a population word in its path reads "analytic sample". When the
    analysis records another analytic n than the data report's, the data
    report's own size says "the data report's sample" and a class-balance
    figure says "the data report (not the analysis's sample)". The same leaves
    take a note (_gap_note), chosen by the same test (_gap_role). The leaves
    are walked as position_notes walks them: a key is its first leaf's.

    The fix trial (2026-11-15): a figure of the positivity guard reads
    "training split", or that split's treated or control students where its
    path names the arm (guard_figure_words).
    """
    from src import numbers as numbers_mod

    roots = {"results": results or {}, "data_report": data_report or {}}
    gap = report_sample_gap(roots["results"], roots["data_report"]) is not None
    # The fix trial (2026-11-14): a balance that the arithmetic shows to be a
    # split's says so in this column too, gap or no gap (balance_sample).
    split = BALANCE_SPLIT_WORDS.get(balance_sample(roots["data_report"]), "")
    # And the host's value-label counts are the extract's, in every run.
    labelled = isinstance(_resolve(roots, VALUE_LABELS_PATH), Mapping)
    # And the figures of the positivity guard are the training split's, in
    # every run that holds the host's record or its copy (guard_figure_words).
    guarded = _guard_report(roots) is not None or _guard_result(roots) is not None
    # Phase 1j batch 30: and the two stages of the flow that hold the host's
    # own counts say what their numbers count (host_flow_words).
    hosted = any(
        str((_resolve(roots, ("results", "participant_flow", "stages", stage)) or {}).get("source") or "").startswith("the host's count")
        for stage in HOST_FLOW_WORDS
        if isinstance(_resolve(roots, ("results", "participant_flow", "stages", stage)), Mapping)
    )
    if not gap and not split and not labelled and not guarded and not hosted:
        return {}
    extract_size = _extract_size(roots) if labelled else None
    # The flow record's count of rows left out, when its own note calls them
    # rows of the extract (_flow_stage_note): the number, else None.
    left_out_of_the_extract = None
    if labelled and _flow_stage_note(roots, FLOW_LEFT_OUT_PATH).startswith("rows of the extract"):
        left_out_of_the_extract = _resolve(roots, FLOW_LEFT_OUT_PATH)
        if not _is_count(left_out_of_the_extract):
            left_out_of_the_extract = None
    leaves: list[tuple[Path_, float]] = []
    numbers_mod._walk(roots["results"], ("results",), leaves)
    numbers_mod._walk(roots["data_report"], ("data_report",), leaves)
    keys = {str(entry.key) for entry in entries}
    words = {"report_size": REPORT_SAMPLE_WORDS, "balance": REPORT_FIGURE_WORDS}
    seen: set[str] = set()
    out: dict[str, str] = {}
    for path, _ in leaves:
        key = numbers_mod._safe_key(".".join(path))
        if key in seen:
            continue
        seen.add(key)
        if key not in keys:
            continue
        path = tuple(path)
        if hosted:
            flow_words = host_flow_words(roots, path)
            if flow_words:
                out[key] = flow_words
                continue
        if guarded:
            guard_words = guard_figure_words(roots, path)
            if guard_words:
                out[key] = guard_words
                continue
        if labelled and _extract_count_note(roots, path)[0]:
            out[key] = EXTRACT_WORDS
            continue
        if labelled and path in EXTRACT_SIZE_PATHS and extract_size is not None and _resolve(roots, path) == extract_size:
            # The extract's own size, where the host's counts confirm it: the
            # data report's figure and the flow record's copies of it.
            out[key] = EXTRACT_WORDS
            continue
        if labelled and path in FLOW_LEFT_OUT_PATHS and left_out_of_the_extract is not None and (
            _resolve(roots, path) == left_out_of_the_extract
        ):
            # The rows data preparation left out are rows of the extract: the
            # key's own note says so, and the outcome's empty-rows note names
            # this key. They are not rows of the analytic sample.
            out[key] = EXTRACT_WORDS
            continue
        if (
            split
            and len(path) == 3
            and path[:2] == REPORT_BALANCE_PATH
            and str(path[2]).strip().lower() in OUTCOME_CLASS_LEAVES
        ):
            out[key] = split
            continue
        role = _gap_role(path) if gap else ""
        if role in words:
            out[key] = words[role]
    return out


#: The fix trial (2026-11-13, after run 8). Three keys whose path alone let
#: the Writer take a number for something else in dev round 98, each with a
#: note that says what the record knows and no more.
#:
#: 1. data_report.class_balance is the outcome's class balance: the Data
#:    Engineer's contract defines it so, and where the host fills it, it
#:    fills it from the outcome. The key table called it "class balance / 1",
#:    and ho_itr_apmath_college gave it three times as the share of students
#:    who received the treatment (.76; the treatment's share is about .15).
#:    Only the leaves the contract and the host write get the note: a rate or
#:    a count of one outcome class, directly under class_balance. Anything
#:    else found there (a deeper block, another name) is not known to be the
#:    outcome's and is left alone.
#: 2. A subgroup row of the policy-value helper is named by the frame's
#:    column: X1RACE_7 is the level "7". The same paper's table had rows 0 to
#:    8, and the Writer called 8 "White, the largest recorded group" (by the
#:    sizes it is the students with no recorded race). The frame's record
#:    holds no label for a code, and the data report's codebook, which the
#:    Writer is also shown, numbers the levels another way (there 8 is White).
#: 3. When no outcome count is recorded, the flow record puts the Data
#:    Engineer's analytic n in the stage "outcome_observed" and the rest of
#:    the extract in its "dropped". x1mtheff_itr wrote "9,578 students
#:    dropped for a missing outcome"; 3,410 of them lacked the treatment. The
#:    notes speak of this stage's record only: other records of the run can
#:    hold what it lacks (the data report's counts of the outcome's values,
#:    its warning about rows dropped for a missing treatment).
OUTCOME_CLASS_LEAVES = {
    "1": "1", "class_1": "1", "n_1": "1",
    "0": "0", "class_0": "0", "n_0": "0",
}
NOT_THE_TREATMENT = "not the share or number of treated students"
FLOW_STAGE_PATH = ("results", "participant_flow", "stages", "outcome_observed")
SUBGROUP_ROWS_KEY = "subgroup_value_parity"
SUBGROUP_SOURCE_KEY = "subgroup_value_parity_source"
_CODE_NAME = re.compile(r"-?\d+")


def _has_treatment(roots: Mapping[str, Any]) -> bool:
    """Whether the run has a treatment at all (a causal task)."""
    results = roots.get("results") if isinstance(roots.get("results"), Mapping) else {}
    report = roots.get("data_report") if isinstance(roots.get("data_report"), Mapping) else {}
    flow = results.get("participant_flow") if isinstance(results.get("participant_flow"), Mapping) else {}
    return bool(
        str(flow.get("task_type") or "").startswith("causal")
        or report.get("treatment_variable")
        or results.get("estimand")
    )


def _outcome_balance_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """What a rate or count directly under data_report.class_balance is about: the outcome.

    Only for the six leaf names the Data Engineer's contract and the host
    write (class_1, class_0, 1, 0, n_1, n_0; whatever the case). The note
    says "students in outcome class 1" and not "share" or "number": the
    record holds a share under these names in some runs and a count in
    others.
    """
    path = tuple(path)
    if len(path) != 3 or path[:2] != REPORT_BALANCE_PATH:
        return ""
    which = OUTCOME_CLASS_LEAVES.get(str(path[2]).strip().lower())
    if which is None:
        return ""
    text = "about the outcome: students in outcome class " + which
    if _has_treatment(roots):
        text += "; " + NOT_THE_TREATMENT
    # The fix trial (2026-11-14): where the arithmetic shows the balance to
    # be a split's, the note says so (balance_sample).
    split = balance_sample(roots.get("data_report"))
    if split in BALANCE_SPLIT_WORDS:
        text += "; a figure of the " + BALANCE_SPLIT_WORDS[split] + ", not of the whole analytic sample"
    return text


def _coded_level_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """For a field of a subgroup row of the policy-value helper that is named by a bare number."""
    from src.itr_contract import HELPER_SUBGROUP_SOURCE

    path = tuple(path)
    if SUBGROUP_ROWS_KEY not in path:
        return ""
    at = path.index(SUBGROUP_ROWS_KEY)
    # ..., subgroup_value_parity, <attribute>, <level>, <field>
    if len(path) != at + 4 or not _CODE_NAME.fullmatch(str(path[at + 2]).strip()):
        return ""
    block = _resolve(roots, path[:at])
    if not isinstance(block, Mapping) or block.get(SUBGROUP_SOURCE_KEY) != HELPER_SUBGROUP_SOURCE:
        return ""
    return (
        "the row of code " + str(path[at + 2]).strip() + " of the analysis frame; "
        "the frame's record gives no label for this code, and it need not be the "
        "codebook's code of the same number"
    )


#: What a number of the two host-counted stages is a count OF, for the key
#: table's "describes" column. By its path alone a key of the treatment stage
#: read "treated" (14,042 students with a treatment value are not the treated
#: arm) and a key of the outcome stage read "analytic sample" (17,335
#: students with an outcome are not the analysed students).
HOST_FLOW_WORDS = {
    "extract": "the extract",
    "outcome_observed": "the extract",
    "treatment_observed": "students with an observed outcome",
}
#: The students a later stage leaves out are counted from the students the
#: host's treatment stage holds: by its path the key read "analytic sample",
#: which they are not part of.
HOST_FLOW_PARENT_WORDS = {
    "covariates_complete": ("treatment_observed", "students with a treatment value"),
}
FLOW_KEYS_PATH = ("results", "participant_flow", "keys")


def _host_flow_stage_path(path: tuple) -> tuple:
    """The stage's own path for a flat copy under participant_flow.keys; else the path."""
    if len(path) == 4 and path[:3] == FLOW_KEYS_PATH and str(path[3]).startswith("participant_flow."):
        pieces = str(path[3]).split(".")
        if len(pieces) == 3:
            return ("results", "participant_flow", "stages", pieces[1], pieces[2])
    return path


def host_flow_words(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """The "describes" words of a key of a host-counted stage, or ""."""
    stage_path = _host_flow_stage_path(tuple(path))
    if len(stage_path) < 5 or stage_path[:3] != ("results", "participant_flow", "stages"):
        return ""
    leaf = tuple(stage_path[4:])
    parent = HOST_FLOW_PARENT_WORDS.get(str(stage_path[3]))
    if parent is not None:
        upstream = _resolve(roots, stage_path[:3] + (parent[0],))
        hosted = isinstance(upstream, Mapping) and str(upstream.get("source") or "").startswith("the host's count")
        return parent[1] if hosted and leaf == ("dropped",) else ""
    words = HOST_FLOW_WORDS.get(str(stage_path[3]))
    if not words:
        return ""
    stage = _resolve(roots, stage_path[:4])
    if not isinstance(stage, Mapping) or not str(stage.get("source") or "").startswith("the host's count"):
        return ""
    if leaf in (("n",), ("dropped",)) or (len(leaf) == 3 and leaf[0] == "dropped_by_reason" and leaf[2] == "n"):
        return words
    return ""


def _host_flow_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """For the two stages of the flow record that hold the host's own counts.

    Phase 1j batch 30. Where the host counted who has an outcome and who of
    them has a treatment value, each number of the two stages says what it
    counts, so that 3,293 students with no treatment value are not written
    up as students lost for a missing outcome.
    """
    path = _host_flow_stage_path(tuple(path))
    stages = ("results", "participant_flow", "stages")
    if len(path) < 5 or path[:3] != stages or path[3] not in ("outcome_observed", "treatment_observed"):
        return ""
    stage = _resolve(roots, path[:4])
    if not isinstance(stage, Mapping) or not str(stage.get("source") or "").startswith("the host's count"):
        return ""
    leaf = tuple(path[4:])
    if path[3] == "outcome_observed":
        if leaf == ("n",):
            return "students of the extract with an observed outcome, counted by the host"
        if leaf == ("dropped",):
            return "students of the extract with no outcome value; they are not analysed"
        return ""
    if leaf == ("n",):
        return (
            "students with an observed outcome who have a treatment value, counted by the "
            "host; these are the students the analysis starts from"
        )
    if leaf == ("dropped",):
        return (
            "students with an observed outcome and no treatment value; they are left out "
            "of the analysis (not lost for a missing outcome)"
        )
    if len(leaf) == 3 and leaf[0] == "dropped_by_reason" and leaf[2] == "n":
        entry = _resolve(roots, path[:6])
        words = str(entry.get("reason") or "") if isinstance(entry, Mapping) else ""
        return "of the students with no treatment value: " + words if words else ""
    return ""


def _flow_stage_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """For the outcome stage of the flow record when it holds the analytic n."""
    from src.fact_sheet import _stage_holds_the_analytic_n

    path = tuple(path)
    if len(path) != len(FLOW_STAGE_PATH) + 1 or path[:-1] != FLOW_STAGE_PATH:
        return ""
    if path[-1] not in ("n", "dropped"):
        return ""
    if not _stage_holds_the_analytic_n(_resolve(roots, FLOW_STAGE_PATH)):
        return ""
    if path[-1] == "n":
        return (
            "what data preparation kept; this stage's record holds no separate "
            "count of students with an observed outcome"
        )
    return (
        "rows of the extract that data preparation left out, for a missing outcome or "
        "for another reason"
        + (" such as a missing treatment" if _has_treatment(roots) else "")
        + "; this stage's record does not separate the reasons"
    )


#: The fix trial (2026-11-13, after run 10): three kinds of key of a
#: treatment-rule run that papers took for something else.
#:
#: 1. The learned rule's share, its count and its policy value sit side by
#:    side in estimates.M6 with labels that differ by a word. Round 97 printed
#:    the count twice ("16,768 of 16,768 students") and read the overall share
#:    as every subgroup's; round 98 printed the share where the sample's size
#:    belongs ("13,473 of .97 students"); rounds 95 and 99 printed the policy
#:    value as "the share of students it treats" (.96, 0.90), the share's own
#:    key being empty (the rule contract now fills it for a degenerate rule).
#: 2. A value gain is a difference between two probabilities when the outcome
#:    has two classes. x1mtheff_itr's interval ended at .0005 and three of
#:    its papers (rounds 93, 96, 98) called that "half a percentage point";
#:    it is a twentieth of one.
#: 3. When the policy-value evaluation recorded another number of rows than
#:    the trimmed analysis sample has, the flow record's evaluated stage holds
#:    that number (src.participant_flow). Round 99's paper said every quantity
#:    was of the overlap population: 10,096 students, the evaluation 17,335.
RULE_RECORD_PATH = ("results", "estimates", "M6")
VALUE_RECORD_PATH = ("results", "estimates", "M7")
RULE_SHARE_KEY = "share_treated_by_rule"
RULE_COUNT_KEY = "n_treated_by_rule"
RULE_COUNT_SOURCE = "estimates.M6.n_treated_by_rule"
GAIN_KEYS = {
    RULE_RECORD_PATH: ("value_gain_treat_all", "value_gain_treat_none"),
    VALUE_RECORD_PATH: ("value_gain_vs_best_constant", "gain_ci_lower", "gain_ci_upper"),
}
FLOW_PATH = ("results", "participant_flow")
FLOW_STAGES_PATH = FLOW_PATH + ("stages",)
RULE_POLICY_VALUE_NOTE = (
    "a policy value: the expected outcome when students are assigned by the learned "
    "rule; not the share of students the rule treats"
)
RULE_SHARE_NOTE = (
    "the share of students the learned rule treats, between 0 and 1; the overall "
    "share, not a share within a subgroup; not a count and not a policy value"
)
RULE_SHARE_DEGENERATE_NOTE = (
    "the share of students the learned rule would treat, between 0 and 1, as the "
    "tree-fitting step measured it when it refused the rule as degenerate (three "
    "decimals); not a count and not a policy value"
)
RULE_COUNT_NOTE = "the number of students the learned rule treats; a count, not a share"
GAIN_SCALE_NOTE = "a difference between two probabilities on the 0 to 1 scale; in percentage points it is "
EVALUATED_ROWS_NOTE = (
    "the number of rows in the policy-value evaluation's own record of its call; not the "
    "positivity-trimmed analysis sample, which has "
)
TRIMMED_ROWS_NOTE = (
    "the positivity-trimmed analysis sample; the policy-value evaluation's own record of its "
    "call gives another number of rows, "
)
#: The trimmed sample's count as the positivity record holds it: a paper of
#: round 99 called the policy value "an overlap-population quantity on
#: n_after_trim students".
TRIMMED_RECORD_PATH = ("results", "positivity_diagnostics", "n_after_trim")


def _is_treatment_rule_run(roots: Mapping[str, Any]) -> bool:
    """Whether the run's own flow record says it is a treatment-rule run."""
    flow = _resolve(roots, FLOW_PATH)
    return isinstance(flow, Mapping) and str(flow.get("task_type") or "").startswith("causal_itr")


def _two_class_outcome(roots: Mapping[str, Any]) -> bool:
    """Whether the data report records the outcome's two classes.

    The same leaves the outcome note reads (OUTCOME_CLASS_LEAVES), and both
    classes: a mean outcome is a probability only for such an outcome.
    """
    balance = _resolve(roots, REPORT_BALANCE_PATH)
    if not isinstance(balance, Mapping):
        return False
    classes = {OUTCOME_CLASS_LEAVES.get(str(name).strip().lower()) for name in balance}
    return {"0", "1"} <= classes


def _percentage_points(value: float) -> str:
    """value x 100 to two significant digits, in plain decimals."""
    points = float(value) * 100.0
    text = format(points, ".2g")
    if "e" in text or "E" in text:
        text = format(points, ".8f").rstrip("0").rstrip(".")
    if text in ("-0", "-0.0", ""):
        text = "0"
    return text


def _rule_key_note(roots: Mapping[str, Any], path: Sequence[str]) -> tuple[str, Path_]:
    """What the learned rule's share, count and policy value are.

    Returns the note and, for the count, the path of the key that holds the
    number of students it is a count out of. That number is the flow record's
    own division of this count by the recorded share (src.participant_flow).
    It is named only when that record is of this very count, the division
    comes out whole (a share recorded to a few decimals gives a number that
    is no sample's: 13,473 by .968 is 13,918, and the sample was 13,925), and
    the flow record itself found it equal to its evaluated sample's n.
    """
    from src.itr_contract import DEGENERATE_SHARE_SOURCE, DEGENERATE_SHARE_SOURCE_KEY

    path = tuple(path)
    if len(path) != 4 or path[:3] != RULE_RECORD_PATH or not _is_treatment_rule_run(roots):
        return "", ()
    record = _resolve(roots, RULE_RECORD_PATH)
    if not isinstance(record, Mapping):
        return "", ()
    leaf = path[3]
    if leaf == "policy_value":
        return RULE_POLICY_VALUE_NOTE, ()
    if leaf == RULE_SHARE_KEY:
        share = record.get(RULE_SHARE_KEY)
        if not _is_number(share) or not 0 <= share <= 1:
            return "", ()
        if record.get(DEGENERATE_SHARE_SOURCE_KEY) == DEGENERATE_SHARE_SOURCE:
            return RULE_SHARE_DEGENERATE_NOTE, ()
        return RULE_SHARE_NOTE, ()
    if leaf != RULE_COUNT_KEY or not _is_count(record.get(RULE_COUNT_KEY)):
        return "", ()
    count = record.get(RULE_COUNT_KEY)
    listed = _resolve(roots, FLOW_PATH + ("denominators",))
    for position, entry in enumerate(listed if isinstance(listed, list) else []):
        if not isinstance(entry, Mapping) or entry.get("numerator_key") != RULE_COUNT_SOURCE:
            continue
        size = entry.get("denominator")
        if entry.get("numerator") != count or not _is_count(size) or size < count:
            continue
        exact = entry.get("denominator_exact")
        if not _is_number(exact) or abs(float(exact) - size) > 1e-6 or entry.get("matches") is not True:
            continue
        return (
            RULE_COUNT_NOTE + ", out of " + format(size, ",")
            + " students (this count divided by the recorded share)",
            FLOW_PATH + ("denominators", str(position), "denominator"),
        )
    return RULE_COUNT_NOTE, ()


def _gain_scale_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """A value gain or an end of its interval, in percentage points.

    Only in a treatment-rule run whose data report records the outcome's two
    classes, and only for a number between -1 and 1: then the gain is a
    difference between two probabilities.
    """
    path = tuple(path)
    if len(path) != 4 or path[3] not in GAIN_KEYS.get(path[:3], ()):
        return ""
    if not _is_treatment_rule_run(roots) or not _two_class_outcome(roots):
        return ""
    value = _resolve(roots, path)
    if not _is_number(value) or abs(value) > 1:
        return ""
    return GAIN_SCALE_NOTE + _percentage_points(value)


def _evaluated_rows_note(roots: Mapping[str, Any], path: Sequence[str]) -> tuple[str, Path_]:
    """Which sample a count is of, when the evaluation's rows are not the trimmed sample.

    For the evaluated stage's n and headline denominator, for estimates.M7.n
    when it is that n, for the trimmed stage's n, for the positivity record's
    n_after_trim when it is that n, and for the same counts in the flow
    record's flat list. Only when the flow record's evaluated stage says so
    itself (its kind) and both counts are recorded. Returns the note and the
    path of the other count's key.
    """
    from src.participant_flow import POLICY_VALUE_ROWS_KIND

    path = tuple(path)
    evaluated_path = FLOW_STAGES_PATH + ("evaluated",)
    trimmed_path = FLOW_STAGES_PATH + ("trimmed",)
    evaluated = _resolve(roots, evaluated_path)
    trimmed = _resolve(roots, trimmed_path)
    if not isinstance(evaluated, Mapping) or evaluated.get("kind") != POLICY_VALUE_ROWS_KIND:
        return "", ()
    if not isinstance(trimmed, Mapping):
        return "", ()
    rows, kept = evaluated.get("n"), trimmed.get("n")
    if not _is_count(rows) or not _is_count(kept) or rows == kept:
        return "", ()
    # The flow record lists the same counts a second time under flat names
    # (src.participant_flow.flow_keys); a row of that list says the same.
    flat = FLOW_PATH + ("keys",)
    of_the_evaluation = (
        evaluated_path + ("n",),
        evaluated_path + ("headline_denominator",),
        VALUE_RECORD_PATH + ("n",),
        flat + ("participant_flow.evaluated.n",),
        flat + ("participant_flow.evaluated.headline_denominator",),
    )
    of_the_trimmed_sample = (
        trimmed_path + ("n",), flat + ("participant_flow.trimmed.n",), TRIMMED_RECORD_PATH,
    )
    if path in of_the_evaluation:
        if _resolve(roots, path) != rows:
            return "", ()
        return EVALUATED_ROWS_NOTE + format(kept, ",") + " students", trimmed_path + ("n",)
    if path in of_the_trimmed_sample:
        if _resolve(roots, path) != kept:
            return "", ()
        return TRIMMED_ROWS_NOTE + format(rows, ","), evaluated_path + ("n",)
    return "", ()


def _guard_report(roots: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The guard's own record in the data report, when it is the host's.

    None unless the record names the host's schema, holds its number of rows
    as a whole number of at least 1, and its two arms are whole numbers that
    fit into those rows. A record of the DataEngineer's own under the same
    key (round 102: analytic_n, population, a note) is not it, and neither is
    a record whose arms exceed its rows: it is then not what a note would say.
    """
    record = _resolve(roots, GUARD_REPORT_PATH)
    if not isinstance(record, Mapping) or record.get("schema") != GUARD_REPORT_SCHEMA:
        return None
    size = record.get(GUARD_ROWS_KEY)
    arms = [record.get("n_treated"), record.get("n_control")]
    if not _is_count(size) or size < 1 or not all(_is_count(arm) for arm in arms):
        return None
    return record if sum(arms) <= size else None


def _guard_result(roots: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The result record's positivity diagnostics, when the host's overlay wrote them.

    None unless the record's source names the guard and it holds
    n_training_split as a whole number of at least 1, which only that overlay
    writes, from the guard's own record.
    """
    record = _resolve(roots, GUARD_RECORD_PATH)
    if not isinstance(record, Mapping) or record.get("source") != GUARD_SOURCE:
        return None
    size = record.get(GUARD_SPLIT_KEY)
    return record if _is_count(size) and size >= 1 else None


def _guard_declared(roots: Mapping[str, Any], path: Sequence[str]) -> bool:
    """Whether a leaf is a declared constant of the guard's own record."""
    path = tuple(path)
    if len(path) < 3 or path[:2] != GUARD_REPORT_PATH:
        return False
    if not any(str(part) in GUARD_REPORT_DECLARED for part in path[2:]):
        return False
    return _guard_report(roots) is not None


def guard_figure(roots: Mapping[str, Any], path: Sequence[str]) -> Path_:
    """For a figure the guard counted or measured on the training split: the
    path of the key that holds that split's size. () for any other leaf.

    A figure of the guard is any leaf of the host's record in the data report,
    and any leaf the host copied from it into the result record
    (GUARD_RESULT_FIGURES), but never a declared constant
    (GUARD_REPORT_DECLARED), wherever in a record one stands: the ATT record's
    restricted_population block repeats the upper tail bound.
    """
    path = tuple(path)
    if len(path) < 3 or any(str(part) in GUARD_REPORT_DECLARED for part in path[2:]):
        return ()
    if path[:2] == GUARD_REPORT_PATH and _guard_report(roots) is not None:
        return GUARD_REPORT_PATH + (GUARD_ROWS_KEY,)
    if (
        path[:2] == GUARD_RECORD_PATH
        and str(path[2]) in GUARD_RESULT_FIGURES
        and _guard_result(roots) is not None
    ):
        return GUARD_RECORD_PATH + (GUARD_SPLIT_KEY,)
    return ()


def guard_figure_words(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """The "describes" words of a figure of the guard, or "".

    "training split" where the key's path names no population of its own; the
    training split's treated or control students where it names that arm. A
    path with another population word of its own (n_training_split) is left
    alone.
    """
    from src.fact_sheet import fact_population

    if not guard_figure(roots, path):
        return ""
    return GUARD_FIGURE_WORDS.get(fact_population(".".join(str(part) for part in path)), "")


#: Phase 1j batch 34: what the analysis engine's population figures are. Its
#: rows read "analytic sample" by their path and had no note. Once the guard's
#: and the analysis code's own counts leave the agents' view (src/results_view.py),
#: these are the paper's statement of who was analysed.
ENGINE_POPULATION_PATH = ("results", "engine", "population")
ENGINE_POPULATION_NOTES = {
    "n": "the estimation sample: the students every estimate uses, after the engine's rule (results.engine.population.rule)",
    "n_treated": "the treated students of the estimation sample",
    "n_control": "the control students of the estimation sample",
    "n_input": "the analytic sample the engine's rule starts from, before the rule",
    "n_dropped": "the students the engine's rule (results.engine.population.rule) removed from the analytic sample",
    "extreme_tail_fraction": (
        "the share of all students, both arms pooled, whose propensity lies outside the conventional "
        "trimming bounds, measured before the engine's rule; not the share the rule removed"
    ),
}


def _engine_population_note(roots: Mapping[str, Any], path: Sequence[str]) -> str:
    """What a figure of the engine's population record is (batch 34)."""
    path = tuple(path)
    if len(path) != len(ENGINE_POPULATION_PATH) + 1 or path[:-1] != ENGINE_POPULATION_PATH:
        return ""
    return ENGINE_POPULATION_NOTES.get(str(path[-1]), "")


def _guard_sample_note(roots: Mapping[str, Any], path: Sequence[str]) -> tuple[str, Path_]:
    """Which sample a count of the positivity guard was counted in.

    Returns the note and the path of the key that holds the sample's size, or
    ("", ()). The note says one thing, "counted in the training split, which
    has N students", and it is written only where that is true by
    construction:

    - for the result record's two arm counts, when the host's own overlay
      wrote the record: its source names the guard and it holds
      n_training_split, which only that overlay writes, from the same guard
      record as the two counts, in one step;
    - for the same counts and the two retained counts in the guard's own
      record, when the data report holds that record with its number of rows.

    A count that is not a whole number, or that exceeds the split it is said
    to be counted in (alone, or the two arms together), gets no note: the
    record is then not what the note would say. The note gives no second
    number and does not say what an overlap restriction keeps: the guard's
    retained counts are its own model's on the training split, not the
    analysis's.

    The fix trial (2026-11-15): every other count of the guard's own record,
    and of what the host copied from it into the result record
    (guard_figure), takes the same note, when it is a whole number no larger
    than the split's number of rows; that number of rows itself says what it
    is (GUARD_ROWS_NOTE); and a declared constant of the guard's record says
    that it is a limit and no figure of a sample (GUARD_DECLARED_NOTE). The
    six keys above keep their own test.
    """
    path = tuple(path)
    if len(path) == 3 and path[:2] == GUARD_RECORD_PATH and path[2] in GUARD_COUNT_KEYS:
        record = _resolve(roots, GUARD_RECORD_PATH)
        if not isinstance(record, Mapping) or record.get("source") != GUARD_SOURCE:
            return "", ()
        size = record.get(GUARD_SPLIT_KEY)
        arms = [record.get(key) for key in GUARD_COUNT_KEYS]
        size_path = GUARD_RECORD_PATH + (GUARD_SPLIT_KEY,)
    elif path[:2] == GUARD_REPORT_PATH and path[2:] in GUARD_REPORT_KEYS:
        record = _resolve(roots, GUARD_REPORT_PATH)
        if not isinstance(record, Mapping) or record.get("schema") != GUARD_REPORT_SCHEMA:
            return "", ()
        size = record.get("n_rows")
        if len(path) == 3:
            arms = [record.get(key) for key in GUARD_COUNT_KEYS]
        else:
            block = record.get(path[2])
            arms = [block.get(arm) for arm in ("treated", "control")] if isinstance(block, Mapping) else [None]
        size_path = GUARD_REPORT_PATH + ("n_rows",)
    elif guard_figure(roots, path):
        size_path = guard_figure(roots, path)
        value, size = _resolve(roots, path), _resolve(roots, size_path)
        if not _is_count(value) or not _is_count(size):
            return "", ()
        if path == size_path:
            return GUARD_ROWS_NOTE, ()
        if value > size:
            return "", ()
        return GUARD_COUNTED_NOTE + format(size, ",") + " students", size_path
    elif _guard_declared(roots, path):
        return GUARD_DECLARED_NOTE, ()
    else:
        return "", ()
    if not _is_count(size) or size < 1 or not all(_is_count(arm) for arm in arms):
        return "", ()
    if sum(arms) > size:
        return "", ()
    return GUARD_COUNTED_NOTE + format(size, ",") + " students", size_path


def position_notes(
    entries: Sequence[Any],
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """{key: note} for the keys of ``entries`` that have something to say.

    ``entries`` are src.numbers.NumberEntry (only the keys are read). The
    leaves are walked as the inventory walks them, and a key takes a note only
    from the first leaf under it, the one whose value the inventory lists.
    """
    from src import numbers as numbers_mod

    roots = {"results": results or {}, "data_report": data_report or {}}
    leaves: list[tuple[Path_, float]] = []
    numbers_mod._walk(roots["results"], ("results",), leaves)
    numbers_mod._walk(roots["data_report"], ("data_report",), leaves)
    keys = {str(entry.key) for entry in entries}
    if not keys or not leaves:
        return {}

    def key_of(path: Sequence[str]) -> str:
        return numbers_mod._safe_key(".".join(path))

    # The inventory keeps the FIRST leaf of a key (two paths can sanitise to
    # one key). Only that leaf may give the key its note or be named by key.
    first_leaf: dict[str, Path_] = {}
    for path, _ in leaves:
        first_leaf.setdefault(key_of(path), tuple(path))

    same_shape: dict = {}
    notes: dict[str, str] = {}
    for path, _ in leaves:
        path = tuple(path)
        key = key_of(path)
        if key not in keys or first_leaf.get(key) != path:
            continue
        if _skipped(path):
            # The frequency tables get no note of the kinds below; a count of
            # the host's value labels says only whose rows it counts.
            counted, left_out = _extract_count_note(roots, path)
            if counted:
                if left_out is not None:
                    flow_key = key_of(FLOW_LEFT_OUT_PATH)
                    listed = flow_key in keys and first_leaf.get(flow_key) == FLOW_LEFT_OUT_PATH
                    counted += _left_out_clause(roots, left_out, listed)
                notes[key] = _clean(counted)
            continue
        parts = [_record_name(roots, path, same_shape)]
        sample, size_path = _guard_sample_note(roots, path)
        if sample:
            size_key = key_of(size_path)
            if size_key in keys and first_leaf.get(size_key) == size_path:
                sample += " (key " + size_key + ")"
            parts.append(sample)
        for said in (
            _engine_population_note(roots, path),
            _outcome_balance_note(roots, path),
            _coded_level_note(roots, path),
            _flow_stage_note(roots, path),
            _host_flow_note(roots, path),
            _gain_scale_note(roots, path),
            _missing_rows_note(roots, path),
        ):
            if said:
                parts.append(said)
        for said, named_path in (
            _rule_key_note(roots, path),
            _evaluated_rows_note(roots, path),
        ):
            if said:
                named_key = key_of(named_path) if named_path else ""
                if named_key and named_key in keys and first_leaf.get(named_key) == named_path:
                    said += " (key " + named_key + ")"
                parts.append(said)
        other, other_path = _gap_note(roots, path)
        if other:
            other_key = key_of(other_path)
            if other_key in keys and first_leaf.get(other_key) == other_path:
                other += " (key " + other_key + ")"
            parts.append(other)
        if len(path) >= 3 and _is_index(path[-1]):
            values = _resolve(roots, path[:-1])
            name, index = str(path[-2]), int(path[-1])
            if isinstance(values, list) and name in GRID_VALUE_LISTS:
                if all(_is_number(item) for item in values):
                    parts.append("grid point " + str(index + 1) + " of " + str(len(values)))
            else:
                grid = _grid_of(roots, path[:-1])
                if grid is not None:
                    grid_name, grid_values = grid
                    text = "at " + _words(grid_name) + " = " + _format_plain(grid_values[index])
                    grid_path = path[:-2] + (grid_name, path[-1])
                    grid_key = key_of(grid_path)
                    if grid_key in keys and first_leaf.get(grid_key) == grid_path:
                        text += " (key " + grid_key + ")"
                    parts.append(text)
                    extreme = _extreme(index, values)
                    if extreme:
                        parts.append(
                            extreme + " of the " + str(len(values)) + " "
                            + _words(name) + " values"
                        )
        text = _clean("; ".join(part for part in parts if part))
        if text:
            notes[key] = text
    return notes


def write_position_notes(
    output_dir: str | Path, notes: Mapping[str, str], error: str = ""
) -> Path:
    """position_notes.json beside the paper: what the Writer was shown.

    Written on every call, an empty record included, so the file does not keep
    the notes of an earlier cycle when this cycle's Writer was shown none.
    """
    path = Path(output_dir) / FILE_NAME
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "n_notes": len(notes),
        "notes": {key: notes[key] for key in sorted(notes)},
    }
    if error:
        payload["error"] = str(error)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path
