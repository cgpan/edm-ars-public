"""Phase 1j WP1: the compact results view the Writer, Critic and OutlineAgent read.

results.json records per-unit arrays because figures are rebuilt from them
(src/analysis_output_contract.py, src/figure_contract.py): propensity scores
for every treated and comparison student, the test-set labels and predicted
probabilities, and the ROC / precision-recall curve points of every model.
None of those entries is a number a sentence may report, yet every prompt
that dumped results.json carried all of them. In the 1i batch the Writer's
prompt for ho_cau r1 held nine copies of results.json, 89% of which was
propensity scores, and its writing stage used 3.0M prompt tokens in 17 calls.

The view keeps every key, every scalar and every short list exactly as
recorded, and replaces each long numeric array with a short text descriptor.
The descriptor carries no number, so the view cannot introduce a value the
run did not report; the arrays' reportable summaries (AUCs, overlap
diagnostics, calibration bins, n by arm) are separate keys and stay as they
are. results.json on disk is never changed.
"""
from __future__ import annotations

import re

from typing import Any, Optional

#: A numeric list this long or longer is a per-unit or per-threshold array.
#: The longest reportable list in the 1i records (calibration bins, item
#: parameters, test-information grids, covariate balance rows) is far shorter,
#: and the shortest raw array (a ROC curve) is in the hundreds.
DEFAULT_MAX_ARRAY = 50

OMITTED_PREFIX = "[omitted from this view: "

#: Phase 1j WP4: a key ending in "_analyst" holds the Analyst's own values,
#: superseded by the run's code-computed record (the analysis engine's
#: estimates and E-value, the Q46 guard's positivity record) and kept in
#: results.json for audit. No sentence may report them: numbers.py does not
#: list them, and the view shows a descriptor in their place.
SUPERSEDED_SUFFIX = "_analyst"

#: Plain-language names for the raw arrays the analysis contract records.
_ARRAY_NAMES = {
    "propensity_scores": "per-student propensity scores",
    "test_predictions": "per-student test-set labels and every model's predicted scores",
    "roc_curves": "ROC / precision-recall curve points",
    "pr_curves": "precision-recall curve points",
    "calibration_curves": "calibration curve points",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_long_numeric_array(value: Any, max_array: int = DEFAULT_MAX_ARRAY) -> bool:
    """True for a list of max_array or more entries that are numbers or nulls.

    Nulls count as array entries (a curve can carry NaN thresholds), but a list
    that is all nulls, or that holds any string, dict or list, is not a numeric
    array and is left alone.
    """
    if not isinstance(value, list) or len(value) < max_array:
        return False
    numbers = 0
    for item in value:
        if _is_number(item):
            numbers += 1
        elif item is not None:
            return False
    return numbers > 0


def _describe(path: tuple[str, ...]) -> str:
    what = "a per-unit numeric array"
    for key in path:
        if key in _ARRAY_NAMES:
            what = _ARRAY_NAMES[key]
            break
    return (
        OMITTED_PREFIX + what + " (" + ".".join(path) + "); results.json keeps it for the"
        " figures. No sentence may report an entry of it; cite the summary keys instead]"
    )


def is_superseded_key(key: Any) -> bool:
    """True for a key that keeps a superseded Analyst record (see SUPERSEDED_SUFFIX)."""
    return str(key).endswith(SUPERSEDED_SUFFIX)


def _describe_superseded(path: tuple[str, ...]) -> str:
    return (
        OMITTED_PREFIX + "the Analyst's own values (" + ".".join(path) + "), superseded by the"
        " code-computed record and kept in results.json for audit. No sentence may report them]"
    )


_UNSCORED_CELL_KEYS = frozenset({"subgroup_unscored_cells", "unscored_levels"})


def _compact_unscored_cell_list(
    items: list[Any], max_array: int = DEFAULT_MAX_ARRAY
) -> list[Any]:
    """Summarize high-cardinality continuous unscored-cell lists (>= max_array).

    Preserves every discrete/low-cardinality variable's unscored cells verbatim,
    while collapsing a continuous variable's hundreds/thousands of distinct float
    levels (e.g. 2,316 raw X1SES values) into a single summary entry so
    compact_results_view stays well below falsifier size thresholds.
    """
    if len(items) < max_array or not all(isinstance(x, dict) for x in items):
        return items
    by_var: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for row in items:
        var = str(row.get("variable") or "__unknown__")
        if var not in by_var:
            by_var[var] = []
            order.append(var)
        by_var[var].append(row)
    compacted: list[Any] = []
    for var in order:
        rows = by_var[var]
        if len(rows) < max_array:
            compacted.extend(rows)
        else:
            first = rows[0]
            compacted.append(
                {
                    "variable": var,
                    "variable_label": first.get("variable_label", ""),
                    "n_unscored_levels": len(rows),
                    "sample_levels": [r.get("level") for r in rows[:3]],
                    "reason": (
                        OMITTED_PREFIX
                        + f"{len(rows)} high-cardinality/continuous unscored levels for {var}; "
                        "discrete subgroup cells are preserved verbatim]"
                    ),
                }
            )
    return compacted


def compact_results_view(
    results: Optional[dict[str, Any]],
    *,
    max_array: int = DEFAULT_MAX_ARRAY,
) -> dict[str, Any]:
    """A copy of results with every long numeric array replaced by a descriptor.

    Superseded Analyst records (keys ending in "_analyst") are replaced by a
    descriptor too. Pure: the input is never mutated. Keys keep their order, so
    a prompt built from the view reads exactly like one built from the record,
    minus the arrays and the superseded records.
    """
    if not isinstance(results, dict):
        return {}

    def walk(value: Any, path: tuple[str, ...]) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    _describe_superseded(path + (str(key),)) if is_superseded_key(key)
                    else walk(item, path + (str(key),))
                )
                for key, item in value.items()
            }
        if is_long_numeric_array(value, max_array):
            return _describe(path)
        if isinstance(value, list):
            if path and path[-1] in _UNSCORED_CELL_KEYS and len(value) >= max_array:
                return _compact_unscored_cell_list(value, max_array)
            return [walk(item, path + ("[]",)) for item in value]
        return value

    return walk(results, ())


def omitted_paths(results: Optional[dict[str, Any]], *, max_array: int = DEFAULT_MAX_ARRAY) -> list[str]:
    """Dotted paths compact_results_view() omits: arrays and superseded records."""
    found: list[str] = []

    def walk(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if is_superseded_key(key):
                    found.append(".".join(path + (str(key),)))
                    continue
                walk(item, path + (str(key),))
        elif is_long_numeric_array(value, max_array):
            found.append(".".join(path))
        elif isinstance(value, list):
            for item in value:
                walk(item, path + ("[]",))

    walk(results if isinstance(results, dict) else {}, ())
    return found


# ---------------------------------------------------------------------------
# Phase 1j batch 34: the agents' own views, when the engine supplied the estimates
# ---------------------------------------------------------------------------

#: Records that describe other samples than the one every estimate uses, once
#: the analysis engine supplied the estimates. The data stage's positivity
#: guard (src.causal_data_contract.assess_causal_positivity) measures the
#: training split only; the analysis code's own trim figures and sample size
#: are its own. Round 106's paper gave the guard's counts (5,622 + 3,747 =
#: 9,369) as "the estimation sample" beside the engine's 11,469; all 8
#: recorded engine runs with a guard record print the guard's arm counts.
#: The Writer, the Critic and the outline agent see a descriptor in their
#: place; the engine's population (results.engine.population) is the paper's.
#: compact_results_view, the key-table inventory, numbers.tex and the fact
#: sheet are not changed: the falsifier reads them, and what it is shown is
#: the owner's to change.
ENGINE_SUPERSEDED_RESULTS = ("positivity_diagnostics", "analytic_n")
ENGINE_SUPERSEDED_DATA_REPORT = ("positivity_guard",)
_SUPERSEDED_WHAT = {
    "results.positivity_diagnostics": (
        "the positivity record of the data stage's guard, measured on the training split, "
        "and of the analysis code's own trimming"
    ),
    "results.analytic_n": "the analysis code's own count of its sample",
    "data_report.positivity_guard": "the data stage's positivity guard record, measured on the training split only",
}
GUARD_RECORD_SCHEMA = "causal-positivity-record"


def engine_population(results: Any) -> Optional[dict[str, Any]]:
    """The engine's population record when the engine supplied the estimates, else None.

    The same test as the participant flow's (src.participant_flow): the
    engine's status is "ok" and its population holds a whole n.
    """
    if not isinstance(results, dict):
        return None
    from src.participant_flow import _engine_population

    return _engine_population(results)


def engine_superseded_key(key: Any) -> bool:
    """True for a key-table key under a record the engine's population supersedes."""
    key = str(key)
    for root, names in (("results", ENGINE_SUPERSEDED_RESULTS), ("data_report", ENGINE_SUPERSEDED_DATA_REPORT)):
        for name in names:
            prefix = root + "." + name
            if key == prefix or key.startswith(prefix + "."):
                return True
    return False


def _word(value: Any) -> str:
    """A short word from a record, or "" when it is not one (no digits: the descriptor carries no number)."""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or len(value) > 40 or any(ch.isdigit() for ch in value):
        return ""
    return value


def _guard_decision(record: Any) -> str:
    """The guard's decision, from a record the host wrote, or "".

    The data report's record is the guard's own (its schema); in the results
    record only the host's reconcile step writes "analyst_decision"
    (src.orchestrator._reconcile_positivity_diagnostics) beside the guard's
    "guard_decision"; a "source" naming the guard can be written by the
    Analyst's code too.
    """
    if not isinstance(record, dict):
        return ""
    if record.get("schema") == GUARD_RECORD_SCHEMA:
        return _word(record.get("decision"))
    if "analyst_decision" in record:
        return _word(record.get("guard_decision"))
    return ""


def _engine_descriptor(path: str, record: Any) -> str:
    said = ""
    decision = _guard_decision(record)
    if decision:
        estimand = _word(record.get("estimand"))
        said = " (the guard's decision" + (" for the " + estimand if estimand else "") + ": " + decision + ")"
    return (
        OMITTED_PREFIX + _SUPERSEDED_WHAT[path] + said + ", superseded: the analysis engine "
        "supplied the estimates, and the estimation population, its rule in words and the "
        "number of students it discarded are in results.engine.population. No sentence may "
        "report a figure of the superseded record]"
    )


#: Phase 1j batch 69 (B69-1 / M2): figure layout, axis-padding, and collision
#: audit subtrees in figures_metadata[*] carry matplotlib canvas limits (e.g.
#: data_fit.axes.p2.y.1 = 2.90 above a 2.77 curve), never study estimates. On
#: active generated runs, agents see digit-free descriptors in their place and
#: agent_key_entries omits them so validate_section rejects them as unknown.
_FIGURE_AUDIT_DESCRIPTORS: dict[str, str] = {
    "data_fit": (
        OMITTED_PREFIX
        + "figure canvas and axis-padding audit metadata; not a study quantity. "
        "No sentence may report an entry of it; cite the model's summary keys instead]"
    ),
    "collision_audit": (
        OMITTED_PREFIX
        + "figure label-collision audit metadata; not a study quantity. "
        "No sentence may report an entry of it]"
    ),
    "encodings_v2": (
        OMITTED_PREFIX
        + "figure encoding and panel-geometry audit metadata; not a study quantity. "
        "No sentence may report an entry of it; cite the model's summary keys instead]"
    ),
    "tick_labels": (
        OMITTED_PREFIX
        + "figure tick-label audit metadata; not a study quantity]"
    ),
    "binning": (
        OMITTED_PREFIX
        + "figure binning audit metadata; not a study quantity]"
    ),
}
_FIGURE_LAYOUT_AUDIT_KEY_RE = re.compile(
    r"^results\.figures_metadata\.\d+\."
    r"(?:data_fit|collision_audit|encodings_v2|tick_labels|binning)(?:\.|$)"
)


def figure_layout_audit_key(key: Any) -> bool:
    """True for a key-table entry under non-substantive figure layout/audit metadata."""
    return _FIGURE_LAYOUT_AUDIT_KEY_RE.match(str(key)) is not None


def _strip_figure_audit_in_view(view: dict[str, Any]) -> dict[str, Any]:
    fm = view.get("figures_metadata")
    if not isinstance(fm, list):
        return view
    changed = False
    cleaned_fm: list[Any] = []
    for item in fm:
        if isinstance(item, dict) and any(k in item for k in _FIGURE_AUDIT_DESCRIPTORS):
            copied = dict(item)
            for k, desc in _FIGURE_AUDIT_DESCRIPTORS.items():
                if k in copied:
                    copied[k] = desc
            cleaned_fm.append(copied)
            changed = True
        else:
            cleaned_fm.append(item)
    if not changed:
        return view
    out = dict(view)
    out["figures_metadata"] = cleaned_fm
    return out


def agent_results_view(
    results: Optional[dict[str, Any]],
    *,
    max_array: int = DEFAULT_MAX_ARRAY,
) -> dict[str, Any]:
    """The results view the Writer, the Critic and the outline agent read.

    compact_results_view, and, when the engine supplied the estimates, a
    descriptor in place of each record the engine's population supersedes.
    Without the engine (every causal_itr run, a causal_soo run whose engine
    failed, a run from before the engine) it is compact_results_view
    exactly. Pure: the input is never changed.
    """
    from src import registry_resolver

    view = compact_results_view(results, max_array=max_array)
    if engine_population(results) is not None:
        for name in ENGINE_SUPERSEDED_RESULTS:
            if name in view:
                view[name] = _engine_descriptor("results." + name, (results or {}).get(name))
    if registry_resolver.active() is not None:
        view = _strip_figure_audit_in_view(view)
    return view


def agent_data_report_view(
    data_report: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """The data report the Writer, the Critic and the outline agent read.

    The record as it is, and, when the engine supplied the estimates, a
    descriptor in place of the guard's record. Pure: the input is never
    changed (a shallow copy carries the descriptor).
    """
    if not isinstance(data_report, dict):
        return {}
    has_superseded = any(is_superseded_key(k) for k in data_report)
    if engine_population(results) is None and not has_superseded:
        return data_report
    view = {k: v for k, v in data_report.items() if not is_superseded_key(k)}
    if engine_population(results) is None:
        return view
    for name in ENGINE_SUPERSEDED_DATA_REPORT:
        if name in view:
            view[name] = _engine_descriptor("data_report." + name, data_report.get(name))
    return view


def agent_key_entries(entries: list, results: Optional[dict[str, Any]]) -> list:
    """The key-table entries the Writer is shown and a section is validated against.

    All of them, except, when the engine supplied the estimates, the keys of
    the records its population supersedes (engine_superseded_key). A section
    that cites one is then citing an unknown key, and the section rules
    (rewrite, then delete or fail) apply to it.
    """
    from src import registry_resolver

    out = (
        list(entries)
        if engine_population(results) is None
        else [entry for entry in entries if not engine_superseded_key(entry.key)]
    )
    if registry_resolver.active() is not None:
        out = [entry for entry in out if not figure_layout_audit_key(entry.key)]
    return out


_KEY_CLAUSE = re.compile(r" \(key ([^()\s]+)\)")


def agent_position_notes(notes: Optional[dict[str, str]], results: Optional[dict[str, Any]]) -> dict[str, str]:
    """The key table's notes as the Writer is shown them.

    When the engine supplied the estimates, a superseded key's own note goes
    (its row is not shown), and a clause " (key <k>)" that points to a
    superseded key is taken out of every other note: the Writer could not
    cite that key (round 106's data_report.analytic_n pointed to
    results.analytic_n). Otherwise the notes as built.
    """
    from src import registry_resolver

    notes = dict(notes or {})
    has_eng = engine_population(results) is not None
    has_gen = registry_resolver.active() is not None
    if not has_eng and not has_gen:
        return notes

    def _omitted(k: str) -> bool:
        return (has_eng and engine_superseded_key(k)) or (has_gen and figure_layout_audit_key(k))

    shown: dict[str, str] = {}
    for key, note in notes.items():
        if _omitted(key):
            continue
        shown[key] = _KEY_CLAUSE.sub(lambda m: "" if _omitted(m.group(1)) else m.group(0), str(note))
    return shown

