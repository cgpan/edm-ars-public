"""Phase 1j, the fix trial (class B, 2026-11-13, after run 10): the analyses a
treatment-rule study planned and the results hold no estimate for, said to
the Writer.

Both recorded treatment-rule specs (18 run folders) plan seven methods and a
sensitivity adjustment set, and the Writer's prompt carries the rule for a
rerun without high-missingness variables under a heading that says MANDATORY.
In all 18 run folders results.estimates holds no record for propensity-score
matching, inverse-probability weighting or AIPW; in 17 it holds none for the
causal forest; in none does a key of the results name the sensitivity
adjustment set; in none is results.sensitivity_analysis, the rerun's key,
present. Nothing told the Writer: its prompt asks for "heterogeneity evidence
(secondary methods, e.g. M5 CATE)".

In five of the thirteen papers of these two specs that the falsifier read
(dev rounds 94, 96, 97 and 99) the paper stated results of such analyses:
"adding them did not change the conclusion", "the causal-forest analysis
returned no subgroup gap", four sensitivity analyses that "all reproduced the
null", a conditional-effect surface with "no spread large enough", a
missingness check whose contrast "remained within its original confidence
interval". Eleven error-level findings in all, the largest kind left.

This module compares the spec's plan with the results and writes a short
block for the Writer's prompt, after its key table. Every line of the block
rests on a comparison of named keys and is true by construction (the block's
own words name no key and no method id: a paper copies what its Writer is
shown):

- which planned methods have no record under results.estimates (or a record
  that says failed or not run and holds no number); a method with a key that
  only starts with its id (M5_cate) is not listed;
- that the spec names a sensitivity adjustment set and no key of the results
  names it; written only when every key of results.sensitivity is one of the
  kinds the sensitivity contract defines (an E-value, a refuter, a Rosenbaum
  bound), every key of results.estimates is a planned method, and no key or
  text of the results names a variable that only that set holds;
- that results.sensitivity_analysis, the key the rerun's rule defines, is
  absent or null; written only when the data report gives more than 20%
  missing for a variable of the adjustment set, which is when that rule asks
  for the rerun.

The block's last sentences do not say such an analysis was not done. They say
that a result may be reported only through a key that holds it, and what to
write when the key table has none. So an analysis recorded under a name this
module does not know stays reportable.

Nothing here changes a number, a key, a check or a record of the analysis.
What the Writer was shown is kept in unrecorded_analyses.json beside the
paper, an empty record included.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

SCHEMA = "phase1j-unrecorded-analyses/1"
FILE_NAME = "unrecorded_analyses.json"
#: Only this task type: the comparison below was read against its recorded
#: runs and against no other's.
TASK_PREFIX = "causal_itr"
#: A method record with one of these statuses holds no estimate, unless it
#: holds a number all the same: the Analyst's contract records a degenerate
#: rule as "degenerate" or "failed" and still fills its policy value.
NO_ESTIMATE_STATUSES = frozenset({"failed", "not_run", "error", "skipped"})
#: What a key of results.sensitivity may start with and still be known not to
#: be an estimate under another adjustment set.
SENSITIVITY_KEY_PREFIXES = ("e_value", "dowhy_", "rosenbaum_")
#: The key the rule sensitivity-analysis-high-missingness defines for its
#: rerun, and the share of missing values above which it asks for one.
RERUN_KEY = "sensitivity_analysis"
RERUN_ABOVE_PERCENT = 20.0
#: The block names at most this many of the variables above the threshold;
#: the record keeps them all.
RERUN_VARIABLES_NAMED = 5
#: Blocks of the results whose key names are not searched for a sensitivity
#: set: the flow record and the key lists are written by the host.
UNSEARCHED_BLOCKS = frozenset({"participant_flow", "canonical_keys"})
#: A key name holding one of these words could be a result for a sensitivity
#: set; with such a key anywhere, nothing is said about the set.
SENSITIVITY_SET_WORDS = ("sensitiv", "adjustment_set", "alt_adjust", "alternative_adjust")
#: The fix trial (2026-11-14): a text of the results can name the set too
#: ("re-estimated under the sensitivity adjustment set"). A text that holds
#: "adjust" together with one of these words makes the set's line uncertain,
#: and it is not written.
SENSITIVITY_SET_TEXT_WORDS = ("sensitiv", "alternat")
#: The method the causal forest is, in the reader's words (the spec and the
#: Writer's prompt call its output the CATE surface).
FOREST_ID = "M5"
FOREST_WORDS = ", the method of the conditional-effect (CATE) estimates"

#: The fix trial (2026-11-14, after run 11): what the Writer is shown it
#: copies. Dev round 100's papers held "(M2, M3, M4) were planned" (four bare
#: method ids in one paper's prose, a falsifier warning) and "the results hold
#: no key for it", both lifted from this block's first wording. The block now
#: gives each method by its reader's name alone and prints no key of the
#: results, a method's own id included: a method the tables have no name for
#: is counted, not named. Each line says no more than the comparison behind
#: it: the first speaks of a method's own record among the results' method
#: records (an estimate recorded elsewhere, under a name this module does not
#: know, is not denied), the last of the place where the rerun's rule records
#: it. The words "key", "row", "entry" and "table" are not used: none of them
#: would be right in a paper.
HEADING = "## Planned analyses and what the results hold"
OPENING = "Computed from the research spec, the data report and the results."
CLOSING = (
    "Report a result of an analysis named here only if one of the verified numbers "
    "above is that result. If none is, the paper has no result of it to report: state "
    "no result, direction, comparison or conclusion for it, and do not write that it "
    "gave, showed or confirmed anything. Where the paper names such an analysis, "
    "call it by its name as given here, never by a code, and say that it was planned "
    "and that no estimate from it is reported. A rule elsewhere in this prompt that "
    "asks for such an analysis asks for it only when the results hold it."
)


def _method_label(method: str) -> str:
    """The reader's name of a method id, as the tables print it, without the id.

    "" for a method the tables have no name for: the block prints no id.
    """
    try:
        from src.tables import _METHOD_LABELS

        label = _METHOD_LABELS.get(method)
    except Exception:  # noqa: BLE001 - a name is a convenience, never a reason to fail
        label = None
    return str(label) if label else ""


def _with_others(names: list[str], others: int, what: str, joiner: str) -> str:
    """The names, then how many more there are that the tables have no name for."""
    listed = list(names)
    if others:
        listed.append(str(others) + (" other " if names else " ") + what + ("s" if others > 1 else ""))
    return joiner.join(listed)


def _planned_methods(spec: Mapping[str, Any]) -> list[str]:
    """The spec's methods in its own order: primary, secondary, comparator; less the excluded."""
    listed: list[Any] = [spec.get("primary_method")]
    secondary = spec.get("secondary_methods")
    if isinstance(secondary, (list, tuple)):
        listed.extend(secondary)
    listed.append(spec.get("comparator_method"))
    excluded = spec.get("exclude_methods")
    excluded = {str(item).strip() for item in excluded} if isinstance(excluded, (list, tuple)) else set()
    planned: list[str] = []
    for item in listed:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if name and name not in excluded and name not in planned:
            planned.append(name)
    return planned


def _key_names(node: Any, found: set[str], top: bool = False, texts: Optional[set[str]] = None) -> None:
    """Every key name of the nested mappings and lists under node; with texts, every text value too."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            if top and key in UNSEARCHED_BLOCKS:
                continue
            found.add(str(key))
            _key_names(value, found, texts=texts)
    elif isinstance(node, list):
        for item in node:
            _key_names(item, found, texts=texts)
    elif isinstance(node, str) and texts is not None:
        texts.add(node)


def _method_keys(estimates: Mapping[str, Any], method: str) -> list[str]:
    """The keys of results.estimates that are this method's id or start with it.

    M5 and M5_cate for M5; not M10 for M1 (a digit continues another id).
    """
    keys = []
    for name in estimates:
        text = str(name)
        if text == method or (text.startswith(method) and not text[len(method):len(method) + 1].isdigit()):
            keys.append(text)
    return keys


def _names_of(value: Any) -> list[str]:
    """The non-empty texts of a list, stripped; nothing for anything else."""
    if not isinstance(value, (list, tuple)):
        return []
    return [str(name).strip() for name in value if isinstance(name, str) and name.strip()]


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _holds_a_number(node: Any, depth: int = 0) -> bool:
    """Whether a record holds any number, at any depth the key table would read."""
    if depth > 6:
        return False
    if _is_number(node):
        return True
    if isinstance(node, Mapping):
        return any(_holds_a_number(value, depth + 1) for value in node.values())
    if isinstance(node, list):
        return any(_holds_a_number(value, depth + 1) for value in node)
    return False


def _above_the_rerun_threshold(data_report: Any, adjustment_set: list[str]) -> list[str]:
    """The adjustment-set variables the data report gives more than 20% missing for.

    data_report.missingness_summary.<name>.pct_missing, the field the rerun's
    rule reads. A name counts for the adjustment-set variable it is. When the
    report does not list the variable itself, a name that starts with the
    variable and an underscore counts as its indicator column (X1PAREDU_
    Bachelor's degree for X1PAREDU: a data report can list every indicator
    column of a variable in place of the variable). A variable that is not in
    the adjustment set is not one the rerun would leave out, and is not
    named. In the adjustment set's order.

    A value above 20 is a percentage above 20 whatever the scale the report
    was written in (a share cannot exceed 1), so a report that holds shares
    names no variable here and no line is written.
    """
    summary = data_report.get("missingness_summary") if isinstance(data_report, Mapping) else None
    if not isinstance(summary, Mapping):
        return []
    above = []
    for name, entry in summary.items():
        value = entry.get("pct_missing") if isinstance(entry, Mapping) else None
        if _is_number(value) and RERUN_ABOVE_PERCENT < float(value) <= 100.0:
            above.append(str(name))
    listed = {str(name) for name in summary}
    named = []
    for variable in adjustment_set:
        if variable in named:
            continue
        if variable in listed:
            # The report lists the variable itself: only its own figure counts
            # (X1SES_U is another variable, not a column of X1SES).
            if variable in above:
                named.append(variable)
        elif any(name.startswith(variable + "_") for name in above):
            named.append(variable)
    return named


def empty_record() -> dict[str, Any]:
    """The record of a run the comparison does not apply to: every field, nothing listed."""
    return {
        "schema": SCHEMA,
        "applies": False,
        "estimates_held": [],
        "estimates_with_a_number": [],
        "methods_without_estimate": [],
        "sensitivity_set": {"variables": [], "sensitivity_keys": [], "without_estimate": False},
        "rerun_without_high_missingness": {
            "key": "results." + RERUN_KEY, "state": "", "variables_above_20_percent": [],
            "without_record": False,
        },
    }


def unrecorded_analyses(
    spec: Optional[Mapping[str, Any]],
    results: Optional[Mapping[str, Any]],
    data_report: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """What the plan names and the results do not hold. See the module text.

    The record always has the same fields; "applies" is false, and every list
    empty, for another task type or without a results mapping.
    """
    record = empty_record()
    if not isinstance(spec, Mapping) or not isinstance(results, Mapping):
        return record
    if not str(spec.get("task_type") or "").startswith(TASK_PREFIX):
        return record
    estimates = results.get("estimates")
    if not isinstance(estimates, Mapping):
        return record
    record["applies"] = True
    held = [str(name) for name in estimates]
    record["estimates_held"] = held
    # The fix trial (2026-11-14): the block says "hold a number" only of the
    # records that do (a record with a status and no number is not listed).
    record["estimates_with_a_number"] = [str(name) for name, entry in estimates.items() if _holds_a_number(entry)]
    planned = _planned_methods(spec)
    for method in planned:
        entry = estimates.get(method)
        if not _method_keys(estimates, method):
            record["methods_without_estimate"].append({"id": method, "state": "absent"})
        elif method not in estimates:
            continue   # a key that starts with the id: its record may be this method's
        elif _holds_a_number(entry):
            continue   # a number under the method's key is in the key table, whatever a status says
        elif not isinstance(entry, Mapping):
            record["methods_without_estimate"].append({"id": method, "state": "no record"})
        else:
            status = str(entry.get("status") or "").strip().lower()
            if status in NO_ESTIMATE_STATUSES:
                record["methods_without_estimate"].append({"id": method, "state": status})

    variables = _names_of(spec.get("sensitivity_adjustment_set"))
    adjustment_set = _names_of(spec.get("adjustment_set"))
    sensitivity = results.get("sensitivity")
    sensitivity_keys = sorted(str(name) for name in sensitivity) if isinstance(sensitivity, Mapping) else []
    record["sensitivity_set"]["variables"] = variables
    record["sensitivity_set"]["sensitivity_keys"] = sensitivity_keys
    if variables and (sensitivity is None or isinstance(sensitivity, Mapping)):
        names: set[str] = set()
        texts: set[str] = set()
        _key_names(results, names, top=True, texts=texts)
        names -= {"sensitivity", RERUN_KEY}
        names -= set(sensitivity_keys)
        named_elsewhere = any(word in name.lower() for name in names for word in SENSITIVITY_SET_WORDS)
        # A variable that only the sensitivity set holds, named anywhere in
        # the results (a key or a text), could belong to an estimate under
        # that set recorded under a name this module does not know.
        used_elsewhere = set(adjustment_set) | set(_names_of(spec.get("rule_covariates")))
        used_elsewhere |= set(_names_of(spec.get("heterogeneity_subgroups")))
        only_in_the_set = [name.lower() for name in variables if name not in used_elsewhere]
        # Whatever the case, and in the names of results.sensitivity's own
        # keys too (e_value_point_with_x1mthint is not the plain E-value).
        searched = [text.lower() for text in names | texts | set(sensitivity_keys)]
        if any(variable in text for variable in only_in_the_set for text in searched):
            named_elsewhere = True
        # The set itself, named in a text in a reader's words.
        if any(
            "adjust" in text and any(word in text for word in SENSITIVITY_SET_TEXT_WORDS)
            for text in (value.lower() for value in texts)
        ):
            named_elsewhere = True
        known_kinds = all(key.startswith(SENSITIVITY_KEY_PREFIXES) for key in sensitivity_keys)
        only_planned = all(name in planned for name in held)
        record["sensitivity_set"]["without_estimate"] = bool(
            known_kinds and only_planned and not named_elsewhere
        )

    if RERUN_KEY not in results:
        state = "absent"
    elif results.get(RERUN_KEY) is None:
        state = "null"
    else:
        state = "present"
    above = _above_the_rerun_threshold(data_report, adjustment_set)
    rerun = record["rerun_without_high_missingness"]
    rerun["state"] = state
    rerun["variables_above_20_percent"] = above
    rerun["without_record"] = bool(state != "present" and above)
    return record


def unrecorded_analyses_block(record: Optional[Mapping[str, Any]]) -> str:
    """The block for the Writer's prompt, or "" when the record lists nothing."""
    if not isinstance(record, Mapping) or not record.get("applies"):
        return ""
    lines: list[str] = []
    missing = [entry for entry in record.get("methods_without_estimate") or [] if isinstance(entry, Mapping)]
    if missing:
        named = []
        unnamed = 0
        for entry in missing:
            method = str(entry.get("id") or "")
            text = _method_label(method)
            if not text:
                unnamed += 1
                continue
            if method == FOREST_ID:
                text += FOREST_WORDS
            state = str(entry.get("state") or "")
            if state not in ("absent", ""):
                text += " [its record says " + state.replace("_", " ") + "]"
            named.append(text)
        lines.append(
            "- Planned, and with no estimate in a method record of its own in the results: "
            + _with_others(named, unnamed, "planned method", "; ") + "."
        )
    chosen = record.get("sensitivity_set") if isinstance(record.get("sensitivity_set"), Mapping) else {}
    if chosen.get("without_estimate") and chosen.get("variables"):
        lines.append(
            "- The plan names a sensitivity adjustment set (" + ", ".join(str(v) for v in chosen["variables"])
            + "). The results name neither that set nor a variable that only that set holds."
        )
    rerun = record.get("rerun_without_high_missingness")
    if isinstance(rerun, Mapping) and rerun.get("without_record") and rerun.get("variables_above_20_percent"):
        above = [str(v) for v in rerun["variables_above_20_percent"]]
        named = ", ".join(above[:RERUN_VARIABLES_NAMED])
        if len(above) > RERUN_VARIABLES_NAMED:
            named += " and " + str(len(above) - RERUN_VARIABLES_NAMED) + " more"
        lines.append(
            "- A rerun without the high-missingness variables has nothing recorded where its rule "
            "records one; the data report gives more than 20% missing for " + named + "."
        )
    if not lines:
        return ""
    numbered = [str(name) for name in record.get("estimates_with_a_number") or []]
    held = [label for label in (_method_label(name) for name in numbered) if label]
    opening = OPENING
    if held:
        # Not written without a name to give: "none" would be false of a
        # record the tables have no name for.
        opening += " Among the results' method records, these hold a number: " + _with_others(
            held, len(numbered) - len(held), "method record", ", "
        ) + "."
    return "\n".join([HEADING, opening, *lines, CLOSING])


def write_unrecorded_analyses(
    output_dir: str | Path, record: Mapping[str, Any], block: str = "", error: str = ""
) -> Path:
    """unrecorded_analyses.json beside the paper: the comparison and the text shown.

    Written on every call, so the file never keeps an earlier cycle's text
    when this cycle's Writer was shown another or none.
    """
    path = Path(output_dir) / FILE_NAME
    payload = dict(record)
    payload["block"] = str(block or "")
    if error:
        payload["error"] = str(error)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path
