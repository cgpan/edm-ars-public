"""Phase 1i round-1 fix: the ITR record contract.

The round-1 ho_itr cell blocked with primary_analysis_failed because the
generated ITR code recorded estimates.M6 with status="failed" (a degenerate
treat-all rule) and WITHOUT the three keys the spec declares as the primary
analysis: policy_value, value_gain_treat_all, value_gain_treat_none. The same
partial record shape left estimates.M7.subgroup_value_parity as an empty dict,
so the required itr_tab3_subgroups table could not be built.

This module is the deterministic contract that runs on the recorded analysis
result before the primary-analysis check and the display availability read it:

* ensure_primary_analysis_keys fills the three declared M6 keys from the
  recorded M7 policy evaluation when M6 lacks them (arithmetic on recorded
  numbers only: policy_value = M7.policy_value; value_gain_treat_all =
  policy_value - M7.value_treat_all; value_gain_treat_none = policy_value -
  M7.value_treat_none). It records the provenance on the record. It never
  fabricates: missing recorded inputs leave the keys missing, so the
  primary-analysis check still fails honestly.
* Round ten (2026-11-09, N11 Part 2): it also fills
  estimates.M7.value_gain_vs_best_constant when that is missing, null or not
  finite, with the helper's own formula policy_value -
  max(value_treat_all, value_treat_none), recording the provenance and never
  an interval end; and _contract_m7_value_gain records a recorded gain that
  disagrees with the formula by more than 1e-9 and, for a spec whose declared
  primary result is that key, records the run error that makes the
  declared-primary check fail.
* subgroup_value_parity_problems is the ONE structure predicate for
  results.estimates.M7.subgroup_value_parity: a non-empty
  variable -> level -> {policy_value, n, ...} mapping is usable; an empty
  mapping is reported as such rather than treated as present.

The display side uses the predicate through figure_contract; the analysis side
uses the fill function through the orchestrator ANALYZING seam and finalize.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

#: The three keys the spec's primary_analysis declares for an M6 ITR cell.
PRIMARY_ANALYSIS_KEYS: tuple[str, ...] = (
    "policy_value",
    "value_gain_treat_all",
    "value_gain_treat_none",
)

#: Fields a subgroup row must carry to be table-usable.
SUBGROUP_ROW_NUMERIC_FIELDS: tuple[str, ...] = ("policy_value",)


#: Round nine (2026-11-09, N10 Part 3 item 3): the deterministic display-status
#: writer. The Analyst display contract records a required display whose data do
#: not exist as not_estimable; this module now writes the same status itself for
#: the one case the pipeline can decide deterministically - a policy tree with no
#: split - and marks it with this source so only contract-written records are
#: honoured (an older, source-less agent record must not change a recompute).
CONTRACT_DISPLAY_STATUS_SOURCE = "src.itr_contract"

#: The display helper whose figure is the learned M6 policy tree.
POLICY_TREE_HELPER = "policy_tree_plot"


#: Round ten (2026-11-09, N11 Part 2): the M7 value gain the two M6 specs
#: declare, the helper's own formula for it, and the tolerance that makes a
#: recorded value a disagreement rather than the same arithmetic.
M7_VALUE_GAIN_KEY = "value_gain_vs_best_constant"
M7_GAIN_TOLERANCE = 1e-9
M7_GAIN_FORMULA = (
    "estimates.M7.policy_value - max(estimates.M7.value_treat_all, "
    "estimates.M7.value_treat_none)"
)


_NO_MEANINGFUL_RULE_TEXT = re.compile(
    r"^\s*(?:none|no\s+meaningful\s+(?:targeting\s+)?rule|no\s+targeting\s+rule|constant\s+assignment)\s*$",
    re.IGNORECASE,
)


def _no_split_reason(m6: Any, results: Any = None) -> str:
    """Truthful not-estimable reason, only on positive evidence of no split.

    Round ten (2026-11-09, N11 Part 1 item 1): the owner approved the narrower
    scope. A reason is given only for positive evidence the learned rule has no
    split: M6 status "degenerate" (the engine's degeneracy guard in
    itr_learn_policy_tree), a recorded tree_depth of exactly 0, or M6 status
    "failed" with null tree_depth, no learned split rule text, and the
    tree-fitting step's own degeneracy refusal message (DEGENERATE_SHARE_MESSAGE).
    A bare failed, errored or empty M6 record without that refusal message is
    not evidence that the tree has no split: no reason is given, so the display
    stays required and a figure that is not placed is missing.
    """
    if not isinstance(m6, Mapping):
        return ""
    status = str(m6.get("status") or "").strip().lower()
    if status == "degenerate":
        return (
            "No policy tree was learned: the M6 record has status 'degenerate' "
            "with no usable tree_depth (the engine's degeneracy guard: the "
            "learned rule has no split), so the policy-tree display is not "
            "estimable."
        )
    depth = m6.get("tree_depth")
    if isinstance(depth, (int, float)) and not isinstance(depth, bool) and depth == 0:
        return (
            "No policy tree was learned: the M6 record records tree_depth 0 "
            "(no split), so the policy-tree display is not estimable."
        )
    rule_text = str(m6.get("policy_rule_text") or "").strip()
    if (
        status == "failed"
        and depth is None
        and (not rule_text or bool(_NO_MEANINGFUL_RULE_TEXT.match(rule_text)))
        and _degenerate_share_said(
            results if isinstance(results, Mapping) else {},
            m6,
            name_in_warning=True,
        )
        is not None
    ):
        return (
            "No policy tree was learned: the M6 record has status 'failed' with "
            "null tree_depth and the tree-fitting step's degeneracy refusal "
            "message (the learned rule has no split), so the policy-tree display "
            "is not estimable."
        )
    return ""


def _policy_tree_display_id(spec: Mapping | None) -> str:
    """The required display whose helper is the policy tree, else empty."""
    entries = spec.get("required_displays") if isinstance(spec, Mapping) else None
    for entry in entries or []:
        if isinstance(entry, Mapping) and str(entry.get("helper") or "") == POLICY_TREE_HELPER:
            return str(entry.get("id") or "")
    return ""


def ensure_itr_display_status(results: dict, spec: Mapping | None = None) -> dict:
    """Record the policy tree as not_estimable when it has no split (idempotent).

    Only writes when the spec names the policy-tree display and the recorded M6
    estimate gives positive evidence of no split under _no_split_reason (status
    degenerate, or tree_depth recorded as exactly 0). The record carries the
    contract source so the display readers can tell it from an older
    agent-written record. A
    different status the Analyst recorded is kept on the record as
    status_recorded_before; the contract's truthful status replaces it because
    the M6 arithmetic is the recorded fact.
    """
    if not isinstance(results, dict):
        return results
    estimates = results.get("estimates")
    m6 = estimates.get("M6") if isinstance(estimates, Mapping) else None
    display_id = _policy_tree_display_id(spec)
    reason = _no_split_reason(m6, results)
    if not display_id or not reason:
        return results
    statuses = results.get("display_status")
    if not isinstance(statuses, dict):
        statuses = {}
        results["display_status"] = statuses
    current = statuses.get(display_id)
    record = {
        "status": "not_estimable",
        "reason": reason,
        "source": CONTRACT_DISPLAY_STATUS_SOURCE,
    }
    if isinstance(current, Mapping) and current:
        if (
            current.get("status") == record["status"]
            and current.get("reason") == reason
            and current.get("source") == record["source"]
        ):
            return results
        if current.get("status") and str(current.get("status")).lower() != "not_estimable":
            record["status_recorded_before"] = str(current.get("status"))
    statuses[display_id] = record
    return results


def contract_not_estimable(results: Any) -> dict[str, str]:
    """display id -> reason for the not_estimable records THIS contract wrote.

    Round ten (2026-11-09, N11 Part 1 item 2): a contract-written record is
    honoured only while the same results' M6 record still gives a no-split
    reason under _no_split_reason. A mark written in advance on a usable tree
    is therefore ignored: the display is required again, and a figure that is
    not placed is missing.
    """
    if not isinstance(results, dict):
        return {}
    estimates = results.get("estimates")
    m6 = estimates.get("M6") if isinstance(estimates, Mapping) else None
    if not _no_split_reason(m6, results):
        return {}
    statuses = results.get("display_status")
    if not isinstance(statuses, Mapping):
        return {}
    out: dict[str, str] = {}
    for display_id, record in statuses.items():
        if not isinstance(record, Mapping):
            continue
        if str(record.get("status") or "").lower() != "not_estimable":
            continue
        if record.get("source") != CONTRACT_DISPLAY_STATUS_SOURCE:
            continue
        out[str(display_id)] = str(record.get("reason") or "")
    return out


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def subgroup_value_parity_problems(value: Any) -> list[str]:
    """Every reason a recorded subgroup_value_parity cannot produce the table.

    Empty when the value is a non-empty variable -> level -> row mapping whose
    rows carry a numeric policy_value (the column tables._build_subgroup_values
    prints); n / interval fields are optional there. An empty mapping is the
    round-1 shape and is named as empty, never as present.
    """
    if not isinstance(value, Mapping):
        return ["subgroup_value_parity is not a mapping"]
    if not value:
        return [
            "subgroup_value_parity is an empty mapping: the analysis recorded "
            "no subgroup values"
        ]
    problems: list[str] = []
    for variable, levels in value.items():
        if not isinstance(levels, Mapping) or not levels:
            problems.append(
                "subgroup_value_parity." + str(variable)
                + " has no recorded level rows"
            )
            continue
        for level, row in levels.items():
            path = "subgroup_value_parity." + str(variable) + "." + str(level)
            if not isinstance(row, Mapping):
                problems.append(path + " is not a row mapping")
                continue
            if not any(_number(row.get(field)) for field in SUBGROUP_ROW_NUMERIC_FIELDS):
                problems.append(
                    path + " has no numeric policy_value (fields: "
                    + ", ".join(str(key) for key in row)[:120] + ")"
                )
    return problems


def subgroup_value_parity_usable(value: Any) -> bool:
    """True only when the recorded parity can produce the required table."""
    return not subgroup_value_parity_problems(value)


def ensure_primary_analysis_keys(results: dict) -> dict:
    """Give the M6 and M7 records the declared primary-analysis keys, honestly.

    Idempotent. Only fills M6 keys that are absent (existing values are never
    overwritten) and the M7 value gain only when it is missing, null or not a
    finite number. All derived numbers are arithmetic on the recorded M7 policy
    evaluation, and the derivation is recorded on the record it fills
    (primary_analysis_keys_derived for M6, value_gain_vs_best_constant_derived
    for M7). When the recorded inputs are missing, nothing is invented (the
    primary-analysis check keeps failing with the exact missing paths). This
    never fills or touches an interval end.
    """
    if not isinstance(results, dict):
        return results
    estimates = results.get("estimates")
    if not isinstance(estimates, dict):
        return results
    m6 = estimates.get("M6")
    m7 = estimates.get("M7")
    if not isinstance(m7, dict):
        return results
    policy_value = m7.get("policy_value")
    if not _finite_number(policy_value):
        return results
    if isinstance(m6, dict):
        filled: dict[str, Any] = {}
        if not _number(m6.get("policy_value")):
            m6["policy_value"] = float(policy_value)
            filled["policy_value"] = "estimates.M7.policy_value"
        for key, base_key in (
            ("value_gain_treat_all", "value_treat_all"),
            ("value_gain_treat_none", "value_treat_none"),
        ):
            if _number(m6.get(key)):
                continue
            base = m7.get(base_key)
            if not _number(base):
                continue
            m6[key] = float(policy_value) - float(base)
            filled[key] = "estimates.M7.policy_value - estimates.M7." + base_key
        if filled:
            m6["primary_analysis_keys_derived"] = dict(sorted(filled.items()))
            m6.setdefault(
                "primary_analysis_keys_source",
                "derived from the recorded estimates.M7 policy evaluation "
                "(arithmetic on recorded values; no fabrication)",
            )
    # Round ten (2026-11-09, N11 Part 2 item 1): M7's own value gain, filled
    # only from the three recorded M7 values with the helper's own formula.
    treat_all = m7.get("value_treat_all")
    treat_none = m7.get("value_treat_none")
    if (
        _finite_number(treat_all)
        and _finite_number(treat_none)
        and not _finite_number(m7.get(M7_VALUE_GAIN_KEY))
    ):
        m7[M7_VALUE_GAIN_KEY] = float(policy_value) - max(
            float(treat_all), float(treat_none)
        )
        m7["value_gain_vs_best_constant_derived"] = {
            M7_VALUE_GAIN_KEY: M7_GAIN_FORMULA
        }
        m7.setdefault(
            "value_gain_source",
            "derived from the recorded estimates.M7 policy evaluation "
            "(arithmetic on recorded values; no fabrication)",
        )
    return results


def _finite_number(value: Any) -> bool:
    """True for a real finite number (bools, NaN and infinities are not)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return math.isfinite(float(value))


#: The fix trial (2026-11-13, after run 10): the treated share of a rule the
#: tree-fitting helper refused as degenerate.
#:
#: analysis_helpers.itr_learn_policy_tree measures the share of rows its tree
#: would treat and, when that share is outside [0.02, 0.98], raises instead of
#: returning: "degenerate policy rule: share_treated=0.988; ...". The analysis
#: code then has no value to record. Of the eight recorded runs of
#: ho_itr_apmath_college five are degenerate; four of the five recorded
#: share_treated_by_rule as null and one as 0.0 (its own fallback), while the
#: helper's message, with the share, is in estimates.M6.notes of all five. The
#: Writer's prompt asks for "the share of students it treats"; rounds 95 and
#: 99 printed estimates.M6.policy_value in its place (.96, 0.90), and round 94
#: printed "share .00, number treated 0" of a rule that treats everyone.
#:
#: The message is the helper's own text: three decimals, then a semicolon.
#: The contract reads it only in that exact form (a share written any other
#: way is not the helper's and is not read), only from a record whose status
#: is "degenerate", only when every such message it finds gives the same
#: share, and only a share the helper could have refused (at most 0.02 or at
#: least 0.98 as printed).
DEGENERATE_SHARE_MESSAGE = re.compile(r"degenerate policy rule: share_treated=([01]\.\d{3});")
#: The fix trial (2026-11-14, after run 12): the Analyst's prompt has it
#: record a refused rule as "failed" as well as "degenerate". Dev round 101's
#: ho_itr_apmath_college did: status "failed", the rule text "no meaningful
#: targeting rule", an empty share, and the helper's message (share 1.000) in
#: the run's warnings. The contract read only "degenerate", left the share
#: empty, and the paper printed the policy value (.96) as the share once
#: more. Both words are read now. For "failed" the contract does less than
#: for "degenerate": it fills an empty share only (a recorded share or count
#: is never replaced or emptied), and it reads the message only from the M6
#: record's own texts or from a warning that names M6.
DEGENERATE_STATUSES = frozenset({"degenerate", "failed"})
DEGENERATE_SHARE_KEY = "share_treated_by_rule"
DEGENERATE_COUNT_KEY = "n_treated_by_rule"
DEGENERATE_SHARE_SOURCE_KEY = "share_treated_by_rule_source"
#: Plain words: the Writer can read the mark, and a module path in prose is a
#: release blocker.
DEGENERATE_SHARE_SOURCE = (
    "the tree-fitting step's own measurement, taken from its message that "
    "refused the rule as degenerate (three decimals)"
)
#: The message prints three decimals: a recorded share within half a unit of
#: the third decimal is the same share and stays as the analysis recorded it.
DEGENERATE_SHARE_TOLERANCE = 0.0005


#: A warning of the run is taken for the rule's own only when it opens with
#: the rule's method, where the record's status is "failed" (name_in_warning).
#: All six recorded warnings that carry the message open so ("M6 policy
#: learning failed: ...", "M6 policy tree degenerate: ...").
RULE_METHOD_NAME = re.compile(r"\s*M6\b")


def _degenerate_share_said(results: Mapping, m6: Mapping, name_in_warning: bool = False) -> float | None:
    """The one share the helper's refusal message gives, or None.

    The M6 record's own texts come first; only when none of them carries the
    message are the run's warnings read. Two messages with different shares
    (two calls, two rules) say nothing about which one this record is. With
    name_in_warning only a warning that opens with M6 and does not speak of
    a subgroup before the message is read ("M6 policy learning failed:
    degenerate policy rule: ..."): a refusal of another tree says nothing
    about this record.
    """
    def shares(texts: list[str]) -> set[str]:
        return {found for text in texts for found in DEGENERATE_SHARE_MESSAGE.findall(text)}

    own = shares([value for value in m6.values() if isinstance(value, str)])
    if not own:
        warnings = results.get("warnings")
        texts = [item for item in warnings if isinstance(item, str)] if isinstance(warnings, list) else []
        if name_in_warning:
            # The helper's own message says "per the M6 skill", and a warning
            # about another tree can name M6 in passing ("M6 skipped. Subgroup
            # tree: ..."), so the warning has to OPEN with the name.
            # And what stands before the message must not speak of a subgroup.
            own = {
                found.group(1)
                for text in texts
                if RULE_METHOD_NAME.match(text)
                for found in DEGENERATE_SHARE_MESSAGE.finditer(text)
                if "subgroup" not in text[: found.start()].lower()
            }
        else:
            own = shares(texts)
    if len(own) != 1:
        return None
    share = float(next(iter(own)))
    if not (0.0 <= share <= 1.0) or 0.02 < share < 0.98:
        return None
    return share


def ensure_degenerate_rule_share(results: dict) -> dict:
    """estimates.M6.share_treated_by_rule holds the helper's own share for a degenerate rule.

    Only when the M6 record has status "degenerate" and the helper's refusal
    message gives one share (_degenerate_share_said). Then:

    * a recorded share that is that share (within the message's three
      decimals) stays as it is, with no mark;
    * a missing, null or non-numeric share becomes the message's share, and
      share_treated_by_rule_source says where it comes from;
    * a recorded share that is another number is kept as
      share_treated_by_rule_analyst and replaced the same way;
    * whenever the share is filled or replaced, a count recorded beside it
      (n_treated_by_rule) is kept as n_treated_by_rule_analyst and set to
      null. The message gives no count, and a count that did not come with
      this share is not a count out of this share's sample: the flow record
      divides the count by the share to find that sample
      (src.participant_flow), and 10,096 by .988 is a sample of 10,219 that
      exists nowhere.

    Never invents: no count is derived from the share, and without the
    message nothing changes. Idempotent.
    """
    estimates = results.get("estimates") if isinstance(results, dict) else None
    m6 = estimates.get("M6") if isinstance(estimates, dict) else None
    if not isinstance(m6, dict):
        return results
    status = str(m6.get("status") or "").strip().lower()
    if status not in DEGENERATE_STATUSES:
        return results
    failed = status != "degenerate"
    if failed and (m6.get(DEGENERATE_SHARE_KEY) is not None or m6.get(DEGENERATE_COUNT_KEY) is not None):
        # "failed" is a wider word than "degenerate": the rule may have failed
        # for another reason after an earlier call was refused. Only an empty
        # share and an empty count are filled; whatever such a record holds
        # there stays as the analysis recorded it.
        return results
    share = _degenerate_share_said(results, m6, name_in_warning=failed)
    if share is None:
        return results
    recorded = m6.get(DEGENERATE_SHARE_KEY)
    if _finite_number(recorded):
        if abs(float(recorded) - share) <= DEGENERATE_SHARE_TOLERANCE + 1e-12:
            return results
        m6[DEGENERATE_SHARE_KEY + "_analyst"] = recorded
    count = m6.get(DEGENERATE_COUNT_KEY)
    if count is not None:
        m6[DEGENERATE_COUNT_KEY + "_analyst"] = count
        m6[DEGENERATE_COUNT_KEY] = None
    m6[DEGENERATE_SHARE_KEY] = share
    m6[DEGENERATE_SHARE_SOURCE_KEY] = DEGENERATE_SHARE_SOURCE
    return results


def _declares_result_key(spec: Mapping | None, key: str) -> bool:
    """Whether the spec's primary_analysis declares exactly this result key."""
    declaration = spec.get("primary_analysis") if isinstance(spec, Mapping) else None
    if not isinstance(declaration, Mapping):
        return False
    declared = declaration.get("result_keys") or declaration.get("required_keys") or []
    if isinstance(declared, str):
        declared = [declared]
    target = str(key or "").strip()
    for candidate in declared:
        text = str(candidate or "").strip()
        if text.startswith("results."):
            text = text[len("results."):]
        if text and text == target:
            return True
    return False


def _record_run_error(results: dict, message: str) -> None:
    """Record a run-level error once (the channel release.primary_analysis_status reads)."""
    errors = results.get("errors")
    if isinstance(errors, list):
        if message not in [str(item) for item in errors]:
            errors.append(message)
        return
    if isinstance(errors, dict):
        errors.setdefault("m7_value_gain_disagreement", message)
        return
    results["errors"] = [message]


def _contract_m7_value_gain(
    results: dict, spec: Mapping | None = None
) -> dict:
    """Record an M7 value-gain disagreement and block a declared primary result.

    Round ten (2026-11-09, N11 Part 2 item 2). When the recorded
    estimates.M7.value_gain_vs_best_constant differs from the helper's own
    formula by more than M7_GAIN_TOLERANCE, the disagreement is recorded on the
    M7 record (the recorded number is kept, never overwritten). For a spec whose
    declared primary result is that key, the reason is also recorded in the
    run's error channel, which release.primary_analysis_status reads, so the
    declared-primary check fails. Nothing else is changed; this only adds a
    block, and never removes one.
    """
    estimates = results.get("estimates")
    m7 = estimates.get("M7") if isinstance(estimates, dict) else None
    if not isinstance(m7, dict):
        return results
    policy_value = m7.get("policy_value")
    treat_all = m7.get("value_treat_all")
    treat_none = m7.get("value_treat_none")
    recorded = m7.get(M7_VALUE_GAIN_KEY)
    if not (
        _finite_number(policy_value)
        and _finite_number(treat_all)
        and _finite_number(treat_none)
        and _finite_number(recorded)
    ):
        return results
    computed = float(policy_value) - max(float(treat_all), float(treat_none))
    difference = abs(float(recorded) - computed)
    if difference <= M7_GAIN_TOLERANCE:
        return results
    m7[M7_VALUE_GAIN_KEY + "_disagreement"] = {
        "recorded": float(recorded),
        "computed": computed,
        "difference": difference,
        "tolerance": M7_GAIN_TOLERANCE,
        "formula": M7_GAIN_FORMULA,
        "reason": (
            "the recorded estimates.M7.value_gain_vs_best_constant differs "
            "from the helper's own formula by more than the tolerance"
        ),
    }
    declared_path = "estimates.M7." + M7_VALUE_GAIN_KEY
    if _declares_result_key(spec, declared_path):
        _record_run_error(
            results,
            declared_path + " = " + repr(float(recorded))
            + " disagrees with " + M7_GAIN_FORMULA + " = " + repr(computed)
            + " by more than " + repr(M7_GAIN_TOLERANCE)
            + "; the declared primary result is not usable",
        )
    return results


#: The fix trial (2026-11-11): the policy-value helper's own record of its
#: calls (analysis_helpers.ITR_POLICY_VALUE_RECORD), the three recorded numbers
#: that say a recorded M7 is one of those calls, and the marks the contract
#: leaves when it puts the helper's subgroup rows into the result. The source
#: mark is plain words: the Writer can read it, and a module path in prose is
#: a release blocker.
HELPER_RECORD_FILE = "itr_policy_value_record.json"
HELPER_RECORD_SCHEMA = "itr_policy_value_record/1"
HELPER_FIT_KEYS: tuple[str, ...] = ("policy_value", "value_treat_all", "value_treat_none")
HELPER_SUBGROUP_SOURCE = "the policy-value helper's own cross-fitted scores"
#: The keys the contract writes beside the rows; all are removed again when
#: the recorded M7 is no longer one of the helper's calls.
HELPER_MARK_KEYS: tuple[str, ...] = (
    "subgroup_value_parity_source",
    "subgroup_value_parity_analyst",
    "subgroup_value_parity_note_analyst",
)
#: The levels whose interval the helper cut at 0 or 1 (attribute -> level
#: names), copied from the helper's call beside the rows it describes so the
#: subgroup table's note can say so (the fix trial, after run 6). Names only,
#: no number; present only while the mapping holds that call's rows.
HELPER_INTERVAL_CUT_KEY = "subgroup_value_parity_interval_cut"
#: Written when the recorded M7 is a helper call that formed no row and the
#: analysis code's own rows were taken out of the mapping. Plain words: the
#: Writer can read it.
HELPER_WITHHELD_KEY = "subgroup_value_parity_withheld"
#: The structure verdict recorded beside it (the check itself still reads
#: the empty mapping; this is what the record says about why it is empty).
HELPER_WITHHELD_PROBLEM = (
    "subgroup_value_parity is an empty mapping: the rows the analysis code "
    "recorded were withheld, because the policy-value evaluation formed no "
    "subgroup row"
)
HELPER_WITHHELD_REASON = (
    "the policy-value evaluation formed no subgroup row, so no subgroup "
    "policy value is reported; rows computed another way are not policy "
    "values of this evaluation"
)


def read_helper_record(output_dir: Any) -> dict | None:
    """The run folder's helper record, or None when it is absent or unreadable."""
    import json
    import os

    if not isinstance(output_dir, (str, os.PathLike)) or not str(output_dir):
        return None
    path = os.path.join(str(output_dir), HELPER_RECORD_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != HELPER_RECORD_SCHEMA:
        return None
    return record


def _helper_call_for(m7: Mapping, helper_record: Any) -> dict | None:
    """The recorded helper call whose three values are the recorded M7's.

    Of several such calls (the same fit run again) one whose rows can make
    the table comes before one whose rows cannot: the same three values mean
    the same fit on the same rows, so its rows are this evaluation's (a second
    call on a frame without the group columns has the values and no rows).
    Then the one with the most bootstrap draws, and of those the newest.
    """
    calls = helper_record.get("calls") if isinstance(helper_record, Mapping) else None
    if not isinstance(calls, list):
        return None
    best: dict | None = None
    best_rank: tuple[bool, float] = (False, -1.0)
    for call in calls:
        values = call.get("values") if isinstance(call, Mapping) else None
        if not isinstance(values, Mapping):
            continue
        same = True
        for key in HELPER_FIT_KEYS:
            recorded, helper = m7.get(key), values.get(key)
            if not (_finite_number(recorded) and _finite_number(helper)):
                same = False
                break
            if abs(float(recorded) - float(helper)) > M7_GAIN_TOLERANCE:
                same = False
                break
        if not same:
            continue
        draws = float(call.get("n_boot")) if _finite_number(call.get("n_boot")) else 0.0
        rank = (not subgroup_value_parity_problems(call.get("subgroup_value_parity")), draws)
        if rank >= best_rank:
            best, best_rank = call, rank
    return best


def adopt_helper_subgroup_values(results: dict, helper_record: Any) -> dict:
    """estimates.M7.subgroup_value_parity becomes the helper's own rows.

    Only when the recorded M7 is one of the helper's recorded calls (its policy
    value and both constant-rule values agree to 1e-9). Then:

    * estimates.M7.n is the number of rows that call was given (the count the
      policy value was computed on); a different recorded n is kept as
      n_analyst;
    * when the call's rows can produce the table they replace the mapping the
      analysis code wrote, which is kept as subgroup_value_parity_analyst, and
      the call's note replaces the code's note (kept as
      subgroup_value_parity_note_analyst). A key ending in _analyst is
      superseded: no number list reads it.

    * when the call formed no usable row, the mapping the analysis code wrote
      is withheld: kept as subgroup_value_parity_analyst, the mapping left
      empty, and subgroup_value_parity_withheld says why. The evaluation's own
      scores are the only source of its subgroup policy values.

    Never invents. Without a record or a matching call the mapping stays as
    the analysis code wrote it, the display check reports it as before, and
    every mark an earlier adoption left is removed, so no mark says the helper
    wrote rows it did not write. A mapping that was withheld stays withheld:
    a record that is gone later does not make the rows policy values.
    Idempotent.
    """
    import copy

    estimates = results.get("estimates") if isinstance(results, dict) else None
    m7 = estimates.get("M7") if isinstance(estimates, dict) else None
    if not isinstance(m7, dict):
        return results
    call = _helper_call_for(m7, helper_record)
    if call is None:
        if m7.get(HELPER_WITHHELD_KEY) and not m7.get("subgroup_value_parity"):
            return results
        for key in HELPER_MARK_KEYS + (
            "n_analyst", HELPER_WITHHELD_KEY, HELPER_INTERVAL_CUT_KEY
        ):
            m7.pop(key, None)
        return results
    # Rewritten below whenever this call's rows are in the mapping.
    m7.pop(HELPER_INTERVAL_CUT_KEY, None)
    rows_given = call.get("n")
    if _finite_number(rows_given) and rows_given > 0 and float(rows_given) == int(rows_given):
        recorded_n = m7.get("n")
        if recorded_n != int(rows_given):
            if recorded_n is not None:
                m7["n_analyst"] = recorded_n
            m7["n"] = int(rows_given)
    rows = call.get("subgroup_value_parity")
    if subgroup_value_parity_problems(rows):
        # The recorded M7 is this helper call, and the call formed no usable
        # row. Rows from any other computation are not this evaluation's
        # policy values (round 95's ho_itr table printed subgroup means of
        # effect scores, .07 to .31, beside an overall value of .96), so they
        # are withheld: kept for audit, out of the mapping the table reads.
        # The mapping is then empty, the structure check reports it, and the
        # required subgroup table is missing, as it is whenever the analysis
        # recorded no rows.
        adopted_before = m7.pop("subgroup_value_parity_source", None)
        current = m7.get("subgroup_value_parity")
        if isinstance(current, dict) and current:
            # After an adoption the mapping holds an earlier call's rows and
            # the audit copy the code's: that copy and the code's note stay.
            if not (adopted_before and "subgroup_value_parity_analyst" in m7):
                m7["subgroup_value_parity_analyst"] = copy.deepcopy(current)
            if adopted_before and "subgroup_value_parity_note_analyst" in m7:
                m7["subgroup_value_parity_note"] = m7.pop("subgroup_value_parity_note_analyst")
            m7["subgroup_value_parity"] = {}
            m7[HELPER_WITHHELD_KEY] = HELPER_WITHHELD_REASON
        elif not m7.get(HELPER_WITHHELD_KEY):
            for key in HELPER_MARK_KEYS:
                m7.pop(key, None)
        return results
    withheld = m7.pop(HELPER_WITHHELD_KEY, None)
    current = m7.get("subgroup_value_parity")
    if current != rows:
        # Whatever is there and is not the helper's rows was written by the
        # analysis code since the last adoption: that is the audit copy. An
        # empty mapping left by a withholding is not: its audit copy stays.
        if not (withheld and not current and "subgroup_value_parity_analyst" in m7):
            m7["subgroup_value_parity_analyst"] = copy.deepcopy(current)
        m7["subgroup_value_parity"] = copy.deepcopy(rows)
    else:
        m7.setdefault("subgroup_value_parity_analyst", None)
    note = call.get("subgroup_note")
    note = note if isinstance(note, str) and note.strip() else None
    current_note = m7.get("subgroup_value_parity_note")
    if current_note != note:
        m7["subgroup_value_parity_note_analyst"] = current_note
        m7["subgroup_value_parity_note"] = note
    else:
        m7.setdefault("subgroup_value_parity_note_analyst", None)
    m7["subgroup_value_parity_source"] = HELPER_SUBGROUP_SOURCE
    cut = _interval_cut_levels(call.get("subgroup_levels_interval_truncated"), rows)
    if cut:
        m7[HELPER_INTERVAL_CUT_KEY] = cut
    m7.pop("subgroup_value_parity_problems", None)
    return results


def _interval_cut_levels(recorded: Any, rows: Any) -> dict:
    """The helper's list of cut intervals, kept to the rows the mapping holds.

    attribute -> sorted level names. A name that is not a row of the mapping,
    or anything that is not a name, is left out; an attribute with none left
    is left out.
    """
    cut: dict = {}
    if not isinstance(recorded, Mapping) or not isinstance(rows, Mapping):
        return cut
    for attribute in sorted(str(name) for name in recorded if isinstance(name, str)):
        levels = recorded.get(attribute)
        held = rows.get(attribute)
        if not isinstance(levels, (list, tuple)) or not isinstance(held, Mapping):
            continue
        names = sorted({level for level in levels if isinstance(level, str) and level in held})
        if names:
            cut[attribute] = names
    return cut


#: The fix trial (2026-11-13, after run 10): which n of the policy-value record
#: is the evaluation's own.
def helper_rows_confirmed(results: Any) -> bool:
    """Whether estimates.M7.n is the policy-value evaluation's own count of its rows.

    adopt_helper_subgroup_values writes estimates.M7.n from the evaluation's
    record of the call whose three values are the recorded M7's and, when it
    puts that call's subgroup rows into the result, marks their source in the
    same step. It removes the mark whenever no call matches. So the mark says
    that this record is one of the evaluation's calls now. The other mark it
    can leave, the reason rows were withheld, stays on purpose after its call
    is gone and is not read here: a result that has only that one, or
    neither, holds an n this function does not vouch for.
    """
    estimates = results.get("estimates") if isinstance(results, Mapping) else None
    m7 = estimates.get("M7") if isinstance(estimates, Mapping) else None
    if not isinstance(m7, Mapping):
        return False
    return m7.get("subgroup_value_parity_source") == HELPER_SUBGROUP_SOURCE


#: The fix of 2026-11-17: the E-value of a treatment-rule run. The analysis
#: engine computes the E-value of a causal_soo run itself; in a causal_itr run
#: the analysis code's own figure stood unchecked. In dev round 103 that code
#: computed it once from the comparator's ATT with the overall outcome rate as
#: the baseline, and once from the policy-value gain, which gave 1.00 and was
#: printed beside an ATT whose interval excludes zero. Where the run records
#: the comparator's regression-adjusted ATT with its interval, the key now
#: holds the E-value of that ATT, computed by the host with the engine's own
#: function from the helper's record of that call; or, without that record,
#: the analysis code's pair if the interval allows it and nothing if it does
#: not. In a run that records no such ATT the pair is checked only on what
#: holds of any pair of E-values, and stands if it passes.
ITR_TASK_TYPE = "causal_itr"
ATT_RECORD_FILE = "regression_adjustment_att_record.json"
ATT_RECORD_SCHEMA = "regression_adjustment_att_record/1"
ATT_FIT_KEYS: tuple[str, ...] = ("att", "ci_lower", "ci_upper")
#: A recorded comparator estimate is one of the helper's calls when its ATT
#: and both interval ends agree with the call's to this (analysis code that
#: rounds to six decimals still matches; another fit does not).
ATT_FIT_TOLERANCE = 1e-6
E_VALUE_SOURCE_KEY = "e_value_source"
#: Plain words, in a paper's own vocabulary: the Writer reads them and may
#: repeat them, and the falsifier's view of results.json carries them. None
#: of them is on the jargon list (src.jargon; "the pipeline" is).
E_VALUE_SOURCE_HOST = (
    "the E-value of the regression-adjusted contrast (the comparator's ATT), "
    "computed from that estimate, its confidence interval and the treated "
    "group's observed outcome in the same sample"
)
E_VALUE_SOURCE_WITHHELD = (
    "no E-value is reported: the recorded figure is not consistent with the "
    "confidence interval of the regression-adjusted contrast ("
)
E_VALUE_SOURCE_WITHHELD_END = ")"
#: For a run that records no comparator ATT with an interval: the pair is
#: refused on what holds of any pair of E-values.
E_VALUE_SOURCE_NOT_A_PAIR = (
    "no E-value is reported: the recorded pair is not a possible pair of "
    "E-values ("
)


def read_att_record(output_dir: Any) -> dict | None:
    """The run folder's record of the ATT helper's calls, or None when absent or unreadable."""
    import json
    import os

    if not isinstance(output_dir, (str, os.PathLike)) or not str(output_dir):
        return None
    path = os.path.join(str(output_dir), ATT_RECORD_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != ATT_RECORD_SCHEMA:
        return None
    return record


def _att_call_for(estimate: Mapping, att_record: Any) -> dict | None:
    """The newest recorded helper call whose ATT and interval are the recorded estimate's."""
    calls = att_record.get("calls") if isinstance(att_record, Mapping) else None
    if not isinstance(calls, list):
        return None
    found: dict | None = None
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        if all(
            _finite_number(estimate.get(key)) and _finite_number(call.get(key))
            and abs(float(estimate[key]) - float(call[key])) <= ATT_FIT_TOLERANCE
            for key in ATT_FIT_KEYS
        ):
            found = dict(call)
    return found


def e_value_contradiction(point: Any, bound: Any, ci_lower: Any, ci_upper: Any) -> str:
    """Why this E-value pair cannot describe an estimate with this interval ('' when it can).

    An E-value is at least 1, and the interval's is never above the
    estimate's: those two hold of any pair, with or without an interval to
    check against (ci_lower and ci_upper may be None). The interval's E-value
    is 1 exactly when the interval includes no effect. Nothing recorded
    contradicts nothing.
    """
    has_point, has_bound = _finite_number(point), _finite_number(bound)
    if not has_point and not has_bound:
        return ""
    if (has_point and float(point) < 1.0) or (has_bound and float(bound) < 1.0):
        return "an E-value is never below 1"
    if _finite_number(ci_lower) and _finite_number(ci_upper):
        excludes_no_effect = float(ci_lower) > 0.0 or float(ci_upper) < 0.0
        if excludes_no_effect:
            if has_point and float(point) <= 1.0:
                return "an E-value of 1 for an estimate whose interval excludes no effect"
            if has_bound and float(bound) <= 1.0:
                return "an interval E-value of 1 for an interval that excludes no effect"
        elif has_bound and float(bound) > 1.0:
            return "an interval E-value above 1 for an interval that includes no effect"
    if has_point and has_bound and float(bound) > float(point) + 1e-9:
        return "an interval E-value above the estimate's own"
    return ""


def _host_e_value(att: float, ci_lower: float, ci_upper: float, call: Mapping) -> dict | None:
    """The engine's E-values for this ATT, with the baseline from the helper's call; None when it has none."""
    if call.get("outcome_binary") is True:
        treated_mean = call.get("treated_outcome_mean")
        if not _finite_number(treated_mean):
            return None
        # The treated group's risk without treatment, as the engine takes it for an ATT.
        baseline = float(treated_mean) - att
        if not 0.0 < baseline < 1.0:
            return None
        binary = True
    elif call.get("outcome_binary") is False:
        baseline = call.get("outcome_sd")
        if not _finite_number(baseline) or float(baseline) <= 0.0:
            return None
        baseline, binary = float(baseline), False
    else:
        return None
    try:
        from src.analysis_engine import e_values
        computed = e_values(att, ci_lower, ci_upper, outcome_binary=binary, baseline=baseline)
    except Exception:  # noqa: BLE001 - no figure of the host's own, then
        return None
    if not (_finite_number(computed.get("e_value_point")) and _finite_number(computed.get("e_value_ci"))):
        return None
    if e_value_contradiction(computed["e_value_point"], computed["e_value_ci"], ci_lower, ci_upper):
        return None
    return computed


def ensure_comparator_e_value(
    results: dict, spec: Mapping | None = None, output_dir: Any = None
) -> dict:
    """results.sensitivity.e_value_* of a treatment-rule run: the host's own, or none that contradicts.

    Only for a spec whose task type is causal_itr. Where the run records the
    comparator's regression-adjusted ATT (estimates.<comparator_method> with
    att, ci_lower and ci_upper):

    * When the run folder's record of the ATT helper holds that estimate's
      call, the E-value is computed by the engine's function from the
      estimate, its interval and the call's baseline, and replaces what the
      analysis code recorded (kept as e_value_analyst, which no number list
      reads). e_value_scale and e_value_source say what it is.
    * Otherwise the recorded pair is checked against the estimate's interval
      (e_value_contradiction). A pair that cannot describe it is withheld:
      both keys become None, the pair is kept as e_value_analyst and
      e_value_source says why. A pair that can is left as it is.

    Where the run records no such estimate, the pair is checked on what holds
    of any pair of E-values (none below 1; the interval's never above the
    estimate's) and withheld if it fails; otherwise it is left.

    Idempotent. Never invents a number: without the helper's baseline the host
    computes nothing.
    """
    if not isinstance(results, dict) or not isinstance(spec, Mapping):
        return results
    if str(spec.get("task_type") or "") != ITR_TASK_TYPE:
        return results
    estimates = results.get("estimates")
    comparator = str(spec.get("comparator_method") or "M1")
    estimate = estimates.get(comparator) if isinstance(estimates, dict) else None
    has_interval = isinstance(estimate, dict) and all(_finite_number(estimate.get(key)) for key in ATT_FIT_KEYS)
    sensitivity = results.get("sensitivity")
    if sensitivity is not None and not isinstance(sensitivity, dict):
        return results
    held = {
        "e_value_point": (sensitivity or {}).get("e_value_point"),
        "e_value_ci": (sensitivity or {}).get("e_value_ci"),
    }
    computed = None
    if has_interval:
        att, ci_lower, ci_upper = (float(estimate[key]) for key in ATT_FIT_KEYS)
        call = _att_call_for(estimate, read_att_record(output_dir)) if output_dir is not None else None
        computed = _host_e_value(att, ci_lower, ci_upper, call) if call is not None else None
    if computed is not None:
        pair = {"e_value_point": computed["e_value_point"], "e_value_ci": computed["e_value_ci"]}
        scale, source = computed.get("scale"), E_VALUE_SOURCE_HOST
    elif has_interval:
        reason = e_value_contradiction(held["e_value_point"], held["e_value_ci"], ci_lower, ci_upper)
        if not reason:
            return results
        pair = {"e_value_point": None, "e_value_ci": None}
        scale, source = None, E_VALUE_SOURCE_WITHHELD + reason + E_VALUE_SOURCE_WITHHELD_END
    else:
        # No comparator ATT with an interval (2026-11-17, after the replay on the 26 recorded
        # treatment-rule runs: 7 have none, and round 96's x1mtheff_itr holds an interval E-value
        # above the estimate's). What holds of any pair is still checked.
        reason = e_value_contradiction(held["e_value_point"], held["e_value_ci"], None, None)
        if not reason:
            return results
        pair = {"e_value_point": None, "e_value_ci": None}
        scale, source = None, E_VALUE_SOURCE_NOT_A_PAIR + reason + E_VALUE_SOURCE_WITHHELD_END
    if sensitivity is None:
        sensitivity = {}
        results["sensitivity"] = sensitivity
    analyst_wrote_it = any(value is not None for value in held.values()) and held != pair
    if analyst_wrote_it or "e_value_analyst" not in sensitivity:
        sensitivity["e_value_analyst"] = held
    sensitivity["e_value_point"] = pair["e_value_point"]
    sensitivity["e_value_ci"] = pair["e_value_ci"]
    sensitivity["e_value_scale"] = scale
    sensitivity[E_VALUE_SOURCE_KEY] = source
    return results


def ensure_itr_contract(
    results: dict, spec: Mapping | None = None, output_dir: Any = None
) -> dict:
    """The contract seam: primary-analysis keys and value gain now, structure recorded.

    With the run folder (output_dir) the helper's own subgroup rows are put
    into the result first (adopt_helper_subgroup_values). A degenerate rule's
    treated share is taken from the helper's own message
    (ensure_degenerate_rule_share).
    """
    results = ensure_primary_analysis_keys(results)
    results = ensure_degenerate_rule_share(results)
    results = _contract_m7_value_gain(results, spec)
    results = ensure_itr_display_status(results, spec)
    if output_dir is not None and isinstance(results, dict):
        results = adopt_helper_subgroup_values(results, read_helper_record(output_dir))
    results = ensure_comparator_e_value(results, spec, output_dir)
    estimates = results.get("estimates") if isinstance(results, dict) else None
    if isinstance(estimates, dict):
        m7 = estimates.get("M7")
        if isinstance(m7, dict) and "subgroup_value_parity" in m7:
            problems = subgroup_value_parity_problems(
                m7.get("subgroup_value_parity")
            )
            if problems:
                # Record the structure verdict on the record (never invent
                # rows); the display availability reports the same predicate.
                if m7.get(HELPER_WITHHELD_KEY) and not m7.get("subgroup_value_parity"):
                    problems = [HELPER_WITHHELD_PROBLEM]
                m7["subgroup_value_parity_problems"] = problems
    return results
