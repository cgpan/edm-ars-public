"""One keyed participant-flow table per run (Phase 1e section 6.2).

Why this module exists
----------------------
The Phase 1d rev2 ITR paper shipped four sample denominators that did not
reconcile: 17,335 analytic, 11,114 + 2,811 = 13,925 split, 12,910 rule
sample, 2,811 test (LSAR triage H1). It also printed "2,626 training rows
and 784 test rows dropped for missing treatment" although the analytic
sample was already defined on a non-missing outcome, and "9,333 students, or
0.72 of the evaluation sample" where the evaluation sample's n appeared
nowhere. A reader cannot reconstruct the sample from the paper, and a
Writer cannot be held to a denominator it was never given.

This module derives ONE participant-flow record from the run's own artifacts
(no model, no file I/O) with the fixed stage sequence

    extract -> outcome observed -> treatment observed -> covariates complete
            -> trimmed -> train/test split or folds -> evaluated

and exposes:

* build_participant_flow(data_report, results, spec=..., task_type=...)
  -> the flow record: one entry per stage, each with the count and where it
  came from, plus the flat "keys" mapping the Writer/numbers layer may
  print (every n in the manuscript must be one of these keys), a
  machine-readable "denominators" list and an "analysis_samples" block
  for per-analysis n that legitimately differ (FIML vs listwise, ...);
* check_flow(flow) -> deterministic invariant findings. The stages must
  add up: nested counts are non-increasing in the declared order, the split
  sums to its parent, the evaluated sample cannot exceed the split or the
  trimmed sample, and a share of a stated denominator must compute back to
  the key it claims to divide by;
* flow_keys(flow) / render_flow_table(flow) -> the Writer contract and a
  compact writer-facing table.

A finding is a *fact about the numbers*, not an opinion, so the gate track
may make selected codes fail-closed. This module does not edit release.py.
When a stage genuinely was not recorded (for example a complete-case
restriction that collapses outcome/treatment/covariate dropping into one
step), the stage says so and check_flow reports the gap instead of inventing
a number.
"""
from __future__ import annotations

import math
from typing import Any, Optional

from src import dataset_texts, registry_resolver
from collections.abc import Iterable

#: The fixed stage order. A "split" stage is either a holdout (train/test) or
#: a fold count; psychometric runs have neither and mark the stage
#: not applicable.
STAGE_ORDER: tuple[str, ...] = (
    "extract",
    "outcome_observed",
    "treatment_observed",
    "covariates_complete",
    "trimmed",
    "split",
    "evaluated",
)

STAGE_LABELS: dict[str, str] = {
    "extract": "Extracted records",
    "outcome_observed": "Outcome observed",
    "treatment_observed": "Treatment observed",
    "covariates_complete": "Covariates complete",
    "trimmed": "Positivity-trimmed",
    "split": "Train/test split or folds",
    "evaluated": "Evaluated sample",
}

#: Tasks where no treatment variable exists.
_NO_TREATMENT_TASKS = {"prediction", "psychometrics"}
#: Tasks where the analysis sample is the data_report.analytic_n by design.
#: "causal" is the generic fallback when the artifact does not name the task.
_OUTCOME_DRIVEN_TASKS = {
    "prediction",
    "causal",
    "causal_soo",
    "causal_itr",
    "causal_did",
}

#: Finding codes and severity. The gate track decides fail-closed; these are
#: the defaults used by check_flow.
FLOW_SEVERITY: dict[str, str] = {
    "FLOW_STAGE_MISSING": "major",
    "FLOW_STAGE_INCREASED": "major",
    "FLOW_SPLIT_SUM_MISMATCH": "critical",
    "FLOW_EVALUATED_EXCEEDS_SPLIT": "major",
    "FLOW_EVALUATED_EXCEEDS_PARENT": "major",
    "FLOW_DENOMINATOR_MISMATCH": "critical",
    "FLOW_NEGATIVE_COUNT": "critical",
    "FLOW_STAGE_NOT_APPLICABLE": "info",
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _trav(node: Any, path: str) -> Any:
    """Read a dotted path, returning None when any step is absent."""
    current: Any = node
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _as_int(value: Any) -> Optional[int]:
    """An integer count, or None. Floats equal to an integer are accepted."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or number in (float("inf"), float("-inf")):
        return None
    if abs(number - round(number)) > 1e-9:
        return None
    return round(number)


def _first_int(
    sources: Iterable[tuple[str, Any]]
) -> tuple[Optional[int], Optional[str]]:
    """First integer in (source label, value) order, with its source label."""
    for label, value in sources:
        number = _as_int(value)
        if number is not None:
            return number, label
    return None, None


def _task_type(
    data_report: dict[str, Any],
    results: dict[str, Any],
    spec: Optional[dict[str, Any]],
    explicit: Optional[str],
) -> str:
    for candidate in (
        explicit,
        (spec or {}).get("task_type"),
        data_report.get("task_type"),
        results.get("task_type"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    # Fall back to the artifact shape: a policy-value estimand is ITR, a
    # treatment column with an average-effect estimand is a causal contrast.
    estimand = str(
        results.get("estimand")
        or data_report.get("target_estimand")
        or ""
    ).lower()
    if "policy" in estimand:
        return "causal_itr"
    if data_report.get("treatment_variable") or results.get("estimand"):
        return "causal"
    if data_report.get("item_columns") or data_report.get("scale_name"):
        return "psychometrics"
    return "prediction"


def _complete_case(data_report: dict[str, Any]) -> bool:
    """True when the analytic sample is a complete-case restriction."""
    summary = data_report.get("missingness_summary") or {}
    if not isinstance(summary, dict):
        return False
    for item in summary.values():
        if not isinstance(item, dict):
            continue
        method = str(item.get("imputation_method") or "").lower()
        if "complete-case" in method or "complete case" in method:
            return True
    return False


def _imputed_variables(data_report: dict[str, Any]) -> list[str]:
    summary = data_report.get("missingness_summary") or {}
    out: list[str] = []
    if not isinstance(summary, dict):
        return out
    for name, item in summary.items():
        if not isinstance(item, dict):
            continue
        method = str(item.get("imputation_method") or "").lower()
        if method and "none" not in method and "by_design" not in method:
            out.append(str(name))
    return sorted(out)


def _stage(
    n: Optional[int],
    *,
    source: str,
    dropped: Optional[int] = None,
    applicable: bool = True,
    note: str = "",
    **extra: Any,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "n": n,
        "applicable": bool(applicable),
        "source": source,
    }
    if dropped is not None:
        entry["dropped"] = int(dropped)
    if note:
        entry["note"] = note
    for key, value in extra.items():
        if value is not None:
            entry[key] = value
    return entry


def _share_denominator(
    results: dict[str, Any],
    n_key_paths: tuple[str, ...],
    share_key_paths: tuple[str, ...],
    label: str,
) -> Optional[dict[str, Any]]:
    """Recover the denominator behind a reported share.

    A count divided by a share is the denominator the author actually used.
    This is how the ITR paper's 9,333 / 0.7229 = 12,910 was exposed: the
    printed share did not divide by any stated n.
    """
    numerator = None
    numerator_path = None
    for path in n_key_paths:
        numerator = _as_int(_trav(results, path))
        if numerator is not None:
            numerator_path = path
            break
    share = None
    share_path = None
    for path in share_key_paths:
        value = _trav(results, path)
        try:
            candidate = float(value)
        except (TypeError, ValueError):
            continue
        if 0.0 < candidate <= 1.0:
            share = candidate
            share_path = path
            break
    if numerator is None or share is None:
        return None
    denominator = numerator / share
    return {
        "label": label,
        "numerator": numerator,
        "numerator_key": numerator_path,
        "share": share,
        "share_key": share_path,
        "denominator": round(denominator),
        "denominator_exact": denominator,
        "matches": None,  # filled by _verify_denominators
    }


#: The fix trial (2026-11-13, after run 10). The evaluated stage of a
#: treatment-rule run when the policy-value evaluation recorded a number of
#: rows that is not the trimmed analysis sample's: the stage then holds that
#: number, and these two texts say so. Plain words: the Writer reads them.
POLICY_VALUE_ROWS_KIND = "policy_value_rows"
POLICY_VALUE_ROWS_SOURCE = (
    "results.estimates.M7.n (the number of rows in the policy-value "
    "evaluation's own record of its call; this is not the positivity-trimmed "
    "analysis sample)"
)


def _policy_value_rows(results: dict[str, Any]) -> Optional[int]:
    """The policy-value evaluation's own count of its rows, else None.

    estimates.M7.n, only when the rule contract took it from the evaluation's
    record of its call (src.itr_contract.helper_rows_confirmed) and it is a
    positive whole number. An n the analysis code wrote on its own is an
    agent's number: the stage does not take it for a fact. A bool, a
    fraction, a text and a number below 1 are not a count of rows.
    """
    from src.itr_contract import helper_rows_confirmed

    if not helper_rows_confirmed(results):
        return None
    value = _trav(results, "estimates.M7.n")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)) or value < 1 or float(value) != int(value):
        return None
    return int(value)


# ---------------------------------------------------------------------------
# stage derivations
# ---------------------------------------------------------------------------


def _derive_extract(
    data_report: dict[str, Any],
    results: dict[str, Any],
    host: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if host is not None and host.get("n_rows") is not None:
        # Batch 30: the host wrote the extract and knows its size; the Data
        # Engineer's own figure is not preferred to it.
        return _stage(host["n_rows"], source=HOST_COUNT_SOURCE)
    n, source = _first_int(
        [
            ("data_report.original_n", data_report.get("original_n")),
            ("data_report.n_original", data_report.get("n_original")),
            ("data_report.dataset_n", data_report.get("dataset_n")),
            ("results.n_original", _trav(results, "n_original")),
        ]
    )
    return _stage(n, source=source or "not recorded")


#: Phase 1j batch 30. The source of a stage whose count is the host's own,
#: taken from its extraction before any generated code ran.
HOST_COUNT_SOURCE = "the host's count from the extraction (data_manifest.json, treatment_facts)"


def host_counts(host: Any) -> Optional[dict[str, Any]]:
    """The host's count of who has an outcome and a treatment value, for the flow.

    None unless the host could count (src.treatment_facts.compute). The
    reasons for "no treatment value" are merged by their words: two reserved
    codes with the same words in the registry are one reason for a reader.
    """
    if not isinstance(host, dict) or not host.get("countable"):
        return None
    n_outcome = _as_int(host.get("n_with_outcome"))
    n_value = _as_int(host.get("n_with_outcome_and_treatment_value"))
    if n_outcome is None or n_value is None or n_value > n_outcome:
        return None
    merged: dict[str, int] = {}
    for entry in host.get("no_treatment_value_by_reason") or []:
        if not isinstance(entry, dict):
            continue
        count = _as_int(entry.get("n"))
        if not count:
            continue
        code = entry.get("code")
        words = str(entry.get("label") or "").strip() or (
            "no value in the data file" if code is None else "reserved code " + str(code)
        )
        merged[words] = merged.get(words, 0) + count
    reasons = [
        {"reason": words, "n": count}
        for words, count in sorted(merged.items(), key=lambda item: (-item[1], item[0]))
    ]
    if sum(item["n"] for item in reasons) != n_outcome - n_value:
        reasons = []
    return {
        "n_rows": _as_int(host.get("n_rows")),
        "n_outcome": n_outcome,
        "n_value": n_value,
        "n_none": n_outcome - n_value,
        "reasons": reasons,
    }


def _derive_outcome_observed(
    data_report: dict[str, Any],
    results: dict[str, Any],
    task_type: str,
    host: Optional[dict[str, Any]] = None,
    extract_n: Optional[int] = None,
) -> dict[str, Any]:
    if host is not None:
        # Batch 30: the students with an observed outcome, as the host
        # counted them. Without it this stage held the Data Engineer's
        # analytic n, which from this batch is the treatment stage's count.
        whole = extract_n if extract_n is not None else host.get("n_rows")
        dropped = whole - host["n_outcome"] if whole is not None and whole >= host["n_outcome"] else None
        return _stage(host["n_outcome"], source=HOST_COUNT_SOURCE, dropped=dropped)
    n, source = _first_int(
        [
            ("data_report.outcome_observed_n", data_report.get("outcome_observed_n")),
            ("data_report.n_outcome_observed", data_report.get("n_outcome_observed")),
            ("results.n_outcome_observed", _trav(results, "n_outcome_observed")),
        ]
    )
    if n is not None:
        return _stage(n, source=source or "recorded")
    if task_type not in _OUTCOME_DRIVEN_TASKS:
        return _stage(
            None,
            source="not applicable",
            applicable=False,
            note="no outcome variable in a measurement study",
        )
    analytic_n = _as_int(data_report.get("analytic_n"))
    if analytic_n is None:
        return _stage(None, source="not recorded")
    if _complete_case(data_report):
        # The report collapses outcome/treatment/covariate selection into one
        # complete-case restriction; it does not record how many rows had the
        # outcome observed. Do not invent that number.
        return _stage(
            None,
            source="not recorded (complete-case restriction)",
            note=(
                "the analytic sample is a complete-case restriction; the report "
                "does not separate outcome, treatment and covariate dropping"
            ),
        )
    dropped = None
    original_n = _as_int(data_report.get("original_n"))
    if original_n is not None and analytic_n <= original_n:
        dropped = original_n - analytic_n
    return _stage(
        analytic_n,
        source="data_report.analytic_n (defined on a non-missing outcome)",
        dropped=dropped,
        note=ANALYTIC_N_STAGE_NOTE,
    )


#: The fix trial (2026-11-15). The note of the outcome stage when no outcome
#: count is recorded and the stage holds the Data Engineer's analytic n. It
#: read "the DataEngineer's analytic_n drops rows with a missing outcome before
#: any other selection; no finer outcome-drop key is recorded", beside a
#: dropped count that is the whole of what data preparation left out. Dev
#: round 102's x1mtheff_itr: dropped 9,578, of which 6,168 rows have an empty
#: outcome by the host's own count. The Writer is shown the record 14 times in
#: one prompt, and the paper said "the remaining students are lost to Wave-4
#: unit non-response and are excluded before any other selection", against
#: two notes of the key table that said the opposite. The note now says what
#: this stage's record knows, in the words of those two notes
#: (src.fact_position._flow_stage_note), and no more: other keys of the run
#: can hold what it lacks (the data report's counts of the outcome's values,
#: a count of rows dropped for a missing treatment), so it does not say that
#: no key separates the reasons. No number and no source changes.
ANALYTIC_N_STAGE_NOTE = (
    "this stage holds the DataEngineer's analytic_n, which is what data "
    "preparation kept; any row it left out lacks the outcome or was left out "
    "for another reason, and this stage's record does not separate the reasons"
)


def _derive_treatment_observed(
    data_report: dict[str, Any],
    results: dict[str, Any],
    task_type: str,
    parent_n: Optional[int],
    host: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if task_type in _NO_TREATMENT_TASKS:
        return _stage(
            None,
            source="not applicable",
            applicable=False,
            note="no treatment variable",
        )
    if host is not None:
        # Batch 30: the students with an outcome who have a treatment value,
        # as the host counted them, and why the others have none. The data
        # stage's files were held to this count before the analysis ran.
        return _stage(
            host["n_value"],
            source=HOST_COUNT_SOURCE,
            dropped=host["n_none"],
            note=(
                "students with an observed outcome and no treatment value are "
                "left out before the treatment is coded"
            ),
            dropped_by_reason=host["reasons"] or None,
        )
    if not (
        task_type.startswith("causal")
        or data_report.get("treatment_variable")
        or _trav(results, "estimand")
    ):
        return _stage(
            None,
            source="not applicable",
            applicable=False,
            note="no treatment variable",
        )
    explicit, source = _first_int(
        [
            ("data_report.treatment_observed_n", data_report.get("treatment_observed_n")),
            ("data_report.n_treatment_observed", data_report.get("n_treatment_observed")),
            ("results.n_treatment_observed", _trav(results, "n_treatment_observed")),
        ]
    )
    handling = data_report.get("treatment_missing_handling") or {}
    dropped = None
    if isinstance(handling, dict):
        train_drop = _as_int(handling.get("train_rows_dropped_missing_treatment")) or 0
        test_drop = _as_int(handling.get("test_rows_dropped_missing_treatment")) or 0
        if train_drop or test_drop:
            dropped = int(train_drop + test_drop)
    if explicit is not None:
        return _stage(explicit, source=source or "recorded", dropped=dropped)
    if parent_n is not None and dropped is not None:
        return _stage(
            parent_n - dropped,
            source=(
                "outcome_observed - "
                "treatment_missing_handling.train_rows_dropped_missing_treatment "
                "- test_rows_dropped_missing_treatment"
            ),
            dropped=dropped,
            note="rows with a missing treatment dropped before the split",
        )
    analytic_n = _as_int(data_report.get("analytic_n"))
    if analytic_n is not None and _complete_case(data_report):
        return _stage(
            analytic_n,
            source="data_report.analytic_n (complete-case restriction)",
            note=(
                "the complete-case analytic sample already requires a non-missing "
                "treatment; outcome/treatment/covariate dropping is not separated"
            ),
        )
    if analytic_n is not None:
        return _stage(
            analytic_n,
            source="data_report.analytic_n (treatment assumed complete in the "
            "analytic sample; no treatment-drop key recorded)",
        )
    return _stage(None, source="not recorded")


def _derive_covariates_complete(
    data_report: dict[str, Any],
    results: dict[str, Any],
    task_type: str,
    parent_n: Optional[int],
    parent_source: str,
    parent_hosted: bool = False,
    spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    explicit, source = _first_int(
        [
            ("data_report.covariates_complete_n", data_report.get("covariates_complete_n")),
            ("data_report.n_complete_cases", data_report.get("n_complete_cases")),
            ("data_report.n_covariates_complete", data_report.get("n_covariates_complete")),
            ("results.n_covariates_complete", _trav(results, "n_covariates_complete")),
        ]
    )
    if explicit is not None:
        dropped = parent_n - explicit if parent_n is not None else None
        return _stage(explicit, source=source or "recorded", dropped=dropped)
    if task_type == "psychometrics":
        ds_name = (
            (spec or {}).get("dataset")
            or data_report.get("dataset")
            or results.get("dataset")
        )
        if dataset_texts.is_generated(ds_name) or registry_resolver.active() is not None:
            meas = results.get("measurement_results")
            if isinstance(meas, dict):
                blocks: list[dict[str, Any]] = []
                p3 = meas.get("P3_cfa")
                if isinstance(p3, dict):
                    blocks.append(p3)
                p6 = meas.get("P6_invariance")
                if isinstance(p6, dict):
                    for gval in p6.values():
                        if isinstance(gval, dict):
                            blocks.append(gval)
                uses_wlsmv_pairwise = any(
                    str(b.get("missing") or "").strip().lower() == "pairwise"
                    or str(b.get("estimator") or "").strip().upper() == "WLSMV"
                    for b in blocks
                )
                if uses_wlsmv_pairwise:
                    return _stage(
                        None,
                        source="not applicable",
                        applicable=False,
                        note=(
                            "item missingness is handled without imputation "
                            "(pairwise polychoric in WLSMV CFA/invariance; "
                            "native observed-response likelihood in GRM); "
                            "only all-items-missing rows are dropped"
                        ),
                    )
        # Item missingness is modelled (FIML / native NA) rather than dropping
        # rows, so there is no separate covariate-complete stage.
        return _stage(
            None,
            source="not applicable",
            applicable=False,
            note="item missingness is modelled (FIML/native NA); no row drop",
        )
    if _complete_case(data_report):
        analytic_n = _as_int(data_report.get("analytic_n"))
        if (
            analytic_n is not None
            and parent_n is not None
            and parent_hosted
            and analytic_n <= parent_n
        ):
            # Batch 30: the stage before this one holds the host's count of
            # the students with an outcome and a treatment value, so what a
            # complete-case sample leaves out after it is counted: these are
            # students who had both and lacked a covariate.
            return _stage(
                analytic_n,
                source="data_report.analytic_n (complete-case restriction)",
                dropped=parent_n - analytic_n,
                note=(
                    "complete-case analytic sample; the students left out at this "
                    "stage had an outcome and a treatment value by the host's count"
                ),
            )
        if analytic_n is not None:
            return _stage(
                analytic_n,
                source="data_report.analytic_n (complete-case restriction)",
                note=(
                    "complete-case analytic sample; outcome/treatment/covariate "
                    "dropping is not separated"
                ),
            )
    raw_dropped = _as_int(data_report.get("rows_dropped_missing_covariates"))
    if parent_n is not None and raw_dropped is not None:
        return _stage(
            parent_n - raw_dropped,
            source="parent - data_report.rows_dropped_missing_covariates",
            dropped=raw_dropped,
        )
    if parent_n is not None:
        imputed = _imputed_variables(data_report)
        return _stage(
            parent_n,
            source=f"unchanged from {parent_source or 'the previous stage'}",
            dropped=0,
            imputed=imputed or None,
            note=(
                "rows are retained and covariates imputed; no covariate-complete "
                "row drop is recorded"
            ),
        )
    return _stage(None, source="not recorded")


def _engine_population(results: dict[str, Any]) -> dict[str, Any] | None:
    """The analysis engine's population record, when the engine supplied the estimates."""
    engine = _trav(results, "engine")
    if not isinstance(engine, dict) or engine.get("status") != "ok":
        return None
    population = engine.get("population")
    if not isinstance(population, dict) or _as_int(population.get("n")) is None:
        return None
    return population


def _derive_trimmed(
    results: dict[str, Any],
    parent_n: Optional[int],
    parent_source: str,
) -> dict[str, Any]:
    # Phase 1j WP5: when the analysis engine supplied the estimates, the
    # trimmed sample is the engine's population (every method's n), not the
    # positivity record's counts (the Q46 guard measures the training split).
    population = _engine_population(results)
    if population is not None:
        n = _as_int(population.get("n"))
        n_input = _as_int(population.get("n_input"))
        by_rule = _as_int(population.get("n_dropped"))
        scores = _trav(results, "propensity_scores")
        return _stage(
            n,
            source="results.engine.population.n",
            dropped=(parent_n - n) if parent_n is not None and n is not None else by_rule,
            note=(
                "the analysis engine's population: " + str(population.get("rule") or "recorded rule")
                + "; " + str(n_input) + " students with complete treatment, outcome and covariates, of whom "
                + str(by_rule) + " were dropped by the rule"
            ),
            trim_thresholds=scores.get("trim_thresholds") if isinstance(scores, dict) else None,
            decision="engine",
        )
    positivity = _trav(results, "positivity_diagnostics")
    if not isinstance(positivity, dict):
        positivity = {}
    n_trimmed = _as_int(positivity.get("n_trimmed"))
    n_after = _as_int(positivity.get("n_after_trim"))
    if n_after is None:
        n_after, after_source = _first_int(
            [
                ("results.positivity_diagnostics.n_after_trim", positivity.get("n_after_trim")),
                ("results.n_after_trim", _trav(results, "n_after_trim")),
            ]
        )
    else:
        after_source = "results.positivity_diagnostics.n_after_trim"
    if n_trimmed is not None and parent_n is not None:
        return _stage(
            parent_n - n_trimmed,
            source="parent - results.positivity_diagnostics.n_trimmed",
            dropped=n_trimmed,
            note=(
                "rows outside the propensity-score overlap region (thresholds "
                + str(positivity.get("trim_thresholds") or "not recorded")
                + ") were trimmed"
            ),
            trim_thresholds=positivity.get("trim_thresholds"),
            decision=positivity.get("decision"),
        )
    if n_after is not None:
        dropped = parent_n - n_after if parent_n is not None else None
        return _stage(
            n_after,
            source=after_source or "recorded",
            dropped=dropped,
            note="positivity trimming recorded only as the after-trim count",
            trim_thresholds=positivity.get("trim_thresholds"),
            decision=positivity.get("decision"),
        )
    return _stage(
        parent_n,
        source=f"unchanged from {parent_source or 'the previous stage'}",
        dropped=0,
        applicable=False,
        note="no positivity trimming recorded in results.json",
    )


def _derive_split(
    data_report: dict[str, Any],
    results: dict[str, Any],
    task_type: str,
    parent_n: Optional[int],
) -> dict[str, Any]:
    n_train = _as_int(data_report.get("n_train"))
    n_test = _as_int(data_report.get("n_test"))
    split_info = data_report.get("split_info") or {}
    if n_train is not None and n_test:
        total = int(n_train + n_test)
        entry = _stage(
            total,
            source="data_report.n_train + data_report.n_test",
            kind="holdout",
        )
        entry.update(
            {
                "train": n_train,
                "test": n_test,
                "total": total,
                "method": split_info.get("split_method"),
                "group_aware": split_info.get("group_aware"),
                "n_groups_train": split_info.get("n_groups_train"),
                "n_groups_test": split_info.get("n_groups_test"),
            }
        )
        return entry
    folds = _as_int(_trav(results, "estimates.M7.n_folds")) or _as_int(
        data_report.get("n_folds")
    )
    if folds:
        return _stage(
            parent_n,
            source="fold count recorded; no holdout split",
            applicable=False,
            kind="folds",
            folds=folds,
            note="cross-fitting only; the evaluated sample is the parent sample",
        )
    if n_train is not None and not n_test:
        return _stage(
            n_train,
            source="data_report.n_train; n_test = 0",
            applicable=False,
            kind="none",
            note="no train/test split in measurement mode (n_test = 0)",
        )
    if task_type == "psychometrics":
        return _stage(
            None,
            source="not applicable",
            applicable=False,
            kind="none",
            note="no train/test split in a measurement study",
        )
    return _stage(None, source="not recorded", applicable=False, kind="none")


def _derive_evaluated(
    data_report: dict[str, Any],
    results: dict[str, Any],
    task_type: str,
    split: dict[str, Any],
    trimmed: dict[str, Any],
    covariates: dict[str, Any],
    outcome: dict[str, Any],
) -> dict[str, Any]:
    split_total = _as_int(split.get("total")) or _as_int(split.get("n"))
    split_test = _as_int(split.get("test"))
    trimmed_n = _as_int(trimmed.get("n"))
    covariates_n = _as_int(covariates.get("n"))
    outcome_n = _as_int(outcome.get("n"))
    analysis_samples: dict[str, int] = {}
    evidence: list[str] = []
    n: Optional[int] = None
    source = "not recorded"
    folds = _as_int(split.get("folds"))

    if task_type == "prediction":
        calibration_n = _as_int(_trav(results, "calibration.n"))
        incremental_n = _as_int(_trav(results, "incremental_validity.n_test"))
        candidates = [
            ("results.calibration.n (test partition)", calibration_n),
            ("results.incremental_validity.n_test", incremental_n),
            ("data_report.n_test", split_test),
        ]
        for label, value in candidates:
            if value is not None:
                n, source = value, label
                break
        if incremental_n is not None:
            analysis_samples["incremental_validity"] = incremental_n
        if calibration_n is not None:
            analysis_samples["calibration"] = calibration_n
        evaluated_kind = "test_partition"
    elif task_type.startswith("causal_itr"):
        # The headline policy value is evaluated on the pooled overlap sample
        # (train + test recombined), cross-fitted with K folds.
        n = trimmed_n if trimmed_n is not None else covariates_n
        source = (
            "the positivity-trimmed analysis sample (the sample the policy tree "
            "and the cross-fitted policy value were computed on)"
        )
        if split_test is not None:
            analysis_samples["test_partition"] = split_test
        if split_total is not None and split_total != n:
            evidence.append(
                f"split total {split_total} != trimmed analysis sample {n}: "
                "the split was drawn before trimming"
            )
        evaluated_kind = "overlap_rule_sample"
        # The fix trial (2026-11-13, after run 10): the policy value's own n.
        # The lines above take it that the policy value was computed on the
        # trimmed sample. The record can say otherwise: the rule contract
        # writes estimates.M7.n from the policy-value evaluation's own record
        # of its call whenever the recorded values are that call's, and marks
        # the subgroup rows it takes from that call (only an n beside that
        # mark is read here).
        # In dev round 99 the analysis code gave the evaluation all 17,335
        # rows and the regression comparator the 10,096 trimmed ones; this
        # stage said 10,096 "the sample the policy tree and the cross-fitted
        # policy value were computed on", and the paper said every quantity
        # was of the overlap population. When the two counts differ the stage
        # holds the evaluation's own count and says which it is; when they
        # agree, or the contract matched no call, it is what it was.
        value_n = _policy_value_rows(results)
        if value_n is not None and n is not None and value_n != n:
            evidence.append(
                f"the policy-value evaluation's own record gives {value_n} rows "
                f"(results.estimates.M7.n); the trimmed analysis sample has {n}"
            )
            n = value_n
            source = POLICY_VALUE_ROWS_SOURCE
            evaluated_kind = POLICY_VALUE_ROWS_KIND
    elif task_type.startswith("causal"):
        positive = _trav(results, "positivity_diagnostics")
        population = _engine_population(results)
        if population is not None:
            n, source = _as_int(population.get("n")), "results.engine.population.n"
        elif isinstance(positive, dict):
            n_after = _as_int(positive.get("n_after_trim"))
            if n_after is not None:
                n, source = n_after, "results.positivity_diagnostics.n_after_trim"
        if n is None:
            m1 = _trav(results, "estimates.M1")
            if isinstance(m1, dict):
                treated = _as_int(m1.get("n_treated"))
                control = _as_int(m1.get("n_control"))
                if treated is not None and control is not None:
                    n = treated + control
                    source = "results.estimates.M1.n_treated + n_control"
        if n is None:
            n = trimmed_n if trimmed_n is not None else covariates_n
            source = "the positivity-trimmed analysis sample"
        evaluated_kind = "analysis_sample"
    else:
        # psychometrics: the measurement models use the analytic item matrix;
        # CTT/IRT/DIF listwise samples can legitimately differ and are recorded
        # separately rather than collapsing the flow to one number.
        n = covariates_n or outcome_n
        if n is None:
            n = _as_int(data_report.get("analytic_n"))
        source = "data_report.analytic_n (measurement sample)"
        ctt_persons = _as_int(_trav(results, "measurement_results.P1_ctt.n_persons"))
        ctt_complete = _as_int(_trav(results, "measurement_results.P1_ctt.n_complete"))
        if ctt_persons is not None:
            analysis_samples["P1_ctt_persons"] = ctt_persons
        if ctt_complete is not None:
            analysis_samples["P1_ctt_complete"] = ctt_complete
        dif_groups = _trav(results, "measurement_results.P5_dif")
        if isinstance(dif_groups, dict):
            for group_name, block in dif_groups.items():
                if isinstance(block, dict):
                    dif_n = _as_int(block.get("n"))
                    if dif_n is not None:
                        analysis_samples[f"P5_dif_{group_name}"] = dif_n
        evaluated_kind = "measurement_sample"

    headline_denominator = n
    headline_source = source
    denominators: list[dict[str, Any]] = []
    itr_share = _share_denominator(
        results,
        ("estimates.M6.n_treated_by_rule",),
        ("estimates.M6.share_treated_by_rule",),
        "share of students treated by the learned rule",
    )
    if itr_share is not None:
        itr_share["matches"] = (
            headline_denominator is not None
            and itr_share["denominator"] == headline_denominator
        )
        denominators.append(itr_share)
        analysis_samples["rule_sample"] = itr_share["denominator"]
        evidence.append(
            "M6 n_treated_by_rule / share_treated_by_rule = "
            f"{itr_share['denominator']} (the denominator the printed share used)"
        )

    entry = _stage(n, source=source, kind=evaluated_kind)
    entry.update(
        {
            "headline_denominator": headline_denominator,
            "headline_denominator_source": headline_source,
            "folds": folds,
            "analysis_samples": analysis_samples or None,
            "denominators": denominators or None,
            "evidence": evidence or None,
        }
    )
    return entry


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def build_participant_flow(
    data_report: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    *,
    task_type: Optional[str] = None,
    spec: Optional[dict[str, Any]] = None,
    host_treatment_facts: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the one keyed participant-flow record for a run.

    Args:
        data_report: the run's data_report.json content.
        results: the run's results.json content.
        task_type: optional override; otherwise read from spec/data_report/
            results, then inferred from the artifact shape.
        spec: optional research_spec.json content (only task_type is read).

    Returns:
        A flow record with stages (the fixed stage order), keys (flat
        n-key -> value, the only n the Writer may print), analysis_samples
        (per-analysis n that legitimately differ), denominators and
        task_type. Every count carries its source; a count that was not
        recorded is n: None with applicable: false and a note, never a
        fabricated number.
    """
    data_report = data_report or {}
    results = results or {}
    resolved_task = _task_type(data_report, results, spec, task_type)

    # Batch 30: for a causal run the host has counted, from its own
    # extraction, the students with an outcome and those of them with a
    # treatment value (host_treatment_facts is data_manifest.json's
    # treatment_facts). The extract's size and the two stages take those
    # counts; without them the flow is derived as before.
    host = host_counts(host_treatment_facts)
    extract = _derive_extract(data_report, results, host)
    outcome = _derive_outcome_observed(
        data_report, results, resolved_task, host, _as_int(extract.get("n"))
    )
    treatment = _derive_treatment_observed(
        data_report, results, resolved_task, _as_int(outcome.get("n")), host
    )
    parent_source = ""
    if treatment.get("applicable") and _as_int(treatment.get("n")) is not None:
        parent_n = _as_int(treatment.get("n"))
        parent_source = "treatment_observed"
    else:
        parent_n = _as_int(outcome.get("n"))
        parent_source = "outcome_observed"
    covariates = _derive_covariates_complete(
        data_report,
        results,
        resolved_task,
        parent_n,
        parent_source,
        # True where the stage before holds the host's own count of the
        # students with an outcome and a treatment value.
        parent_hosted=(
            parent_source == "treatment_observed"
            and str(treatment.get("source") or "") == HOST_COUNT_SOURCE
        ),
        spec=spec,
    )
    if covariates.get("applicable") and _as_int(covariates.get("n")) is not None:
        trimmed_parent = _as_int(covariates.get("n"))
        trimmed_parent_source = "covariates_complete"
    else:
        trimmed_parent = parent_n
        trimmed_parent_source = parent_source
    trimmed = _derive_trimmed(results, trimmed_parent, trimmed_parent_source)
    split = _derive_split(data_report, results, resolved_task, trimmed_parent)
    evaluated = _derive_evaluated(
        data_report, results, resolved_task, split, trimmed, covariates, outcome
    )

    stages = {
        "extract": extract,
        "outcome_observed": outcome,
        "treatment_observed": treatment,
        "covariates_complete": covariates,
        "trimmed": trimmed,
        "split": split,
        "evaluated": evaluated,
    }
    flow: dict[str, Any] = {
        "schema": "participant_flow/1",
        "task_type": resolved_task,
        "stages": stages,
        "keys": {},
        "analysis_samples": {},
        "denominators": list(evaluated.get("denominators") or []),
        "sources": _sources(stages),
    }
    flow["keys"] = flow_keys(flow)
    flow["analysis_samples"] = dict(evaluated.get("analysis_samples") or {})
    # The analysis_samples dict is where per-analysis n live; expose them as
    # keys too so the Writer can name the sample it quotes.
    for name, value in flow["analysis_samples"].items():
        flow["keys"][f"participant_flow.analysis_samples.{name}"] = int(value)
    return flow


def _sources(stages: dict[str, Any]) -> dict[str, str]:
    """Human-readable provenance per stage, for the report and the Writer."""
    return {
        stage: str((entry or {}).get("source") or "not recorded")
        for stage, entry in stages.items()
    }


def _stage_value(stage: str, entry: dict[str, Any]) -> Optional[int]:
    """The count that participates in the non-increasing chain."""
    if not isinstance(entry, dict):
        return None
    if stage == "split":
        return _as_int(entry.get("total")) or _as_int(entry.get("n"))
    return _as_int(entry.get("n"))


_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    "extract": ("n",),
    "outcome_observed": ("n", "dropped"),
    "treatment_observed": ("n", "dropped"),
    "covariates_complete": ("n", "dropped"),
    "trimmed": ("n", "dropped"),
    "split": ("n", "train", "test", "total", "folds"),
    "evaluated": ("n", "rule_sample", "test", "headline_denominator", "folds"),
}


def flow_keys(flow: dict[str, Any]) -> dict[str, int]:
    """Flat participant_flow.<stage>.<field> -> int map for numbers.tex.

    Every n the manuscript prints must resolve to one of these keys. Only
    recorded integers appear; a stage that did not apply contributes no key.
    """
    keys: dict[str, int] = {}
    stages = flow.get("stages") or {}
    for stage in STAGE_ORDER:
        entry = stages.get(stage) or {}
        if not isinstance(entry, dict) or not entry.get("applicable", True):
            continue
        for field_name in _KEY_FIELDS.get(stage, ()):  # canonical fields
            value = _as_int(entry.get(field_name))
            if value is not None:
                keys[f"participant_flow.{stage}.{field_name}"] = value
        if stage == "evaluated":
            for analysis_name, value in (entry.get("analysis_samples") or {}).items():
                number = _as_int(value)
                if number is not None:
                    keys[
                        f"participant_flow.evaluated.analysis_samples.{analysis_name}"
                    ] = number
    return keys


def check_flow(flow: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic invariants: the stages must add up.

    Checks, in the declared stage order:
      * a required stage for this task type is missing;
      * nested counts are non-increasing (each applicable stage <= the
        previous applicable stage);
      * a holdout split's train + test equals its recorded total;
      * the evaluated sample is <= the split (and <= the test partition when
        the evaluated sample is the test partition) and <= the trimmed
        analysis sample;
      * every reported share divides by the stated headline denominator.

    Returns a list of finding dicts: {code, severity, message, stages,
    evidence}. An empty list means the flow adds up.
    """
    findings: list[dict[str, Any]] = []
    stages = flow.get("stages") or {}
    if not isinstance(stages, dict) or not stages:
        return [
            {
                "code": "FLOW_STAGE_MISSING",
                "severity": FLOW_SEVERITY["FLOW_STAGE_MISSING"],
                "message": "the participant flow has no stages",
                "stages": [],
                "evidence": {},
            }
        ]

    task_type = str(flow.get("task_type") or "")
    required = {"extract", "evaluated"}
    if task_type in _OUTCOME_DRIVEN_TASKS:
        required.add("outcome_observed")
    if task_type.startswith("causal"):
        required.add("treatment_observed")
    if task_type != "psychometrics":
        required.update({"trimmed", "split"})
    for stage in STAGE_ORDER:
        entry = stages.get(stage) or {}
        if not isinstance(entry, dict):
            continue
        is_required = stage in required
        if not entry.get("applicable", True):
            if is_required and _stage_value(stage, entry) is None:
                findings.append(
                    {
                        "code": "FLOW_STAGE_NOT_APPLICABLE",
                        "severity": FLOW_SEVERITY["FLOW_STAGE_NOT_APPLICABLE"],
                        "message": (
                            f"stage {stage!r} is marked not applicable: "
                            + str(
                                entry.get("note")
                                or entry.get("source")
                                or "no reason recorded"
                            )
                        ),
                        "stages": [stage],
                        "evidence": {"stage": stage, "source": entry.get("source")},
                    }
                )
            continue
        if _stage_value(stage, entry) is None:
            findings.append(
                {
                    "code": "FLOW_STAGE_MISSING",
                    "severity": FLOW_SEVERITY["FLOW_STAGE_MISSING"],
                    "message": (
                        f"stage {stage!r} applies to a {task_type} run but its n "
                        "is not recorded in the run artifacts; the manuscript must "
                        "not print a number for it"
                    ),
                    "stages": [stage],
                    "evidence": {"stage": stage, "source": entry.get("source")},
                }
            )

    # 1) nested counts are non-increasing in the declared order
    previous_stage = None
    previous_n: Optional[int] = None
    for stage in STAGE_ORDER:
        entry = stages.get(stage) or {}
        if not isinstance(entry, dict) or not entry.get("applicable", True):
            continue
        n = _stage_value(stage, entry)
        if n is None:
            continue
        if previous_n is not None and n > previous_n:
            findings.append(
                {
                    "code": "FLOW_STAGE_INCREASED",
                    "severity": FLOW_SEVERITY["FLOW_STAGE_INCREASED"],
                    "message": (
                        f"the participant-flow stages are not nested: {stage} "
                        f"reports n = {n:,} after {previous_stage} reported "
                        f"n = {previous_n:,}. Either the stage order is not the "
                        "analysis order (say so) or one of the counts is wrong."
                    ),
                    "stages": [previous_stage, stage],
                    "evidence": {
                        "parent_stage": previous_stage,
                        "parent_n": previous_n,
                        "child_n": n,
                        "child_source": entry.get("source"),
                        "remedy": (
                            "if the analysis order really is split-then-trim, say so "
                            "in Methods and report the split as drawn from the "
                            "pre-trim sample; do not present the split as a subset "
                            "of the trimmed sample"
                        ),
                    },
                }
            )
        previous_stage, previous_n = stage, n

    # 2) a holdout split sums to its recorded total
    split = stages.get("split") or {}
    if isinstance(split, dict) and split.get("applicable", True):
        train = _as_int(split.get("train"))
        test = _as_int(split.get("test"))
        total = _as_int(split.get("total"))
        if train is not None and test is not None:
            computed = train + test
            if total is None:
                findings.append(
                    {
                        "code": "FLOW_SPLIT_SUM_MISMATCH",
                        "severity": FLOW_SEVERITY["FLOW_SPLIT_SUM_MISMATCH"],
                        "message": (
                            f"the split reports train = {train:,} and test = "
                            f"{test:,} but no total; the split sum {computed:,} "
                            "is not recorded"
                        ),
                        "stages": ["split"],
                        "evidence": {"train": train, "test": test, "total": None},
                    }
                )
            elif computed != total:
                findings.append(
                    {
                        "code": "FLOW_SPLIT_SUM_MISMATCH",
                        "severity": FLOW_SEVERITY["FLOW_SPLIT_SUM_MISMATCH"],
                        "message": (
                            f"the split does not sum: train {train:,} + test "
                            f"{test:,} = {computed:,}, recorded total {total:,}"
                        ),
                        "stages": ["split"],
                        "evidence": {"train": train, "test": test, "total": total},
                    }
                )

    # 3) the evaluated sample cannot exceed its parents
    evaluated = stages.get("evaluated") or {}
    evaluated_n = _as_int(evaluated.get("n")) if isinstance(evaluated, dict) else None
    split_total = (
        _as_int(split.get("total")) or _as_int(split.get("n"))
        if isinstance(split, dict)
        else None
    )
    if evaluated_n is not None and split_total is not None:
        if evaluated_n > split_total:
            findings.append(
                {
                    "code": "FLOW_EVALUATED_EXCEEDS_SPLIT",
                    "severity": FLOW_SEVERITY["FLOW_EVALUATED_EXCEEDS_SPLIT"],
                    "message": (
                        f"the evaluated sample n = {evaluated_n:,} exceeds the "
                        f"split n = {split_total:,}; a model cannot be evaluated "
                        "on more rows than the split supplies"
                    ),
                    "stages": ["split", "evaluated"],
                    "evidence": {"evaluated_n": evaluated_n, "split_n": split_total},
                }
            )
        if (
            str(evaluated.get("kind") or "") == "test_partition"
            and _as_int(split.get("test")) is not None
            and evaluated_n > int(split.get("test"))
        ):
            findings.append(
                {
                    "code": "FLOW_EVALUATED_EXCEEDS_SPLIT",
                    "severity": FLOW_SEVERITY["FLOW_EVALUATED_EXCEEDS_SPLIT"],
                    "message": (
                        f"the evaluated test sample n = {evaluated_n:,} exceeds "
                        f"the test split n = {int(split.get('test')):,}"
                    ),
                    "stages": ["split", "evaluated"],
                    "evidence": {
                        "evaluated_n": evaluated_n,
                        "test_n": int(split.get("test")),
                    },
                }
            )
    trimmed = stages.get("trimmed") or {}
    trimmed_n = _as_int(trimmed.get("n")) if isinstance(trimmed, dict) else None
    if (
        evaluated_n is not None
        and trimmed_n is not None
        and trimmed.get("applicable", True)
        and evaluated_n > trimmed_n
    ):
        findings.append(
            {
                "code": "FLOW_EVALUATED_EXCEEDS_PARENT",
                "severity": FLOW_SEVERITY["FLOW_EVALUATED_EXCEEDS_PARENT"],
                "message": (
                    f"the evaluated sample n = {evaluated_n:,} exceeds the "
                    f"trimmed analysis sample n = {trimmed_n:,}"
                ),
                "stages": ["trimmed", "evaluated"],
                "evidence": {"evaluated_n": evaluated_n, "trimmed_n": trimmed_n},
            }
        )

    # 4) every reported share divides by the stated headline denominator
    denominators = evaluated.get("denominators") if isinstance(evaluated, dict) else None
    for entry in denominators or []:
        if not isinstance(entry, dict) or entry.get("matches") is not False:
            continue
        findings.append(
            {
                "code": "FLOW_DENOMINATOR_MISMATCH",
                "severity": FLOW_SEVERITY["FLOW_DENOMINATOR_MISMATCH"],
                "message": (
                    f"{entry.get('label')}: {entry.get('numerator')} divided by "
                    f"the reported share {entry.get('share')} gives "
                    f"{entry.get('denominator')}, not the headline denominator "
                    f"{evaluated.get('headline_denominator')}"
                ),
                "stages": ["evaluated"],
                "evidence": dict(entry),
            }
        )

    # 5) non-negative counts
    for stage in STAGE_ORDER:
        entry = stages.get(stage) or {}
        if not isinstance(entry, dict):
            continue
        for field_name in ("n", "dropped", "train", "test", "total", "folds"):
            value = _as_int(entry.get(field_name))
            if value is not None and value < 0:
                findings.append(
                    {
                        "code": "FLOW_NEGATIVE_COUNT",
                        "severity": FLOW_SEVERITY["FLOW_NEGATIVE_COUNT"],
                        "message": (
                            f"{stage}.{field_name} is negative ({value}); a count "
                            "cannot be negative"
                        ),
                        "stages": [stage],
                        "evidence": {
                            "stage": stage,
                            "field": field_name,
                            "value": value,
                        },
                    }
                )
    return findings


def format_count(value: Any) -> str:
    """Thousands-separated integer, or an em dash for a missing count."""
    number = _as_int(value)
    return "\u2014" if number is None else f"{number:,}"


def render_flow_table(flow: dict[str, Any], fmt: str = "markdown") -> str:
    """A compact writer-facing participant-flow table.

    One row per applicable stage: stage label, n, excluded, and the recorded
    source. fmt is "markdown" or "text". The table carries only counts from
    flow so it can be regenerated at release time.
    """
    rows: list[list[str]] = [["Stage", "n", "Excluded", "Source"]]
    for stage in STAGE_ORDER:
        entry = (flow.get("stages") or {}).get(stage) or {}
        if not isinstance(entry, dict) or not entry.get("applicable", True):
            continue
        n = _stage_value(stage, entry)
        dropped = _as_int(entry.get("dropped"))
        if stage == "split" and entry.get("kind") == "holdout":
            n_text = (
                f"{format_count(entry.get('train'))} train / "
                f"{format_count(entry.get('test'))} test"
            )
        else:
            n_text = format_count(n)
        rows.append(
            [
                STAGE_LABELS.get(stage, stage),
                n_text,
                format_count(dropped),
                str(entry.get("source") or ""),
            ]
        )
    if fmt == "text":
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        lines = [
            "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
            for row in rows
        ]
        separators = ["-" * width for width in widths]
        lines.insert(1, "  ".join(separators))
        return "\n".join(lines)
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "|" + "|".join("---" for _ in rows[0]) + "|",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def flow_summary(flow: dict[str, Any]) -> dict[str, Any]:
    """Small JSON-ready summary for run_status.json and the release packet."""
    findings = check_flow(flow)
    return {
        "schema": flow.get("schema"),
        "task_type": flow.get("task_type"),
        "stages": {
            stage: {
                "n": _stage_value(stage, (flow.get("stages") or {}).get(stage) or {}),
                "applicable": bool(
                    ((flow.get("stages") or {}).get(stage) or {}).get(
                        "applicable", True
                    )
                ),
            }
            for stage in STAGE_ORDER
        },
        "keys": dict(flow.get("keys") or {}),
        "n_findings": len(findings),
        "findings": findings,
        "ok": not findings,
    }
