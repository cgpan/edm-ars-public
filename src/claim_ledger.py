"""V7 M2.2 — Deterministic Epistemic Compiler (`claim_ledger.json`).

Pure deterministic host Python ($0 LLM calls) extending ``src/fact_sheet.py``,
``src/numbers.py``, ``src/participant_flow.py``, and ``src/fact_position.py``.

Compiles ``research_spec.json``, ``data_report.json``, ``participant_flow``,
``results.json``, ``numbers.tex``, ``fact_sheet.json``, and
``display_schemas.json`` into ``claim_ledger.json`` — a list of atomic,
section-scoped **Claim Cards** with pre-computed booleans, exact ``\\val{}``
macro keys, population/sample-stage tags, display provenance, allowed
interpretations, and explicit prohibitions.

Covers all five EDM-ARS study families:
- ``prediction``
- ``causal_soo``
- ``causal_itr``
- ``causal_did``
- ``psychometrics``
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from typing import Any, Mapping, Sequence

from src import numbers as numbers_mod

SCHEMA_VERSION = "v7-claim-ledger/1"
LEDGER_FILENAME = "claim_ledger.json"

#: Default covariate balance threshold (|SMD| <= 0.10).
SMD_BALANCE_THRESHOLD = 0.10


# ---------------------------------------------------------------------------
# Generic numeric & lookup helpers
# ---------------------------------------------------------------------------


def _f(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


def _i(val: Any) -> int | None:
    x = _f(val)
    return int(round(x)) if x is not None else None


def _ci_overlaps_zero(lo: float | None, hi: float | None) -> bool | None:
    if lo is None or hi is None:
        return None
    low, high = (lo, hi) if lo <= hi else (hi, lo)
    return low <= 0.0 <= high


def _cis_overlap(
    a_lo: float | None,
    a_hi: float | None,
    b_lo: float | None,
    b_hi: float | None,
) -> bool | None:
    if None in (a_lo, a_hi, b_lo, b_hi):
        return None
    assert a_lo is not None and a_hi is not None and b_lo is not None and b_hi is not None
    lo1, hi1 = (a_lo, a_hi) if a_lo <= a_hi else (a_hi, a_lo)
    lo2, hi2 = (b_lo, b_hi) if b_lo <= b_hi else (b_hi, b_lo)
    return max(lo1, lo2) <= min(hi1, hi2)


def _direction_label(val: float | None, *, negative_is_protective: bool = False) -> str:
    if val is None:
        return "unknown"
    if abs(val) < 1e-12:
        return "zero"
    if val < 0:
        return "negative (protective)" if negative_is_protective else "negative"
    return "positive (risk-increasing)" if negative_is_protective else "positive"


def _build_val_index(
    results: Mapping[str, Any],
    data_report: Mapping[str, Any],
    entries: Sequence[Any] | None = None,
) -> dict[str, str]:
    """Return ``{exact_key: rendered_str}`` for every valid \\val{} macro in the run."""
    index: dict[str, str] = {}
    if entries:
        for e in entries:
            k = getattr(e, "key", None) or (e.get("key") if isinstance(e, Mapping) else None)
            r = (
                getattr(e, "rendered", None)
                or getattr(e, "formatted", None)
                or (e.get("rendered") if isinstance(e, Mapping) else None)
            )
            if k and r is not None:
                index[str(k)] = str(r)
    if not index:
        try:
            for e in numbers_mod.inventory(dict(results), dict(data_report)):
                index[str(e.key)] = str(e.rendered)
        except Exception:  # noqa: BLE001
            pass
    return index


def _bind_vals(
    val_index: Mapping[str, str],
    candidates: Mapping[str, Sequence[str] | str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Resolve candidate artifact key(s) against ``val_index`` without inventing keys."""
    val_keys: dict[str, str] = {}
    val_rendered: dict[str, str] = {}
    lower_map: dict[str, str] | None = None
    for alias, raw_cands in candidates.items():
        cand_list = [raw_cands] if isinstance(raw_cands, str) else list(raw_cands)
        matched_key: str | None = None
        for key in cand_list:
            if key in val_index:
                matched_key = key
                break
        if matched_key is None:
            if lower_map is None:
                lower_map = {k.lower(): k for k in val_index}
            for key in cand_list:
                hit = lower_map.get(key.lower())
                if hit is not None:
                    matched_key = hit
                    break
        if matched_key is not None:
            val_keys[alias] = f"\\val{{{matched_key}}}"
            val_rendered[alias] = val_index[matched_key]
    return val_keys, val_rendered


def _infer_family(
    spec: Mapping[str, Any],
    results: Mapping[str, Any],
) -> str:
    """Infer canonical study family from ``research_spec`` and ``results`` shapes."""
    tt = str(spec.get("task_type") or "").strip().lower()
    if tt in ("simulation", "methodological_simulation", "phase2_simulation"):
        return "simulation"
    if tt in ("prediction", "causal_soo", "causal_itr", "causal_did", "psychometrics"):
        return tt
    if tt == "psychometric":
        return "psychometrics"
    if isinstance(results.get("simulation_cells"), Mapping) and results["simulation_cells"]:
        return "simulation"
    if isinstance(results.get("measurement_results"), Mapping) and results["measurement_results"]:
        return "psychometrics"
    ests = results.get("estimates")
    if isinstance(ests, Mapping) and ests:
        if any(k in ests for k in ("M6", "M7")):
            return "causal_itr"
        if any(
            k in results or k in ests
            for k in ("did", "event_study", "parallel_trends", "att_gt", "did_estimate")
        ):
            return "causal_did"
        return "causal_soo"
    if isinstance(results.get("balance_diagnostics"), Mapping) and results["balance_diagnostics"]:
        return "causal_soo"
    if isinstance(results.get("all_models"), Mapping) and results["all_models"]:
        return "prediction"
    return "prediction"


def _find_table_ref(
    display_schemas: Mapping[str, Any] | None,
    display_ids: Sequence[str],
    default: str = "json_only",
) -> str:
    if not isinstance(display_schemas, Mapping):
        return default
    wanted = set(display_ids)
    for t in display_schemas.get("tables") or []:
        if isinstance(t, Mapping) and str(t.get("display_id") or "") in wanted:
            return f"{t.get('table_number', 'Table')} (tab:{t['display_id']})"
    for f in display_schemas.get("figures") or []:
        if isinstance(f, Mapping) and str(f.get("display_id") or "") in wanted:
            return f"{f.get('figure_number', 'Figure')} (fig:{f['display_id']})"
    return default


def _make_card(
    *,
    claim_id: str,
    family: str,
    section_scope: Sequence[str],
    estimand: str,
    population: str,
    sample_stage: str,
    val_keys: Mapping[str, str],
    val_rendered: Mapping[str, str],
    printed_in: str,
    computed_facts: Mapping[str, Any],
    allowed_interpretation: str,
    explicit_prohibitions: Sequence[str],
) -> dict[str, Any]:
    dedup_prohibs: list[str] = []
    for p in explicit_prohibitions:
        s = str(p or "").strip()
        if s and s not in dedup_prohibs:
            dedup_prohibs.append(s)
    return {
        "claim_id": claim_id,
        "family": family,
        "section_scope": list(section_scope),
        "estimand": estimand,
        "population": population,
        "sample_stage": sample_stage,
        "val_keys": dict(val_keys),
        "val_rendered": dict(val_rendered),
        "printed_in": printed_in,
        "computed_facts": dict(computed_facts),
        "allowed_interpretation": allowed_interpretation,
        "explicit_prohibitions": dedup_prohibs,
    }


# ---------------------------------------------------------------------------
# Shared / cross-family compilers (sample flow, class balance, weights/ICC)
# ---------------------------------------------------------------------------


def _compile_shared_cards(
    *,
    family: str,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []

    # 1) CLM_SAMPLE_FLOW: exact sample-stage disambiguation
    pf = res.get("participant_flow") if isinstance(res.get("participant_flow"), Mapping) else {}
    pf_keys = pf.get("keys") if isinstance(pf.get("keys"), Mapping) else {}
    engine = res.get("engine") if isinstance(res.get("engine"), Mapping) else {}
    eng_pop = engine.get("population") if isinstance(engine.get("population"), Mapping) else {}
    pos_guard = dr.get("positivity_guard") if isinstance(dr.get("positivity_guard"), Mapping) else {}
    pos_diag = res.get("positivity_diagnostics") if isinstance(res.get("positivity_diagnostics"), Mapping) else {}
    mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
    ctt = mr.get("P1_ctt") if isinstance(mr.get("P1_ctt"), Mapping) else {}

    original_n = _i(pf_keys.get("participant_flow.extract.n") or dr.get("original_n"))
    outcome_obs_n = _i(pf_keys.get("participant_flow.outcome_observed.n"))
    treat_obs_n = _i(pf_keys.get("participant_flow.treatment_observed.n"))
    analytic_n = _i(dr.get("analytic_n") or res.get("analytic_n"))
    trimmed_n = _i(pf_keys.get("participant_flow.trimmed.n") or eng_pop.get("n"))
    trimmed_dropped = _i(pf_keys.get("participant_flow.trimmed.dropped") or eng_pop.get("n_dropped"))
    n_train = _i(dr.get("n_train") or pf_keys.get("participant_flow.split.train"))
    n_test = _i(dr.get("n_test") or pf_keys.get("participant_flow.split.test"))
    n_complete = _i(ctt.get("n_complete"))
    n_persons = _i(ctt.get("n_persons"))
    evaluated_n = _i(pf_keys.get("participant_flow.evaluated.n"))

    # Matched sample counts if causal M2 exists
    m2 = (res.get("estimates") or {}).get("M2") if isinstance(res.get("estimates"), Mapping) else {}
    n_treated_m2 = _i(m2.get("n_treated")) if isinstance(m2, Mapping) else None
    n_control_m2 = _i(m2.get("n_control")) if isinstance(m2, Mapping) else None
    n_matched_m2 = _i(m2.get("n_matched")) if isinstance(m2, Mapping) else None
    n_unmatched_m2 = _i(m2.get("n_unmatched_treated")) if isinstance(m2, Mapping) else None

    val_keys, val_rendered = _bind_vals(
        val_index,
        {
            "original_n": ("data_report.original_n", "results.participant_flow.keys.participant_flow.extract.n"),
            "outcome_observed_n": ("results.participant_flow.keys.participant_flow.outcome_observed.n",),
            "treatment_observed_n": ("results.participant_flow.keys.participant_flow.treatment_observed.n",),
            "analytic_n": ("data_report.analytic_n", "results.analytic_n"),
            "trimmed_n": ("results.participant_flow.keys.participant_flow.trimmed.n", "results.engine.population.n"),
            "trimmed_dropped": ("results.participant_flow.keys.participant_flow.trimmed.dropped", "results.engine.population.n_dropped"),
            "n_train": ("data_report.n_train", "results.participant_flow.keys.participant_flow.split.train"),
            "n_test": ("data_report.n_test", "results.participant_flow.keys.participant_flow.split.test"),
            "evaluated_n": ("results.participant_flow.keys.participant_flow.evaluated.n",),
            "n_complete": ("results.measurement_results.P1_ctt.n_complete",),
            "n_persons": ("results.measurement_results.P1_ctt.n_persons",),
            "m2_n_treated": ("results.estimates.M2.n_treated",),
            "m2_n_control": ("results.estimates.M2.n_control",),
            "m2_n_matched": ("results.estimates.M2.n_matched",),
        },
    )

    flow_facts: dict[str, Any] = {
        k: v
        for k, v in {
            "raw_original_n": original_n,
            "outcome_observed_n": outcome_obs_n,
            "treatment_observed_n": treat_obs_n,
            "analytic_pre_trim_n": analytic_n,
            "analytic_post_trim_n": trimmed_n,
            "n_dropped_by_trim": trimmed_dropped,
            "evaluated_n": evaluated_n,
            "n_train": n_train,
            "n_test": n_test,
            "n_complete_listwise": n_complete,
            "n_persons_pairwise": n_persons,
            "m2_n_treated": n_treated_m2,
            "m2_n_control": n_control_m2,
            "m2_n_matched": n_matched_m2,
            "m2_n_unmatched_treated": n_unmatched_m2,
        }.items()
        if v is not None
    }
    if original_n and original_n > 0:
        if outcome_obs_n is not None and original_n >= outcome_obs_n:
            dropped_out = original_n - outcome_obs_n
            flow_facts["outcome_dropped_n"] = dropped_out
            flow_facts["outcome_dropped_pct_of_extract"] = round(100.0 * dropped_out / original_n, 2)
        if analytic_n is not None and original_n >= analytic_n:
            dropped_tot = original_n - analytic_n
            flow_facts["total_dropped_to_analytic_n"] = dropped_tot
            flow_facts["total_dropped_pct_of_extract"] = round(100.0 * dropped_tot / original_n, 2)

    flow_prohibs: list[str] = [
        "DO NOT conflate raw extract N (original_n), analytic pre-trim N (analytic_n), post-trim estimation N, training/test split N, matched control N, or complete-case listwise N.",
        "DO NOT attach a single-variable data_report.missingness_summary percentage to a multi-step sample-flow attrition drop count (check exact dropped_n / original_n percentages above).",
    ]
    if analytic_n is not None and trimmed_n is not None and trimmed_n != analytic_n:
        flow_facts["trim_reduced_sample"] = True
        flow_prohibs.append(
            f"Pre-trim analytic sample is n={analytic_n:,} and post-trim estimation population is n={trimmed_n:,} ({trimmed_dropped} dropped) — NEVER swap pre-trim and post-trim N."
        )
        # Distinguish DE training-split positivity guard vs full-sample estimation trim
        guard_n = _i(pos_guard.get("n_rows"))
        guard_disc = _i(pos_guard.get("n_discarded_outside_control_support"))
        eng_input = _i(eng_pop.get("n_input"))
        if guard_n is not None and eng_input is not None and guard_n != eng_input:
            flow_facts["de_positivity_guard_split"] = f"train_only (n={guard_n}, discarded={guard_disc})"
            flow_facts["engine_estimation_trim_scope"] = f"full_analytic (n_input={eng_input} -> n={trimmed_n}, dropped={trimmed_dropped})"
            flow_prohibs.append(
                f"The estimation population (n={trimmed_n:,}) came from trimming the full analytic sample (n={eng_input:,}, {trimmed_dropped} dropped), whereas the DataEngineer positivity screen ran on the training split (n={guard_n:,}, {guard_disc} flagged) — DO NOT claim the estimation trim ran on the training split only."
            )

    tail_meaning = str(pos_diag.get("tail_fraction_meaning") or pos_guard.get("tail_fraction_meaning") or "")
    if tail_meaning:
        is_informational = "not an abort threshold" in tail_meaning.lower() or "informational" in tail_meaning.lower()
        flow_facts["tail_fraction_is_abort_threshold"] = not is_informational
        if is_informational:
            flow_prohibs.append(
                "DO NOT call positivity tail_fraction_limit (0.10) an abort threshold — artifacts explicitly record tail_fraction_meaning as informational, not an abort threshold."
            )

    if n_persons is not None and n_complete is not None and n_persons != n_complete:
        flow_prohibs.append(
            f"Pairwise-present analytic sample is n={n_persons:,} while listwise complete-case sample (alpha_listwise / DIF) is n={n_complete:,} — NEVER conflate these two counts."
        )

    if n_matched_m2 is not None and analytic_n is not None and n_matched_m2 != analytic_n:
        flow_prohibs.append(
            f"Matched sample counts (treated={n_treated_m2}, control={n_control_m2}, matched={n_matched_m2}) differ from full analytic N ({analytic_n:,}) — label each count with its exact stage."
        )

    sample_stage = "analytic_post_trim" if trimmed_n is not None else "analytic_pre_trim"
    cards.append(
        _make_card(
            claim_id="CLM_SAMPLE_FLOW",
            family="shared",
            section_scope=["Abstract", "Introduction", "Method", "Results", "Discussion"],
            estimand="Sample flow and analytic denominators across pipeline stages",
            population="analytic_sample",
            sample_stage=sample_stage,
            val_keys=val_keys,
            val_rendered=val_rendered,
            printed_in=_find_table_ref(display_schemas, ("pred_tab1_sample", "itr_tab1_sample"), "json_only"),
            computed_facts=flow_facts,
            allowed_interpretation=(
                "Report each sample count strictly tied to its exact participant-flow stage "
                "(extract -> observed outcome/treatment -> analytic pre-trim -> post-trim/matched/split/complete-case)."
            ),
            explicit_prohibitions=flow_prohibs,
        )
    )

    # 2) CLM_CLASS_BALANCE: overall / train outcome rate vs treated-arm rate
    cb = dr.get("class_balance") if isinstance(dr.get("class_balance"), Mapping) else None
    if cb:
        rate_1 = _f(cb.get("class_1") if cb.get("class_1") is not None else cb.get("positive_rate"))
        n_0 = _i(cb.get("n_0"))
        n_1 = _i(cb.get("n_1"))
        cb_total = (n_0 + n_1) if (n_0 is not None and n_1 is not None) else None
        # Determine exact population of data_report.class_balance!
        if cb_total is not None and n_train is not None and cb_total == n_train and (analytic_n is None or n_train != analytic_n):
            cb_pop = "train"
            cb_stage = "train_split"
        elif cb_total is not None and n_test is not None and cb_total == n_test and (analytic_n is None or n_test != analytic_n):
            cb_pop = "test"
            cb_stage = "test_split"
        elif cb_total is not None and analytic_n is not None and cb_total == analytic_n:
            cb_pop = "analytic_sample"
            cb_stage = "analytic_pre_trim"
        else:
            cb_pop = "analytic_sample"
            cb_stage = "analytic_pre_trim"

        # Also check results.imbalance_handling.models.* (training split proportion vs %)
        imb = res.get("imbalance_handling") if isinstance(res.get("imbalance_handling"), Mapping) else {}
        imb_models = imb.get("models") if isinstance(imb.get("models"), Mapping) else {}
        imb_first: Mapping[str, Any] = {}
        for _mv in imb_models.values():
            if isinstance(_mv, Mapping):
                imb_first = _mv
                break
        imb_n_pos = _i(imb_first.get("n_positive"))
        imb_n_neg = _i(imb_first.get("n_negative"))
        imb_min_prop = _f(imb_first.get("minority_pct"))
        imb_total = (imb_n_pos + imb_n_neg) if (imb_n_pos is not None and imb_n_neg is not None) else None
        imb_min_pct_true = (
            round(100.0 * imb_n_pos / imb_total, 2)
            if (imb_n_pos is not None and imb_total and imb_total > 0)
            else (round(100.0 * imb_min_prop, 2) if (imb_min_prop is not None and imb_min_prop <= 1.0) else None)
        )

        # Also respect fact_position.describes_overrides if available
        try:
            from src.fact_position import describes_overrides

            inv = numbers_mod.inventory(dict(res), dict(dr))
            overrides = describes_overrides(inv, dict(res), dict(dr))
            cb_desc = str(
                overrides.get("data_report.class_balance.class_1")
                or overrides.get("data_report.class_balance.positive_rate")
                or ""
            ).lower()
            if "train" in cb_desc:
                cb_pop = "train"
                cb_stage = "train_split"
            elif "test" in cb_desc:
                cb_pop = "test"
                cb_stage = "test_split"
        except Exception:  # noqa: BLE001
            pass

        cb_val_keys, cb_val_rendered = _bind_vals(
            val_index,
            {
                "positive_rate": ("data_report.class_balance.class_1", "data_report.class_balance.positive_rate"),
                "negative_rate": ("data_report.class_balance.class_0",),
                "n_positive": ("data_report.class_balance.n_1",),
                "n_negative": ("data_report.class_balance.n_0",),
            },
        )
        cb_prohibs = [
            "DO NOT attribute data_report.class_balance (overall, training-split, or test-split outcome prevalence) to the treated arm or control arm.",
        ]
        if cb_pop == "train":
            cb_prohibs.append(
                f"data_report.class_balance (rate={rate_1:.4f} = {rate_1 * 100:.2f}%, n={cb_total:,}) describes the TRAINING SPLIT ONLY (n_train={n_train:,}) — DO NOT describe it as the full analytic sample, outcome-observed sample, or treated-arm rate."
                if rate_1 is not None and cb_total is not None and n_train is not None
                else "data_report.class_balance describes the TRAINING SPLIT ONLY — DO NOT describe it as the full analytic sample or treated-arm rate."
            )
        elif cb_pop == "test":
            cb_prohibs.append(
                f"data_report.class_balance (rate={rate_1:.4f} = {rate_1 * 100:.2f}%, n={cb_total:,}) describes the TEST SPLIT ONLY (n_test={n_test:,}), NOT the training split or full analytic sample — label it as held-out test prevalence."
                if rate_1 is not None and cb_total is not None and n_test is not None
                else "data_report.class_balance describes the TEST SPLIT ONLY — DO NOT describe it as the full analytic sample."
            )
        if rate_1 is not None and 0.0 < rate_1 < 1.0:
            cb_prohibs.append(
                f"data_report.class_balance.class_1 is stored as a 0-to-1 PROPORTION ({rate_1:.4f} = {rate_1 * 100:.2f}%), NOT a percentage — NEVER append '%' directly to a 0-to-1 proportion macro (which would misprint {rate_1 * 100:.2f}% as {rate_1:.2f}%)!"
            )
        if imb_min_prop is not None and 0.0 < imb_min_prop < 1.0 and imb_min_pct_true is not None:
            cb_prohibs.append(
                f"results.imbalance_handling.models.*.minority_pct stores a 0-to-1 PROPORTION ({imb_min_prop:.4f} = {imb_min_pct_true:.2f}%, n_pos={imb_n_pos}, n_neg={imb_n_neg}), NOT a 0-to-100 percentage — NEVER cite '\\val{{...minority_pct}}' in prose because numbers.tex automatically appends '%' to '_pct' keys and misprints '{imb_min_prop:.2f}%' (off by 100x)! Instead cite '\\val{{results.probability_calibration.base_rate_train}}' (as a 0-to-1 proportion, NO percent sign) or report exact counts '\\val{{...n_positive}}' and '\\val{{...n_negative}}'!"
            )
        cards.append(
            _make_card(
                claim_id="CLM_CLASS_BALANCE",
                family="shared",
                section_scope=["Abstract", "Method", "Results", "Discussion"],
                estimand="Outcome prevalence / class balance (proportion vs percentage scaling)",
                population=cb_pop,
                sample_stage=cb_stage,
                val_keys=cb_val_keys,
                val_rendered=cb_val_rendered,
                printed_in=_find_table_ref(display_schemas, ("pred_tab1_sample", "itr_tab1_sample"), "json_only"),
                computed_facts={
                    "positive_rate_proportion": round(rate_1, 6) if rate_1 is not None else None,
                    "positive_rate_pct": round(rate_1 * 100.0, 2) if (rate_1 is not None and rate_1 <= 1.0) else None,
                    "n_positive": n_1,
                    "n_negative": n_0,
                    "denominator_n": cb_total,
                    "imbalance_train_n_positive": imb_n_pos,
                    "imbalance_train_n_negative": imb_n_neg,
                    "imbalance_train_minority_proportion": round(imb_min_prop, 6) if imb_min_prop is not None else None,
                    "imbalance_train_minority_pct": imb_min_pct_true,
                    "is_train_split_only": cb_pop == "train",
                    "is_test_split_only": cb_pop == "test",
                    "is_treated_arm_rate": False,
                },
                allowed_interpretation=(
                    f"Describe class_balance strictly as the outcome prevalence in the {cb_pop.replace('_', ' ')} "
                    + (f"(n={cb_total:,}) " if cb_total is not None else "")
                    + "and keep 0-to-1 proportions strictly distinct from percentages (never attach '%' to a 0-to-1 proportion)."
                ),
                explicit_prohibitions=cb_prohibs,
            )
        )

    # 3) CLM_DESIGN_WEIGHTS_CLUSTERS: weights, Table 1 BRR, clusters, predictor counts
    icc = res.get("icc") if isinstance(res.get("icc"), Mapping) else {}
    sr = dr.get("school_reconstruction") if isinstance(dr.get("school_reconstruction"), Mapping) else {}
    cl_dr = dr.get("cluster") if isinstance(dr.get("cluster"), Mapping) else {}
    full_clusters = _i(sr.get("n_clusters") or sr.get("n_schools") or cl_dr.get("n_clusters"))
    icc_clusters = _i(icc.get("n_clusters"))
    icc_students = _i(icc.get("n_students"))
    icc_validated = icc.get("validated")
    has_table1_brr = bool(res.get("table1_brr"))
    n_pred_raw = _i(dr.get("n_predictors_raw"))
    n_pred_enc = _i(dr.get("n_predictors_encoded"))
    adj_set = spec.get("adjustment_set") if isinstance(spec.get("adjustment_set"), list) else []

    dw_val_keys, dw_val_rendered = _bind_vals(
        val_index,
        {
            "icc": ("results.icc.icc",),
            "icc_n_clusters": ("results.icc.n_clusters",),
            "icc_n_students": ("results.icc.n_students",),
            "full_n_clusters": (
                "data_report.school_reconstruction.n_clusters",
                "data_report.cluster.n_clusters",
            ),
            "n_predictors_raw": ("data_report.n_predictors_raw",),
            "n_predictors_encoded": ("data_report.n_predictors_encoded",),
        },
    )
    dw_prohibs: list[str] = []
    weighting = spec.get("weighting") if isinstance(spec.get("weighting"), Mapping) else {}
    is_weighted = bool(weighting.get("weighted") or weighting.get("primary_weighted"))
    if not is_weighted:
        dw_prohibs.append(
            "Estimates are UNWEIGHTED — DO NOT claim national representativeness or population-weighted generalization."
        )
    if not has_table1_brr:
        dw_prohibs.append(
            "results.table1_brr is ABSENT — DO NOT claim Table 1 reports BRR or replicate-weight design-based standard errors."
        )
    if icc_clusters is not None and full_clusters is not None and icc_clusters != full_clusters:
        dw_prohibs.append(
            f"results.icc.n_clusters={icc_clusters} counts clusters on the evaluation/test subset (n={icc_students}), NOT total reconstructed clusters ({full_clusters}) — NEVER conflate the two."
        )
    if icc_validated is False:
        dw_prohibs.append(
            "Reconstructed school clusters have validated=false — whenever citing results.icc.*, explicitly label clusters as 'reconstructed' or 'unvalidated'."
        )
    if n_pred_raw is not None and adj_set and n_pred_raw != len(adj_set):
        dw_prohibs.append(
            f"spec.adjustment_set lists {len(adj_set)} covariates while data_report.n_predictors_raw={n_pred_raw} (encoded={n_pred_enc}) — account explicitly for the difference (e.g., treatment/indicator columns) rather than stating contradictory counts."
        )

    cards.append(
        _make_card(
            claim_id="CLM_DESIGN_WEIGHTS_CLUSTERS",
            family="shared",
            section_scope=["Method", "Results", "Limitations"],
            estimand="Survey weighting, clustering, ICC, and covariate dimensionality",
            population="analytic_sample",
            sample_stage="analytic_pre_trim",
            val_keys=dw_val_keys,
            val_rendered=dw_val_rendered,
            printed_in="json_only",
            computed_facts={
                "primary_estimates_weighted": is_weighted,
                "table1_brr_recorded": has_table1_brr,
                "full_sample_clusters": full_clusters,
                "icc_eval_clusters": icc_clusters,
                "icc_eval_students": icc_students,
                "icc_validated": icc_validated,
                "n_predictors_raw": n_pred_raw,
                "n_predictors_encoded": n_pred_enc,
                "spec_adjustment_set_len": len(adj_set) if adj_set else None,
            },
            allowed_interpretation=(
                "State weighting status honestly (unweighted unless weighted estimates are recorded), "
                "distinguish reconstructed test-split ICC clusters from full-sample clusters, "
                "and report exact raw/encoded predictor counts."
            ),
            explicit_prohibitions=dw_prohibs,
        )
    )

    # 4) CLM_UNRECORDED_ANALYSES: null / skipped / spec-planned analyses with no recorded output
    null_blocks: list[str] = []
    for k in ("ablation", "sensitivity_analysis"):
        if k in res and res.get(k) is None:
            null_blocks.append(k)
    if res.get("shap_skipped"):
        null_blocks.append(f"shap (reason: {res.get('shap_skip_reason') or 'skipped'})")
    try:
        from src.unrecorded_analyses import unrecorded_analyses as _detect_unrecorded

        for item in _detect_unrecorded(dict(spec), dict(res), dict(dr)) or []:
            label = str(
                item.get("label")
                or item.get("name")
                or item.get("analysis")
                or item.get("description")
                or item
            ).strip()
            if label and label not in null_blocks:
                null_blocks.append(label)
    except Exception:  # noqa: BLE001
        pass
    # Also flag common causal sensitivity branches & unrun secondary_methods absent from results
    if family in ("causal_soo", "causal_itr", "causal_did"):
        spec_txt = json.dumps(dict(spec), default=str).lower()
        res_keys_low = " ".join(str(k).lower() for k in res.keys())
        sens_keys_low = " ".join(
            str(k).lower() for k in (res.get("sensitivity") or {}).keys()
        ) if isinstance(res.get("sensitivity"), Mapping) else ""
        est_map = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
        est_keys_low = " ".join(str(k).lower() for k in est_map.keys())
        combined_res_keys = f"{res_keys_low} {sens_keys_low} {est_keys_low}"
        if not any(kw in combined_res_keys for kw in ("missingness", "ipcw", "attrition_weight", "censoring_weight")):
            if "missingness-weighting sensitivity" not in null_blocks:
                null_blocks.append("missingness-weighting sensitivity")
        for branch_kw, branch_name in (
            ("ipcw", "inverse-probability-of-censoring weighting sensitivity"),
            ("mediator", "mediator sensitivity"),
            ("same_wave", "same-wave motivational-construct sensitivity"),
            ("same-wave", "same-wave motivational-construct sensitivity"),
        ):
            if branch_kw in spec_txt and branch_kw not in combined_res_keys:
                if branch_name not in null_blocks:
                    null_blocks.append(branch_name)
        # Check if same-wave motivational sensitivity was NOT run when adaptive probes exist
        ap_blk = res.get("adaptive_probes") if isinstance(res.get("adaptive_probes"), Mapping) else {}
        ap_probes = ap_blk.get("probes") if isinstance(ap_blk.get("probes"), Mapping) else {}
        if ap_probes and not any(
            kw in combined_res_keys or kw in " ".join(str(k).lower() for k in ap_probes.keys())
            for kw in ("mediator", "same_wave", "same-wave", "motivat")
        ):
            if "same-wave motivational-construct / mediator adjustment sensitivity" not in null_blocks:
                null_blocks.append("same-wave motivational-construct / mediator adjustment sensitivity")
        sec_methods = spec.get("secondary_methods")
        if isinstance(sec_methods, list) and est_map:
            present_methods = {str(k).strip().upper() for k in est_map.keys()}
            _METHOD_LABELS = {
                "M2": "propensity score matching (M2)",
                "M3": "IPW/AIPW weighting (M3)",
                "M4": "doubly robust estimation (M4)",
                "M5": "secondary causal-forest heterogeneity analysis (M5)",
                "M6": "policy-tree learning (M6)",
                "M7": "policy-value evaluation (M7)",
            }
            for sm in sec_methods:
                sm_key = str(sm).strip().upper()
                if sm_key in _METHOD_LABELS and sm_key not in present_methods:
                    lbl = _METHOD_LABELS[sm_key]
                    if lbl not in null_blocks:
                        null_blocks.append(lbl)
    if null_blocks:
        cards.append(
            _make_card(
                claim_id="CLM_UNRECORDED_ANALYSES",
                family="shared",
                section_scope=["Abstract", "Introduction", "Method", "Results", "Discussion", "Limitations"],
                estimand="Planned or spec-referenced analyses with NO recorded output in results.json",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys={},
                val_rendered={},
                printed_in="json_only",
                computed_facts={
                    "unrecorded_or_null_blocks": null_blocks,
                    "ablation_recorded": res.get("ablation") is not None,
                    "sensitivity_analysis_recorded": res.get("sensitivity_analysis") is not None,
                },
                allowed_interpretation=(
                    f"State honestly and consistently across Method, Results, and Limitations that {', '.join(null_blocks)} "
                    "were NOT executed / produced no recorded output in results.json and therefore are not reported."
                ),
                explicit_prohibitions=[
                    f"NEVER claim that any of these unrecorded analyses were executed or produced results: {', '.join(null_blocks)}.",
                    "Do NOT promise unexecuted sensitivity branches in RQs unless explicitly qualified as absent/not run, and use ONE consistent explanation across Method, Results, and Limitations.",
                ],
            )
        )

    return cards


# ---------------------------------------------------------------------------
# Family 1: Prediction
# ---------------------------------------------------------------------------


def _compile_prediction_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    all_models = res.get("all_models") if isinstance(res.get("all_models"), Mapping) else {}
    best_model = str(res.get("best_model") or "")
    best_single = str(res.get("best_single_model") or "")
    primary_metric = str(res.get("primary_metric") or "auc").lower()
    mct = res.get("model_comparison_test") if isinstance(res.get("model_comparison_test"), Mapping) else {}
    cal = res.get("calibration") if isinstance(res.get("calibration"), Mapping) else {}
    prob_cal = res.get("probability_calibration") if isinstance(res.get("probability_calibration"), Mapping) else {}

    # 1) Headline model performance & calibration
    model_summary: dict[str, dict[str, Any]] = {}
    val_cands: dict[str, Sequence[str] | str] = {}
    n_test_ref = _i(dr.get("n_test"))
    flag_rates: dict[str, float] = {}
    for mname, mdata in all_models.items():
        if not isinstance(mdata, Mapping):
            continue
        auc = _f(mdata.get("auc"))
        lo = _f(mdata.get("auc_ci_lower"))
        hi = _f(mdata.get("auc_ci_upper"))
        rmse = _f(mdata.get("rmse"))
        brier = _f(mdata.get("brier"))
        n_flagged = _i(mdata.get("n_flagged"))
        if n_flagged is None and isinstance(mdata.get("confusion"), Mapping):
            cm = mdata["confusion"]
            tp_v, fp_v = _i(cm.get("tp")), _i(cm.get("fp"))
            if tp_v is not None and fp_v is not None:
                n_flagged = tp_v + fp_v
        m_ntest = _i(mdata.get("n_test")) or n_test_ref
        flag_pct = (
            round(100.0 * n_flagged / m_ntest, 1)
            if (n_flagged is not None and m_ntest and m_ntest > 0)
            else None
        )
        if flag_pct is not None:
            flag_rates[str(mname)] = flag_pct
        model_summary[str(mname)] = {
            k: v
            for k, v in {
                "auc": round(auc, 4) if auc is not None else None,
                "auc_ci": [round(lo, 4), round(hi, 4)] if lo is not None and hi is not None else None,
                "pr_auc": round(_f(mdata.get("pr_auc")), 4) if _f(mdata.get("pr_auc")) is not None else None,
                "brier_raw": round(brier, 4) if brier is not None else None,
                "rmse": round(rmse, 4) if rmse is not None else None,
                "n_flagged": n_flagged,
                "flagged_pct_of_test": flag_pct,
                "recall_positive": round(_f(mdata.get("recall_positive")), 4) if _f(mdata.get("recall_positive")) is not None else None,
            }.items()
            if v is not None
        }
        if str(mname) in (best_model, best_single):
            tag = "best" if str(mname) == best_model else "best_single"
            val_cands[f"{tag}_auc"] = f"results.all_models.{mname}.auc"
            val_cands[f"{tag}_auc_ci_lower"] = f"results.all_models.{mname}.auc_ci_lower"
            val_cands[f"{tag}_auc_ci_upper"] = f"results.all_models.{mname}.auc_ci_upper"
            val_cands[f"{tag}_pr_auc"] = f"results.all_models.{mname}.pr_auc"
            val_cands[f"{tag}_brier_raw"] = f"results.all_models.{mname}.brier"
            val_cands[f"{tag}_rmse"] = f"results.all_models.{mname}.rmse"

    val_cands["cal_brier"] = ("results.calibration.brier", "results.probability_calibration.brier")
    val_cands["cal_brier_base_rate"] = ("results.calibration.brier_base_rate",)
    val_cands["cal_brier_skill"] = ("results.calibration.brier_skill_score",)
    val_cands["cal_ece"] = ("results.calibration.ece",)
    val_cands["cal_slope"] = ("results.calibration.calibration_slope",)
    val_cands["cal_intercept"] = ("results.calibration.calibration_intercept",)
    val_cands["raw_brier_cal_block"] = ("results.calibration.raw.brier",)

    vk, vr = _bind_vals(val_index, val_cands)

    mct_lo = _f(mct.get("ci_lower"))
    mct_hi = _f(mct.get("ci_upper"))
    mct_diff = _f(mct.get("auc_diff"))
    mct_pair = (str(mct.get("model_a") or ""), str(mct.get("model_b") or ""))
    cal_model = cal.get("model") or prob_cal.get("model")
    dec_thresh = res.get("decision_threshold") if isinstance(res.get("decision_threshold"), Mapping) else {}
    cal_thresh = prob_cal.get("threshold") if isinstance(prob_cal.get("threshold"), Mapping) else {}
    dt_val = _f(dec_thresh.get("threshold"))
    dt_rule = str(dec_thresh.get("rule") or "")
    ct_val = _f(cal_thresh.get("threshold"))
    ct_crit = str(cal_thresh.get("criterion") or "")
    ct_applies = str(cal_thresh.get("applies_to") or "")
    prohibs: list[str] = []
    if len(all_models) >= 3 and mct:
        prohibs.append(
            f"model_comparison_test compared ONLY one pair ({mct_pair[0]} vs {mct_pair[1]}) — DO NOT claim 'all {len(all_models)} models are statistically indistinguishable' or 'no pairwise differences exist across all models'."
        )
    if dt_val is not None and ct_val is not None:
        prohibs.append(
            f"TWO DISTINCT DECISION THRESHOLDS EXIST: (1) results.decision_threshold ({dt_val:.4f}, rule={dt_rule}) is the shared training-set threshold applied across all models for comparability; (2) results.probability_calibration.threshold ({ct_val:.4f}, criterion={ct_crit or 'validation'}, applies_to='{ct_applies or 'calibrated model only'}') applies ONLY to {ct_applies or 'the single calibrated model'} — NEVER claim the validation/Youden threshold was applied across all models for comparability!"
        )
    if cal and cal_model is None:
        prohibs.append(
            "results.calibration.model is null/unrecorded — DO NOT attribute calibration metrics to a specific named model unless explicitly recorded."
        )
    if cal and isinstance(cal.get("raw"), Mapping):
        prohibs.append(
            "Distinguish raw Brier (results.all_models.<M>.brier / calibration.raw.brier) from post-hoc calibrated Brier (results.calibration.brier) and base-rate Brier (results.calibration.brier_base_rate) — NEVER conflate raw and calibrated Brier scores."
        )
    # Check accuracy not in Table 2
    t2_ref = _find_table_ref(display_schemas, ("pred_tab2_model_performance",), "Table 2 (tab:pred_tab2_model_performance)")
    prohibs.append(
        f"DO NOT cite unprinted JSON-only keys (e.g. accuracy, f1_macro, log_loss, confusion_matrix) as columns of {t2_ref}."
    )
    if flag_rates:
        max_flag = max(flag_rates.values())
        if max_flag < 90.0:
            prohibs.append(
                f"Model flag rates (n_flagged/n_test) are {flag_rates} (max {max_flag:.1f}%) — DO NOT conflate high positive-class recall with flagging 'nearly every student'!"
            )

    cards.append(
        _make_card(
            claim_id="CLM_PRED_HEADLINE_MODELS",
            family="prediction",
            section_scope=["Abstract", "Method", "Results", "Discussion"],
            estimand=f"Held-out test predictive performance ({primary_metric}), thresholds, and calibration across {len(all_models)} models",
            population="test",
            sample_stage="test_split",
            val_keys=vk,
            val_rendered=vr,
            printed_in=t2_ref,
            computed_facts={
                "n_models": len(all_models),
                "model_names": list(all_models.keys()),
                "best_model": best_model,
                "best_single_model": best_single,
                "models": model_summary,
                "shared_decision_threshold": (
                    {"threshold": round(dt_val, 4), "rule": dt_rule, "scope": "all_models"}
                    if dt_val is not None
                    else None
                ),
                "calibrated_threshold": (
                    {"threshold": round(ct_val, 4), "criterion": ct_crit, "applies_to": ct_applies}
                    if ct_val is not None
                    else None
                ),
                "calibration_model": cal_model,
                "calibration_beats_base_rate": cal.get("beats_base_rate"),
                "model_comparison_single_pair": mct_pair if any(mct_pair) else None,
                "model_comparison_diff": round(mct_diff, 4) if mct_diff is not None else None,
                "model_comparison_ci_overlaps_zero": _ci_overlaps_zero(mct_lo, mct_hi),
            },
            allowed_interpretation=(
                f"Report held-out test performance for the primary model ({best_model or best_single}) with its 95% CI, "
                "clearly separating the shared training-set decision threshold from any single-model calibrated validation threshold, "
                "raw vs. calibrated probability metrics, and the exact pair tested in model_comparison_test."
            ),
            explicit_prohibitions=prohibs,
        )
    )

    # 2) Incremental validity (baseline vs full)
    iv = res.get("incremental_validity") if isinstance(res.get("incremental_validity"), Mapping) else {}
    if iv:
        base_auc = _f(iv.get("auc_baseline") if iv.get("auc_baseline") is not None else iv.get("baseline_auc"))
        full_auc = _f(iv.get("auc_full") if iv.get("auc_full") is not None else iv.get("full_auc"))
        delta_auc = _f(iv.get("delta_auc"))
        d_lo = _f(iv.get("delta_auc_ci_lower"))
        d_hi = _f(iv.get("delta_auc_ci_upper"))
        iv_model = str(iv.get("model") or iv.get("estimator") or "").strip()
        if not iv_model and full_auc is not None:
            for mname, mdata in all_models.items():
                if not isinstance(mdata, Mapping):
                    continue
                m_auc = _f(mdata.get("auc"))
                if m_auc is not None and abs(m_auc - full_auc) < 1e-4:
                    iv_model = str(mname)
                    break
        iv_vk, iv_vr = _bind_vals(
            val_index,
            {
                "auc_baseline": ("results.incremental_validity.auc_baseline", "results.incremental_validity.baseline_auc"),
                "auc_full": ("results.incremental_validity.auc_full", "results.incremental_validity.full_auc"),
                "delta_auc": "results.incremental_validity.delta_auc",
                "delta_ci_lower": "results.incremental_validity.delta_auc_ci_lower",
                "delta_ci_upper": "results.incremental_validity.delta_auc_ci_upper",
                "n_test": "results.incremental_validity.n_test",
            },
        )
        iv_overlaps = _ci_overlaps_zero(d_lo, d_hi)
        iv_prohibs = [
            "DO NOT swap baseline-model AUC and full-model AUC — full_model includes all predictors, baseline_model is the reduced benchmark.",
        ]
        if iv_model and best_model and iv_model != best_model:
            best_auc = _f((all_models.get(best_model) or {}).get("auc")) if isinstance(all_models.get(best_model), Mapping) else None
            iv_prohibs.append(
                f"incremental_validity.full_auc ({full_auc:.4f}) matches {iv_model}, NOT {best_model}"
                + (f" (AUC={best_auc:.4f})" if best_auc is not None else "")
                + f" — state that the nested incremental-validity Delta-AUC test used {iv_model} (NEVER claim the nested Delta-AUC test was estimated with {best_model})!"
            )
        if iv_overlaps is True:
            iv_prohibs.append(
                "Delta AUC 95% CI overlaps zero — DO NOT claim a statistically significant incremental validity gain."
            )
        cards.append(
            _make_card(
                claim_id="CLM_PRED_INCREMENTAL_VALIDITY",
                family="prediction",
                section_scope=["Abstract", "Method", "Results", "Discussion"],
                estimand="Incremental predictive validity (full model minus baseline model)",
                population="test",
                sample_stage="test_split",
                val_keys=iv_vk,
                val_rendered=iv_vr,
                printed_in=_find_table_ref(display_schemas, ("pred_tab3_increment",), "Table 3 (tab:pred_tab3_increment)"),
                computed_facts={
                    "incremental_validity_model": iv_model or None,
                    "best_overall_model": best_model or None,
                    "auc_baseline": round(base_auc, 4) if base_auc is not None else None,
                    "auc_full": round(full_auc, 4) if full_auc is not None else None,
                    "delta_auc": round(delta_auc, 4) if delta_auc is not None else None,
                    "ci_overlaps_zero": iv_overlaps,
                    "direction": _direction_label(delta_auc),
                    "full_exceeds_baseline": (full_auc > base_auc) if (full_auc is not None and base_auc is not None) else None,
                },
                allowed_interpretation=(
                    "Report baseline AUC, full-model AUC, and Delta AUC with its 95% CI, explicitly naming the exact model "
                    + (f"({iv_model}) " if iv_model else "")
                    + "used for the nested incremental-validity test and noting whether the interval excludes zero."
                ),
                explicit_prohibitions=iv_prohibs,
            )
        )

    # 3) Subgroup performance & CI overlap (strictly separating estimable vs non-estimable vs unscored cells!)
    sp = res.get("subgroup_performance") if isinstance(res.get("subgroup_performance"), Mapping) else {}
    if sp:
        unscored = res.get("subgroup_unscored_cells") if isinstance(res.get("subgroup_unscored_cells"), list) else []
        min_cell = _i(res.get("min_cell_n")) or 25
        min_pos = _i(res.get("min_positive_n")) or 10
        group_summaries: dict[str, Any] = {}
        sg_prohibs: list[str] = []
        sg_cands: dict[str, str] = {}
        all_non_est_cells: list[dict[str, Any]] = []

        for gname, levels in sp.items():
            if not isinstance(levels, Mapping):
                continue
            scored_levels: list[tuple[str, float | None, float | None, float | None, int | None]] = []
            non_est_levels: list[dict[str, Any]] = []
            for lname, lval in levels.items():
                if not isinstance(lval, Mapping):
                    continue
                est = _f(lval.get("auc") if lval.get("auc") is not None else lval.get("rmse"))
                lo = _f(lval.get("auc_ci_lower") if lval.get("auc_ci_lower") is not None else lval.get("rmse_ci_lower"))
                hi = _f(lval.get("auc_ci_upper") if lval.get("auc_ci_upper") is not None else lval.get("rmse_ci_upper"))
                n_lv = _i(lval.get("n"))
                n_pos_lv = _i(lval.get("n_positive"))
                is_non_est = (lval.get("estimable") is False) or (lval.get("low_n") is True) or (est is None)
                if is_non_est:
                    reasons_ne: list[str] = []
                    if n_lv is not None and n_lv < min_cell:
                        reasons_ne.append(f"n={n_lv}<{min_cell}")
                    if n_pos_lv is not None and n_pos_lv < min_pos:
                        reasons_ne.append(f"n_positive={n_pos_lv}<{min_pos}")
                    if not reasons_ne:
                        reasons_ne.append("estimable=false")
                    entry_ne = {
                        "group": str(gname),
                        "level": str(lname),
                        "n": n_lv,
                        "n_positive": n_pos_lv,
                        "reason": " & ".join(reasons_ne),
                    }
                    non_est_levels.append(entry_ne)
                    all_non_est_cells.append(entry_ne)
                else:
                    scored_levels.append((str(lname), est, lo, hi, n_lv))
                    sg_cands[f"{gname}.{lname}.auc"] = f"results.subgroup_performance.{gname}.{lname}.auc"
            n_pairs = 0
            n_overlapping = 0
            non_overlapping_pairs: list[str] = []
            for i in range(len(scored_levels)):
                for j in range(i + 1, len(scored_levels)):
                    ov = _cis_overlap(
                        scored_levels[i][2],
                        scored_levels[i][3],
                        scored_levels[j][2],
                        scored_levels[j][3],
                    )
                    if ov is not None:
                        n_pairs += 1
                        if ov:
                            n_overlapping += 1
                        else:
                            non_overlapping_pairs.append(f"{scored_levels[i][0]} vs {scored_levels[j][0]}")
            all_ov = (n_pairs > 0 and n_overlapping == n_pairs)
            g_unscored = [
                u for u in unscored
                if isinstance(u, Mapping) and str(u.get("variable") or u.get("subgroup") or "") == str(gname)
            ]
            group_summaries[str(gname)] = {
                "n_estimable_levels": len(scored_levels),
                "n_non_estimable_levels": len(non_est_levels),
                "n_unscored_levels": len(g_unscored),
                "non_estimable_cells": non_est_levels,
                "all_cis_overlap": all_ov,
                "n_pairs_checked": n_pairs,
                "n_pairs_overlapping": n_overlapping,
                "non_overlapping_pairs": non_overlapping_pairs,
                "levels": {
                    lv[0]: {"est": round(lv[1], 4) if lv[1] is not None else None, "ci": [round(lv[2], 4), round(lv[3], 4)] if lv[2] is not None and lv[3] is not None else None, "n": lv[4]}
                    for lv in scored_levels
                },
            }
            if all_ov:
                sg_prohibs.append(
                    f"Across estimable {gname} cells, ALL pairwise 95% CIs overlap ({n_overlapping}/{n_pairs} pairs) — DO NOT claim subgroup performance differences in {gname} are statistically significant or reliable."
                )
            elif n_overlapping > 0:
                sg_prohibs.append(
                    f"Across estimable {gname} cells, {n_overlapping}/{n_pairs} pairwise 95% CIs overlap — only non-overlapping pairs ({', '.join(non_overlapping_pairs) or 'none'}) separate cleanly; DO NOT overclaim universal subgroup disparity."
                )
            if non_est_levels or g_unscored:
                ne_desc = ", ".join(
                    f"{c['level']} (n={c['n']}, n_pos={c['n_positive']}, {c['reason']})"
                    for c in non_est_levels
                )
                us_desc = ", ".join(
                    f"{u.get('level')} (n={u.get('n')}, n_pos={u.get('n_positive')})"
                    for u in g_unscored
                )
                total_excluded = len(non_est_levels) + len(g_unscored)
                sg_prohibs.append(
                    f"EXACT {gname} NON-ESTIMABLE / UNSCORED COUNTS ({total_excluded} total): "
                    f"{len(non_est_levels)} cell(s) have estimable=false [{ne_desc or 'none'}] AND "
                    f"{len(g_unscored)} cell(s) are completely unscored [{us_desc or 'none'}] — "
                    f"NEVER conflate the unscored count ({len(g_unscored)}) with total non-estimable cells ({total_excluded})!"
                )
                pos_only_fails = [
                    c for c in non_est_levels
                    if (c["n"] is not None and c["n"] >= min_cell and c["n_positive"] is not None and c["n_positive"] < min_pos)
                ]
                if pos_only_fails:
                    pf_str = ", ".join(f"{c['level']} (n={c['n']}, n_pos={c['n_positive']})" for c in pos_only_fails)
                    sg_prohibs.append(
                        f"These {gname} cell(s) EXCEED min_cell_n={min_cell} and failed estimability ONLY because n_positive < {min_pos}: {pf_str} — NEVER claim they failed the {min_cell}-student minimum cell-size rule!"
                    )

        if unscored or all_non_est_cells or res.get("min_cell_n") is not None:
            sg_prohibs.append(
                f"Subgroup estimability requires BOTH n >= min_cell_n={min_cell} AND n_positive >= {min_pos} "
                f"({len(all_non_est_cells)} non-estimable cell(s) with estimable=false, {len(unscored)} completely unscored cell(s)) — DO NOT fabricate metrics for excluded/non-estimable groups or misstate which criterion excluded a cell."
            )

        sg_vk, sg_vr = _bind_vals(val_index, sg_cands)
        any_all_ov = any(g.get("all_cis_overlap") for g in group_summaries.values())
        cards.append(
            _make_card(
                claim_id="CLM_PRED_SUBGROUPS",
                family="prediction",
                section_scope=["Method", "Results", "Discussion", "Limitations"],
                estimand="Held-out test subgroup discrimination, estimability rules (n >= min_cell_n AND n_positive >= 10), and CI overlap",
                population="subgroup:all_evaluated",
                sample_stage="test_split",
                val_keys=sg_vk,
                val_rendered=sg_vr,
                printed_in=_find_table_ref(display_schemas, ("pred_tab4_subgroup",), "Table 4 (tab:pred_tab4_subgroup)"),
                computed_facts={
                    "ci_overlaps_reference": any_all_ov,
                    "groups": group_summaries,
                    "min_cell_n": min_cell,
                    "min_positive_n": min_pos,
                    "n_non_estimable_cells": len(all_non_est_cells),
                    "n_unscored_cells": len(unscored),
                },
                allowed_interpretation=(
                    "Describe estimable subgroup point estimates descriptively alongside their 95% CIs, explicitly noting where CIs overlap and accurately reporting both non-estimable (estimable=false, distinguishing n < min_cell_n vs n_positive < 10) and completely unscored cells."
                ),
                explicit_prohibitions=sg_prohibs,
            )
        )

    # 4) Feature attribution / SHAP direction & figure provenance
    top_feats = res.get("top_features") if isinstance(res.get("top_features"), list) else []
    if top_feats:
        outcome_txt = str(spec.get("outcome") or dr.get("outcome_variable") or "").lower()
        neg_protective = any(w in outcome_txt for w in ("dropout", "attrition", "fail", "absent", "risk", "everdrop"))
        try:
            from src import tables as _tmod

            var_labels = _tmod.variable_label_map(None, dict(dr))
        except Exception:  # noqa: BLE001
            var_labels = {}
        feat_facts: list[dict[str, Any]] = []
        feat_prohibs: list[str] = []
        feat_cands: dict[str, str] = {}
        other_feat_specs: list[str] = []
        for idx_f, item in enumerate(top_feats[:8]):
            if not isinstance(item, Mapping):
                continue
            fname = str(item.get("feature") or f"feature_{idx_f}")
            flabel = str(var_labels.get(fname) or fname)
            mag = _f(item.get("shap_mean_abs") if item.get("shap_mean_abs") is not None else item.get("importance"))
            raw_dir = str(item.get("direction") or "").strip().lower()
            if raw_dir in ("negative", "neg", "-"):
                dir_lbl = "negative (protective)" if neg_protective else "negative"
                opp_lbl = "positive"
            elif raw_dir in ("positive", "pos", "+"):
                dir_lbl = "positive (risk-increasing)" if neg_protective else "positive"
                opp_lbl = "negative"
            else:
                dir_lbl = raw_dir or "unsigned"
                opp_lbl = ""
            feat_facts.append(
                {
                    "rank": idx_f + 1,
                    "feature": fname,
                    "construct_label": flabel,
                    "shap_mean_abs": round(mag, 4) if mag is not None else None,
                    "direction": dir_lbl,
                }
            )
            feat_cands[f"top{idx_f + 1}_{fname}"] = f"results.top_features.{idx_f}.shap_mean_abs"
            if opp_lbl:
                label_tag = f"{flabel} ({fname})" if flabel != fname else fname
                if idx_f == 0:
                    feat_prohibs.append(
                        f"DO NOT flip SHAP sign or construct label for top feature {label_tag}: value={mag:.4f}, direction={dir_lbl} (NEVER describe as {opp_lbl})."
                        if mag is not None
                        else f"DO NOT flip SHAP sign for top feature {label_tag}: recorded direction is {dir_lbl}."
                    )
                else:
                    other_feat_specs.append(f"{label_tag}={dir_lbl}")
        if other_feat_specs:
            feat_prohibs.append(
                "Exact SHAP directions & construct labels for features #2-#8: "
                + "; ".join(other_feat_specs)
                + " — NEVER flip any sign or swap construct labels across features!"
            )
        shap_model = res.get("shap_model")
        shap_n = _i(res.get("shap_sample_n"))
        if shap_model or shap_n:
            feat_prohibs.append(
                f"SHAP attributions come from model={shap_model} on n={shap_n} — DO NOT attribute them to a different model or claim causal effects from SHAP."
            )
        # Cross-check figure 3 attribution metadata for any subsample difference
        if isinstance(display_schemas, Mapping):
            for fig in display_schemas.get("figures") or []:
                if isinstance(fig, Mapping) and ("attribution" in str(fig.get("display_id") or "").lower()):
                    if fig.get("model") and shap_model and str(fig["model"]) != str(shap_model):
                        feat_prohibs.append(
                            f"Figure ({fig['display_id']}) plots model={fig['model']} while results.top_features records shap_model={shap_model} — keep the two distinct."
                        )
                    feat_prohibs.extend(fig.get("prohibitions") or [])
        f_vk, f_vr = _bind_vals(val_index, feat_cands)
        primary_dir = feat_facts[0]["direction"] if feat_facts else "unknown"
        cards.append(
            _make_card(
                claim_id="CLM_PRED_FEATURE_ATTRIBUTION",
                family="prediction",
                section_scope=["Results", "Discussion"],
                estimand="SHAP feature attribution magnitudes and sign directions (associational, non-causal)",
                population="test",
                sample_stage="test_split",
                val_keys=f_vk,
                val_rendered=f_vr,
                printed_in=_find_table_ref(display_schemas, ("pred_fig3_attribution",), "Figure 3 (fig:pred_fig3_attribution)"),
                computed_facts={
                    "shap_model": shap_model,
                    "shap_sample_n": shap_n,
                    "direction": primary_dir,
                    "top_features": feat_facts,
                },
                allowed_interpretation=(
                    "Describe SHAP attributions as predictive associations matching the exact recorded sign direction "
                    "(never as causal effects)."
                ),
                explicit_prohibitions=feat_prohibs,
            )
        )

    return cards


# ---------------------------------------------------------------------------
# Family 2: Causal SOO
# ---------------------------------------------------------------------------


def _compile_causal_soo_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    ests = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
    primary_key = str(spec.get("primary_method") or "M2")
    if primary_key not in ests and ests:
        primary_key = next(iter(ests.keys()))
    estimand = str(res.get("estimand") or spec.get("target_estimand_hint") or "ATT")
    manipulable = spec.get("manipulable_treatment")

    # 1) Primary & secondary causal estimates
    est_rows: dict[str, dict[str, Any]] = {}
    pts: list[float] = []
    cands: dict[str, str] = {}
    for ek, ev in ests.items():
        if not isinstance(ev, Mapping):
            continue
        pt = _f(ev.get("point_estimate") if ev.get("point_estimate") is not None else ev.get("att"))
        se = _f(ev.get("se"))
        lo = _f(ev.get("ci_lower"))
        hi = _f(ev.get("ci_upper"))
        if pt is None:
            continue
        pts.append(pt)
        est_rows[str(ek)] = {
            "point_estimate": round(pt, 4),
            "se": round(se, 4) if se is not None else None,
            "ci_lower": round(lo, 4) if lo is not None else None,
            "ci_upper": round(hi, 4) if hi is not None else None,
            "ci_overlaps_zero": _ci_overlaps_zero(lo, hi),
            "direction": _direction_label(pt),
            "n_treated": _i(ev.get("n_treated")),
            "n_control": _i(ev.get("n_control")),
        }
        cands[f"{ek}_point"] = f"results.estimates.{ek}.point_estimate"
        cands[f"{ek}_se"] = f"results.estimates.{ek}.se"
        cands[f"{ek}_ci_lower"] = f"results.estimates.{ek}.ci_lower"
        cands[f"{ek}_ci_upper"] = f"results.estimates.{ek}.ci_upper"

    prim = est_rows.get(primary_key, {})
    prim_ci_width = (
        round(prim["ci_upper"] - prim["ci_lower"], 4)
        if prim.get("ci_lower") is not None and prim.get("ci_upper") is not None
        else None
    )
    spread = round(max(pts) - min(pts), 4) if len(pts) >= 2 else 0.0
    min_est_item = min(est_rows.items(), key=lambda kv: kv[1]["point_estimate"]) if est_rows else None
    max_est_item = max(est_rows.items(), key=lambda kv: kv[1]["point_estimate"]) if est_rows else None
    unadj_recorded = any(
        "unadjusted" in str(k).lower() or "raw_diff" in str(k).lower() or "naive" in str(k).lower()
        for k in ests.keys()
    )

    vk, vr = _bind_vals(val_index, cands)
    prohibs: list[str] = [
        f"DO NOT conflate estimator spread across estimators ({spread:.4f}) with sampling uncertainty (primary CI width = {prim_ci_width}).",
    ]
    if min_est_item and max_est_item and len(est_rows) >= 2:
        prohibs.append(
            f"Exact cross-estimator spread (max minus min across all {len(est_rows)} estimators) is {spread:.4f} "
            f"(from {min_est_item[0]}={min_est_item[1]['point_estimate']:.4f} to {max_est_item[0]}={max_est_item[1]['point_estimate']:.4f}), "
            f"NOT the largest single estimate ({max_est_item[1]['point_estimate']:.4f}) — NEVER confuse max estimate with cross-estimator spread!"
        )
    if manipulable is False:
        prohibs.append(
            "research_spec sets manipulable_treatment=false — DO NOT use policy-intervention, clinical-treatment, or causal-impact wording; frame strictly as adjusted observational association / conditional ATT under selection on observables."
        )
    if prim.get("ci_overlaps_zero") is True:
        prohibs.append(
            f"Primary estimator ({primary_key}) 95% CI includes zero — DO NOT claim a statistically significant nonzero effect."
        )
    if not unadj_recorded:
        prohibs.append(
            "No unadjusted/raw outcome difference is recorded in results.estimates — DO NOT claim 'much of the raw gap is explained/carried by covariates'."
        )
    if isinstance(ests.get("M2"), Mapping) and ests["M2"].get("caliper_used") is not None:
        prohibs.append(
            "results.estimates.M2.caliper_used is the propensity-score matching caliper, NOT a covariate balance SMD threshold (0.10)."
        )

    cards.append(
        _make_card(
            claim_id="CLM_CAUSAL_PRIMARY_ESTIMATE",
            family="causal_soo",
            section_scope=["Abstract", "Results", "Discussion"],
            estimand=f"Primary {estimand} ({primary_key}) and cross-estimator sensitivity ({', '.join(est_rows.keys())})",
            population="treated" if estimand.upper() == "ATT" else "analytic_sample",
            sample_stage="analytic_post_trim",
            val_keys=vk,
            val_rendered=vr,
            printed_in=_find_table_ref(display_schemas, ("cau_tab2_estimates",), "Table 2 (tab:cau_tab2_estimates)"),
            computed_facts={
                "primary_method": primary_key,
                "estimand": estimand,
                "ci_overlaps_zero": prim.get("ci_overlaps_zero"),
                "direction": prim.get("direction", "unknown"),
                "estimator_spread": spread,
                "primary_ci_width": prim_ci_width,
                "manipulable_treatment": manipulable,
                "unadjusted_outcome_gap_recorded": unadj_recorded,
                "estimators": est_rows,
            },
            allowed_interpretation=(
                f"Report the primary {estimand} estimate from {primary_key} with its 95% CI, "
                "compare cross-estimator agreement honestly (distinguishing spread from CI width), "
                "and respect manipulable_treatment wording constraints."
            ),
            explicit_prohibitions=prohibs,
        )
    )

    # 2) Covariate balance diagnostics
    bd = res.get("balance_diagnostics") if isinstance(res.get("balance_diagnostics"), Mapping) else {}
    if bd:
        bal_summary: dict[str, Any] = {}
        violating_all: list[str] = []
        not_shrunk_all: list[str] = []
        max_post_overall = 0.0
        for bk, bv in bd.items():
            if not isinstance(bv, Mapping):
                continue
            pre = bv.get("pre_adjustment_smd") if isinstance(bv.get("pre_adjustment_smd"), Mapping) else {}
            post = bv.get("post_adjustment_smd") if isinstance(bv.get("post_adjustment_smd"), Mapping) else {}
            pre_abs = [abs(_f(v) or 0.0) for v in pre.values() if _f(v) is not None]
            post_items = [(str(k), abs(_f(v) or 0.0)) for k, v in post.items() if _f(v) is not None]
            max_pre = round(max(pre_abs), 4) if pre_abs else None
            max_post = round(max(v for _, v in post_items), 4) if post_items else None
            if max_post is not None:
                max_post_overall = max(max_post_overall, max_post)
            over = [k for k, v in post_items if v > SMD_BALANCE_THRESHOLD]
            for cov in over:
                violating_all.append(f"{bk}:{cov}")
            not_shrunk: list[str] = []
            for cov, post_v in post_items:
                pre_raw = _f(pre.get(cov))
                if pre_raw is not None and post_v >= abs(pre_raw) - 1e-12:
                    not_shrunk.append(cov)
                    not_shrunk_all.append(f"{bk}:{cov}")
            bal_summary[str(bk)] = {
                "n_covariates": len(post_items),
                "max_pre_abs_smd": max_pre,
                "max_post_abs_smd": max_post,
                "exceeds_0_10": bool(over),
                "covariates_above_0_10": over[:10],
                "covariates_not_shrunk_after_adjustment": not_shrunk[:10],
            }
        any_exceeds = max_post_overall > SMD_BALANCE_THRESHOLD
        bal_prohibs = [
            "Table 1 (cau_tab1_balance) prints unsigned |SMD| values — DO NOT cite signed SMD directions as columns of Table 1.",
        ]
        if any_exceeds:
            bal_prohibs.append(
                f"Residual imbalance persists: max post |SMD| = {max_post_overall:.4f} > 0.10 ({', '.join(violating_all[:6])}) — DO NOT claim all covariates achieved balance below 0.10."
            )
        else:
            bal_prohibs.append(
                f"All adjusted covariates meet |post SMD| <= 0.10 (max = {max_post_overall:.4f}) — DO NOT contradict this in Limitations."
            )
        if not_shrunk_all:
            bal_prohibs.append(
                f"Adjustment did NOT shrink |SMD| for every covariate ({len(not_shrunk_all)} unchanged or larger after matching, e.g., {', '.join(not_shrunk_all[:6])}) — NEVER claim balance shrank or improved 'for every covariate' or 'across all covariates'."
            )
        cards.append(
            _make_card(
                claim_id="CLM_CAUSAL_BALANCE",
                family="causal_soo",
                section_scope=["Method", "Results", "Discussion", "Limitations"],
                estimand="Pre- and post-adjustment covariate balance (|SMD| vs 0.10 threshold)",
                population="analytic_sample",
                sample_stage="matched" if "M2" in bal_summary else "analytic_post_trim",
                val_keys={},
                val_rendered={},
                printed_in=_find_table_ref(display_schemas, ("cau_tab1_balance",), "Table 1 (tab:cau_tab1_balance)"),
                computed_facts={
                    "threshold": SMD_BALANCE_THRESHOLD,
                    "max_post_smd_overall": round(max_post_overall, 4),
                    "max_post_smd_exceeds_threshold": any_exceeds,
                    "violating_covariates": violating_all[:12],
                    "by_estimator": bal_summary,
                },
                allowed_interpretation=(
                    "Report pre- vs. post-adjustment |SMD| range accurately and explicitly flag any covariate exceeding 0.10."
                ),
                explicit_prohibitions=bal_prohibs,
            )
        )

    # 3) Unmeasured confounding sensitivity (E-value)
    sens = res.get("sensitivity") if isinstance(res.get("sensitivity"), Mapping) else {}
    ev_pt = _f(sens.get("e_value_point"))
    ev_ci = _f(sens.get("e_value_ci"))
    if ev_pt is not None or ev_ci is not None:
        s_vk, s_vr = _bind_vals(
            val_index,
            {
                "e_value_point": "results.sensitivity.e_value_point",
                "e_value_ci": "results.sensitivity.e_value_ci",
            },
        )
        sens_prohibs = [
            "E-values ARE recorded and reported — DO NOT claim in Limitations that E-values or unmeasured-confounding sensitivity were omitted.",
            "DO NOT invent an unrecorded binary E-value cutoff (such as 1.5 or 2.0) — interpret E-values continuously.",
        ]
        rosen_app = sens.get("rosenbaum_applicable_methods")
        rosen_gamma = sens.get("rosenbaum_gamma_critical")
        if rosen_gamma is None and isinstance(rosen_app, list) and rosen_app:
            sens_prohibs.append(
                f"Rosenbaum bounds are recorded as APPLICABLE to {rosen_app} (rosenbaum_applicable_methods) but were NOT computed (rosenbaum_gamma_critical is null) — state that they were not computed, NEVER write that they are 'unavailable' or 'inapplicable' for the matched design."
            )
        cards.append(
            _make_card(
                claim_id="CLM_CAUSAL_SENSITIVITY",
                family="causal_soo",
                section_scope=["Results", "Discussion", "Limitations"],
                estimand="Unmeasured confounding sensitivity (E-value for point estimate and CI bound)",
                population="treated" if estimand.upper() == "ATT" else "analytic_sample",
                sample_stage="analytic_post_trim",
                val_keys=s_vk,
                val_rendered=s_vr,
                printed_in="json_only",
                computed_facts={
                    "e_value_recorded": True,
                    "e_value_point": round(ev_pt, 4) if ev_pt is not None else None,
                    "e_value_ci": round(ev_ci, 4) if ev_ci is not None else None,
                    "e_value_scale": sens.get("e_value_scale"),
                    "rosenbaum_applicable_methods": rosen_app if isinstance(rosen_app, list) else None,
                    "rosenbaum_gamma_critical": rosen_gamma,
                },
                allowed_interpretation=(
                    "Report the E-value for the point estimate and CI bound continuously on the risk-ratio scale "
                    "(minimum confounder-treatment and confounder-outcome strength required to explain away the estimate)."
                ),
                explicit_prohibitions=sens_prohibs,
            )
        )

    # 4) CATE heterogeneity (M5)
    m5 = ests.get("M5") if isinstance(ests.get("M5"), Mapping) else {}
    cates = m5.get("cate_percentiles") if isinstance(m5.get("cate_percentiles"), Mapping) else {}
    if cates:
        c_vk, c_vr = _bind_vals(
            val_index,
            {f"cate_{k}": f"results.estimates.M5.cate_percentiles.{k}" for k in cates.keys()},
        )
        cards.append(
            _make_card(
                claim_id="CLM_CAUSAL_HETEROGENEITY",
                family="causal_soo",
                section_scope=["Results", "Discussion"],
                estimand="Marginal CATE percentile distribution (M5 causal forest)",
                population="analytic_sample",
                sample_stage="analytic_post_trim",
                val_keys=c_vk,
                val_rendered=c_vr,
                printed_in="json_only",
                computed_facts={
                    "cate_percentiles": {str(k): round(_f(v), 4) for k, v in cates.items() if _f(v) is not None},
                    "subgroup_specific_cates_recorded": False,
                },
                allowed_interpretation=(
                    "Describe M5 CATE percentiles strictly as descriptive marginal heterogeneity across the analytic sample."
                ),
                explicit_prohibitions=[
                    "Overall CATE percentiles (10th/50th/90th) are NOT subgroup-specific estimates — DO NOT attribute CATE percentiles to named demographic subgroups (e.g., Black women, low-SES students).",
                ],
            )
        )

    return cards


# ---------------------------------------------------------------------------
# Family 3: Causal ITR
# ---------------------------------------------------------------------------


def _parse_policy_tree_splits(rule_text: str) -> list[dict[str, Any]]:
    """Deterministically extract split variables and numeric thresholds from sklearn tree text."""
    splits: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float]] = set()
    for m in re.finditer(r"---\s*([A-Za-z0-9_]+)\s*(<=|>)\s*(-?[0-9]+(?:\.[0-9]+)?)", rule_text or ""):
        var, op, val_s = m.group(1), m.group(2), m.group(3)
        val = float(val_s)
        key = (var, op, val)
        if key not in seen:
            seen.add(key)
            splits.append({"covariate": var, "operator": op, "threshold": val})
    return splits


def _compile_causal_itr_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    ests = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
    m6 = ests.get("M6") if isinstance(ests.get("M6"), Mapping) else {}
    m7 = ests.get("M7") if isinstance(ests.get("M7"), Mapping) else {}
    m1 = ests.get("M1") if isinstance(ests.get("M1"), Mapping) else {}
    manipulable = spec.get("manipulable_treatment")

    # 1) Policy tree (M6)
    if m6:
        rule_text = str(m6.get("policy_rule_text") or "")
        splits = _parse_policy_tree_splits(rule_text)
        share = _f(m6.get("share_treated_by_rule"))
        n_tr = _i(m6.get("n_treated_by_rule"))
        n_train_itr = _i(dr.get("n_train"))
        analytic_n_itr = _i(dr.get("analytic_n") or res.get("analytic_n"))
        treat_med = _f(dr.get("treatment_median"))
        gain_all = _f(m6.get("value_gain_treat_all"))
        gain_none = _f(m6.get("value_gain_treat_none"))
        near_const = bool(share is not None and (share >= 0.90 or share <= 0.10))
        try:
            from src import tables as _tmod_itr

            itr_var_labels = _tmod_itr.variable_label_map(None, dict(dr))
        except Exception:  # noqa: BLE001
            itr_var_labels = {}
        splits_labeled = [
            {
                **sp_item,
                "covariate_label": str(itr_var_labels.get(sp_item["covariate"]) or sp_item["covariate"]),
            }
            for sp_item in splits
        ]
        m6_vk, m6_vr = _bind_vals(
            val_index,
            {
                "policy_value": "results.estimates.M6.policy_value",
                "n_treated_by_rule": "results.estimates.M6.n_treated_by_rule",
                "share_treated_by_rule": "results.estimates.M6.share_treated_by_rule",
                "tree_depth": "results.estimates.M6.tree_depth",
                "value_gain_treat_all": "results.estimates.M6.value_gain_treat_all",
                "value_gain_treat_none": "results.estimates.M6.value_gain_treat_none",
                "n_train": "data_report.n_train",
                "analytic_n": ("data_report.analytic_n", "results.analytic_n"),
            },
        )
        m6_prohibs = [
            "DO NOT invent policy-tree split variables or split thresholds that are not in M6.policy_rule_text.",
            "DO NOT conflate value_gain_treat_all (learned rule minus treat-all) with value_gain_treat_none (learned rule minus treat-none).",
        ]
        if n_train_itr is not None and n_tr is not None and n_train_itr != n_tr:
            m6_prohibs.append(
                f"Training split size is n_train={n_train_itr:,} (\\val{{data_report.n_train}}), whereas M6.n_treated_by_rule={n_tr:,} "
                f"(\\val{{results.estimates.M6.n_treated_by_rule}}) is the count prioritized in the FULL analytic sample"
                + (f" (n={analytic_n_itr:,})" if analytic_n_itr is not None else "")
                + f" — NEVER claim the policy tree was fit on {n_tr:,} students in the training split!"
            )
        if splits_labeled:
            unique_thresh_desc = ", ".join(
                f"{s['covariate_label']} ({s['covariate']}) {s['operator']} {s['threshold']}"
                for s in splits_labeled[:8]
            )
            if treat_med is not None and not any(abs(s["threshold"] - treat_med) < 1e-6 for s in splits_labeled):
                m6_prohibs.append(
                    f"EXACT policy-tree split thresholds are [{unique_thresh_desc}]; treatment_median={treat_med} is ONLY the treatment-binarization cutpoint, NOT a policy-tree threshold — NEVER cite {treat_med} as a policy-tree split threshold!"
                )
            else:
                m6_prohibs.append(
                    f"EXACT policy-tree split thresholds are [{unique_thresh_desc}] — cite ONLY these exact thresholds."
                )
        rule_covs = [str(c) for c in (m6.get("rule_covariates_used") or []) if c]
        if rule_covs:
            m6_prohibs.append(
                f"Learned policy tree ONLY used rule_covariates_used={rule_covs} — NEVER claim the learned rule used, tested, or failed to partition on other covariates (such as the treatment variable itself) that were NOT in rule_covariates_used!"
            )
        if near_const:
            m6_prohibs.append(
                f"Learned rule treats {share * 100:.1f}% of students (near-constant) — DO NOT overclaim substantive individualized targeting."
                if share is not None
                else "Learned rule is near-constant — DO NOT overclaim individualized targeting."
            )
        cards.append(
            _make_card(
                claim_id="CLM_ITR_POLICY_TREE",
                family="causal_itr",
                section_scope=["Abstract", "Method", "Results", "Discussion"],
                estimand="Learned individualized treatment rule (M6 doubly-robust policy tree)",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=m6_vk,
                val_rendered=m6_vr,
                printed_in="Figure 2 (fig:itr_fig2_policy_tree)",
                computed_facts={
                    "rule_covariates_used": list(m6.get("rule_covariates_used") or []),
                    "tree_depth": _i(m6.get("tree_depth")),
                    "parsed_splits": splits_labeled,
                    "treatment_median_cutpoint": treat_med,
                    "n_train": n_train_itr,
                    "analytic_n": analytic_n_itr,
                    "n_treated_by_rule": n_tr,
                    "share_treated_by_rule": round(share, 4) if share is not None else None,
                    "is_near_constant": near_const,
                    "value_gain_treat_all": round(gain_all, 4) if gain_all is not None else None,
                    "value_gain_treat_none": round(gain_none, 4) if gain_none is not None else None,
                },
                allowed_interpretation=(
                    "State the exact split covariate(s) and thresholds from the policy tree (never confusing them with treatment_median), "
                    "keep n_train distinct from n_treated_by_rule in the full analytic sample, and note if the rule is near-constant."
                ),
                explicit_prohibitions=m6_prohibs,
            )
        )

    # 2) Policy value evaluation (M7)
    if m7:
        pv = _f(m7.get("policy_value"))
        v_all = _f(m7.get("value_treat_all"))
        v_none = _f(m7.get("value_treat_none"))
        gain = _f(m7.get("value_gain_vs_best_constant"))
        g_lo = _f(m7.get("gain_ci_lower"))
        g_hi = _f(m7.get("gain_ci_upper"))
        ov_zero = _ci_overlaps_zero(g_lo, g_hi)
        best_const = (
            "treat_all"
            if (v_all is not None and (v_none is None or v_all >= v_none))
            else "treat_none"
        )
        beats_best = bool(gain is not None and gain > 0 and ov_zero is False)
        m7_vk, m7_vr = _bind_vals(
            val_index,
            {
                "policy_value": "results.estimates.M7.policy_value",
                "value_treat_all": "results.estimates.M7.value_treat_all",
                "value_treat_none": "results.estimates.M7.value_treat_none",
                "value_gain_vs_best_constant": "results.estimates.M7.value_gain_vs_best_constant",
                "gain_ci_lower": "results.estimates.M7.gain_ci_lower",
                "gain_ci_upper": "results.estimates.M7.gain_ci_upper",
                "n": "results.estimates.M7.n",
            },
        )
        m7_prohibs = [
            f"Best constant benchmark is '{best_const}' — DO NOT conflate gain vs. treat-none with gain vs. best constant policy.",
            "DO NOT claim in Limitations that policy values or cross-fitted value gains were not reported.",
        ]
        if not beats_best:
            m7_prohibs.append(
                f"Learned rule does NOT outperform {best_const} (gain={gain:.4f}, 95% CI overlaps zero={ov_zero}) — DO NOT claim the learned policy improves over {best_const}."
                if gain is not None
                else f"Learned rule does NOT reliably outperform {best_const} — DO NOT claim improvement."
            )
        if manipulable is False:
            m7_prohibs.append(
                "research_spec sets manipulable_treatment=false — DO NOT prescribe clinical or policy deployment; frame strictly as an observational individualized rule evaluation."
            )
        cards.append(
            _make_card(
                claim_id="CLM_ITR_POLICY_VALUE",
                family="causal_itr",
                section_scope=["Abstract", "Results", "Discussion"],
                estimand="Cross-fitted policy value and gain over best constant rule (M7)",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=m7_vk,
                val_rendered=m7_vr,
                printed_in=_find_table_ref(display_schemas, ("itr_tab2_policy_values",), "Table 2 (tab:itr_tab2_policy_values)"),
                computed_facts={
                    "policy_value": round(pv, 4) if pv is not None else None,
                    "value_treat_all": round(v_all, 4) if v_all is not None else None,
                    "value_treat_none": round(v_none, 4) if v_none is not None else None,
                    "best_constant_policy": best_const,
                    "value_gain_vs_best_constant": round(gain, 4) if gain is not None else None,
                    "ci_overlaps_zero": ov_zero,
                    "direction": _direction_label(gain),
                    "learned_beats_best_constant": beats_best,
                },
                allowed_interpretation=(
                    "Report cross-fitted policy value, treat-all and treat-none values, and gain vs. best constant policy with its 95% CI."
                ),
                explicit_prohibitions=m7_prohibs,
            )
        )

        # 3) Subgroup value parity (with exact ranked spread ordering across all groupings!)
        svp = m7.get("subgroup_value_parity") if isinstance(m7.get("subgroup_value_parity"), Mapping) else {}
        if svp:
            sg_groups: dict[str, Any] = {}
            sg_prohibs: list[str] = []
            spread_ranking: list[dict[str, Any]] = []
            for gname, levels in svp.items():
                if not isinstance(levels, Mapping):
                    continue
                scored = []
                for lname, lval in levels.items():
                    if not isinstance(lval, Mapping):
                        continue
                    v = _f(lval.get("policy_value"))
                    lo = _f(lval.get("ci_lower"))
                    hi = _f(lval.get("ci_upper"))
                    if v is not None:
                        scored.append((str(lname), v, lo, hi, _i(lval.get("n"))))
                n_pairs, n_ov = 0, 0
                non_ov: list[str] = []
                for i in range(len(scored)):
                    for j in range(i + 1, len(scored)):
                        ov = _cis_overlap(scored[i][2], scored[i][3], scored[j][2], scored[j][3])
                        if ov is not None:
                            n_pairs += 1
                            if ov:
                                n_ov += 1
                            else:
                                non_ov.append(f"{scored[i][0]} vs {scored[j][0]}")
                min_s = min(scored, key=lambda x: x[1]) if scored else None
                max_s = max(scored, key=lambda x: x[1]) if scored else None
                g_spread = round(max_s[1] - min_s[1], 4) if (min_s and max_s) else None
                sg_groups[str(gname)] = {
                    "all_cis_overlap": n_pairs > 0 and n_ov == n_pairs,
                    "n_pairs_overlapping": n_ov,
                    "n_pairs_checked": n_pairs,
                    "non_overlapping_pairs": non_ov,
                    "min_level": {"level": min_s[0], "policy_value": round(min_s[1], 4)} if min_s else None,
                    "max_level": {"level": max_s[0], "policy_value": round(max_s[1], 4)} if max_s else None,
                    "value_spread": g_spread,
                }
                if g_spread is not None and min_s and max_s:
                    spread_ranking.append(
                        {
                            "group": str(gname),
                            "spread": g_spread,
                            "min_level": min_s[0],
                            "min_val": round(min_s[1], 4),
                            "max_level": max_s[0],
                            "max_val": round(max_s[1], 4),
                        }
                    )
                if n_pairs > 0 and n_ov == n_pairs:
                    sg_prohibs.append(
                        f"All {gname} subgroup policy-value 95% CIs overlap — DO NOT claim statistically reliable subgroup value differences in {gname}."
                    )
            spread_ranking.sort(key=lambda x: x["spread"], reverse=True)
            if len(spread_ranking) >= 2:
                rank_str = " > ".join(
                    f"{r['group']} ({r['spread']:.4f}: {r['min_level']} {r['min_val']:.4f} to {r['max_level']} {r['max_val']:.4f})"
                    for r in spread_ranking
                )
                widest = spread_ranking[0]
                smaller_names = ", ".join(r["group"] for r in spread_ranking[1:])
                sg_prohibs.insert(
                    0,
                    f"RANKED SUBGROUP POLICY-VALUE SPREADS (widest to narrowest): {rank_str}. "
                    f"The WIDEST spread is {widest['group']} ({widest['spread']:.4f}) — NEVER describe a smaller grouping ({smaller_names}) as 'the widest'!",
                )
            cards.append(
                _make_card(
                    claim_id="CLM_ITR_SUBGROUPS",
                    family="causal_itr",
                    section_scope=["Results", "Discussion"],
                    estimand="Subgroup policy-value parity and ranked spreads across groupings (M7)",
                    population="subgroup:all_evaluated",
                    sample_stage="analytic_pre_trim",
                    val_keys={},
                    val_rendered={},
                    printed_in=_find_table_ref(display_schemas, ("itr_tab3_subgroups",), "Table 3 (tab:itr_tab3_subgroups)"),
                    computed_facts={
                        "ci_overlaps_reference": any(g.get("all_cis_overlap") for g in sg_groups.values()),
                        "ranked_groupings_by_spread": spread_ranking,
                        "groups": sg_groups,
                    },
                    allowed_interpretation="Report subgroup policy values with 95% CIs, obeying the exact widest-to-narrowest spread ranking across groupings and noting overlapping vs. non-overlapping intervals accurately.",
                    explicit_prohibitions=sg_prohibs,
                )
            )

    # 4) Baseline M1 ATT/ATE and sensitivity (if present)
    if m1:
        pt = _f(m1.get("att") if m1.get("att") is not None else m1.get("point_estimate"))
        lo = _f(m1.get("ci_lower"))
        hi = _f(m1.get("ci_upper"))
        m1_vk, m1_vr = _bind_vals(
            val_index,
            {
                "m1_estimate": ("results.estimates.M1.att", "results.estimates.M1.point_estimate"),
                "m1_ci_lower": "results.estimates.M1.ci_lower",
                "m1_ci_upper": "results.estimates.M1.ci_upper",
            },
        )
        cards.append(
            _make_card(
                claim_id="CLM_ITR_BASELINE_EFFECT",
                family="causal_itr",
                section_scope=["Results", "Discussion"],
                estimand=f"Average effect baseline ({m1.get('estimand', 'ATT')}, M1)",
                population="treated" if str(m1.get("estimand", "")).upper() == "ATT" else "analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=m1_vk,
                val_rendered=m1_vr,
                printed_in="json_only",
                computed_facts={
                    "point_estimate": round(pt, 4) if pt is not None else None,
                    "ci_overlaps_zero": _ci_overlaps_zero(lo, hi),
                    "direction": _direction_label(pt),
                },
                allowed_interpretation="Report the M1 average effect baseline as context alongside the M6/M7 individualized policy evaluation.",
                explicit_prohibitions=[
                    "DO NOT conflate the M1 average treatment effect with the M7 learned policy value or policy-value gain.",
                ],
            )
        )

    sens = res.get("sensitivity") if isinstance(res.get("sensitivity"), Mapping) else {}
    ev_pt = _f(sens.get("e_value_point"))
    ev_ci = _f(sens.get("e_value_ci"))
    if ev_pt is not None or ev_ci is not None:
        s_vk, s_vr = _bind_vals(
            val_index,
            {
                "e_value_point": "results.sensitivity.e_value_point",
                "e_value_ci": "results.sensitivity.e_value_ci",
            },
        )
        cards.append(
            _make_card(
                claim_id="CLM_ITR_SENSITIVITY",
                family="causal_itr",
                section_scope=["Results", "Discussion", "Limitations"],
                estimand="Unmeasured confounding sensitivity (E-value)",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=s_vk,
                val_rendered=s_vr,
                printed_in="json_only",
                computed_facts={
                    "e_value_recorded": True,
                    "e_value_point": round(ev_pt, 4) if ev_pt is not None else None,
                    "e_value_ci": round(ev_ci, 4) if ev_ci is not None else None,
                },
                allowed_interpretation="Interpret E-values continuously as minimum confounder association strength needed to nullify the estimate.",
                explicit_prohibitions=[
                    "DO NOT invent an unrecorded binary E-value cutoff such as 1.5; interpret E-value continuously.",
                    "E-values ARE recorded — DO NOT claim they were omitted in Limitations.",
                ],
            )
        )

    return cards


# ---------------------------------------------------------------------------
# Family 4: Causal DiD
# ---------------------------------------------------------------------------


def _compile_causal_did_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    ests = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
    did_blk = (
        res.get("did")
        or ests.get("did")
        or ests.get("M1")
        or (next(iter(ests.values())) if ests else {})
    )
    if not isinstance(did_blk, Mapping):
        did_blk = {}

    pt = _f(did_blk.get("att") if did_blk.get("att") is not None else did_blk.get("point_estimate"))
    se = _f(did_blk.get("se"))
    lo = _f(did_blk.get("ci_lower"))
    hi = _f(did_blk.get("ci_upper"))
    ov_zero = _ci_overlaps_zero(lo, hi)

    vk, vr = _bind_vals(
        val_index,
        {
            "did_att": ("results.did.att", "results.estimates.did.point_estimate", "results.estimates.M1.point_estimate"),
            "did_se": ("results.did.se", "results.estimates.did.se", "results.estimates.M1.se"),
            "did_ci_lower": ("results.did.ci_lower", "results.estimates.did.ci_lower", "results.estimates.M1.ci_lower"),
            "did_ci_upper": ("results.did.ci_upper", "results.estimates.did.ci_upper", "results.estimates.M1.ci_upper"),
        },
    )
    prohibs: list[str] = []
    if ov_zero is True:
        prohibs.append("DiD 95% CI includes zero — DO NOT claim a statistically significant policy/treatment effect.")

    # Parallel trends / event study pre-leads
    pt_blk = res.get("parallel_trends") if isinstance(res.get("parallel_trends"), Mapping) else {}
    pt_p = _f(pt_blk.get("p_value") or pt_blk.get("joint_p_value"))
    ev_study = res.get("event_study") if isinstance(res.get("event_study"), (list, Mapping)) else None
    pre_lead_violations: list[str] = []
    if isinstance(ev_study, list):
        for row in ev_study:
            if not isinstance(row, Mapping):
                continue
            rel_t = _i(row.get("relative_time") if row.get("relative_time") is not None else row.get("period"))
            if rel_t is not None and rel_t < 0:
                l_lo = _f(row.get("ci_lower"))
                l_hi = _f(row.get("ci_upper"))
                if _ci_overlaps_zero(l_lo, l_hi) is False:
                    pre_lead_violations.append(f"t={rel_t}")
    pretrends_fail = bool((pt_p is not None and pt_p < 0.05) or pre_lead_violations)
    if pretrends_fail:
        prohibs.append(
            f"Pre-trends test indicates violation (p={pt_p}, violating leads={pre_lead_violations}) — DO NOT claim parallel trends hold or unbiased causal identification."
        )

    cards.append(
        _make_card(
            claim_id="CLM_DID_PRIMARY_ESTIMATE",
            family="causal_did",
            section_scope=["Abstract", "Method", "Results", "Discussion", "Limitations"],
            estimand="Difference-in-Differences ATT and parallel-trends diagnostics",
            population="treated",
            sample_stage="analytic_pre_trim",
            val_keys=vk,
            val_rendered=vr,
            printed_in=_find_table_ref(display_schemas, ("cau_tab2_estimates",), "json_only"),
            computed_facts={
                "point_estimate": round(pt, 4) if pt is not None else None,
                "se": round(se, 4) if se is not None else None,
                "ci_overlaps_zero": ov_zero,
                "direction": _direction_label(pt),
                "parallel_trends_p": round(pt_p, 4) if pt_p is not None else None,
                "pre_lead_violations": pre_lead_violations,
                "parallel_trends_failed": pretrends_fail,
            },
            allowed_interpretation=(
                "Report the DiD ATT with its 95% CI alongside pre-trend/event-study diagnostics, qualifying causal claims whenever parallel trends fail."
            ),
            explicit_prohibitions=prohibs,
        )
    )
    return cards


# ---------------------------------------------------------------------------
# Family 5: Psychometrics
# ---------------------------------------------------------------------------


def _compile_psychometrics_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
    ctt = mr.get("P1_ctt") if isinstance(mr.get("P1_ctt"), Mapping) else {}
    omega = mr.get("P2_omega") if isinstance(mr.get("P2_omega"), Mapping) else {}
    cfa = mr.get("P3_cfa") if isinstance(mr.get("P3_cfa"), Mapping) else {}
    cfa_mlr = mr.get("P3_cfa_numeric_sensitivity") if isinstance(mr.get("P3_cfa_numeric_sensitivity"), Mapping) else {}
    grm = mr.get("P4_grm") if isinstance(mr.get("P4_grm"), Mapping) else (
        mr.get("P4_irt") if isinstance(mr.get("P4_irt"), Mapping) else {}
    )
    grm_key = "P4_grm" if isinstance(mr.get("P4_grm"), Mapping) else "P4_irt"
    dif = mr.get("P5_dif") if isinstance(mr.get("P5_dif"), Mapping) else {}
    inv = mr.get("P6_invariance") if isinstance(mr.get("P6_invariance"), Mapping) else {}

    # Detect number of ordinal response categories from P1_ctt item distributions
    # and build a complete deterministic item_code -> exact human item_label map.
    n_categories: int | None = None
    ctt_items = ctt.get("items") if isinstance(ctt.get("items"), list) else []
    item_label_map: dict[str, str] = {}
    try:
        from src import tables as _tmod_psy

        for _k, _v in (_tmod_psy.variable_label_map(None, dict(dr)) or {}).items():
            if _k and _v:
                item_label_map[str(_k)] = str(_v)
    except Exception:  # noqa: BLE001
        pass
    for _blk_items in (
        ctt_items,
        cfa.get("loadings") if isinstance(cfa.get("loadings"), list) else [],
        cfa_mlr.get("loadings") if isinstance(cfa_mlr.get("loadings"), list) else [],
        *[
            (gblk.get("items") if isinstance(gblk, Mapping) and isinstance(gblk.get("items"), list) else [])
            for gblk in dif.values()
        ],
    ):
        for _row in _blk_items:
            if not isinstance(_row, Mapping):
                continue
            _ic = str(_row.get("item") or "").strip()
            _il = str(_row.get("item_label") or _row.get("label") or "").strip()
            if _ic and _il and _il != _ic:
                item_label_map[_ic] = _il

    def _ilbl(code: str) -> str:
        lbl = item_label_map.get(code)
        return f"'{lbl}' ({code})" if (lbl and lbl != code) else code

    rev_block = dr.get("reverse_coding") if isinstance(dr.get("reverse_coding"), Mapping) else {}
    rev_items_map = rev_block.get("items") if isinstance(rev_block.get("items"), Mapping) else {}
    rev_item_codes: set[str] = {str(k) for k in rev_items_map.keys()}

    for it in ctt_items:
        if isinstance(it, Mapping) and isinstance(it.get("response_distribution"), Mapping):
            n_categories = len(it["response_distribution"])
            break

    # 1) CTT & Reliability (including EXACT min/max item mean/SD across ALL items + missingness disambiguation!)
    if ctt or omega:
        alpha = _f(ctt.get("cronbach_alpha"))
        alpha_lw = _f(ctt.get("alpha_listwise"))
        om_tot = _f(omega.get("omega_total"))
        om_src = str(omega.get("from_loadings") or "WLSMV")
        item_means: list[tuple[int, str, float]] = []
        item_sds: list[tuple[int, str, float]] = []
        lowest_cat_not_min_items: list[str] = []
        for idx_i, it in enumerate(ctt_items):
            if not isinstance(it, Mapping):
                continue
            iname = str(it.get("item") or f"item_{idx_i}")
            mv = _f(it.get("mean"))
            sv = _f(it.get("sd"))
            if mv is not None:
                item_means.append((idx_i, iname, mv))
            if sv is not None:
                item_sds.append((idx_i, iname, sv))
            rdist = it.get("response_distribution") if isinstance(it.get("response_distribution"), Mapping) else {}
            if len(rdist) >= 2:
                try:
                    ordered_cats = sorted(
                        [(int(str(k).strip()), _f(v)) for k, v in rdist.items() if _f(v) is not None],
                        key=lambda x: x[0],
                    )
                except ValueError:
                    ordered_cats = []
                if len(ordered_cats) >= 2:
                    lo_cat, lo_pct = ordered_cats[0]
                    min_cat, min_pct = min(ordered_cats, key=lambda x: x[1] if x[1] is not None else 1e9)
                    if lo_pct is not None and min_pct is not None and min_cat != lo_cat and min_pct < lo_pct - 1e-6:
                        lowest_cat_not_min_items.append(
                            f"{_ilbl(iname)} (cat {lo_cat}={lo_pct:.2f}% > cat {min_cat}={min_pct:.2f}%)"
                        )
        mean_min = min(item_means, key=lambda x: x[2]) if item_means else None
        mean_max = max(item_means, key=lambda x: x[2]) if item_means else None
        sd_min = min(item_sds, key=lambda x: x[2]) if item_sds else None
        sd_max = max(item_sds, key=lambda x: x[2]) if item_sds else None

        # Analytic-sample item missingness vs raw-extract item missingness
        analytic_miss = res.get("items_missingness") if isinstance(res.get("items_missingness"), Mapping) else {}
        analytic_miss_vals = [
            (str(k), _f(v)) for k, v in analytic_miss.items() if _f(v) is not None
        ]
        raw_miss = dr.get("missingness_summary") if isinstance(dr.get("missingness_summary"), Mapping) else {}
        item_code_set = {str(it.get("item")) for it in ctt_items if isinstance(it, Mapping) and it.get("item")}
        raw_miss_vals: list[tuple[str, float]] = []
        for k, v in raw_miss.items():
            if item_code_set and str(k) not in item_code_set:
                continue
            mv_raw = _f(v.get("pct_missing") if isinstance(v, Mapping) else v)
            if mv_raw is not None:
                raw_miss_vals.append((str(k), mv_raw))

        r_cands: dict[str, str] = {
            "cronbach_alpha": "results.measurement_results.P1_ctt.cronbach_alpha",
            "alpha_listwise": "results.measurement_results.P1_ctt.alpha_listwise",
            "omega_total": "results.measurement_results.P2_omega.omega_total",
            "n_persons": "results.measurement_results.P1_ctt.n_persons",
            "n_complete": "results.measurement_results.P1_ctt.n_complete",
            "n_items": "results.measurement_results.P1_ctt.n_items",
        }
        if mean_min:
            r_cands["min_item_mean"] = f"results.measurement_results.P1_ctt.items.{mean_min[0]}.mean"
        if mean_max:
            r_cands["max_item_mean"] = f"results.measurement_results.P1_ctt.items.{mean_max[0]}.mean"
        if sd_min:
            r_cands["min_item_sd"] = f"results.measurement_results.P1_ctt.items.{sd_min[0]}.sd"
        if sd_max:
            r_cands["max_item_sd"] = f"results.measurement_results.P1_ctt.items.{sd_max[0]}.sd"
        r_vk, r_vr = _bind_vals(val_index, r_cands)
        r_prohibs = [
            "omega_total is computed from primary WLSMV CFA loadings ONLY (no MLR omega is recorded) — DO NOT claim reliability or omega is estimator-independent across WLSMV and MLR.",
            "Table 1 (psy_tab1_items) prints response distribution, mean, SD, and missingness — DO NOT claim Table 1 prints item-total correlations (item_total_r is JSON-only).",
        ]
        if mean_min and mean_max:
            r_prohibs.append(
                f"Across ALL {len(item_means)} items, item MEANS span EXACTLY {mean_min[2]:.2f} ({_ilbl(mean_min[1])}) to {mean_max[2]:.2f} ({_ilbl(mean_max[1])})"
                + (
                    f" and item SDs span EXACTLY {sd_min[2]:.2f} ({_ilbl(sd_min[1])}) to {sd_max[2]:.2f} ({_ilbl(sd_max[1])})"
                    if (sd_min and sd_max)
                    else ""
                )
                + " — NEVER swap an SD macro into the item-mean range or report a subset range as full-scale!"
            )
        if lowest_cat_not_min_items:
            r_prohibs.append(
                "The lowest response category is NOT the least-chosen category on every item — exceptions: "
                + "; ".join(lowest_cat_not_min_items[:5])
                + " — NEVER write 'the lowest category was chosen least often on every item'!"
            )
        if analytic_miss_vals and raw_miss_vals:
            a_lo, a_hi = min(v for _, v in analytic_miss_vals if v is not None), max(v for _, v in analytic_miss_vals if v is not None)
            r_min_it = min(raw_miss_vals, key=lambda x: x[1])
            r_max_it = max(raw_miss_vals, key=lambda x: x[1])
            r_prohibs.append(
                f"Distinguish analytic-sample item missingness (results.items_missingness: {a_lo:.2f}%–{a_hi:.2f}%, printed in Table 1) from raw-extract missingness (data_report.missingness_summary: {r_min_it[1]:.2f}% on {_ilbl(r_min_it[0])} to {r_max_it[1]:.2f}% on {_ilbl(r_max_it[0])}) — NEVER conflate the two or swap item labels!"
            )
        cards.append(
            _make_card(
                claim_id="CLM_PSY_CTT_RELIABILITY",
                family="psychometrics",
                section_scope=["Abstract", "Method", "Results", "Discussion"],
                estimand="Item descriptives (all items), Cronbach's alpha, and McDonald's omega",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=r_vk,
                val_rendered=r_vr,
                printed_in=_find_table_ref(display_schemas, ("psy_tab1_items",), "Table 1 (tab:psy_tab1_items)"),
                computed_facts={
                    "n_items": _i(ctt.get("n_items")) or len(ctt_items),
                    "n_categories": n_categories,
                    "n_persons": _i(ctt.get("n_persons")),
                    "n_complete": _i(ctt.get("n_complete")),
                    "item_mean_range_all_items": (
                        {"min_item": _ilbl(mean_min[1]), "min": round(mean_min[2], 3), "max_item": _ilbl(mean_max[1]), "max": round(mean_max[2], 3)}
                        if (mean_min and mean_max)
                        else None
                    ),
                    "item_sd_range_all_items": (
                        {"min_item": _ilbl(sd_min[1]), "min": round(sd_min[2], 3), "max_item": _ilbl(sd_max[1]), "max": round(sd_max[2], 3)}
                        if (sd_min and sd_max)
                        else None
                    ),
                    "lowest_category_least_chosen_on_every_item": not bool(lowest_cat_not_min_items),
                    "cronbach_alpha": round(alpha, 4) if alpha is not None else None,
                    "alpha_listwise": round(alpha_lw, 4) if alpha_lw is not None else None,
                    "omega_total": round(om_tot, 4) if om_tot is not None else None,
                    "omega_source_estimator": om_src,
                    "mlr_omega_recorded": False,
                },
                allowed_interpretation=(
                    "Report item mean/SD range across ALL items (keeping means separate from SDs and citing exact item labels), Cronbach's alpha (pairwise and listwise N), and McDonald's omega (explicitly tied to primary WLSMV loadings)."
                ),
                explicit_prohibitions=r_prohibs,
            )
        )

    # 2) CFA Fit (WLSMV primary + MLR numeric sensitivity + fit_robust evaluation!)
    if cfa:
        fit = cfa.get("fit") if isinstance(cfa.get("fit"), Mapping) else {}
        fit_rob = cfa.get("fit_robust") if isinstance(cfa.get("fit_robust"), Mapping) else {}
        fit_rule = cfa.get("fit_rule") if isinstance(cfa.get("fit_rule"), Mapping) else {}
        thresh = fit_rule.get("thresholds") if isinstance(fit_rule.get("thresholds"), Mapping) else {}
        t_cfi = _f(thresh.get("cfi")) or 0.95
        t_tli = _f(thresh.get("tli")) or 0.95
        t_tli_ad = _f(thresh.get("tli_adequate")) or 0.90
        t_rmsea = _f(thresh.get("rmsea")) or 0.06
        t_srmr = _f(thresh.get("srmr")) or 0.08

        rob_cfi = _f(fit_rob.get("cfi.robust") if fit_rob.get("cfi.robust") is not None else fit_rob.get("cfi"))
        rob_tli = _f(fit_rob.get("tli.robust") if fit_rob.get("tli.robust") is not None else fit_rob.get("tli"))
        rob_rmsea = _f(fit_rob.get("rmsea.robust") if fit_rob.get("rmsea.robust") is not None else fit_rob.get("rmsea"))

        failing_robust: list[dict[str, Any]] = []
        if rob_cfi is not None and rob_cfi < t_cfi:
            failing_robust.append({"index": "cfi.robust", "raw": round(rob_cfi, 4), "threshold": t_cfi, "rule": f">= {t_cfi}"})
        if rob_tli is not None and rob_tli < t_tli_ad:
            failing_robust.append({"index": "tli.robust", "raw": round(rob_tli, 4), "threshold": t_tli_ad, "rule": f"adequate >= {t_tli_ad}"})
        if rob_rmsea is not None and rob_rmsea > t_rmsea:
            failing_robust.append({"index": "rmsea.robust", "raw": round(rob_rmsea, 4), "threshold": t_rmsea, "rule": f"<= {t_rmsea}"})

        mlr_fit = cfa_mlr.get("fit") if isinstance(cfa_mlr.get("fit"), Mapping) else {}
        mlr_rob = cfa_mlr.get("fit_robust") if isinstance(cfa_mlr.get("fit_robust"), Mapping) else {}

        cfa_vk, cfa_vr = _bind_vals(
            val_index,
            {
                "wlsmv_cfi": "results.measurement_results.P3_cfa.fit.cfi",
                "wlsmv_tli": "results.measurement_results.P3_cfa.fit.tli",
                "wlsmv_rmsea": "results.measurement_results.P3_cfa.fit.rmsea",
                "wlsmv_srmr": "results.measurement_results.P3_cfa.fit.srmr",
                "wlsmv_cfi_robust": "results.measurement_results.P3_cfa.fit_robust.cfi.robust",
                "wlsmv_tli_robust": "results.measurement_results.P3_cfa.fit_robust.tli.robust",
                "wlsmv_rmsea_robust": "results.measurement_results.P3_cfa.fit_robust.rmsea.robust",
                "mlr_cfi": "results.measurement_results.P3_cfa_numeric_sensitivity.fit.cfi",
                "mlr_tli": "results.measurement_results.P3_cfa_numeric_sensitivity.fit.tli",
                "mlr_rmsea": "results.measurement_results.P3_cfa_numeric_sensitivity.fit.rmsea",
                "mlr_srmr": "results.measurement_results.P3_cfa_numeric_sensitivity.fit.srmr",
                "mlr_rmsea_robust": "results.measurement_results.P3_cfa_numeric_sensitivity.fit_robust.rmsea.robust",
            },
        )
        cfa_prohibs = [
            "DO NOT claim Table 2 (psy_tab2_fit) prints fit_robust (cfi.robust, tli.robust, rmsea.robust) as table columns — fit_robust is JSON-only and must be reported in prose via \\val{}.",
            "Primary WLSMV CFA uses limited-information pairwise-present missing-data handling — DO NOT claim WLSMV uses FIML (only numeric MLR sensitivity can use FIML).",
        ]
        if failing_robust:
            fail_desc = "; ".join(f"{x['index']}={x['raw']:.3f} fails {x['rule']}" for x in failing_robust)
            cfa_prohibs.append(
                f"CRITICAL ROBUST FIT SHORTFALL ({fail_desc}) — DO NOT claim global fit passed cleanly in Abstract, Results, or Discussion without explicitly disclosing EVERY failing robust WLSMV index (even if a 2-decimal rounding like 0.945->0.95 masks the shortfall!)."
            )
        cards.append(
            _make_card(
                claim_id="CLM_PSY_CFA_FIT",
                family="psychometrics",
                section_scope=["Abstract", "Method", "Results", "Discussion"],
                estimand="CFA global fit (primary WLSMV naive & robust vs. MLR numeric sensitivity)",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=cfa_vk,
                val_rendered=cfa_vr,
                printed_in=_find_table_ref(display_schemas, ("psy_tab2_fit",), "Table 2 (tab:psy_tab2_fit)"),
                computed_facts={
                    "primary_estimator": str(cfa.get("estimator") or "WLSMV"),
                    "wlsmv_missing_handling": "pairwise_present_limited_information (NOT FIML)",
                    "naive_fit": {k: round(_f(v), 4) for k, v in fit.items() if _f(v) is not None},
                    "robust_fit": {k: round(_f(v), 4) for k, v in fit_rob.items() if _f(v) is not None},
                    "naive_overall_pass": fit_rule.get("overall_pass"),
                    "any_robust_index_fails": bool(failing_robust),
                    "failing_robust_indices": failing_robust,
                    "mlr_fit": {k: round(_f(v), 4) for k, v in mlr_fit.items() if _f(v) is not None} if mlr_fit else None,
                    "mlr_robust_fit": {k: round(_f(v), 4) for k, v in mlr_rob.items() if _f(v) is not None} if mlr_rob else None,
                },
                allowed_interpretation=(
                    "Report both standard/scaled and robust WLSMV fit indices alongside MLR sensitivity fit, disclosing every index that misses its pre-specified rule threshold."
                ),
                explicit_prohibitions=cfa_prohibs,
            )
        )

    # 3) CFA Loadings min/max range for BOTH WLSMV and MLR (kills M1 R5 psy_els 0.87 vs 0.88 error!)
    def _loading_range(block: Mapping[str, Any], prefix: str) -> dict[str, Any] | None:
        raw_ld = block.get("loadings")
        rows_ld: list[tuple[int, str, float, float | None]] = []
        if isinstance(raw_ld, list):
            for idx_l, row in enumerate(raw_ld):
                if isinstance(row, Mapping):
                    val = _f(row.get("est_std") if row.get("est_std") is not None else row.get("loading"))
                    se = _f(row.get("se"))
                    if val is not None:
                        rows_ld.append((idx_l, str(row.get("item") or idx_l), val, se))
        if not rows_ld:
            return None
        min_r = min(rows_ld, key=lambda x: x[2])
        max_r = max(rows_ld, key=lambda x: x[2])
        ses = [r[3] for r in rows_ld if r[3] is not None]
        return {
            "n_items": len(rows_ld),
            "item_rank_order_asc": [r[1] for r in sorted(rows_ld, key=lambda x: x[2])],
            "min_item": min_r[1],
            "min_item_label": item_label_map.get(min_r[1], min_r[1]),
            "min_idx": min_r[0],
            "min_raw": round(min_r[2], 4),
            "min_3dp": f"{min_r[2]:.3f}",
            "min_2dp": f"{min_r[2]:.2f}",
            "min_key": f"{prefix}.loadings.{min_r[0]}.est_std",
            "max_item": max_r[1],
            "max_item_label": item_label_map.get(max_r[1], max_r[1]),
            "max_idx": max_r[0],
            "max_raw": round(max_r[2], 4),
            "max_3dp": f"{max_r[2]:.3f}",
            "max_2dp": f"{max_r[2]:.2f}",
            "max_key": f"{prefix}.loadings.{max_r[0]}.est_std",
            "min_se": round(min(ses), 4) if ses else None,
            "max_se": round(max(ses), 4) if ses else None,
            "by_item": {r[1]: round(r[2], 4) for r in rows_ld},
        }

    wlsmv_rng = _loading_range(cfa, "results.measurement_results.P3_cfa") if cfa else None
    mlr_rng = _loading_range(cfa_mlr, "results.measurement_results.P3_cfa_numeric_sensitivity") if cfa_mlr else None
    if wlsmv_rng or mlr_rng:
        ld_cands: dict[str, str] = {}
        ld_prohibs: list[str] = []
        same_rank_order: bool | None = None
        rev_atten: list[tuple[str, float]] = []
        fwd_atten: list[tuple[str, float]] = []
        if wlsmv_rng and mlr_rng:
            same_rank_order = wlsmv_rng["item_rank_order_asc"] == mlr_rng["item_rank_order_asc"]
            if not same_rank_order:
                ld_prohibs.append(
                    f"WLSMV item loading rank order ({' < '.join(wlsmv_rng['item_rank_order_asc'])}) DIFFERS from MLR ({' < '.join(mlr_rng['item_rank_order_asc'])}) — DO NOT claim both estimators agree on the exact ordering of items."
                )
            w_by = wlsmv_rng.get("by_item") or {}
            m_by = mlr_rng.get("by_item") or {}
            for _ic, _wv in w_by.items():
                if _ic in m_by:
                    diff = round(float(_wv) - float(m_by[_ic]), 4)
                    if _ic in rev_item_codes:
                        rev_atten.append((_ic, diff))
                    else:
                        fwd_atten.append((_ic, diff))
            if rev_atten:
                r_lo = min(d for _, d in rev_atten)
                r_hi = max(d for _, d in rev_atten)
                fwd_note = (
                    f" (forward-keyed items: {min(d for _, d in fwd_atten):.3f} to {max(d for _, d in fwd_atten):.3f})"
                    if fwd_atten
                    else ""
                )
                ld_prohibs.append(
                    f"WLSMV-to-MLR continuous-scoring attenuation on reverse-keyed items spans EXACTLY {r_lo:.3f} to {r_hi:.3f}{fwd_note} — NEVER approximate reverse-item attenuation outside [{r_lo:.2f}, {r_hi:.2f}] (e.g. DO NOT say 'roughly a tenth' when attenuation is {r_lo:.2f}–{r_hi:.2f})!"
                )
        if wlsmv_rng:
            ld_cands["wlsmv_min_loading"] = wlsmv_rng["min_key"]
            ld_cands["wlsmv_max_loading"] = wlsmv_rng["max_key"]
            ld_prohibs.append(
                f"Primary WLSMV standardized loadings: WEAKEST is {_ilbl(wlsmv_rng['min_item'])} ({wlsmv_rng['min_3dp']} / {wlsmv_rng['min_2dp']}) and STRONGEST is {_ilbl(wlsmv_rng['max_item'])} ({wlsmv_rng['max_3dp']} / {wlsmv_rng['max_2dp']}) across ALL {wlsmv_rng['n_items']} items — NEVER swap item wordings or misquote min/max endpoints!"
            )
        if mlr_rng:
            ld_cands["mlr_min_loading"] = mlr_rng["min_key"]
            ld_cands["mlr_max_loading"] = mlr_rng["max_key"]
            ld_prohibs.append(
                f"Numeric-sensitivity MLR standardized loadings: WEAKEST is {_ilbl(mlr_rng['min_item'])} ({mlr_rng['min_3dp']} / {mlr_rng['min_2dp']}) and STRONGEST is {_ilbl(mlr_rng['max_item'])} ({mlr_rng['max_3dp']} / {mlr_rng['max_2dp']}) across ALL {mlr_rng['n_items']} items — cite \\val{{{mlr_rng['min_key']}}} and \\val{{{mlr_rng['max_key']}}} and NEVER misstate endpoints!"
            )
            ld_prohibs.append(
                "MLR sensitivity loadings are JSON-only unless explicitly printed in Table 3 — DO NOT claim Table 3 prints MLR loadings."
            )
        ld_vk, ld_vr = _bind_vals(val_index, ld_cands)
        cards.append(
            _make_card(
                claim_id="CLM_PSY_CFA_LOADINGS",
                family="psychometrics",
                section_scope=["Results", "Discussion"],
                estimand="Exact standardized factor loading ranges, item labels, and WLSMV-vs-MLR attenuation",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=ld_vk,
                val_rendered=ld_vr,
                printed_in=_find_table_ref(display_schemas, ("psy_tab3_loadings",), "Table 3 (tab:psy_tab3_loadings)"),
                computed_facts={
                    "wlsmv_loadings_range": {k: v for k, v in wlsmv_rng.items() if k != "by_item"} if wlsmv_rng else None,
                    "mlr_loadings_range": {k: v for k, v in mlr_rng.items() if k != "by_item"} if mlr_rng else None,
                    "reverse_item_wlsmv_minus_mlr_range": (
                        [round(min(d for _, d in rev_atten), 3), round(max(d for _, d in rev_atten), 3)]
                        if rev_atten
                        else None
                    ),
                    "forward_item_wlsmv_minus_mlr_range": (
                        [round(min(d for _, d in fwd_atten), 3), round(max(d for _, d in fwd_atten), 3)]
                        if fwd_atten
                        else None
                    ),
                    "same_item_rank_order": same_rank_order,
                },
                allowed_interpretation=(
                    "Cite exact weakest/strongest items using their exact recorded item_label and \\val{} keys, and state exact WLSMV-to-MLR attenuation magnitudes."
                ),
                explicit_prohibitions=ld_prohibs,
            )
        )

    # 4) IRT / Graded Response Model (k categories -> k - 1 thresholds; theta_grid != thresholds)
    if grm:
        params = grm.get("params") if isinstance(grm.get("params"), list) else (
            grm.get("item_parameters") if isinstance(grm.get("item_parameters"), list) else []
        )
        n_thresholds: int | None = None
        a_items: list[tuple[str, float]] = []
        b_vals: list[float] = []
        for p in params:
            if not isinstance(p, Mapping):
                continue
            av = _f(p.get("a"))
            if av is not None:
                a_items.append((str(p.get("item") or ""), av))
            bv = p.get("b")
            if isinstance(bv, list) and bv:
                if n_thresholds is None:
                    n_thresholds = len(bv)
                for b_item in bv:
                    bf = _f(b_item)
                    if bf is not None:
                        b_vals.append(bf)
        a_vals = [x[1] for x in a_items]
        max_a_item = max(a_items, key=lambda x: x[1]) if a_items else None
        if n_categories is None and n_thresholds is not None:
            n_categories = n_thresholds + 1
        elif n_thresholds is None and n_categories is not None:
            n_thresholds = max(1, n_categories - 1)

        t_info = grm.get("test_information") if isinstance(grm.get("test_information"), list) else []
        t_grid = grm.get("theta_grid") if isinstance(grm.get("theta_grid"), list) else []
        peak_info: float | None = None
        peak_theta: float | None = None
        low_tail_info: tuple[float, float, float] | None = None
        high_tail_info: tuple[float, float, float] | None = None
        if t_info and len(t_info) == len(t_grid):
            paired = [(_f(info_v), _f(th_v)) for info_v, th_v in zip(t_info, t_grid)]
            valid_pairs = [(iv, tv) for iv, tv in paired if iv is not None and tv is not None]
            if valid_pairs:
                best_pair = max(valid_pairs, key=lambda x: x[0])
                peak_info = round(best_pair[0], 4)
                peak_theta = round(best_pair[1], 4)
                lo_p = min(valid_pairs, key=lambda x: x[1])
                hi_p = max(valid_pairs, key=lambda x: x[1])
                if lo_p[0] > 0:
                    low_tail_info = (round(lo_p[1], 2), round(lo_p[0], 4), round(1.0 / math.sqrt(lo_p[0]), 2))
                if hi_p[0] > 0:
                    high_tail_info = (round(hi_p[1], 2), round(hi_p[0], 4), round(1.0 / math.sqrt(hi_p[0]), 2))

        grm_vk, grm_vr = _bind_vals(
            val_index,
            {
                "marginal_reliability": f"results.measurement_results.{grm_key}.marginal_reliability",
                "grm_n": f"results.measurement_results.{grm_key}.n",
                "central_1sd_min_info": f"results.measurement_results.{grm_key}.central_band_1sd_min_info",
                "central_1p25sd_min_info": f"results.measurement_results.{grm_key}.central_band_1p25sd_min_info",
            },
        )
        grm_prohibs = [
            f"Response scale has {n_categories} categories, so a graded response model (GRM) has EXACTLY {n_thresholds} (= {n_categories} - 1) ordered thresholds per item — NEVER write '{n_categories} thresholds'!"
            if n_categories is not None and n_thresholds is not None
            else "A k-category graded response model (GRM) always has k - 1 ordered thresholds per item — NEVER k thresholds.",
            f"DO NOT cite theta_grid plotting coordinates (results.measurement_results.{grm_key}.theta_grid.*) as item difficulty/threshold parameters b.",
            "Test information I(theta) PEAKS in the central trait region and FALLS toward zero in the tails, whereas conditional standard error (CSEM = 1/sqrt(I)) RISES in the tails — NEVER state that test information rises toward the tails or report CSEM values as test information!",
        ]
        if max_a_item:
            grm_prohibs.append(
                f"Highest GRM discrimination parameter a belongs to item {max_a_item[0]} (a={max_a_item[1]:.3f}) — DO NOT attribute the maximum discrimination to another item."
            )
        cards.append(
            _make_card(
                claim_id="CLM_PSY_IRT_GRM",
                family="psychometrics",
                section_scope=["Abstract", "Method", "Results", "Discussion"],
                estimand="Graded response model (GRM) item parameters and test information curve",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys=grm_vk,
                val_rendered=grm_vr,
                printed_in=_find_table_ref(display_schemas, ("psy_fig1_information",), "Figure 1 (fig:psy_fig1_information)"),
                computed_facts={
                    "n_categories": n_categories,
                    "n_thresholds": n_thresholds,
                    "marginal_reliability": round(_f(grm.get("marginal_reliability")), 4) if _f(grm.get("marginal_reliability")) is not None else None,
                    "discrimination_a_range": [round(min(a_vals), 3), round(max(a_vals), 3)] if a_vals else None,
                    "max_discrimination_item": {"item": max_a_item[0], "a": round(max_a_item[1], 3)} if max_a_item else None,
                    "threshold_b_range": [round(min(b_vals), 3), round(max(b_vals), 3)] if b_vals else None,
                    "test_information_peak": peak_info,
                    "test_information_peak_theta": peak_theta,
                    "csem_at_peak": round(1.0 / math.sqrt(peak_info), 3) if (peak_info and peak_info > 0) else None,
                    "low_tail_theta_info_csem": low_tail_info,
                    "high_tail_theta_info_csem": high_tail_info,
                },
                allowed_interpretation=(
                    f"Describe the GRM with {n_thresholds} thresholds per item (for {n_categories} categories), "
                    "citing peak test information at its exact theta grid point and never confusing theta_grid with item thresholds."
                ),
                explicit_prohibitions=grm_prohibs,
            )
        )

    # 5) DIF (p_overall vs delta_pseudo_r2 flagging, all vs most, p_uniform/p_nonuniform JSON-only)
    if dif:
        dif_groups: dict[str, Any] = {}
        dif_prohibs = [
            "DO NOT cite p_uniform or p_nonuniform as columns of Table 4 (psy_tab4_dif) — Table 4 prints ONLY Item, Delta R2, p (p_overall), and Flag; p_uniform and p_nonuniform are JSON-only.",
        ]
        for gname, gblk in dif.items():
            if not isinstance(gblk, Mapping):
                continue
            items = gblk.get("items") if isinstance(gblk.get("items"), list) else []
            n_it = len(items)
            p_lt_01_items = [
                it for it in items
                if isinstance(it, Mapping) and (_f(it.get("p_overall")) is not None and (_f(it.get("p_overall")) or 1.0) < 0.01)
            ]
            n_p_lt_01 = len(p_lt_01_items)
            n_flagged = sum(1 for it in items if isinstance(it, Mapping) and it.get("flagged") is True)
            dr2_vals = [
                (idx_d, str(it.get("item") or ""), _f(it.get("delta_pseudo_r2")))
                for idx_d, it in enumerate(items)
                if isinstance(it, Mapping) and _f(it.get("delta_pseudo_r2")) is not None
            ]
            max_dr2_idx, max_dr2_item, max_dr2 = max(dr2_vals, key=lambda x: x[2] or 0.0) if dr2_vals else (0, "", None)
            all_sig = (n_it > 0 and n_p_lt_01 == n_it)
            max_dr2_macro = ""
            for cand in (
                f"results.measurement_results.P5_dif.{gname}.items.{max_dr2_idx}.delta_pseudo_r2",
                f"results.measurement_results.P5_dif.{gname}.items.{max_dr2_item}.delta_pseudo_r2",
            ):
                if cand in val_index:
                    max_dr2_macro = f"\\val{{{cand}}}"
                    break
            rule_obj = gblk.get("rule") if isinstance(gblk.get("rule"), Mapping) else {}
            rule_thresh = rule_obj.get("thresholds") if isinstance(rule_obj.get("thresholds"), Mapping) else {}
            flag_dr2_t = _f(rule_thresh.get("delta_pseudo_r2")) or 0.02
            large_dr2_t = _f(rule_thresh.get("delta_pseudo_r2_large"))
            sig_labeled = [
                {
                    "item": str(it.get("item") or ""),
                    "item_label": item_label_map.get(str(it.get("item") or ""), str(it.get("item") or "")),
                    "p_overall": _f(it.get("p_overall")),
                    "delta_pseudo_r2": round(_f(it.get("delta_pseudo_r2")) or 0.0, 5),
                }
                for it in p_lt_01_items
            ]
            dif_groups[str(gname)] = {
                "n_items": n_it,
                "n_p_overall_lt_01": n_p_lt_01,
                "p_lt_01_items": sig_labeled,
                "all_items_p_overall_lt_01": all_sig,
                "n_flagged": n_flagged,
                "max_delta_pseudo_r2_item": _ilbl(max_dr2_item) if max_dr2_item else "",
                "max_delta_pseudo_r2_raw": round(max_dr2, 5) if max_dr2 is not None else None,
                "max_delta_pseudo_r2_3dp": f"{max_dr2:.3f}" if max_dr2 is not None else None,
                "max_delta_pseudo_r2_macro": max_dr2_macro or None,
                "flag_rule": f"p_overall < .01 AND delta_pseudo_r2 >= {flag_dr2_t:.2f}",
                "large_effect_threshold": large_dr2_t,
            }
            if large_dr2_t is not None and large_dr2_t > flag_dr2_t:
                dif_prohibs.append(
                    f"For DIF group {gname}, flagging requires p_overall < .01 AND delta_pseudo_r2 >= {flag_dr2_t:.2f} (NOT the large-effect band >= {large_dr2_t:.2f}) — NEVER claim an item must fall in the large ({large_dr2_t:.2f}) band to be flagged!"
                )
            if p_lt_01_items and not all_sig:
                sig_desc = "; ".join(
                    f"{_ilbl(x['item'])} (delta_R2={x['delta_pseudo_r2']:.4f})"
                    for x in sig_labeled[:6]
                )
                dif_prohibs.append(
                    f"For DIF group {gname}, EXACTLY {n_p_lt_01} of {n_it} item(s) reach p_overall < .01: {sig_desc} — NEVER attribute these p-values or delta_R2 values to other items!"
                )
            if all_sig:
                dif_prohibs.append(
                    f"For DIF group {gname}, ALL {n_it} of {n_it} items have p_overall < .01 — write 'all {n_it} items', NEVER 'most items'."
                )
            if max_dr2 is not None and 0.014 <= max_dr2 < 0.020:
                pct_of_thresh = int(round(100.0 * max_dr2 / 0.020))
                macro_hint = f" (cite via {max_dr2_macro}, NEVER type raw decimal digits)" if max_dr2_macro else ""
                dif_prohibs.append(
                    f"For DIF group {gname}, max delta_pseudo_r2 is {max_dr2:.3f} (item {_ilbl(max_dr2_item)}, raw {max_dr2:.5f} = {pct_of_thresh}% of the .020 cutoff){macro_hint} — DO NOT round it to .02 and write '.02 fell below .02', AND DO NOT describe all items as 'far below' or 'well below' the .020 threshold (state that it sits just below .020)."
                )
        if res.get("group_mean_comparison_permitted") is False:
            dif_prohibs.append(
                "group_mean_comparison_permitted is FALSE (measurement invariance was not established/run) — NEVER conclude from low DIF alone that group/sex comparisons of scale scores are safe, valid, or licensed!"
            )
        cards.append(
            _make_card(
                claim_id="CLM_PSY_DIF",
                family="psychometrics",
                section_scope=["Abstract", "Results", "Discussion"],
                estimand="Ordinal logistic DIF (p_overall < .01 AND McFadden delta pseudo-R2 >= .02)",
                population="complete_case",
                sample_stage="complete_case",
                val_keys={},
                val_rendered={},
                printed_in=_find_table_ref(display_schemas, ("psy_tab4_dif",), "Table 4 (tab:psy_tab4_dif)"),
                computed_facts={"groups": dif_groups},
                allowed_interpretation=(
                    "Distinguish statistical significance (p_overall < .01) from practical DIF flagging (delta_pseudo_r2 >= .02), stating exact counts and 3-decimal effect sizes."
                ),
                explicit_prohibitions=dif_prohibs,
            )
        )

    # 6) Measurement Invariance (P6_invariance)
    if inv:
        inv_groups: dict[str, Any] = {}
        for gname, gblk in inv.items():
            if not isinstance(gblk, Mapping) or gblk.get("error"):
                continue
            steps = gblk.get("steps")
            step_list = list(steps.values()) if isinstance(steps, Mapping) else (steps if isinstance(steps, list) else [])
            step_summaries = []
            for st in step_list:
                if not isinstance(st, Mapping):
                    continue
                step_summaries.append(
                    {
                        "step": st.get("step"),
                        "holds": st.get("holds"),
                        "delta_cfi": round(_f(st.get("delta_cfi")), 5) if _f(st.get("delta_cfi")) is not None else None,
                        "delta_rmsea": round(_f(st.get("delta_rmsea")), 5) if _f(st.get("delta_rmsea")) is not None else None,
                    }
                )
            inv_groups[str(gname)] = {
                "highest_level_held": gblk.get("highest_level_held"),
                "stopped_at": gblk.get("stopped_at"),
                "steps": step_summaries,
            }
        permitted = res.get("group_mean_comparison_permitted")
        inv_prohibs = [
            "DO NOT claim Table (psy_tab0_invariance) prints TLI, SRMR, p-values, or MLR invariance sensitivity rows as table columns.",
        ]
        if inv_groups:
            inv_prohibs.append(
                f"Multi-group invariance (P6_invariance) WAS estimated and recorded for {', '.join(inv_groups.keys())} — DO NOT claim 'no configural, metric, or scalar invariance model was estimated'."
            )
        if permitted is False:
            inv_prohibs.append(
                "group_mean_comparison_permitted is FALSE — DO NOT claim latent-mean comparisons across groups are licensed."
            )
        inv_num_sens = mr.get("P6_invariance_numeric_sensitivity") if isinstance(mr.get("P6_invariance_numeric_sensitivity"), Mapping) else {}
        inv_num_meta: dict[str, Any] = {}
        for gn, gb in inv_num_sens.items():
            if isinstance(gb, Mapping) and not gb.get("error"):
                inv_num_meta[str(gn)] = {
                    "estimator": gb.get("estimator"),
                    "missing": gb.get("missing"),
                    "highest_level_held": gb.get("highest_level_held"),
                }
        if inv_num_meta:
            desc_num = "; ".join(
                f"{gn}: estimator={m['estimator']}, missing={m['missing']}, held={m['highest_level_held']}"
                for gn, m in inv_num_meta.items()
            )
            inv_prohibs.append(
                f"Numeric-scored invariance sensitivity (P6_invariance_numeric_sensitivity) IS recorded ({desc_num}) — NEVER claim 'no ML invariance ladder was estimated' OR 'no missing-data handling is recorded for the numeric-scored sensitivity model'!"
            )
        cards.append(
            _make_card(
                claim_id="CLM_PSY_INVARIANCE",
                family="psychometrics",
                section_scope=["Abstract", "Results", "Discussion"],
                estimand="Multi-group measurement invariance ladder (configural -> metric -> scalar)",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys={},
                val_rendered={},
                printed_in=_find_table_ref(display_schemas, ("psy_tab0_invariance",), "Table 1 (tab:psy_tab0_invariance)"),
                computed_facts={
                    "group_mean_comparison_permitted": permitted,
                    "invariance_highest_level": res.get("invariance_highest_level"),
                    "groups": inv_groups,
                },
                allowed_interpretation=(
                    "Report the highest invariance level held for each grouping variable and whether latent-mean comparisons are licensed."
                ),
                explicit_prohibitions=inv_prohibs,
            )
        )

    # 7) Dedicated Item-Code <-> Exact Human Label & Extrema Binding Card (prevents item-wording swaps!)
    ordered_codes: list[str] = [
        str(it.get("item")) for it in ctt_items if isinstance(it, Mapping) and it.get("item")
    ]
    for _c in item_label_map.keys():
        if _c not in ordered_codes and (not ctt_items or _c in rev_item_codes):
            ordered_codes.append(_c)
    if ordered_codes and item_label_map:
        raw_miss_map = dr.get("missingness_summary") if isinstance(dr.get("missingness_summary"), Mapping) else {}
        item_table: dict[str, dict[str, Any]] = {}
        rev_corr_strs: list[str] = []
        raw_miss_pairs: list[tuple[str, float]] = []
        for code in ordered_codes:
            lbl = item_label_map.get(code, code)
            entry_it: dict[str, Any] = {"label": lbl}
            if code in rev_items_map and isinstance(rev_items_map[code], Mapping):
                rv = _f(rev_items_map[code].get("r_with_anchor"))
                entry_it["reversed"] = True
                if rv is not None:
                    entry_it["r_with_anchor"] = round(rv, 3)
                    rev_corr_strs.append(f"'{lbl}' ({code}): r={rv:.2f}")
            rm = raw_miss_map.get(code)
            rm_pct = _f(rm.get("pct_missing") if isinstance(rm, Mapping) else rm)
            if rm_pct is not None:
                entry_it["raw_pct_missing"] = round(rm_pct, 2)
                raw_miss_pairs.append((code, rm_pct))
            item_table[code] = entry_it
        map_prohibs: list[str] = [
            "EXACT ITEM-CODE TO HUMAN WORDING MAP (NEVER invent or swap item wordings in prose): "
            + "; ".join(f"{c}='{item_label_map.get(c, c)}'" for c in ordered_codes[:16])
            + "."
        ]
        if raw_miss_pairs:
            rm_min = min(raw_miss_pairs, key=lambda x: x[1])
            rm_max = max(raw_miss_pairs, key=lambda x: x[1])
            map_prohibs.append(
                f"EXACT raw-extract item missingness extrema: LOWEST={rm_min[1]:.2f}% on {_ilbl(rm_min[0])}; "
                f"HIGHEST={rm_max[1]:.2f}% on {_ilbl(rm_max[0])} — NEVER attach {rm_max[1]:.2f}% or {rm_min[1]:.2f}% to a different item wording!"
            )
        if rev_corr_strs:
            map_prohibs.append(
                "EXACT reverse-coded item correlations with anchor (data_report.reverse_coding.items): "
                + "; ".join(rev_corr_strs[:8])
                + " — NEVER attribute any reverse-coding r value to a different or invented item wording!"
            )
        cards.append(
            _make_card(
                claim_id="CLM_PSY_ITEM_LABELS_AND_EXTREMA",
                family="psychometrics",
                section_scope=["Method", "Results", "Discussion"],
                estimand="Authoritative item-code to human wording map, missingness extrema, and reverse-coding anchor correlations",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys={},
                val_rendered={},
                printed_in=_find_table_ref(display_schemas, ("psy_tab1_items",), "Table 1 (tab:psy_tab1_items)"),
                computed_facts={"items": item_table},
                allowed_interpretation=(
                    "Whenever referring to an item by its human wording in prose, copy the EXACT wording from this card's item-code map and verify every missingness %, reverse-coding r, loading, and DIF p-value against the exact matching item."
                ),
                explicit_prohibitions=map_prohibs,
            )
        )

    return cards


# ---------------------------------------------------------------------------
# Display schema prohibition cards (from display_schemas.json)
# ---------------------------------------------------------------------------


def _compile_display_cards(
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(display_schemas, Mapping):
        return []
    cards: list[dict[str, Any]] = []
    for t in display_schemas.get("tables") or []:
        if not isinstance(t, Mapping):
            continue
        did = str(t.get("display_id") or "")
        json_only = list(t.get("json_only_fields_not_in_display") or [])
        prohibs = list(t.get("prohibitions") or [])
        if not json_only and not prohibs:
            continue
        tnum = str(t.get("table_number") or "Table")
        cols = [str(c) for c in (t.get("printed_columns") or [])]
        cards.append(
            _make_card(
                claim_id=f"CLM_DISPLAY_{did.upper()}",
                family="display",
                section_scope=["Method", "Results", "Discussion"],
                estimand=f"Exact printed schema of {tnum} ({did})",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys={},
                val_rendered={},
                printed_in=f"{tnum} (tab:{did})",
                computed_facts={
                    "printed_columns": cols,
                    "n_rows": t.get("n_rows"),
                    "json_only_fields_not_in_display": json_only[:16],
                    "compile_status": t.get("compile_status"),
                },
                allowed_interpretation=(
                    f"Refer to {tnum} (\\ref{{tab:{did}}}) ONLY for its printed columns: {', '.join(cols)}."
                ),
                explicit_prohibitions=prohibs
                or [
                    f"DO NOT cite {', '.join(json_only[:8])} as columns of {tnum} (tab:{did}) — JSON-only."
                ],
            )
        )
    for fig in display_schemas.get("figures") or []:
        if not isinstance(fig, Mapping):
            continue
        fid = str(fig.get("display_id") or "")
        prohibs = list(fig.get("prohibitions") or [])
        if not fid or not prohibs:
            continue
        fnum = str(fig.get("figure_number") or "Figure")
        cards.append(
            _make_card(
                claim_id=f"CLM_DISPLAY_{fid.upper()}",
                family="display",
                section_scope=["Method", "Results", "Discussion"],
                estimand=f"Verified figure provenance for {fnum} ({fid})",
                population="analytic_sample",
                sample_stage="analytic_pre_trim",
                val_keys={},
                val_rendered={},
                printed_in=f"{fnum} (fig:{fid})",
                computed_facts={
                    "graphic_exists_and_placed": bool(fig.get("graphic_exists")),
                    "model": fig.get("model"),
                    "sample_n": fig.get("sample_n"),
                    "plotted_values_preview": fig.get("plotted_values_preview") or None,
                },
                allowed_interpretation=(
                    f"Cite {fnum} (\\ref{{fig:{fid}}}) consistently with its exact graphic, model, and plotted values."
                ),
                explicit_prohibitions=prohibs,
            )
        )
    return cards


def _compile_adaptive_probe_cards(
    *,
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
) -> list[dict[str, Any]]:
    """V7 M3.2: Compile Stage 3 Adaptive Investigator sensitivity probes into Claim Cards."""
    ap = res.get("adaptive_probes")
    if not isinstance(ap, Mapping):
        return []
    probes = ap.get("probes")
    if not isinstance(probes, Mapping) or not probes:
        return []
    cards: list[dict[str, Any]] = []
    for pid, rec in probes.items():
        if not isinstance(rec, Mapping) or rec.get("status") != "ok":
            continue
        metrics = rec.get("metrics") if isinstance(rec.get("metrics"), Mapping) else {}
        candidates: dict[str, str] = {}
        for mkey, mval in list(metrics.items())[:12]:
            if isinstance(mval, (int, float)) and not isinstance(mval, bool):
                candidates[str(mkey)] = f"results.adaptive_probes.probes.{pid}.metrics.{mkey}"
        val_keys, val_rendered = _bind_vals(val_index, candidates)
        note = str(rec.get("interpretation_note") or "").strip()
        params = rec.get("params") if isinstance(rec.get("params"), Mapping) else {}
        cards.append(
            _make_card(
                claim_id=f"CLM_PROBE_{str(pid).upper()}",
                family="adaptive_sensitivity",
                section_scope=["Results", "Discussion"],
                estimand=f"Adaptive sensitivity probe: {pid}",
                population="sensitivity_subsample",
                sample_stage="adaptive_sensitivity",
                val_keys=val_keys,
                val_rendered=val_rendered,
                printed_in="json_only",
                computed_facts={
                    "probe_id": str(pid),
                    "role": "adaptive_sensitivity",
                    "headline_eligible": False,
                    "params": dict(params),
                    "metrics": {k: v for k, v in list(metrics.items())[:12]},
                },
                allowed_interpretation=(
                    note
                    or f"Report adaptive sensitivity probe '{pid}' as a post-hoc sensitivity check supporting the primary analysis."
                ),
                explicit_prohibitions=[
                    (
                        f"DO NOT treat adaptive sensitivity probe '{pid}' as the primary "
                        "pre-specified estimand or claim it replaces the headline estimate; "
                        "label it explicitly as a post-hoc adaptive sensitivity check."
                    ),
                    (
                        f"DO NOT claim adaptive sensitivity probe '{pid}' appears in a main-text "
                        "table or figure unless listed in FROZEN DISPLAY SCHEMAS."
                    ),
                ],
            )
        )
    return cards


def _compile_simulation_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """V7 M4.3 — Compile Phase 2 ADEMP simulation Claim Cards locking bias, coverage, RMSE, empirical SE, and 2×MCSE thresholds."""
    cards: list[dict[str, Any]] = []
    sim_cells = res.get("simulation_cells")
    if not isinstance(sim_cells, Mapping) or not sim_cells:
        return cards

    proto_sha = str(res.get("protocol_sha256") or spec.get("protocol_sha256") or "")
    estimand = str(res.get("estimand") or spec.get("estimand") or "simulation_estimand")
    reps = res.get("replications_executed")
    nominal = res.get("nominal_coverage", 0.95)
    exploratory = bool(res.get("exploratory_deviation", False))
    table_ref = _find_table_ref(
        display_schemas,
        ("sim_tab1_performance", "tab_simulation_results"),
        default="Table 1 (tab:sim_tab1_performance)",
    )

    # 1. Protocol freeze & confirmatory vs. exploratory claim card
    vk_proto, vr_proto = _bind_vals(
        val_index,
        {
            "replications_executed": "results.replications_executed",
            "nominal_coverage": "results.nominal_coverage",
        },
    )
    proto_prohibs = [
        "NEVER omit the frozen ADEMP protocol SHA-256 digest or Monte Carlo replication count.",
        "NEVER report simulation metrics (bias, RMSE, coverage, empirical SE) without their accompanying Monte Carlo standard errors (MCSE).",
    ]
    if exploratory:
        proto_prohibs.append(
            "CRITICAL: exploratory_deviation is TRUE — NEVER describe these results as confirmatory preregistered findings; explicitly disclose the deviation."
        )
    cards.append(
        _make_card(
            claim_id="CLM_SIM_PROTOCOL_FREEZE",
            family="simulation",
            section_scope=["Abstract", "Method", "Results", "Limitations"],
            estimand=estimand,
            population=f"Preregistered ADEMP simulation ({reps} replications)",
            sample_stage="simulation_protocol",
            val_keys=vk_proto,
            val_rendered=vr_proto,
            printed_in=table_ref,
            computed_facts={
                "protocol_sha256": proto_sha,
                "replications_executed": reps,
                "nominal_coverage": nominal,
                "exploratory_deviation": exploratory,
            },
            allowed_interpretation=(
                f"Monte Carlo evaluation under frozen ADEMP protocol {proto_sha[:12]} "
                f"with {reps} replications per DGP cell (nominal coverage {nominal})."
            ),
            explicit_prohibitions=proto_prohibs,
        )
    )

    # 2. One Claim Card per DGP cell locking exact bias, RMSE, empirical SE, and coverage + MCSE
    dgp_labels = res.get("dgp_labels") if isinstance(res.get("dgp_labels"), Mapping) else {}
    non_converged_cells: list[str] = []
    coverage_misses: list[str] = []
    for dgp_key, methods_map in sorted(sim_cells.items()):
        if not isinstance(methods_map, Mapping):
            continue
        cand_keys: dict[str, str] = {}
        facts_by_method: dict[str, Any] = {}
        for mkey, cell in sorted(methods_map.items()):
            if not isinstance(cell, Mapping):
                continue
            prefix = f"results.simulation_cells.{dgp_key}.{mkey}"
            for metric in (
                "bias",
                "bias_mcse",
                "rmse",
                "rmse_mcse",
                "empirical_se",
                "empirical_se_mcse",
                "coverage",
                "coverage_mcse",
            ):
                cand_keys[f"{mkey}_{metric}"] = f"{prefix}.{metric}"
            facts_by_method[mkey] = {
                "bias": cell.get("bias"),
                "bias_mcse": cell.get("bias_mcse"),
                "bias_exceeds_2mcse": cell.get("bias_exceeds_2mcse"),
                "rmse": cell.get("rmse"),
                "rmse_mcse": cell.get("rmse_mcse"),
                "empirical_se": cell.get("empirical_se"),
                "coverage": cell.get("coverage"),
                "coverage_mcse": cell.get("coverage_mcse"),
                "coverage_deviates_2mcse": cell.get("coverage_deviates_2mcse"),
                "non_converged_count": cell.get("non_converged_count", 0),
            }
            if (cell.get("non_converged_count") or 0) > 0:
                non_converged_cells.append(f"{dgp_key}/{mkey}: {cell.get('non_converged_count')}")
            if cell.get("coverage_deviates_2mcse") is True:
                coverage_misses.append(
                    f"{dgp_key}/{mkey} (cov={cell.get('coverage')}, MCSE={cell.get('coverage_mcse')})"
                )

        vk_dgp, vr_dgp = _bind_vals(val_index, cand_keys)
        dgp_prohibs = [
            f"NEVER transfer metrics from DGP '{dgp_key}' to another DGP cell.",
            f"NEVER claim a method is unbiased in '{dgp_key}' when bias_exceeds_2mcse is True.",
        ]
        cards.append(
            _make_card(
                claim_id=f"CLM_SIM_DGP_{re.sub(r'[^A-Za-z0-9]+', '_', str(dgp_key)).upper()}",
                family="simulation",
                section_scope=["Abstract", "Results", "Discussion"],
                estimand=estimand,
                population=str(dgp_labels.get(dgp_key) or dgp_key),
                sample_stage="simulation_dgp_cell",
                val_keys=vk_dgp,
                val_rendered=vr_dgp,
                printed_in=table_ref,
                computed_facts={"dgp_id": dgp_key, "methods": facts_by_method},
                allowed_interpretation=(
                    f"Exact Monte Carlo performance in DGP '{dgp_key}' across "
                    f"{len(facts_by_method)} competing method(s) with accompanying MCSEs."
                ),
                explicit_prohibitions=dgp_prohibs,
            )
        )

    # 3. Pairwise 2×MCSE separability guard
    pairwise = res.get("pairwise_comparisons")
    if isinstance(pairwise, list) and pairwise:
        tied = [
            f"{c.get('dgp_id')}: {c.get('method_a')} vs {c.get('method_b')} on {c.get('metric')} "
            f"(|diff|={abs(float(c.get('difference_a_minus_b') or 0)):.4f} <= 2*MCSE={float(c.get('threshold_2mcse') or 0):.4f})"
            for c in pairwise
            if isinstance(c, Mapping) and c.get("exceeds_2mcse") is False
        ]
        separable = [
            f"{c.get('dgp_id')}: {c.get('winner')} beats opponent on {c.get('metric')} "
            f"(|diff|={abs(float(c.get('difference_a_minus_b') or 0)):.4f} > 2*MCSE={float(c.get('threshold_2mcse') or 0):.4f})"
            for c in pairwise
            if isinstance(c, Mapping) and c.get("exceeds_2mcse") is True
        ]
        sep_prohibs = [
            "NEVER claim Method A outperformed Method B in any DGP cell where exceeds_2mcse is False — differences within 2×MCSE are indistinguishable from Monte Carlo noise."
        ]
        if tied:
            sep_prohibs.append(
                "Indistinguishable pairs (<= 2×MCSE, MUST NOT declare a winner): " + "; ".join(tied[:8])
            )
        cards.append(
            _make_card(
                claim_id="CLM_SIM_MCSE_SEPARATION",
                family="simulation",
                section_scope=["Abstract", "Results", "Discussion"],
                estimand="2×MCSE pairwise method separability",
                population="All DGP × competing method pairs",
                sample_stage="simulation_mcse_comparison",
                val_keys={},
                val_rendered={},
                printed_in=table_ref,
                computed_facts={
                    "n_pairs_separable_2mcse": len(separable),
                    "n_pairs_indistinguishable_2mcse": len(tied),
                    "separable_preview": separable[:10],
                    "indistinguishable_preview": tied[:10],
                },
                allowed_interpretation=(
                    f"{len(separable)} pairwise comparison(s) exceed 2×MCSE; "
                    f"{len(tied)} comparison(s) lie within 2×MCSE Monte Carlo noise."
                ),
                explicit_prohibitions=sep_prohibs,
            )
        )

    # 4. Convergence & nominal coverage deviation guard
    cov_prohibs = [
        "NEVER claim nominal 95% confidence interval coverage in any cell where |coverage - nominal| > 2×coverage_mcse."
    ]
    if non_converged_cells:
        cov_prohibs.append(
            "MUST report non-converged replicates explicitly (never silently drop): "
            + "; ".join(non_converged_cells[:8])
        )
    if coverage_misses:
        cov_prohibs.append(
            "Cells deviating from nominal coverage beyond 2×MCSE: " + "; ".join(coverage_misses[:8])
        )
    cards.append(
        _make_card(
            claim_id="CLM_SIM_CONVERGENCE_AND_COVERAGE",
            family="simulation",
            section_scope=["Results", "Discussion", "Limitations"],
            estimand="Confidence interval coverage & estimator convergence",
            population="All simulation cells",
            sample_stage="simulation_diagnostics",
            val_keys={},
            val_rendered={},
            printed_in=table_ref,
            computed_facts={
                "non_converged_cells": non_converged_cells,
                "coverage_deviations_2mcse": coverage_misses,
            },
            allowed_interpretation=(
                "Coverage and convergence diagnostics across all preregistered DGP × method cells."
            ),
            explicit_prohibitions=cov_prohibs,
        )
    )
    from src.research.methodology_claims import compile_methodology_claim_cards

    cards.extend(
        compile_methodology_claim_cards(
            spec=spec,
            dr=dr,
            res=res,
            val_index=val_index,
            display_schemas=display_schemas,
        )
    )
    return cards


# ---------------------------------------------------------------------------
# Public Epistemic Compiler entry point + section-scoped prompt formatter
# ---------------------------------------------------------------------------


def compile_claim_ledger(
    *,
    research_spec: Mapping[str, Any] | None,
    data_report: Mapping[str, Any] | None,
    results_object: Mapping[str, Any] | None,
    display_schemas: Mapping[str, Any] | None = None,
    entries: Sequence[Any] | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Deterministically compile all run artifacts into ``claim_ledger.json`` ($0 LLM calls)."""
    spec = dict(research_spec) if isinstance(research_spec, Mapping) else {}
    dr = dict(data_report) if isinstance(data_report, Mapping) else {}
    res = dict(results_object) if isinstance(results_object, Mapping) else {}
    if display_schemas is None and output_dir:
        from src.display_subgraph import load_display_schemas

        display_schemas = load_display_schemas(output_dir)

    family = _infer_family(spec, res)
    val_index = _build_val_index(res, dr, entries=entries)

    cards: list[dict[str, Any]] = []
    cards.extend(
        _compile_shared_cards(
            family=family,
            spec=spec,
            dr=dr,
            res=res,
            val_index=val_index,
            display_schemas=display_schemas,
        )
    )

    if family == "prediction":
        cards.extend(
            _compile_prediction_cards(
                spec=spec, dr=dr, res=res, val_index=val_index, display_schemas=display_schemas
            )
        )
    elif family == "causal_soo":
        cards.extend(
            _compile_causal_soo_cards(
                spec=spec, dr=dr, res=res, val_index=val_index, display_schemas=display_schemas
            )
        )
    elif family == "causal_itr":
        cards.extend(
            _compile_causal_itr_cards(
                spec=spec, dr=dr, res=res, val_index=val_index, display_schemas=display_schemas
            )
        )
    elif family == "causal_did":
        cards.extend(
            _compile_causal_did_cards(
                spec=spec, dr=dr, res=res, val_index=val_index, display_schemas=display_schemas
            )
        )
    elif family == "psychometrics":
        cards.extend(
            _compile_psychometrics_cards(
                spec=spec, dr=dr, res=res, val_index=val_index, display_schemas=display_schemas
            )
        )
    elif family == "simulation":
        cards.extend(
            _compile_simulation_cards(
                spec=spec, dr=dr, res=res, val_index=val_index, display_schemas=display_schemas
            )
        )

    cards.extend(_compile_adaptive_probe_cards(res=res, val_index=val_index))
    cards.extend(_compile_display_cards(display_schemas))

    all_prohibitions = [
        p for card in cards for p in (card.get("explicit_prohibitions") or [])
    ]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
        "study_family": family,
        "n_claims": len(cards),
        "n_prohibitions": len(all_prohibitions),
        "claims": cards,
    }

    if output_dir:
        os.makedirs(str(output_dir), exist_ok=True)
        out_path = os.path.join(str(output_dir), LEDGER_FILENAME)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
            fh.write("\n")
        os.replace(tmp_path, out_path)

    return payload


def load_claim_ledger(output_dir: str | None) -> dict[str, Any] | None:
    """Load ``claim_ledger.json`` from ``output_dir`` if present and valid."""
    if not output_dir:
        return None
    path = os.path.join(str(output_dir), LEDGER_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        data = json.loads(open(path, encoding="utf-8").read())
        return data if isinstance(data, dict) and isinstance(data.get("claims"), list) else None
    except (OSError, ValueError):
        return None


def canonical_section_scope(section_name: str) -> str:
    """Map an arbitrary journal section heading to a canonical Claim Card scope."""
    low = str(section_name or "").strip().lower()
    if "abstract" in low or "front" in low:
        return "Abstract"
    if any(w in low for w in ("intro", "literature", "prior", "background", "framework", "related", "theor")):
        return "Introduction"
    if any(w in low for w in ("method", "data", "measure", "analytic", "design")):
        return "Method"
    if any(w in low for w in ("result", "finding")):
        return "Results"
    if any(w in low for w in ("limitation", "future")):
        return "Limitations"
    if any(w in low for w in ("discussion", "conclusion", "implication")):
        return "Discussion"
    return "Results"


def claims_for_section(
    ledger: Mapping[str, Any] | None,
    section_name: str,
) -> list[dict[str, Any]]:
    """Return the subset of Claim Cards whose ``section_scope`` includes ``section_name``."""
    if not isinstance(ledger, Mapping):
        return []
    claims = ledger.get("claims")
    if not isinstance(claims, list):
        return []
    scope = canonical_section_scope(section_name)
    # "Limitations and Future Directions" should also inherit Discussion cards when relevant
    low = str(section_name or "").strip().lower()
    scopes = {scope}
    if scope == "Discussion" and ("limitation" in low or "future" in low):
        scopes.add("Limitations")
    elif scope == "Limitations":
        scopes.add("Discussion")
    out: list[dict[str, Any]] = []
    for card in claims:
        if not isinstance(card, Mapping):
            continue
        card_scopes = {str(s) for s in (card.get("section_scope") or [])}
        if card_scopes & scopes:
            out.append(dict(card))
    return out


def format_claim_cards_for_section(
    ledger: Mapping[str, Any] | None,
    section_name: str,
    *,
    include_display_cards: bool = True,
    max_chars: int = 16_000,
) -> str:
    """Render section-scoped Claim Cards into a concise, high-salience prompt block."""
    selected = claims_for_section(ledger, section_name)
    if not include_display_cards:
        selected = [c for c in selected if c.get("family") != "display"]
    if not selected:
        return ""
    scope = canonical_section_scope(section_name)
    lines: list[str] = [
        f"## SECTION CLAIM CARDS — {scope} (DETERMINISTIC EPISTEMIC GROUND TRUTH; OBEY EVERY PROHIBITION)"
    ]
    for card in selected:
        cid = str(card.get("claim_id") or "")
        estimand = str(card.get("estimand") or "")
        pop = str(card.get("population") or "")
        stage = str(card.get("sample_stage") or "")
        printed = str(card.get("printed_in") or "json_only")
        lines.append(
            f"### {cid}: {estimand} | population={pop} | stage={stage} | printed_in={printed}"
        )
        vk = card.get("val_keys") if isinstance(card.get("val_keys"), Mapping) else {}
        vr = card.get("val_rendered") if isinstance(card.get("val_rendered"), Mapping) else {}
        if vk:
            pairs = [
                f"{alias}={macro} ({vr.get(alias, '')})" if alias in vr else f"{alias}={macro}"
                for alias, macro in list(vk.items())[:12]
            ]
            lines.append("- Keys: " + "; ".join(pairs))
        cf = card.get("computed_facts") if isinstance(card.get("computed_facts"), Mapping) else {}
        if cf:
            cf_compact = json.dumps(cf, separators=(",", ":"), default=str)
            if len(cf_compact) > 900:
                cf_compact = cf_compact[:900] + "...}"
            lines.append(f"- Computed facts: {cf_compact}")
        allowed = str(card.get("allowed_interpretation") or "").strip()
        if allowed:
            lines.append(f"- Allowed: {allowed}")
        for p in (card.get("explicit_prohibitions") or [])[:8]:
            lines.append(f"- **PROHIBITION**: {p}")

    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n... [claim cards truncated]"
    return out


def format_section_prohibitions_reminder(
    ledger: Mapping[str, Any] | None,
    section_name: str,
    *,
    max_chars: int = 6_500,
) -> str:
    """Compact cache-friendly reminder of section-scoped Claim Card prohibitions.

    Placed in the uncached per-section suffix while the full Claim Ledger and
    Frozen Display Schemas live once in the cached shared prefix — maximizing
    Anthropic prompt cache hit rate while keeping hard prohibitions in the
    high-attention recency zone.
    """
    selected = claims_for_section(ledger, section_name)
    if not selected:
        return ""
    scope = canonical_section_scope(section_name)
    lines: list[str] = [
        f"## SECTION CLAIM GUARDRAILS — {scope} (OBEY EVERY RULE BELOW)"
    ]
    for card in selected:
        cid = str(card.get("claim_id") or "")
        prohibs = card.get("explicit_prohibitions") or []
        if not prohibs:
            continue
        for p in prohibs[:7]:
            lines.append(f"- [{cid}] {p}")
    if len(lines) == 1:
        return ""
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n... [guardrails truncated]"
    return out


def format_claim_ledger_overview(
    ledger: Mapping[str, Any] | None,
    *,
    max_chars: int = 24_000,
) -> str:
    """Render the full Claim Ledger concisely (used in MicroFalsifier cached ground truth)."""
    if not isinstance(ledger, Mapping) or not ledger.get("claims"):
        return ""
    lines: list[str] = [
        f"## DETERMINISTIC CLAIM LEDGER (study_family={ledger.get('study_family')}, "
        f"{ledger.get('n_claims')} claims, {ledger.get('n_prohibitions')} prohibitions)"
    ]
    for card in ledger.get("claims") or []:
        if not isinstance(card, Mapping):
            continue
        cid = str(card.get("claim_id") or "")
        pop = str(card.get("population") or "")
        stage = str(card.get("sample_stage") or "")
        printed = str(card.get("printed_in") or "")
        lines.append(f"- **{cid}** [{pop} | {stage} | {printed}]: {card.get('estimand', '')}")
        cf = card.get("computed_facts") if isinstance(card.get("computed_facts"), Mapping) else {}
        if cf:
            cf_str = json.dumps(cf, separators=(",", ":"), default=str)
            if len(cf_str) > 750:
                cf_str = cf_str[:750] + "...}"
            lines.append(f"  facts: {cf_str}")
        for p in (card.get("explicit_prohibitions") or [])[:7]:
            lines.append(f"  PROHIBITION: {p}")
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n... [claim ledger truncated]"
    return out
