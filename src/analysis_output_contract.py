"""Phase 1i round-1: the analysis-output contract for display arrays.

ho_pred round-1 blocked with required_display_missing for the required ROC/PR
figure pred_fig1_roc_pr. The host fallback for roc_pr_plot can redraw the
figure from either recorded shape:

  results["roc_curves"] = {model: {fpr, tpr, auc, auc_ci_lower, auc_ci_upper,
                                   precision, recall, pr_auc}}
  results["test_predictions"] = {y_true, y_prob, model, partition}

but the round-1 results.json recorded only all_models metrics (AUC/CI/Brier/
PR-AUC), top_features and calibration bins -- no per-row predictions and no
curve coordinates. Without either array the figure cannot be redrawn, so the
block was correct: the gap is the analysis-output record, and this module makes
that record a contract:

* roc_curves_instruction() is the exact instruction the Analyst (and the one
  classified display retry) receives: compute the curves from the held-out test
  predictions the analysis already computed, with sklearn.metrics, and store
  them under results["roc_curves"] before results.json is written.
* prediction_display_array_gaps() reports the missing/malformed arrays for the
  prediction displays (structure, not bare key presence).
* display_retry_instructions() appends the shape instruction to the existing
  classified-retry text.
* contract_problems() is the orchestrator's record of what a prediction cell
  failed to record; it never fabricates the arrays.

The host fallback and the page check stay the consumers; this module only owns
the producer-side record.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: The display whose arrays this contract records.
ROC_PR_DISPLAY = "roc_pr_plot"

#: The analysis-output keys the host ROC/PR fallback accepts.
ROC_CURVES_KEY = "roc_curves"
TEST_PREDICTIONS_KEY = "test_predictions"

ROC_CURVE_FIELDS: tuple[str, ...] = ("fpr", "tpr", "auc", "precision", "recall")


def roc_curves_instruction() -> str:
    """The exact recording instruction for the per-model test predictions."""
    return (
        "REQUIRED analysis output for the ROC/PR display (this is a number "
        "record, not a figure): before writing results.json, store "
        "results['test_predictions'] = {y_true: [...], models: {<model_name>: "
        "[<score>, ...], ...}, partition: 'test'} -- the true label and EVERY "
        "model's score on the SAME held-out test rows, for every model in "
        "results['all_models'] including results['best_model']. The pipeline "
        "computes every model's AUC, its 95% CI (one stated bootstrap method "
        "for all models) and its ROC/PR curve from that record; the metric "
        "table and the ROC/PR figure print those numbers. If the per-model "
        "record is absent, also store results['roc_curves'] = {model_name: "
        "{fpr: [...], tpr: [...], auc: <float>, auc_ci_lower: <float|null>, "
        "auc_ci_upper: <float|null>, precision: [...], recall: [...], "
        "pr_auc: <float|null>}}, computed from the same held-out test "
        "predictions with sklearn.metrics.roc_curve, sklearn.metrics.precision_recall_curve and sklearn.metrics.auc, and the figure falls back to it. "
        "Without one of these records the required ROC/PR figure cannot be "
        "drawn."
    )


def _curve_usable(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if not all(isinstance(entry.get(field), list) for field in ("fpr", "tpr", "precision", "recall")):
        return False
    auc = entry.get("auc")
    return isinstance(auc, (int, float)) and not isinstance(auc, bool)


def recorded_roc_curves_problem(results: Mapping[str, Any]) -> str:
    """Why the recorded ROC/PR arrays are unusable ('' when they are usable)."""
    payload = results.get(ROC_CURVES_KEY)
    if isinstance(payload, Mapping) and payload:
        usable = [name for name, entry in payload.items() if _curve_usable(entry)]
        if usable:
            return ""
        return (
            "results.roc_curves is recorded but no entry carries fpr/tpr/"
            "precision/recall lists and a numeric auc"
        )
    predictions = results.get(TEST_PREDICTIONS_KEY)
    if isinstance(predictions, Mapping) and predictions:
        from src import prediction_curves

        if prediction_curves.per_model_predictions(results) is not None:
            return ""
        # The round-1 single-model record ({y_true, y_prob, model}) is still
        # accepted: the figure's existing fallback reads it.
        if isinstance(predictions.get("y_prob"), list) and isinstance(
            predictions.get("y_true"), list
        ):
            return ""
        return (
            "results.test_predictions is recorded but carries no usable per-model "
            "y_true/models arrays"
        )
    return (
        "results.roc_curves and results.test_predictions are both absent: "
        "the ROC/PR figure cannot be rebuilt"
    )


def prediction_display_array_gaps(
    results: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Missing/malformed analysis-output arrays per prediction display."""
    if not isinstance(results, Mapping):
        return {}
    if not results.get("all_models"):
        # A non-prediction result: the ROC/PR display is not in its plan.
        return {}
    problem = recorded_roc_curves_problem(results)
    if not problem:
        return {}
    return {ROC_PR_DISPLAY: [ROC_CURVES_KEY + "|" + TEST_PREDICTIONS_KEY + " (" + problem + ")"]}


def display_retry_instructions(display_retry: Mapping[str, Any]) -> str:
    """The classified display retry text, with the exact array shapes."""
    base = str(display_retry.get("instructions") or "")
    missing = display_retry.get("missing_arrays") or {}
    text = base + " Missing display arrays: " + str(missing) + "."
    roc_missing = ROC_PR_DISPLAY in missing or any(
        "roc" in str(key).lower() or "roc" in str(paths).lower()
        for key, paths in missing.items()
    )
    if roc_missing:
        text += " " + roc_curves_instruction()
    text += " Save results.json when done."
    return text


def contract_problems(results: Mapping[str, Any]) -> list[str]:
    """The analysis-output contract problems for the orchestrator's record."""
    problems: list[str] = []
    for display, gaps in sorted(prediction_display_array_gaps(results).items()):
        for gap in gaps:
            problems.append(display + ": " + gap)
    return problems


def _auc_from_points(x, y):
    """Trapezoid area under a recorded coordinate list (no model refit).

    Pure Python: the sandbox's numpy may not expose np.trapz (removed in
    numpy 2), and the area is arithmetic on recorded coordinates either way.
    """
    try:
        paired = [
            (float(a), float(b))
            for a, b in zip(x, y)
            if a is not None and b is not None
        ]
        if len(paired) < 2:
            return None
        area = 0.0
        from itertools import pairwise

        for (x0, y0), (x1, y1) in pairwise(paired):
            area += (x1 - x0) * (y0 + y1) / 2.0
        return abs(area)
    except (TypeError, ValueError):
        return None


def roc_curves_from_recorded_figure(output_dir, display_id="pred_fig1_roc_pr"):
    """results.roc_curves from the coordinates a recorded ROC/PR figure drew.

    The plot helper records the exact fpr/tpr and precision/recall arrays it
    plotted in its sidecar (values.curves). When a run has the figure but not
    the results arrays, this recovers the recorded coordinates (area under the
    recorded curve is computed from them, never from a model) in the shape the
    host fallback accepts. Returns {} when no recorded figure/coordinates
    exist - nothing is fabricated.
    """
    import json
    from pathlib import Path

    root = Path(str(output_dir))
    candidates = sorted(root.glob("fig_" + str(display_id) + ".json"))
    if not candidates:
        return {}
    try:
        sidecar = json.loads(candidates[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    values = sidecar.get("values") if isinstance(sidecar, dict) else None
    curves = values.get("curves") if isinstance(values, dict) else None
    if not isinstance(curves, dict) or not curves:
        return {}
    recorded = {}
    for name, entry in sorted(curves.items()):
        if not isinstance(entry, dict):
            continue
        roc = entry.get("roc") or {}
        pr = entry.get("pr") or {}
        fpr = roc.get("fpr") if isinstance(roc, dict) else None
        tpr = roc.get("tpr") if isinstance(roc, dict) else None
        precision = pr.get("precision") if isinstance(pr, dict) else None
        recall = pr.get("recall") if isinstance(pr, dict) else None
        if not all(isinstance(item, list) and item for item in (fpr, tpr, precision, recall)):
            continue
        recorded[str(name)] = {
            "fpr": [float(item) for item in fpr],
            "tpr": [float(item) for item in tpr],
            "auc": _auc_from_points(fpr, tpr),
            "precision": [float(item) for item in precision],
            "recall": [float(item) for item in recall],
            "pr_auc": _auc_from_points(recall, precision),
        }
    return recorded


def record_roc_curves_from_figure(results, output_dir, display_id="pred_fig1_roc_pr"):
    """Fill results["roc_curves"] from the recorded figure, idempotently.

    Never overwrites arrays the analysis recorded itself, and never invents a
    curve: only coordinates a recorded figure actually drew are copied. The
    provenance is recorded on the result.
    """
    if not isinstance(results, dict):
        return results
    if isinstance(results.get(ROC_CURVES_KEY), dict) and results[ROC_CURVES_KEY]:
        return results
    recovered = roc_curves_from_recorded_figure(output_dir, display_id)
    if not recovered:
        return results
    results[ROC_CURVES_KEY] = recovered
    results["roc_curves_source"] = (
        "recovered from the recorded figure sidecar fig_"
        + str(display_id)
        + ".json values.curves (coordinates the figure drew; areas computed "
        "from them)"
    )
    return results

# ---------------------------------------------------------------------------
# Phase 1i round-5 (batch dev-B adjudication): measurement rule thresholds
# ---------------------------------------------------------------------------
# The generated analysis recorded observed CFA fit values under the rule-named
# keys (ho_psy_interest r1: fit_rule.cfi == fit.cfi == .9937) and omitted the
# rule block entirely in other cells (psy_interest r3 / psy_efficacy r2), so the
# Writer bound threshold sentences to observed values ("both above the .994
# threshold" while TLI was .984 and the real threshold is .95). P5_dif recorded
# no threshold either, so the Writer reused an observed delta_pseudo_r2 as the
# "threshold" (.002 instead of .02). This contract records the thresholds under
# explicit keys at every Analyst adoption; the Writer rules bind to
# measurement_results.<producer>.fit_rule.thresholds.* and
# measurement_results.P5_dif.<group>.rule.thresholds.* instead of observed keys.

#: The certified CFA fit rule thresholds.
FIT_RULE_THRESHOLDS: dict[str, float] = {
    "cfi": 0.95,
    "tli": 0.95,
    "tli_adequate": 0.90,
    "rmsea": 0.06,
    "srmr": 0.08,
}

#: The certified CFA fit rule sentence (thresholds only; observed values stay
#: in the fit block). The .95 target applies to CFI and TLI; the .90 line is
#: the recorded adequate-fallback, not a replacement for the .95 target.
FIT_RULE = (
    "CFI >= .95; TLI >= .95 (adequate >= .90); RMSEA <= .06; SRMR <= .08"
)

#: The certified DIF flag/effect-size rule thresholds.
DIF_RULE_THRESHOLDS: dict[str, float] = {
    "delta_pseudo_r2": 0.02,
    "p_overall": 0.01,
    "delta_pseudo_r2_large": 0.05,
}

DIF_RULE = (
    "p_overall < .01 AND McFadden delta pseudo-R2 >= .02 "
    "(moderate .02 / large .05 bands)"
)

#: The certified measurement-invariance ladder rule thresholds (Chen, 2007).
INVARIANCE_RULE_THRESHOLDS: dict[str, float] = {
    "delta_cfi": -0.01,
    "abs_delta_cfi": 0.01,
    "cfi_drop": 0.01,
    "cfi_change": -0.01,
    "delta_rmsea": 0.015,
    "rmsea_change": 0.015,
    "configural_cfi": 0.90,
}

INVARIANCE_RULE = (
    "holds iff delta CFI >= -0.01 AND delta RMSEA <= 0.015; "
    "configural CFI >= 0.90 (Chen 2007)"
)


def _finite_number(value: Any) -> float | None:
    """float(value) when it is a finite number, else None (never raises)."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _extract_dist_share(value: Any) -> float | None:
    """Numeric category share from a bare float or a {count, pct, label} mapping."""
    if isinstance(value, Mapping):
        for key in ("pct", "percent", "share", "proportion", "count"):
            candidate = _finite_number(value.get(key))
            if candidate is not None:
                return candidate
        return None
    return _finite_number(value)


def _coerce_category_code(raw_key: str) -> int | str:
    text = str(raw_key).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return int(float(text))
    return text


def _enrich_ctt_items_list(node: dict[str, Any]) -> None:
    items = node.get("items")
    if not isinstance(items, list):
        return
    counts: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        dist = item.get("response_distribution")
        if not isinstance(dist, Mapping) or not dist:
            continue
        scored: list[tuple[float, int, str]] = []
        for idx, (cat_key, raw_val) in enumerate(dist.items()):
            share = _extract_dist_share(raw_val)
            if share is not None:
                scored.append((share, -idx, str(cat_key)))
        if not scored:
            continue
        best_cat = max(scored)[2]
        modal_val = _coerce_category_code(best_cat)
        item["modal_category"] = modal_val
        key_str = str(modal_val)
        counts[key_str] = counts.get(key_str, 0) + 1
    if counts:
        node["modal_category_counts"] = dict(
            sorted(
                counts.items(),
                key=lambda kv: (0, int(kv[0])) if re.fullmatch(r"[+-]?\d+", kv[0]) else (1, kv[0]),
            )
        )
    # Batch 65 (B65-3 / M3): on active generated runs whose response_distribution
    # holds 0-100 percentages (sum > 1.5), attach category_extremes across all
    # items (including 0.0 shares) without *_index leaves.
    from src import registry_resolver

    if registry_resolver.active() is not None and len(items) >= 2:
        pct_rows: list[tuple[int, str, dict[str, float]]] = []
        all_cats: list[str] = []
        seen_cats: set[str] = set()
        is_pct_scale = True
        for idx_row, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            item_code = str(item.get("item") or "").strip()
            dist = item.get("response_distribution")
            if not item_code or not isinstance(dist, Mapping) or not dist:
                is_pct_scale = False
                break
            parsed_d: dict[str, float] = {}
            for ck, cv in dist.items():
                sh = _extract_dist_share(cv)
                if sh is not None:
                    ck_s = str(ck)
                    parsed_d[ck_s] = float(sh)
                    if ck_s not in seen_cats:
                        seen_cats.add(ck_s)
                        all_cats.append(ck_s)
            if not parsed_d or sum(parsed_d.values()) <= 1.5:
                is_pct_scale = False
                break
            pct_rows.append((idx_row, item_code, parsed_d))
        if is_pct_scale and len(pct_rows) >= 2 and all_cats:
            ordered_cats = sorted(
                all_cats,
                key=lambda c: (0, int(c)) if re.fullmatch(r"[+-]?\d+", c) else (1, c),
            )
            extremes: dict[str, dict[str, Any]] = {}
            for cat_s in ordered_cats:
                by_desc = sorted(
                    pct_rows,
                    key=lambda r: (-r[2].get(cat_s, 0.0), r[0]),
                )
                by_asc = sorted(
                    pct_rows,
                    key=lambda r: (r[2].get(cat_s, 0.0), r[0]),
                )
                extremes[cat_s] = {
                    "max_item": by_desc[0][1],
                    "max_pct": round(float(by_desc[0][2].get(cat_s, 0.0)), 2),
                    "second_item": by_desc[1][1],
                    "second_pct": round(float(by_desc[1][2].get(cat_s, 0.0)), 2),
                    "min_item": by_asc[0][1],
                    "min_pct": round(float(by_asc[0][2].get(cat_s, 0.0)), 2),
                }
            node["category_extremes"] = extremes


def _truncate_item_note_label(raw_label: str, max_chars: int = 60) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw_label or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip(" ,;:-")
    return cut if len(cut) >= 12 else cleaned[:max_chars].strip()


def _enrich_active_registry_item_labels(measurement: dict[str, Any]) -> None:
    """Attach item_label and <=60-char label onto psychometric item records on generated runs."""
    from src import registry_resolver

    active = registry_resolver.active()
    if active is None:
        return
    reg = active.content()
    label_map: dict[str, str] = {}
    banks = reg.get("item_banks")
    if isinstance(banks, Mapping):
        for bank in banks.values():
            if not isinstance(bank, Mapping):
                continue
            il = bank.get("item_labels")
            if isinstance(il, Mapping):
                for code, text in il.items():
                    if isinstance(code, str) and isinstance(text, str) and text.strip():
                        label_map[code.strip()] = re.sub(r"\s+", " ", text).strip()
    for entry in registry_resolver.variable_entries(reg):
        code = entry.get("name") or entry.get("variable")
        lbl = entry.get("label")
        if isinstance(code, str) and code.strip() not in label_map and isinstance(lbl, str) and lbl.strip():
            label_map[code.strip()] = re.sub(r"\s+", " ", lbl).strip()
    if not label_map:
        return

    def _stamp_list(rows: Any) -> None:
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            code = str(row.get("item") or "").strip()
            if not code or code not in label_map:
                continue
            full_stem = label_map[code]
            row.setdefault("item_label", full_stem)
            cur_lbl = row.get("label")
            if not isinstance(cur_lbl, str) or not cur_lbl.strip():
                row["label"] = _truncate_item_note_label(full_stem, 60)

    ctt = measurement.get("P1_ctt")
    if isinstance(ctt, dict):
        _stamp_list(ctt.get("items"))
        for sub in ctt.values():
            if isinstance(sub, dict):
                _stamp_list(sub.get("items"))
    for cfa_key in ("P3_cfa", "P3_cfa_numeric_sensitivity"):
        cfa_b = measurement.get(cfa_key)
        if isinstance(cfa_b, dict):
            _stamp_list(cfa_b.get("loadings"))
    grm = measurement.get("P4_grm")
    if isinstance(grm, dict):
        _stamp_list(grm.get("params"))
    dif = measurement.get("P5_dif")
    if isinstance(dif, dict):
        for g_block in dif.values():
            if isinstance(g_block, dict):
                _stamp_list(g_block.get("items"))


def _enrich_ctt_block(ctt: Any) -> None:
    if not isinstance(ctt, dict) or "error" in ctt:
        return
    if isinstance(ctt.get("items"), list):
        _enrich_ctt_items_list(ctt)
    for sub in ctt.values():
        if isinstance(sub, dict) and isinstance(sub.get("items"), list):
            _enrich_ctt_items_list(sub)


def _enrich_grm_block(grm: Any) -> None:
    if not isinstance(grm, dict) or "error" in grm:
        return
    grid = grm.get("theta_grid")
    if not isinstance(grid, list) or not grid:
        return
    grid_vals = [_finite_number(x) for x in grid]
    if any(x is None for x in grid_vals):
        return
    grm["n_grid_points"] = int(len(grid_vals))
    ti = grm.get("test_information")
    if not isinstance(ti, list) or len(ti) != len(grid_vals):
        return
    ti_vals = [_finite_number(y) for y in ti]
    pairs = [
        (float(th), float(inf))
        for th, inf in zip(grid_vals, ti_vals)
        if th is not None and inf is not None
    ]
    if len(pairs) != len(grid_vals):
        return
    band_1 = [inf for th, inf in pairs if -1.0 - 1e-9 <= th <= 1.0 + 1e-9]
    if band_1:
        grm["central_band_1sd_min_info"] = float(min(band_1))
    band_125 = [inf for th, inf in pairs if -1.25 - 1e-9 <= th <= 1.25 + 1e-9]
    if band_125:
        grm["central_band_1p25sd_min_info"] = float(min(band_125))
    from src import registry_resolver

    if registry_resolver.active() is not None and all(inf > 0.0 for _th, inf in pairs):
        import math

        ordered_pairs = sorted(pairs, key=lambda kv: kv[0])
        se_vals = [1.0 / math.sqrt(inf) for _th, inf in ordered_pairs]
        grm["conditional_se_at_min_theta"] = float(se_vals[0])
        grm["conditional_se_at_max_theta"] = float(se_vals[-1])
        grm["conditional_se_min"] = float(min(se_vals))
        grm["conditional_se_max"] = float(max(se_vals))


def _compare_fit_dicts(
    num_fit: Mapping[str, Any], ord_fit: Mapping[str, Any]
) -> dict[str, Any] | None:
    worse: list[str] = []
    better: list[str] = []
    tied: list[str] = []
    higher_better = {"cfi", "tli"}
    for idx_name in ("cfi", "tli", "rmsea", "srmr"):
        n_val = _finite_number(num_fit.get(idx_name))
        o_val = _finite_number(ord_fit.get(idx_name))
        if n_val is None or o_val is None:
            continue
        if idx_name in higher_better:
            if n_val < o_val - 1e-9:
                worse.append(idx_name)
            elif n_val > o_val + 1e-9:
                better.append(idx_name)
            else:
                tied.append(idx_name)
        else:
            if n_val > o_val + 1e-9:
                worse.append(idx_name)
            elif n_val < o_val - 1e-9:
                better.append(idx_name)
            else:
                tied.append(idx_name)
    if len(worse) + len(better) + len(tied) < 2:
        return None
    return {
        "worse_indices": worse,
        "better_indices": better,
        "tied_indices": tied,
        "worse_on_all_indices": bool(worse and not better and not tied),
    }


def _configural_fit(group_block: Mapping[str, Any]) -> Mapping[str, Any] | None:
    steps = group_block.get("steps")
    if not isinstance(steps, list):
        return None
    for step in steps:
        if isinstance(step, Mapping) and str(step.get("step") or "").lower() == "configural":
            fit = step.get("fit")
            if isinstance(fit, Mapping):
                return fit
    return None


def ensure_measurement_rules(results: Any) -> Any:
    """Record the CFA fit and DIF rule thresholds under explicit keys.

    Runs after every Analyst result adoption (the orchestrator canonicaliser
    chain), so the same rule block exists in every psychometric cell regardless
    of what the generated code happened to write. Idempotent. Observed fit
    values stay in measurement_results.<producer>.fit; the fit_rule record
    carries the thresholds and the pass flags only (never observed values under
    threshold-named keys). P5_dif group blocks carry a rule block with the
    thresholds; the R helper's flag_rule sentence is preserved.
    """
    if not isinstance(results, dict):
        return results
    measurement = results.get("measurement_results")
    if not isinstance(measurement, dict):
        return results

    _enrich_active_registry_item_labels(measurement)

    fit_keys = ("cfi", "tli", "rmsea", "srmr")
    for block in measurement.values():
        if not isinstance(block, dict):
            continue
        fit = block.get("fit")
        if not isinstance(fit, Mapping):
            continue
        observed = {key: _finite_number(fit.get(key)) for key in fit_keys}
        if all(value is None for value in observed.values()):
            continue
        thresholds = dict(FIT_RULE_THRESHOLDS)
        # Preserve an existing rule sentence when it already states both the
        # .95 target and the .90 adequate fallback (the batch artifact's own
        # sentence does); otherwise record the certified sentence.
        existing_fit_rule = block.get("fit_rule")
        existing_sentence = ""
        if isinstance(existing_fit_rule, Mapping):
            existing_sentence = str(existing_fit_rule.get("rule") or "").strip()
        sentence = existing_sentence
        if (
            not sentence
            or ".95" not in sentence
            or ".90" not in sentence
        ):
            sentence = FIT_RULE
        fit_rule: dict[str, Any] = {
            "rule": sentence,
            "thresholds": thresholds,
        }
        cfi = observed["cfi"]
        tli = observed["tli"]
        rmsea = observed["rmsea"]
        srmr = observed["srmr"]
        fit_rule["cfi_pass"] = cfi is not None and cfi >= thresholds["cfi"]
        fit_rule["tli_pass"] = tli is not None and tli >= thresholds["tli"]
        fit_rule["tli_adequate_pass"] = (
            tli is not None and tli >= thresholds["tli_adequate"]
        )
        fit_rule["rmsea_pass"] = (
            rmsea is not None and rmsea <= thresholds["rmsea"]
        )
        fit_rule["srmr_pass"] = (
            srmr is not None and srmr <= thresholds["srmr"]
        )
        fit_rule["overall_pass"] = bool(
            fit_rule["cfi_pass"]
            and fit_rule["tli_pass"]
            and fit_rule["rmsea_pass"]
            and fit_rule["srmr_pass"]
        )
        block["fit_rule"] = fit_rule

    dif = measurement.get("P5_dif")
    if isinstance(dif, dict):
        from src import registry_resolver as _rr_dif

        active_dif = _rr_dif.active() is not None
        p6_map = measurement.get("P6_invariance") if isinstance(measurement.get("P6_invariance"), Mapping) else {}
        eng_groups = (
            (results.get("engine") or {}).get("groups")
            if isinstance(results.get("engine"), Mapping)
            and isinstance((results.get("engine") or {}).get("groups"), Mapping)
            else {}
        )
        for grp_name, group_block in dif.items():
            if not isinstance(group_block, dict):
                continue
            if not isinstance(group_block.get("items"), list):
                continue
            existing = str(group_block.get("flag_rule") or "").strip()
            group_block["rule"] = {
                "rule": existing or DIF_RULE,
                "thresholds": dict(DIF_RULE_THRESHOLDS),
            }
            if active_dif and str(group_block.get("method") or "") == "available_rest_mean":
                k_items = len(group_block["items"])
                if k_items >= 2:
                    min_rest = min(3, max(1, k_items - 1))
                    group_block["min_rest_items"] = int(min_rest)
                    group_block["min_observed_items"] = int(min_rest + 1)
                raw_lvls = group_block.get("levels_used")
                if isinstance(raw_lvls, list) and raw_lvls:
                    lvls_used = [str(lv) for lv in raw_lvls]
                elif isinstance(group_block.get("groups"), Mapping):
                    lvls_used = [str(lv) for lv in group_block["groups"].keys()]
                else:
                    lvls_used = []
                p6_grp = p6_map.get(grp_name) if isinstance(p6_map, Mapping) else None
                eng_grp = eng_groups.get(grp_name) if isinstance(eng_groups, Mapping) else None
                n_rec_used: int | None = None
                n_all_rec: int | None = None
                if (
                    lvls_used
                    and isinstance(p6_grp, Mapping)
                    and isinstance(p6_grp.get("groups"), Mapping)
                ):
                    p6_cnts = {str(k): _finite_number(v) for k, v in p6_grp["groups"].items()}
                    if all(v is not None for v in p6_cnts.values()) and p6_cnts:
                        n_all_rec = int(round(sum(float(v) for v in p6_cnts.values() if v is not None)))
                    if all(lv in p6_cnts and p6_cnts[lv] is not None for lv in lvls_used):
                        n_rec_used = int(round(sum(float(p6_cnts[lv]) for lv in lvls_used)))
                if (
                    lvls_used
                    and isinstance(eng_grp, Mapping)
                    and isinstance(eng_grp.get("counts"), Mapping)
                ):
                    eg_cnts = {str(k): _finite_number(v) for k, v in eng_grp["counts"].items()}
                    if n_all_rec is None and all(v is not None for v in eg_cnts.values()) and eg_cnts:
                        n_all_rec = int(round(sum(float(v) for v in eg_cnts.values() if v is not None)))
                    if n_rec_used is None and all(lv in eg_cnts and eg_cnts[lv] is not None for lv in lvls_used):
                        n_rec_used = int(round(sum(float(eg_cnts[lv]) for lv in lvls_used)))
                if (
                    n_rec_used is None
                    and isinstance(p6_grp, Mapping)
                    and _finite_number(p6_grp.get("n_analyzed")) is not None
                    and (
                        not isinstance(p6_grp.get("groups"), Mapping)
                        or len(p6_grp["groups"]) <= max(len(lvls_used), 2)
                    )
                ):
                    n_rec_used = int(round(float(p6_grp["n_analyzed"])))
                if n_all_rec is not None and n_rec_used is not None and n_all_rec > n_rec_used:
                    group_block["n_dropped_other_levels"] = int(n_all_rec - n_rec_used)
                if isinstance(p6_grp, Mapping) and _finite_number(p6_grp.get("n_dropped_missing_group")) is not None:
                    group_block["n_dropped_missing_group"] = int(round(float(p6_grp["n_dropped_missing_group"])))
                elif (
                    isinstance(eng_grp, Mapping)
                    and _finite_number(eng_grp.get("n_other_levels_or_missing")) is not None
                    and isinstance(eng_grp.get("levels"), list)
                    and len(lvls_used) == len(eng_grp["levels"])
                ):
                    group_block["n_dropped_missing_group"] = int(round(float(eng_grp["n_other_levels_or_missing"])))
                dif_n_num = _finite_number(group_block.get("n"))
                if n_rec_used is not None and dif_n_num is not None and n_rec_used >= int(round(dif_n_num)):
                    group_block["n_dropped_sparse_rest"] = int(n_rec_used - int(round(dif_n_num)))

    _enrich_ctt_block(measurement.get("P1_ctt"))
    _enrich_grm_block(measurement.get("P4_grm"))

    p3_ord = measurement.get("P3_cfa")
    p3_num = measurement.get("P3_cfa_numeric_sensitivity")
    if (
        isinstance(p3_ord, dict)
        and isinstance(p3_num, dict)
        and isinstance(p3_ord.get("fit"), Mapping)
        and isinstance(p3_num.get("fit"), Mapping)
    ):
        cmp_p3 = _compare_fit_dicts(p3_num["fit"], p3_ord["fit"])
        if cmp_p3 is not None:
            p3_num["vs_ordinal"] = cmp_p3

    has_valid_invariance = False
    for inv_name in ("P6_invariance", "P6_invariance_numeric_sensitivity"):
        inv_block = measurement.get(inv_name)
        if not isinstance(inv_block, dict):
            continue
        for group_block in inv_block.values():
            if not isinstance(group_block, dict) or "error" in group_block:
                continue
            if not (
                isinstance(group_block.get("steps"), list)
                or group_block.get("decision_rule")
            ):
                continue
            has_valid_invariance = True
            existing_inv = str(group_block.get("decision_rule") or "").strip()
            group_block["rule"] = {
                "rule": existing_inv or INVARIANCE_RULE,
                "thresholds": dict(INVARIANCE_RULE_THRESHOLDS),
            }
    if has_valid_invariance:
        measurement["invariance_rule"] = {
            "rule": INVARIANCE_RULE,
            "thresholds": dict(INVARIANCE_RULE_THRESHOLDS),
        }

    p6_ord = measurement.get("P6_invariance")
    p6_num = measurement.get("P6_invariance_numeric_sensitivity")
    if isinstance(p6_ord, dict) and isinstance(p6_num, dict):
        for gv, num_group in p6_num.items():
            ord_group = p6_ord.get(gv)
            if not isinstance(num_group, dict) or not isinstance(ord_group, dict):
                continue
            num_cfg = _configural_fit(num_group)
            ord_cfg = _configural_fit(ord_group)
            if num_cfg is not None and ord_cfg is not None:
                cmp_cfg = _compare_fit_dicts(num_cfg, ord_cfg)
                if cmp_cfg is not None:
                    num_group["vs_ordinal_configural"] = cmp_cfg
    return results

#: Phase 1i round-5: an estimator SE this many times the batch median is
#: flagged as a recording anomaly (non-blocking, never rewritten).
SE_ANOMALY_RATIO = 5.0


def flag_estimator_se_anomalies(results: Any) -> Any:
    """Flag recorded estimator SEs that are implausible against their peers.

    Batch dev-B adjudication: ho_cau r2 M4 reported SE .0775 and
    x4college r1 M5 .0747 while the other estimates of the same cell's method
    battery report .0064-.0145 (ratios 10.2x the cell median). Those are
    generated-code recording defects (M5 built its "SE" from the mean pointwise
    CATE interval; M4's hand-written AIPW influence function). This contract
    does not rewrite the number: it records that the SE is suspect, with the
    comparator median and ratio, so prose/checks can avoid presenting it as a
    precise standard error until the certified helper records the real one.
    Idempotent; groups of fewer than three estimates are left alone.
    """
    if not isinstance(results, dict):
        return results
    estimates = results.get("estimates")
    if not isinstance(estimates, dict):
        return results
    rows: list[tuple[str, float, dict]] = []
    for method, estimate in estimates.items():
        if not isinstance(estimate, dict):
            continue
        se = _finite_number(estimate.get("se"))
        if se is None or se <= 0:
            continue
        rows.append((str(method), float(se), estimate))
    if len(rows) < 3:
        return results
    ordered = sorted(row[1] for row in rows)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2.0
    flagged: list[dict] = []
    for method, se, estimate in rows:
        ratio = se / median if median > 0 else float("inf")
        if ratio < SE_ANOMALY_RATIO:
            continue
        estimate["se_recorded_suspect"] = True
        estimate["se_comparator_median"] = median
        estimate["se_comparator_ratio"] = round(ratio, 3)
        flagged.append(
            {
                "method": method,
                "se": se,
                "comparator_median_se": median,
                "ratio": round(ratio, 3),
            }
        )
    if flagged:
        results["estimator_se_anomalies"] = {
            "rule": (
                "an estimate's recorded se >= "
                + str(SE_ANOMALY_RATIO)
                + "x the median peer se in the same method battery is flagged "
                "as a recording anomaly (number is never rewritten)"
            ),
            "ratio_threshold": SE_ANOMALY_RATIO,
            "comparator_median_se": median,
            "n_estimates": len(rows),
            "methods": flagged,
        }
    return results
