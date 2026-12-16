"""V7 M2.1 — Display-First Pre-Write Subgraph (`display_schemas.json`).

Runs between ``CRITIQUING`` and ``WRITING`` (gated behind ``v7.enabled`` and
``v7.display_first.enabled``) so every table and figure is generated, compiled,
overflow-repaired, optionally vision-audited, and frozen into a machine-readable
display schema BEFORE any manuscript prose is written.

Core responsibilities:
1. Ensure required/appendix figures, figure sidecars, and APA tables exist on
   disk up front (reusing ``src.figure_contract`` and ``src.tables``).
2. Compile a minimal standalone ``_display_preview/display_preview.tex`` ->
   ``display_preview.pdf`` under the venue's exact ``apa7`` page geometry to
   detect ``Overfull \\hbox`` and ``Float too large`` before Writing.
3. On overflow, deterministically step through layout repairs
   (compact headers + column wrapping + ``\\small`` -> ``\\footnotesize`` ->
   ``sidewaystable`` / ``\\scriptsize``) and recompile (max 2 repair loops),
   persisting verified layouts to ``tables/<id>.{json,tex}``.
4. Optional low-cost Haiku Vision Audit (``display_vision`` sub-role via M1's
   Anthropic base64 vision support) inspects cropped rendered figures using
   ``src.vision_review.DISPLAY_REVIEW_CHECKLIST`` and logs advisory flags.
5. Write ``display_schemas.json`` recording exact ``printed_columns``,
   ``column_keys``, ``printed_row_labels``, ``caption``, ``compile_status``,
   ``vision_audit``, AND explicit ``json_only_fields_not_in_display`` +
   per-display ``prohibitions`` (flagging e.g. ``fit_robust``, ``p_uniform``,
   ``p_nonuniform``, ``accuracy``, ``item_total_r``, or absent ``table1_brr``
   SEs as NOT in the table).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from src import assembler as assembler_mod
from src import table_checks as table_checks_mod
from src import tables as tables_mod
from src import vision_review as vision_review_mod

SCHEMA_VERSION = "v7-display-schemas/1"
SCHEMA_FILENAME = "display_schemas.json"
PREVIEW_SUBDIR = "_display_preview"
PREVIEW_TEX_NAME = "display_preview.tex"
PREVIEW_PDF_NAME = "display_preview.pdf"
PREVIEW_LOG_NAME = "display_preview.log"
OVERFLOW_THRESHOLD_PT = 1.0

#: Deterministic compact header abbreviations used during width-overflow repair.
_COMPACT_HEADER_MAP: tuple[tuple[str, str], ...] = (
    ("Standardized loading", "Std. loading"),
    ("Response distribution (\\%)", "Response dist. (\\%)"),
    ("Response distribution (%)", "Response dist. (%)"),
    ("Brier skill (calibrated)", "Brier skill (cal.)"),
    ("Brier (calibrated)", "Brier (cal.)"),
    ("Base-rate Brier", "Base Brier"),
    ("Calibration intercept", "Cal. int."),
    ("Calibration slope", "Cal. slope"),
    ("Estimated policy value", "Policy value"),
    ("Grouping variable", "Group"),
    ("Balanced accuracy", "Bal. acc."),
    ("Recall (positive class)", "Recall (+)"),
    ("Precision (positive class)", "Precision (+)"),
    ("Baseline AUC", "Base AUC"),
    ("Full-model AUC", "Full AUC"),
    ("Positive cases", "Pos. cases"),
    ("Outcome rate", "Outcome"),
    ("Chi-square", "$\\chi^2$"),
    ("Delta RMSEA", "$\\Delta$RMSEA"),
    ("Delta CFI", "$\\Delta$CFI"),
    ("Delta AUC", "$\\Delta$AUC"),
    ("Delta R2", "$\\Delta R^2$"),
    ("AUC 95\\% CI", "AUC 95\\% CI"),
)

#: Normalized header -> artifact key(s) backing that printed column.
_HEADER_TO_ARTIFACT_KEYS: dict[str, tuple[str, ...]] = {
    "sample": ("stage", "split"),
    "n": ("n", "analytic_n", "n_train", "n_test"),
    "outcome rate": ("outcome_rate", "positive_rate", "class_1"),
    "outcome": ("outcome_rate", "positive_rate", "class_1"),
    "model": ("model", "model_name"),
    "auc": ("auc", "auroc"),
    "auc 95% ci": ("auc_ci_lower", "auc_ci_upper"),
    "pr-auc": ("pr_auc",),
    "balanced accuracy": ("balanced_accuracy",),
    "bal. acc.": ("balanced_accuracy",),
    "recall": ("recall_positive", "recall"),
    "recall (positive class)": ("recall_positive", "recall"),
    "recall (+)": ("recall_positive", "recall"),
    "precision": ("precision_positive", "precision"),
    "precision (positive class)": ("precision_positive", "precision"),
    "precision (+)": ("precision_positive", "precision"),
    "threshold": ("threshold",),
    "brier": ("brier", "brier_score"),
    "brier (raw)": ("brier", "raw.brier"),
    "brier (calibrated)": ("probability_calibration.brier", "calibration.brier"),
    "brier (cal.)": ("probability_calibration.brier", "calibration.brier"),
    "base-rate brier": ("brier_base_rate",),
    "base brier": ("brier_base_rate",),
    "brier skill": ("brier_skill", "brier_skill_score"),
    "brier skill (calibrated)": ("brier_skill_score", "brier_skill"),
    "brier skill (cal.)": ("brier_skill_score", "brier_skill"),
    "calibration intercept": ("calibration_intercept",),
    "cal. int.": ("calibration_intercept",),
    "calibration slope": ("calibration_slope",),
    "cal. slope": ("calibration_slope",),
    "rmse": ("rmse",),
    "rmse 95% ci": ("rmse_ci_lower", "rmse_ci_upper"),
    "mae": ("mae",),
    "r2": ("r2",),
    "baseline auc": ("auc_baseline",),
    "base auc": ("auc_baseline",),
    "full-model auc": ("auc_full",),
    "full auc": ("auc_full",),
    "delta auc": ("delta_auc",),
    "95% ci": ("ci_lower", "ci_upper", "delta_auc_ci_lower", "delta_auc_ci_upper", "gain_ci_lower", "gain_ci_upper"),
    "subgroup": ("subgroup", "variable"),
    "level": ("level", "group"),
    "positive cases": ("n_positive", "n_positive_true"),
    "pos. cases": ("n_positive", "n_positive_true"),
    "covariate": ("covariate",),
    "pre |smd|": ("pre_adjustment_smd",),
    "post |smd|": ("post_adjustment_smd",),
    "estimator": ("estimator", "method_name"),
    "estimate": ("point_estimate", "att", "ate"),
    "se": ("se",),
    "n treated": ("n_treated",),
    "n control": ("n_control",),
    "policy": ("policy",),
    "estimated policy value": ("policy_value", "value_treat_all", "value_treat_none"),
    "policy value": ("policy_value",),
    "grouping variable": ("grouping_variable",),
    "group": ("grouping_variable",),
    "step": ("step",),
    "chi-square": ("chisq",),
    "df": ("df",),
    "cfi": ("fit.cfi", "cfi"),
    "tli": ("fit.tli", "tli"),
    "rmsea": ("fit.rmsea", "rmsea"),
    "srmr": ("fit.srmr", "srmr"),
    "delta cfi": ("delta_cfi",),
    "delta rmsea": ("delta_rmsea",),
    "holds": ("holds",),
    "item": ("item",),
    "response distribution (%)": ("response_distribution",),
    "response dist. (%)": ("response_distribution",),
    "mean": ("mean",),
    "sd": ("sd",),
    "missing (%)": ("missing_pct",),
    "factor": ("factor",),
    "standardized loading": ("est_std",),
    "std. loading": ("est_std",),
    "delta r2": ("delta_pseudo_r2",),
    "p": ("p_overall", "p_value"),
    "flag": ("flagged",),
}

#: Metadata / bookkeeping keys in results.json blocks that are never table columns.
_BOOKKEEPING_KEYS: frozenset[str] = frozenset(
    {
        "metric_naming_contract",
        "positive_label",
        "estimable",
        "excluded_reason",
        "in_alpha",
        "status",
        "source",
        "engine",
        "method_name",
        "population",
        "estimand",
        "note",
        "notes",
        "warnings",
        "converged",
        "headline_eligible",
        "model_form",
        "centering",
        "estimator",
        "label",
        "vs_ordinal",
        "item",
        "factor",
        "step",
        "rule",
        "decision_rule",
        "flag_rule",
        "thresholds",
        "ci_method",
        "se_method",
        "smd_definition",
        "adjustment",
    }
)


def _norm_header(text: Any) -> str:
    s = str(text or "")
    s = s.replace("\\%", "%").replace("\\ensuremath{-}", "-")
    s = s.replace("$\\chi^2$", "chi-square").replace("$\\Delta$", "delta ")
    s = s.replace("$\\Delta R^2$", "delta r2").replace("R$^2$", "r2")
    s = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"[$\\]", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _strip_tex_simple(text: Any) -> str:
    s = str(text or "")
    s = s.replace("\\%", "%").replace("\\ensuremath{-}", "-").replace("{,}", ",")
    s = re.sub(r"\\hspace\{[^{}]*\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def table_content_hash(record: Mapping[str, Any]) -> str:
    """Deterministic hash of a table's underlying data rows and base column count."""
    rows_clean = [
        [
            str(cell.get("text") if isinstance(cell, Mapping) else cell)
            for cell in row
        ]
        for row in (record.get("rows") or [])
    ]
    payload = {
        "display_id": str(record.get("display_id") or ""),
        "n_columns": int(record.get("n_columns") or len(record.get("header") or [])),
        "rows": rows_clean,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def compact_header_label(header: str) -> str:
    """Return a concise, faithful header label for width-overflow repair."""
    text = str(header or "")
    for long_form, short_form in _COMPACT_HEADER_MAP:
        if text == long_form:
            return short_form
    return text


def compute_table_column_keys(
    display_id: str,
    printed_columns: Sequence[str],
    record: Mapping[str, Any] | None = None,
) -> list[list[str]]:
    """Map each printed table column header to the artifact key(s) it displays."""
    base_header = list((record or {}).get("header") or printed_columns)
    out: list[list[str]] = []
    for col in base_header:
        norm = _norm_header(col)
        keys = _HEADER_TO_ARTIFACT_KEYS.get(norm)
        if keys:
            out.append(list(keys))
        else:
            # Handle estimator-qualified balance columns such as "Post |SMD| (M2)"
            if "post" in norm and "smd" in norm:
                out.append(["post_adjustment_smd"])
            elif "pre" in norm and "smd" in norm:
                out.append(["pre_adjustment_smd"])
            elif "ci" in norm:
                out.append(["ci_lower", "ci_upper"])
            else:
                slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
                out.append([slug] if slug else [])
    return out


def _flatten_column_keys(column_keys: Sequence[Sequence[str]]) -> set[str]:
    flat: set[str] = set()
    for group in column_keys:
        for k in group:
            flat.add(str(k))
            if "." in str(k):
                flat.add(str(k).rsplit(".", 1)[-1])
    return flat


def compute_json_only_fields(
    display_id: str,
    printed_columns: Sequence[str],
    results: Mapping[str, Any] | None,
    data_report: Mapping[str, Any] | None = None,
    record: Mapping[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Diff results/data_report keys for ``display_id`` against printed columns.

    Returns ``(json_only_fields_not_in_display, explicit_prohibitions)``.
    """
    res = results if isinstance(results, Mapping) else {}
    dr = data_report if isinstance(data_report, Mapping) else {}
    col_keys = compute_table_column_keys(display_id, printed_columns, record)
    printed_key_set = _flatten_column_keys(col_keys)
    printed_norm_headers = {_norm_header(c) for c in (record or {}).get("header") or printed_columns}

    json_only: list[str] = []
    prohibitions: list[str] = []

    def _add_json_only(name: str) -> None:
        if name and name not in json_only:
            json_only.append(name)

    def _add_prohibition(msg: str) -> None:
        if msg and msg not in prohibitions:
            prohibitions.append(msg)

    # Dropped empty columns from tables.py are explicitly absent from the display.
    for dropped in (record or {}).get("dropped_columns") or []:
        if isinstance(dropped, Mapping) and dropped.get("header"):
            hdr = str(dropped["header"])
            _add_json_only(f"dropped_column:{hdr}")
            _add_prohibition(
                f"DO NOT claim {display_id} prints a '{hdr}' column (it was empty and dropped)."
            )

    # Dashed / empty cells in the printed table.
    dashed_rows: list[str] = []
    rows = (record or {}).get("rows") or []
    headers = [str(h) for h in ((record or {}).get("header") or printed_columns)]
    for row in rows:
        if not isinstance(row, list) or not row:
            continue
        row_label = _strip_tex_simple(
            row[0].get("text") if isinstance(row[0], Mapping) else row[0]
        )
        for ci, cell in enumerate(row[1:], 1):
            text = str(cell.get("text") if isinstance(cell, Mapping) else cell)
            if text == "--" and ci < len(headers):
                dashed_rows.append(f"{row_label}:{_strip_tex_simple(headers[ci])}")
    if dashed_rows:
        sample_dashes = ", ".join(dashed_rows[:4])
        _add_prohibition(
            f"Note that {display_id} prints dashes ('--') for {sample_dashes}; DO NOT claim those cells show numeric values in the table."
        )

    # Family- & display-specific JSON-vs-Table diffs.
    if display_id in ("pred_tab1_sample", "itr_tab1_sample"):
        has_se_col = any("se" in h or "standard error" in h for h in printed_norm_headers)
        if not has_se_col:
            _add_json_only("table1_brr.standard_errors (absent from table)")
            if not res.get("table1_brr"):
                _add_prohibition(
                    f"Table ({display_id}) prints ONLY {', '.join(_strip_tex_simple(h) for h in headers)} and records NO replicate-weight or design-based standard errors; DO NOT claim Table 1 reports standard errors, BRR SEs, or covariate descriptives."
                )
            else:
                _add_prohibition(
                    f"Table ({display_id}) prints ONLY {', '.join(_strip_tex_simple(h) for h in headers)}; DO NOT claim Table 1 displays BRR standard errors or covariate means/SDs."
                )
        for k in ("missingness_summary", "n_predictors_raw", "n_predictors_encoded", "school_reconstruction"):
            if dr.get(k) is not None:
                _add_json_only(f"data_report.{k}")
        if "outcome rate" not in printed_norm_headers and "outcome" not in printed_norm_headers:
            _add_json_only("data_report.class_balance")
            _add_prohibition(
                f"Table ({display_id}) prints sample counts ONLY (no outcome rate column); DO NOT claim it displays outcome rates."
            )

    elif display_id == "pred_tab2_model_performance":
        all_models = res.get("all_models")
        if isinstance(all_models, Mapping):
            observed_keys: set[str] = set()
            for mrow in all_models.values():
                if isinstance(mrow, Mapping):
                    for k, v in mrow.items():
                        if v is not None and k not in _BOOKKEEPING_KEYS:
                            observed_keys.add(str(k))
            for k in sorted(observed_keys):
                if k not in printed_key_set:
                    _add_json_only(k)
        cal = res.get("calibration")
        if isinstance(cal, Mapping) and cal.get("ece") is not None and "ece" not in printed_key_set:
            _add_json_only("calibration.ece")
        unprinted_metrics = [
            k for k in ("accuracy", "f1_macro", "f1_positive", "log_loss", "precision_macro", "recall_macro", "balanced_accuracy", "calibration.ece")
            if k in json_only
        ]
        if unprinted_metrics:
            _add_prohibition(
                f"DO NOT cite {', '.join(unprinted_metrics)} as columns of {display_id} (they exist in JSON only, not printed in the table)."
            )

    elif display_id == "pred_tab3_increment":
        for block_name in ("incremental_validity", "model_comparison_test"):
            blk = res.get(block_name)
            if isinstance(blk, Mapping):
                for k, v in blk.items():
                    if v is not None and k not in _BOOKKEEPING_KEYS and k not in printed_key_set:
                        _add_json_only(f"{block_name}.{k}")

    elif display_id == "pred_tab4_subgroup":
        sp = res.get("subgroup_performance")
        if isinstance(sp, Mapping):
            observed: set[str] = set()
            for grp in sp.values():
                if isinstance(grp, Mapping):
                    for lvl in grp.values():
                        if isinstance(lvl, Mapping):
                            for k, v in lvl.items():
                                if v is not None and k not in _BOOKKEEPING_KEYS:
                                    observed.add(str(k))
            for k in sorted(observed):
                if k not in printed_key_set:
                    _add_json_only(k)
        if res.get("subgroup_unscored_cells"):
            _add_json_only("subgroup_unscored_cells")

    elif display_id == "cau_tab1_balance":
        bd = res.get("balance_diagnostics")
        if isinstance(bd, Mapping):
            for est_key, est_val in bd.items():
                if isinstance(est_val, Mapping):
                    for k, v in est_val.items():
                        if v is not None and k not in _BOOKKEEPING_KEYS and k not in printed_key_set:
                            _add_json_only(f"balance_diagnostics.{est_key}.{k}")
        if res.get("positivity_diagnostics"):
            _add_json_only("positivity_diagnostics")
        if any("|smd|" in h for h in printed_norm_headers):
            _add_prohibition(
                f"Table ({display_id}) prints unsigned absolute |SMD| magnitudes (not signed SMDs or variance ratios); DO NOT claim the table shows signed SMD directions or KS statistics."
            )

    elif display_id == "cau_tab2_estimates":
        ests = res.get("estimates")
        if isinstance(ests, Mapping):
            observed_est_keys: set[str] = set()
            for ev in ests.values():
                if isinstance(ev, Mapping):
                    for k, v in ev.items():
                        if v is not None and k not in _BOOKKEEPING_KEYS:
                            observed_est_keys.add(str(k))
            for k in sorted(observed_est_keys):
                if k not in printed_key_set:
                    _add_json_only(k)
        if res.get("sensitivity"):
            _add_json_only("sensitivity.e_value_point")
            _add_json_only("sensitivity.e_value_ci")
        unprinted_est = [
            k for k in ("caliper_used", "ess", "max_weight", "n_matched", "n_unmatched_treated", "cate_percentiles", "p_value", "sensitivity.e_value_point")
            if k in json_only
        ]
        if unprinted_est:
            _add_prohibition(
                f"DO NOT claim {display_id} prints {', '.join(unprinted_est)} as table columns (JSON only; cite in prose via \\val{{}})."
            )

    elif display_id == "itr_tab2_policy_values":
        ests = res.get("estimates") if isinstance(res.get("estimates"), Mapping) else {}
        for mk in ("M6", "M7"):
            blk = ests.get(mk)
            if isinstance(blk, Mapping):
                for k, v in blk.items():
                    if v is not None and k not in _BOOKKEEPING_KEYS and k not in printed_key_set and k != "subgroup_value_parity":
                        _add_json_only(f"estimates.{mk}.{k}")

    elif display_id == "itr_tab3_subgroups":
        m7 = (res.get("estimates") or {}).get("M7") if isinstance(res.get("estimates"), Mapping) else {}
        svp = m7.get("subgroup_value_parity") if isinstance(m7, Mapping) else {}
        if isinstance(svp, Mapping):
            observed_itr: set[str] = set()
            for grp in svp.values():
                if isinstance(grp, Mapping):
                    for lvl in grp.values():
                        if isinstance(lvl, Mapping):
                            for k, v in lvl.items():
                                if v is not None and k not in _BOOKKEEPING_KEYS:
                                    observed_itr.add(str(k))
            for k in sorted(observed_itr):
                if k not in printed_key_set:
                    _add_json_only(k)

    elif display_id == "psy_tab1_items":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        ctt = mr.get("P1_ctt") if isinstance(mr.get("P1_ctt"), Mapping) else {}
        items = ctt.get("items") if isinstance(ctt.get("items"), list) else []
        observed_item_keys: set[str] = set()
        for it in items:
            if isinstance(it, Mapping):
                for k, v in it.items():
                    if v is not None and k not in _BOOKKEEPING_KEYS:
                        observed_item_keys.add(str(k))
        for k in sorted(observed_item_keys):
            if k not in printed_key_set:
                _add_json_only(k)
        if "item_total_r" in json_only:
            _add_prohibition(
                f"DO NOT claim {display_id} prints item-total correlations (item_total_r), item difficulty, or n_used (they are JSON-only, not columns of Table 1)."
            )

    elif display_id == "psy_tab2_fit":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        for block_key in ("P3_cfa", "P3_cfa_numeric_sensitivity"):
            cfa = mr.get(block_key)
            if isinstance(cfa, Mapping):
                if isinstance(cfa.get("fit_robust"), Mapping) and cfa["fit_robust"]:
                    _add_json_only("fit_robust")
                    for rk in sorted(cfa["fit_robust"].keys()):
                        _add_json_only(f"fit_robust.{rk}")
                fit = cfa.get("fit") if isinstance(cfa.get("fit"), Mapping) else {}
                for fk in sorted(fit.keys()):
                    if fk not in printed_key_set and fk not in _BOOKKEEPING_KEYS:
                        _add_json_only(f"fit.{fk}")
                if cfa.get("empirical_residual_corr_max_abs") is not None:
                    _add_json_only("empirical_residual_corr_max_abs")
        if "fit_robust" in json_only:
            _add_prohibition(
                f"DO NOT claim {display_id} prints robust WLSMV fit indices (fit_robust: cfi.robust, tli.robust, rmsea.robust) as table columns unless explicitly present — report fit_robust in prose via \\val{{}}."
            )

    elif display_id == "psy_tab3_loadings":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        if isinstance(mr.get("P3_cfa_numeric_sensitivity"), Mapping):
            # Check if MLR rows are actually printed in Table 3
            row_texts = " ".join(
                str(c.get("text") if isinstance(c, Mapping) else c)
                for r in rows
                for c in (r if isinstance(r, list) else [])
            ).lower()
            if "mlr" not in row_texts and "numeric" not in row_texts:
                _add_json_only("P3_cfa_numeric_sensitivity.loadings")
                _add_prohibition(
                    f"Table ({display_id}) prints primary WLSMV standardized loadings ONLY; numeric-sensitivity MLR loadings are JSON-only (report MLR loadings in prose via \\val{{}}, do not claim they appear in {display_id})."
                )
        for grm_key in ("P4_grm", "P4_irt"):
            if isinstance(mr.get(grm_key), Mapping):
                _add_json_only(f"{grm_key}.params.a")
                _add_json_only(f"{grm_key}.params.b")
                _add_prohibition(
                    f"DO NOT claim {display_id} prints GRM/IRT discrimination (a) or threshold (b) parameters (JSON-only)."
                )

    elif display_id == "psy_tab4_dif":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        dif = mr.get("P5_dif") if isinstance(mr.get("P5_dif"), Mapping) else {}
        observed_dif: set[str] = set()
        for grp in dif.values():
            if isinstance(grp, Mapping) and isinstance(grp.get("items"), list):
                for it in grp["items"]:
                    if isinstance(it, Mapping):
                        for k, v in it.items():
                            if v is not None and k not in _BOOKKEEPING_KEYS:
                                observed_dif.add(str(k))
        for k in sorted(observed_dif):
            if k not in printed_key_set:
                _add_json_only(k)
        unprinted_dif = [k for k in ("p_uniform", "p_nonuniform", "effect_size_label") if k in json_only]
        if unprinted_dif:
            _add_prohibition(
                f"DO NOT cite {', '.join(unprinted_dif)} as columns of {display_id} (the table prints ONLY {', '.join(_strip_tex_simple(h) for h in headers)}; {', '.join(unprinted_dif)} are JSON-only)."
            )

    elif display_id == "psy_tab0_invariance":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        inv = mr.get("P6_invariance") if isinstance(mr.get("P6_invariance"), Mapping) else {}
        observed_inv: set[str] = set()
        for grp in inv.values():
            if not isinstance(grp, Mapping):
                continue
            steps = grp.get("steps")
            step_rows = steps.values() if isinstance(steps, Mapping) else (steps if isinstance(steps, list) else [])
            for st in step_rows:
                if not isinstance(st, Mapping):
                    continue
                fit = st.get("fit") if isinstance(st.get("fit"), Mapping) else {}
                for fk, fv in fit.items():
                    if fv is not None and fk not in printed_key_set and fk not in _BOOKKEEPING_KEYS:
                        observed_inv.add(f"fit.{fk}")
                for sk, sv in st.items():
                    if sk != "fit" and sv is not None and sk not in printed_key_set and sk not in _BOOKKEEPING_KEYS:
                        observed_inv.add(str(sk))
        for k in sorted(observed_inv):
            _add_json_only(k)
        if isinstance(mr.get("P6_invariance_numeric_sensitivity"), Mapping):
            _add_json_only("P6_invariance_numeric_sensitivity")
        if any(k in json_only for k in ("fit.tli", "fit.srmr", "fit.pvalue", "P6_invariance_numeric_sensitivity")):
            _add_prohibition(
                f"Table ({display_id}) prints ONLY {', '.join(_strip_tex_simple(h) for h in headers)}; DO NOT cite TLI, SRMR, p-values, or MLR invariance sensitivity rows as columns of {display_id}."
            )

    return json_only, prohibitions


def _build_figure_schema_entry(
    fig_index: int,
    entry: Mapping[str, Any],
    results: Mapping[str, Any],
    output_dir: str,
) -> dict[str, Any]:
    """Build a structured display schema record for one figure."""
    fig_id = str(entry.get("id") or f"fig_{fig_index}")
    sidecar: dict[str, Any] = {}
    sidecar_path = os.path.join(output_dir, f"fig_{fig_id}.json")
    if os.path.isfile(sidecar_path):
        try:
            loaded = json.loads(open(sidecar_path, encoding="utf-8").read())
            if isinstance(loaded, dict):
                sidecar = loaded
        except (OSError, ValueError):
            pass

    # Merge matching results.figures_metadata entry if available
    fmeta_match: dict[str, Any] = {}
    fmeta_list = results.get("figures_metadata")
    if isinstance(fmeta_list, list):
        for fm in fmeta_list:
            if not isinstance(fm, Mapping):
                continue
            cand_ids = {
                str(fm.get("id") or ""),
                str(fm.get("figure_id") or ""),
                str(fm.get("name") or ""),
                os.path.splitext(os.path.basename(str(fm.get("filename") or "")))[0],
            }
            if fig_id in cand_ids:
                fmeta_match = dict(fm)
                break

    def _pick(*keys: str) -> Any:
        for k in keys:
            for src in (sidecar, fmeta_match, entry):
                val = src.get(k)
                if val is not None and val != "":
                    return val
        return None

    model = _pick("model", "model_name")
    sample_n = _pick("n", "n_rows", "sample_size")
    subsample_n = _pick("subsample_n")
    features = _pick("features", "tick_labels")
    if isinstance(features, list):
        features = [str(x) for x in features[:20]]

    graphic = str(entry.get("graphic") or "")
    graphic_exists = bool(graphic and os.path.isfile(os.path.join(output_dir, graphic)))

    json_only: list[str] = []
    prohibitions: list[str] = []
    plotted_values_preview: dict[str, Any] = {}

    if graphic_exists:
        prohibitions.append(
            f"Figure {fig_index} ({fig_id}) EXISTS on disk ({graphic}) and WILL be placed in the manuscript — NEVER claim this figure is missing, removed, or unavailable."
        )

    # Catch figure-vs-results attribution mismatches (e.g. pred_fig3_attribution SHAP model/subsample)
    if fig_id == "pred_fig3_attribution" or "shap" in fig_id.lower() or "attribution" in fig_id.lower():
        if model:
            prohibitions.append(
                f"Figure {fig_index} ({fig_id}) displays attributions for model '{model}'"
                + (f" (n={sample_n})" if sample_n else "")
                + "; DO NOT attribute this figure to a different model or different sample size."
            )
        top_feats = results.get("top_features")
        fm_vals = fmeta_match.get("values") or sidecar.get("values")
        if isinstance(fm_vals, Mapping):
            for k_v, v_v in list(fm_vals.items())[:10]:
                if isinstance(v_v, (int, float)):
                    plotted_values_preview[str(k_v)] = round(float(v_v), 4)
        elif isinstance(fm_vals, list):
            for item_v in fm_vals[:10]:
                if isinstance(item_v, Mapping):
                    lbl = str(item_v.get("label") or item_v.get("feature") or item_v.get("name") or "")
                    num = item_v.get("value") if item_v.get("value") is not None else item_v.get("shap_mean_abs")
                    if lbl and isinstance(num, (int, float)):
                        plotted_values_preview[lbl] = round(float(num), 4)
        if plotted_values_preview:
            prohibitions.append(
                f"Figure {fig_index} ({fig_id}) plots exact values {plotted_values_preview} — DO NOT cite values from a different model/scale (e.g., XGBoost log-odds vs Random Forest probability scale) as what Figure {fig_index} shows."
            )
        if isinstance(top_feats, list) and top_feats and isinstance(fm_vals, (list, dict)):
            shap_n = results.get("shap_sample_n")
            if sample_n and shap_n and str(sample_n) != str(shap_n):
                json_only.append("results.top_features (different sample_n than plotted figure)")
                prohibitions.append(
                    f"Note sample-size difference between plotted {fig_id} (n={sample_n}) and results.top_features (shap_sample_n={shap_n})."
                )
    if "calibration" in fig_id.lower():
        cal = results.get("calibration") if isinstance(results.get("calibration"), Mapping) else {}
        if cal and cal.get("model") is None and not model:
            prohibitions.append(
                f"Figure {fig_index} ({fig_id}) has no recorded single model name in results.calibration.model; DO NOT invent a model attribution for calibration."
            )

    return {
        "display_id": fig_id,
        "figure_number": f"Figure {fig_index}",
        "label": f"fig:{fig_id}",
        "graphic": graphic,
        "graphic_exists": graphic_exists,
        "title": str(_pick("title") or fig_id.replace("_", " ").title())[:240],
        "caption": str(_pick("caption", "title") or "")[:300],
        "note": str(_pick("note") or "")[:400],
        "model": str(model) if model is not None else None,
        "sample_n": sample_n,
        "subsample_n": subsample_n,
        "features": features if isinstance(features, list) else [],
        "plotted_values_preview": plotted_values_preview,
        "compile_status": "ok" if graphic_exists else "missing_graphic",
        "json_only_fields_not_in_display": json_only,
        "prohibitions": prohibitions,
        "vision_audit": None,
    }


# ---------------------------------------------------------------------------
# Standalone preview compile & deterministic overflow repair
# ---------------------------------------------------------------------------


_OVERFULL_HBOX_RE = re.compile(
    r"Overfull \\hbox \((?P<width>[0-9.]+)pt too wide\) in paragraph at lines (?P<start>[0-9]+)--(?P<end>[0-9]+)"
    r"|Overfull \\hbox \((?P<width2>[0-9.]+)pt too wide\) detected at line (?P<line2>[0-9]+)"
)
_FLOAT_TOO_LARGE_RE = re.compile(
    r"Float too large for page by (?P<width>[0-9.]+)pt on input line (?P<line>[0-9]+)"
)


def parse_preview_log_overflows(
    tex_text: str,
    log_text: str,
    *,
    threshold_pt: float = OVERFLOW_THRESHOLD_PT,
) -> dict[str, dict[str, float]]:
    """Map every overflowing table float in ``display_preview.tex`` to its overflow points.

    Returns ``{display_id: {"overfull_hbox_pt": float, "float_too_large_pt": float}}``
    containing only tables that exceed ``threshold_pt`` in width or height.
    """
    spans = [
        sp for sp in table_checks_mod._float_spans(tex_text or "")
        if sp.get("kind") == "table" and str(sp.get("label") or "").startswith("tab:")
    ]
    if not spans or not log_text:
        return {}

    def _find_display_id(start_line: int, end_line: int) -> str | None:
        for sp in spans:
            if not (sp["end"] < start_line or sp["start"] > end_line):
                return str(sp["label"]).split(":", 1)[1]
        # Sometimes LaTeX reports float-too-large at the \end{table} line + 1
        for sp in spans:
            if abs(start_line - sp["end"]) <= 2 or abs(start_line - sp["start"]) <= 2:
                return str(sp["label"]).split(":", 1)[1]
        return None

    overflows: dict[str, dict[str, float]] = {}

    def _record(display_id: str, kind: str, pt: float) -> None:
        if pt <= threshold_pt:
            return
        entry = overflows.setdefault(
            display_id, {"overfull_hbox_pt": 0.0, "float_too_large_pt": 0.0}
        )
        entry[kind] = max(entry[kind], round(float(pt), 3))

    for line in (log_text or "").splitlines():
        if "Float too large" in line:
            m = _FLOAT_TOO_LARGE_RE.search(line)
            if m:
                pt = float(m.group("width"))
                ln = int(m.group("line"))
                did = _find_display_id(ln, ln)
                if did:
                    _record(did, "float_too_large_pt", pt)
            continue
        if "Overfull \\hbox" in line:
            m = _OVERFULL_HBOX_RE.search(line)
            if m:
                if m.group("width"):
                    pt = float(m.group("width"))
                    st = int(m.group("start"))
                    en = int(m.group("end"))
                else:
                    pt = float(m.group("width2"))
                    st = int(m.group("line2"))
                    en = st
                did = _find_display_id(st, en)
                if did:
                    _record(did, "overfull_hbox_pt", pt)
    return overflows


def build_display_preview_tex(
    table_entries: Sequence[Mapping[str, Any]],
    figure_entries: Sequence[Mapping[str, Any]],
    *,
    graphics_prefix: str = "../",
) -> str:
    """Build a minimal standalone ``apa7`` LaTeX document rendering all displays."""
    lines: list[str] = [
        "\\documentclass[man,floatsintext,longtable]{apa7}",
        "\\usepackage[utf8]{inputenc}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{amsmath,amssymb}",
        "\\usepackage{graphicx}",
        "\\usepackage{booktabs}",
        "\\usepackage{array}",
        "\\usepackage{threeparttable}",
        "\\usepackage{rotating}",
        "\\DeclareUnicodeCharacter{2014}{\\textemdash}",
        "\\DeclareUnicodeCharacter{2013}{\\textendash}",
        "\\DeclareUnicodeCharacter{2212}{\\ensuremath{-}}",
        "\\DeclareUnicodeCharacter{2010}{-}",
        f"\\graphicspath{{{{{graphics_prefix}}}}}",
        "\\title{Display Preview}",
        "\\shorttitle{DISPLAY PREVIEW}",
        "\\author{EDM-ARS}",
        "\\affiliation{Display-First Pre-Write Check}",
        "\\begin{document}",
    ]
    for entry in table_entries:
        float_tex = assembler_mod.build_table_float(dict(entry))
        lines.append(float_tex)
        lines.append("\\clearpage")
    for entry in figure_entries:
        graphic = str(entry.get("graphic") or "")
        out_dir = str(entry.get("output_dir") or "")
        if graphic and out_dir and os.path.isfile(os.path.join(out_dir, graphic)):
            float_tex = assembler_mod.build_figure_float(dict(entry))
            lines.append(float_tex)
            lines.append("\\clearpage")
    lines.append("\\end{document}")
    return "\n".join(lines) + "\n"


def compile_preview_pdf(
    preview_dir: str,
    tex_filename: str = PREVIEW_TEX_NAME,
    *,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Compile ``display_preview.tex`` via ``pdflatex`` and return status + log text."""
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        return {
            "compiled": False,
            "why": "pdflatex not found on PATH",
            "log_text": "",
            "pdf_path": "",
        }
    tex_path = os.path.join(preview_dir, tex_filename)
    if not os.path.isfile(tex_path):
        return {
            "compiled": False,
            "why": f"{tex_filename} not found",
            "log_text": "",
            "pdf_path": "",
        }
    try:
        proc = subprocess.run(
            [
                pdflatex,
                "-interaction=nonstopmode",
                "-file-line-error",
                tex_filename,
            ],
            cwd=preview_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "compiled": False,
            "why": f"pdflatex failed to execute: {type(exc).__name__}: {exc}",
            "log_text": "",
            "pdf_path": "",
        }

    stem = os.path.splitext(tex_filename)[0]
    log_path = os.path.join(preview_dir, stem + ".log")
    pdf_path = os.path.join(preview_dir, stem + ".pdf")
    log_text = ""
    if os.path.isfile(log_path):
        try:
            log_text = open(log_path, encoding="utf-8", errors="replace").read()
        except OSError:
            log_text = ""
    pdf_exists = os.path.isfile(pdf_path) and os.path.getsize(pdf_path) > 0
    return {
        "compiled": pdf_exists,
        "returncode": int(proc.returncode),
        "pdf_path": pdf_path if pdf_exists else "",
        "log_path": log_path if os.path.isfile(log_path) else "",
        "log_text": log_text,
        "why": "" if pdf_exists else f"pdflatex exited {proc.returncode} without PDF",
    }


def apply_table_overflow_repair(
    record: Mapping[str, Any],
    *,
    overfull_hbox_pt: float,
    float_too_large_pt: float,
    repair_step: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically repair one overflowing table record (max 2 loops).

    Ladder:
    - Width overflow (`overfull_hbox_pt > 1.0`):
      - Step 1: compact header labels + font step (`small` or `footnotesize`),
        tighter `tabcolsep_pt=4.0`, and re-planned wrapped `p{}` column widths.
      - Step 2: `footnotesize`, `tabcolsep_pt=3.0`, and `sidewaystable=True`
        (landscape line width 620pt).
    - Height overflow (`float_too_large_pt > 1.0`):
      - Step 1: step font down (`"" -> "small" -> "footnotesize"`) with
        single-spaced `line_stretch`.
      - Step 2: step font down further (`"small" -> "footnotesize" -> "scriptsize"`,
        `line_stretch=0.90`).
    """
    updated = json.loads(json.dumps(dict(record)))
    layout = dict(updated.get("layout") or {})
    actions: list[str] = []
    current_size = str(layout.get("font_size") or "")

    width_over = float(overfull_hbox_pt or 0.0) > OVERFLOW_THRESHOLD_PT
    height_over = float(float_too_large_pt or 0.0) > OVERFLOW_THRESHOLD_PT

    if width_over:
        if repair_step <= 1:
            # 1) Compact verbose header labels (never altering data cells).
            orig_header = [str(h) for h in (updated.get("header") or [])]
            new_header = [compact_header_label(h) for h in orig_header]
            if new_header != orig_header:
                updated["header"] = new_header
                actions.append("compact_headers")
            # 2) Shrink font one notch + tighten tabcolsep + wrap columns.
            target_size = "small" if current_size == "" else "footnotesize"
            font_pt = 10.0 if target_size == "small" else 9.0
            scale = font_pt / 12.0
            layout["font_size"] = target_size
            layout["font_pt"] = font_pt
            layout["line_stretch"] = 1.0 if target_size == "small" else 0.95
            layout["tabcolsep_pt"] = 4.0
            actions.append(f"font_{target_size}")
            actions.append("tabcolsep_4pt")
            # Re-plan wrapped widths for non-panel layouts so p{} fits cleanly.
            if str(layout.get("mode") or "") != "panels":
                hdr = [str(h) for h in (updated.get("header") or [])]
                kinds = [str(k) for k in (updated.get("column_kinds") or [])]
                rows = updated.get("rows") or []
                spanners = tables_mod._normalise_spanners(updated.get("spanners"), len(hdr))
                if layout.get("transposed"):
                    hdr, kinds, rows, spanners = tables_mod._transpose_table(hdr, kinds, rows)
                plan = tables_mod._plan_rows(hdr, kinds, rows, spanners, scale=scale)
                if plan is not None:
                    layout["column_spec"] = plan["column_spec"]
                    layout["widths_pt"] = plan["widths_pt"]
                    layout["wrapped_columns"] = plan["wrapped_columns"]
                    layout["estimated_width_pt"] = plan["estimated_width_pt"]
                    layout["fits"] = True
                    actions.append("replan_wrapped_widths")
        else:
            # Step 2: rotate to sidewaystable (landscape) + footnotesize + 3pt tabcolsep
            layout["sidewaystable"] = True
            layout["font_size"] = "footnotesize"
            layout["font_pt"] = 9.0
            layout["line_stretch"] = 0.95
            layout["tabcolsep_pt"] = 3.0
            layout["line_width_pt"] = 620.0
            actions.extend(["sidewaystable", "font_footnotesize", "tabcolsep_3pt"])
            # Clear narrow portrait p{} wrapping so columns breathe in landscape if possible.
            if str(layout.get("mode") or "") != "panels":
                hdr = [str(h) for h in (updated.get("header") or [])]
                kinds = [str(k) for k in (updated.get("column_kinds") or [])]
                rows = updated.get("rows") or []
                spanners = tables_mod._normalise_spanners(updated.get("spanners"), len(hdr))
                if layout.get("transposed"):
                    hdr, kinds, rows, spanners = tables_mod._transpose_table(hdr, kinds, rows)
                # Use natural column spec if it fits landscape width (620pt) at 0.75 scale
                natural = [
                    tables_mod._column_width_bounds(
                        hdr[i],
                        [r[i] for r in rows if i < len(r)],
                        kinds[i] if i < len(kinds) else "estimate",
                        scale=0.75,
                    )[1]
                    for i in range(len(hdr))
                ]
                if tables_mod._table_width_pt(natural) <= 620.0:
                    layout["column_spec"] = tables_mod._column_spec(hdr, kinds, None)
                    layout["widths_pt"] = [round(v, 2) for v in natural]
                    layout["wrapped_columns"] = []
                    layout["estimated_width_pt"] = round(tables_mod._table_width_pt(natural), 2)
                    layout["fits"] = True

    if height_over:
        cur = str(layout.get("font_size") or "")
        next_map = {
            "": ("small", 10.0, 1.0),
            "small": ("footnotesize", 9.0, 0.95),
            "footnotesize": ("scriptsize", 8.0, 0.90),
            "scriptsize": ("scriptsize", 8.0, 0.85),
        }
        nxt_size, nxt_pt, nxt_stretch = next_map.get(cur, ("footnotesize", 9.0, 0.95))
        if nxt_size != cur or float(layout.get("line_stretch") or 1.2) > nxt_stretch:
            layout["font_size"] = nxt_size
            layout["font_pt"] = nxt_pt
            layout["line_stretch"] = nxt_stretch
            actions.append(f"height_font_{nxt_size}")

    history = list(layout.get("pre_write_repair") or [])
    step_record = {
        "step": int(repair_step),
        "overfull_hbox_pt": round(float(overfull_hbox_pt or 0.0), 3),
        "float_too_large_pt": round(float(float_too_large_pt or 0.0), 3),
        "actions": actions,
    }
    history.append(step_record)
    layout["pre_write_repair"] = history
    layout["pre_write_verified"] = True
    layout["pre_write_source_hash"] = table_content_hash(record)
    updated["layout"] = layout
    return updated, step_record


def preserve_pre_write_table_layouts(
    output_dir: str,
    previous_records: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Restore verified Display-First layout repairs after ``write_apa_tables``.

    Only restores when the regenerated table's underlying data hash
    (``table_content_hash``) is identical to the pre-write verified record, so
    a table whose results actually changed is never pinned to stale styling.
    Returns list of restored display_ids.
    """
    restored: list[str] = []
    tables_dir = os.path.join(str(output_dir), "tables")
    for display_id, prev in (previous_records or {}).items():
        prev_layout = prev.get("layout") if isinstance(prev, Mapping) else None
        if not isinstance(prev_layout, Mapping) or not prev_layout.get("pre_write_repair"):
            continue
        json_path = os.path.join(tables_dir, f"{display_id}.json")
        current = tables_mod.table_record_from_file(json_path)
        if not isinstance(current, dict):
            continue
        expected_hash = str(prev_layout.get("pre_write_source_hash") or "")
        if expected_hash and expected_hash != table_content_hash(current):
            continue
        # Restore verified layout and any compacted header labels of identical arity.
        current["layout"] = dict(prev_layout)
        prev_header = prev.get("header")
        if isinstance(prev_header, list) and len(prev_header) == len(current.get("header") or []):
            current["header"] = list(prev_header)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(current, fh, indent=2, sort_keys=True)
            fh.write("\n")
        tex_path = os.path.join(tables_dir, f"{display_id}.tex")
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tables_mod.render_table_tex(current))
        restored.append(str(display_id))
    return restored


def snapshot_verified_table_records(output_dir: str) -> dict[str, dict[str, Any]]:
    """Snapshot all pre-write verified ``tables/*.json`` records before regeneration."""
    tables_dir = os.path.join(str(output_dir), "tables")
    snap: dict[str, dict[str, Any]] = {}
    if not os.path.isdir(tables_dir):
        return snap
    for fname in sorted(os.listdir(tables_dir)):
        if not fname.endswith(".json"):
            continue
        stem = os.path.splitext(fname)[0]
        rec = tables_mod.table_record_from_file(os.path.join(tables_dir, fname))
        if isinstance(rec, dict) and isinstance(rec.get("layout"), dict):
            if rec["layout"].get("pre_write_verified") and rec["layout"].get("pre_write_repair"):
                snap[stem] = rec
    return snap


# ---------------------------------------------------------------------------
# Optional Haiku Vision Audit on rendered figure crops
# ---------------------------------------------------------------------------


def _render_figure_crop(
    fig_schema: Mapping[str, Any],
    output_dir: str,
    crops_dir: str,
    *,
    dpi: int = 150,
) -> dict[str, Any] | None:
    """Render one figure graphic (.pdf/.png) into a compact PNG crop for vision audit."""
    graphic = str(fig_schema.get("graphic") or "")
    if not graphic:
        return None
    src_path = os.path.join(output_dir, graphic)
    if not os.path.isfile(src_path):
        return None
    os.makedirs(crops_dir, exist_ok=True)
    fig_id = str(fig_schema.get("display_id") or "figure")
    lower = src_path.lower()
    if lower.endswith((".png", ".jpg", ".jpeg")):
        out_path = src_path
    elif lower.endswith(".pdf"):
        try:
            try:
                import pymupdf as fitz  # type: ignore
            except ImportError:
                import fitz  # type: ignore
            doc = fitz.open(src_path)
            try:
                if len(doc) == 0:
                    return None
                page = doc[0]
                out_path = os.path.join(crops_dir, f"{fig_id}.png")
                pix = page.get_pixmap(dpi=dpi)
                pix.save(out_path)
            finally:
                doc.close()
        except Exception:  # noqa: BLE001 - optional dependency / unreadable pdf
            return None
    else:
        return None
    return {
        "display_id": fig_id,
        "page": 1,
        "caption": str(fig_schema.get("caption") or fig_schema.get("title") or ""),
        "image_path": out_path,
    }


def _default_vision_caller(
    ctx: Any,
    config: Mapping[str, Any],
) -> Callable[[str, str], str] | None:
    """Build a lightweight ``display_vision`` BaseAgent caller (returns None if unavailable)."""
    try:
        from src.agents.base import BaseAgent
    except Exception:  # noqa: BLE001
        return None

    class _DisplayVisionAgent(BaseAgent):
        def run(self, **kwargs: Any) -> Any:  # pragma: no cover - direct call_llm used
            return None

    try:
        agent = _DisplayVisionAgent(
            ctx,
            "display_vision",
            dict(config),
        )
        agent.system_prompt = (
            "You are a concise visual quality auditor for publication figures "
            "in quantitative education journals. Return ONLY valid JSON."
        )
        agent.skills = None
    except Exception:  # noqa: BLE001
        return None

    def _call(prompt: str, image_path: str) -> str:
        return agent.call_llm(prompt, image_paths=[image_path], max_tokens=600)

    return _call


def audit_figures_with_vision(
    figure_schemas: list[dict[str, Any]],
    *,
    output_dir: str,
    crops_dir: str,
    ctx: Any = None,
    config: Mapping[str, Any] | None = None,
    vision_caller: Callable[[str, str], str] | None = None,
    max_figures: int = 6,
) -> dict[str, Any]:
    """Run optional Haiku Vision Audit on rendered figure crops.

    Mutates ``fig["vision_audit"]`` in place for audited figures and returns
    a summary record. Never raises — vision failures degrade to an advisory note.
    """
    from src.agents.base import parse_llm_json

    caller = vision_caller
    if caller is None and ctx is not None and config is not None:
        caller = _default_vision_caller(ctx, config)
    if caller is None:
        return {
            "ran": False,
            "why": "display_vision caller unavailable",
            "n_audited": 0,
            "n_issues": 0,
        }

    n_audited = 0
    n_issues = 0
    errors: list[str] = []
    for fig in figure_schemas[:max_figures]:
        if not fig.get("graphic_exists"):
            continue
        crop = _render_figure_crop(fig, output_dir, crops_dir)
        if crop is None:
            continue
        prompt = vision_review_mod.review_prompt(crop)
        try:
            raw = caller(prompt, crop["image_path"])
            parsed = parse_llm_json(raw) if isinstance(raw, str) else raw
            if not isinstance(parsed, Mapping):
                parsed = {"issues": []}
            findings = vision_review_mod.findings_from_review(
                parsed, crop=crop, source="v7_display_vision"
            )
            fig["vision_audit"] = {
                "ran": True,
                "n_issues": len(findings),
                "findings": findings,
                "crop_path": os.path.relpath(crop["image_path"], output_dir).replace(os.sep, "/"),
            }
            n_audited += 1
            n_issues += len(findings)
        except Exception as exc:  # noqa: BLE001 - vision audit is advisory, never fatal
            err_msg = f"{fig.get('display_id')}: {type(exc).__name__}: {exc}"
            errors.append(err_msg)
            fig["vision_audit"] = {
                "ran": False,
                "error": err_msg,
                "n_issues": 0,
                "findings": [],
            }

    return {
        "ran": n_audited > 0,
        "n_audited": n_audited,
        "n_issues": n_issues,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Public Display-First Subgraph entry point
# ---------------------------------------------------------------------------


def _reconcile_calibration_figure_scale(
    output_dir: str,
    spec: Mapping[str, Any],
    results: dict[str, Any],
    log: Callable[[str], None] | None = None,
    *,
    live_results_obj: Any = None,
) -> bool:
    """Rebuild ``pred_fig2_calibration`` on the calibrated scale when Analyst plotted unlabelled raw bins.

    When out-of-fold calibration runs after Analyst plotting, an unlabelled raw
    calibration figure (e.g. intercept=-2.95) contradicts Table 2 and the
    calibrated text (intercept=0.15). Rebuilding via ``generate_missing_displays``
    aligns the graphic, sidecar, and caption with ``results.calibration`` before
    Writing begins.
    """
    cal = results.get("calibration") if isinstance(results.get("calibration"), Mapping) else None
    if not cal or str(cal.get("prediction_scale") or "").strip().lower() != "calibrated":
        return False
    cal_blk = cal.get("calibrated") if isinstance(cal.get("calibrated"), Mapping) else cal
    raw_blk = cal.get("raw") if isinstance(cal.get("raw"), Mapping) else {}
    try:
        cal_int = float(cal_blk.get("calibration_intercept"))
        raw_int = float(raw_blk.get("calibration_intercept"))
    except (TypeError, ValueError):
        return False
    if abs(cal_int - raw_int) <= 0.25 or not isinstance(cal.get("bins"), list) or not cal.get("bins"):
        return False

    pdf_path = os.path.join(output_dir, "pred_fig2_calibration.pdf")
    sc_path = os.path.join(output_dir, "fig_pred_fig2_calibration.json")
    if not os.path.isfile(sc_path):
        return False
    try:
        sc = json.loads(open(sc_path, encoding="utf-8").read())
    except (OSError, ValueError):
        return False
    if not isinstance(sc, dict):
        return False
    if str(sc.get("prediction_scale") or "").strip().lower() == "raw":
        return False
    try:
        fig_int = float(sc.get("calibration_intercept"))
    except (TypeError, ValueError):
        return False
    if not (abs(fig_int - raw_int) <= 0.25 and abs(fig_int - cal_int) > 0.25):
        return False

    pdf_bak = pdf_path + ".raw_bak"
    sc_bak = sc_path + ".raw_bak"
    try:
        if os.path.isfile(pdf_path):
            os.replace(pdf_path, pdf_bak)
        os.replace(sc_path, sc_bak)
        from src.figure_contract import generate_missing_displays

        outcomes = generate_missing_displays(dict(spec), dict(results), output_dir)
        rebuilt = any(
            isinstance(o, Mapping) and o.get("id") == "pred_fig2_calibration" and o.get("generated")
            for o in (outcomes or [])
        )
        if rebuilt and os.path.isfile(pdf_path) and os.path.isfile(sc_path):
            new_sc = json.loads(open(sc_path, encoding="utf-8").read())
            for bak in (pdf_bak, sc_bak):
                if os.path.isfile(bak):
                    try:
                        os.remove(bak)
                    except OSError:
                        pass
            for target_res in (results, live_results_obj):
                if not isinstance(target_res, dict):
                    continue
                fmeta = target_res.get("figures_metadata")
                if not isinstance(fmeta, list):
                    fmeta = []
                    target_res["figures_metadata"] = fmeta
                replaced = False
                for i, rec in enumerate(fmeta):
                    if isinstance(rec, Mapping) and any(
                        "pred_fig2_calibration" in str(rec.get(k) or "")
                        for k in ("id", "figure_id", "file", "filename", "name")
                    ):
                        fmeta[i] = new_sc
                        replaced = True
                        break
                if not replaced:
                    fmeta.append(new_sc)
            res_path = os.path.join(output_dir, "results.json")
            if os.path.isfile(res_path):
                try:
                    tmp = res_path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(results, fh, indent=2, default=str)
                    os.replace(tmp, res_path)
                except OSError:
                    pass
            if log:
                log(
                    f"Display-First: rebuilt pred_fig2_calibration on calibrated scale "
                    f"(intercept={new_sc.get('calibration_intercept')}, slope={new_sc.get('calibration_slope')})"
                )
            return True
    except Exception:  # noqa: BLE001
        pass
    if not os.path.isfile(pdf_path) and os.path.isfile(pdf_bak):
        os.replace(pdf_bak, pdf_path)
    if not os.path.isfile(sc_path) and os.path.isfile(sc_bak):
        os.replace(sc_bak, sc_path)
    return False


def _reconcile_attribution_figure_labels(
    output_dir: str,
    spec: Mapping[str, Any],
    results: dict[str, Any],
    log: Callable[[str], None] | None = None,
    *,
    live_results_obj: Any = None,
) -> bool:
    """Rebuild ``pred_fig3_attribution`` with official registry labels if Analyst plotted raw codes.

    Haiku Analysts occasionally bypass ``PlotContractError`` by prefixing raw
    variable codes with ``Survey item `` (e.g. ``Survey item SCHOOLENG``).
    Rebuilding via ``figure_contract.generate_missing_displays`` uses the
    dataset registry's reader-facing construct labels before Writing begins.
    """
    pdf_path = os.path.join(output_dir, "pred_fig3_attribution.pdf")
    sc_path = os.path.join(output_dir, "fig_pred_fig3_attribution.json")
    if not os.path.isfile(sc_path):
        return False
    try:
        sc = json.loads(open(sc_path, encoding="utf-8").read())
    except (OSError, ValueError):
        return False
    if not isinstance(sc, dict):
        return False

    raw_labels: list[str] = []
    for key in ("tick_labels", "features"):
        vals = sc.get(key)
        if isinstance(vals, list):
            raw_labels.extend(str(v) for v in vals)
    enc = sc.get("encodings_v2") if isinstance(sc.get("encodings_v2"), Mapping) else {}
    for key in ("tick_labels", "y_ticks", "labels", "features"):
        vals = enc.get(key)
        if isinstance(vals, list):
            raw_labels.extend(str(v) for v in vals)
    if not raw_labels:
        return False

    has_raw_code = any(
        "survey item " in lbl.lower()
        or bool(re.fullmatch(r"predictor\s+\d+", lbl.strip(), re.IGNORECASE))
        or bool(re.search(r"\b(?:X\d|S\d|BY)[A-Z0-9_]{3,}\b", lbl))
        or bool(re.search(r"\b[A-Z]{5,}\b", lbl))
        for lbl in raw_labels
    )
    if not has_raw_code:
        return False

    pdf_bak = pdf_path + ".raw_bak"
    sc_bak = sc_path + ".raw_bak"
    try:
        if os.path.isfile(pdf_path):
            os.replace(pdf_path, pdf_bak)
        os.replace(sc_path, sc_bak)
        from src.figure_contract import generate_missing_displays

        outcomes = generate_missing_displays(dict(spec), dict(results), output_dir)
        rebuilt = any(
            isinstance(o, Mapping) and o.get("id") == "pred_fig3_attribution" and o.get("generated")
            for o in (outcomes or [])
        )
        if rebuilt and os.path.isfile(pdf_path) and os.path.isfile(sc_path):
            new_sc = json.loads(open(sc_path, encoding="utf-8").read())
            for bak in (pdf_bak, sc_bak):
                if os.path.isfile(bak):
                    try:
                        os.remove(bak)
                    except OSError:
                        pass
            for target_res in (results, live_results_obj):
                if not isinstance(target_res, dict):
                    continue
                fmeta = target_res.get("figures_metadata")
                if not isinstance(fmeta, list):
                    fmeta = []
                    target_res["figures_metadata"] = fmeta
                replaced = False
                for i, rec in enumerate(fmeta):
                    if isinstance(rec, Mapping) and any(
                        "pred_fig3_attribution" in str(rec.get(k) or "")
                        for k in ("id", "figure_id", "file", "filename", "name")
                    ):
                        fmeta[i] = new_sc
                        replaced = True
                        break
                if not replaced:
                    fmeta.append(new_sc)
            res_path = os.path.join(output_dir, "results.json")
            if os.path.isfile(res_path):
                try:
                    tmp = res_path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(results, fh, indent=2, default=str)
                    os.replace(tmp, res_path)
                except OSError:
                    pass
            if log:
                log("Display-First: rebuilt pred_fig3_attribution with official registry construct labels")
            return True
    except Exception:  # noqa: BLE001
        pass
    if not os.path.isfile(pdf_path) and os.path.isfile(pdf_bak):
        os.replace(pdf_bak, pdf_path)
    if not os.path.isfile(sc_path) and os.path.isfile(sc_bak):
        os.replace(sc_bak, sc_path)
    return False


def run_display_subgraph(
    *,
    output_dir: str,
    research_spec: Mapping[str, Any] | None,
    results_object: Mapping[str, Any] | None,
    data_report: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    ctx: Any = None,
    compile_preview: bool = True,
    max_repair_loops: int = 2,
    vision_audit: bool = False,
    compiler: Callable[[str, str], dict[str, Any]] | None = None,
    vision_caller: Callable[[str, str], str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the M2.1 Display-First Pre-Write Subgraph and write ``display_schemas.json``.

    Steps:
    1. Generate missing required/appendix figures and figure sidecars up front.
    2. Generate all APA tables (``tables/<id>.{json,tex}``) up front.
    3. Build & compile ``_display_preview/display_preview.tex`` -> PDF to detect
       real LaTeX ``Overfull \\hbox`` and ``Float too large`` overflows before Writing.
    4. Deterministically repair overflowing tables and recompile (up to
       ``max_repair_loops`` loops).
    5. Optionally run low-cost Haiku Vision Audit on rendered figure crops.
    6. Compute ``json_only_fields_not_in_display`` and explicit per-display
       prohibitions, and atomically write ``display_schemas.json``.
    """
    log = log_fn or (lambda _msg: None)
    if not output_dir:
        raise ValueError("run_display_subgraph requires a non-empty output_dir")
    os.makedirs(str(output_dir), exist_ok=True)
    spec = dict(research_spec) if isinstance(research_spec, Mapping) else {}
    results = dict(results_object) if isinstance(results_object, Mapping) else {}
    dr = dict(data_report) if isinstance(data_report, Mapping) else {}

    # Step 1: Ensure figures + sidecars exist up front.
    fig_outcomes: list[dict[str, Any]] = []
    try:
        from src import figure_contract

        if spec and results:
            raw_outcomes = figure_contract.generate_missing_displays(spec, results, output_dir)
            if isinstance(raw_outcomes, list):
                fig_outcomes = [o for o in raw_outcomes if isinstance(o, dict)]
        sidecars = figure_contract.build_sidecars(output_dir, results, dr)
        if sidecars:
            figure_contract.write_sidecars(output_dir, sidecars)
        if spec and results:
            _reconcile_calibration_figure_scale(
                output_dir,
                spec,
                results,
                log=log,
                live_results_obj=results_object,
            )
            _reconcile_attribution_figure_labels(
                output_dir,
                spec,
                results,
                log=log,
                live_results_obj=results_object,
            )
    except Exception as exc:  # noqa: BLE001 - non-fatal
        log(f"Display-First: figure pre-generation note: {type(exc).__name__}: {exc}")

    # Step 2: Generate APA tables up front.
    apa_result: dict[str, Any] = {}
    try:
        apa_result = tables_mod.write_apa_tables(
            spec, results, output_dir, data_report=dr
        )
    except Exception as exc:  # noqa: BLE001 - non-fatal
        log(f"Display-First: APA table generation error: {type(exc).__name__}: {exc}")
        apa_result = {"written": [], "report": {}, "missing": [], "n_written": 0}

    # Resolve ordered display plan (matching assembler order).
    try:
        from src import figure_contract

        plan_raw = figure_contract.display_plan(spec, results) if spec else {}
    except Exception:  # noqa: BLE001
        plan_raw = {}
    plan_dict: dict[str, dict[str, Any]] = {}
    if isinstance(plan_raw, Mapping):
        raw_displays = plan_raw.get("displays") if isinstance(plan_raw.get("displays"), list) else []
        for item in raw_displays:
            if isinstance(item, Mapping) and item.get("id"):
                plan_dict[str(item["id"])] = dict(item)
        if not plan_dict:
            for k, v in plan_raw.items():
                if isinstance(v, Mapping):
                    plan_dict[str(k)] = dict(v)

    req_ids = [
        str(d.get("id"))
        for d in (spec.get("required_displays") or [])
        if isinstance(d, Mapping) and d.get("id") and d.get("required", True)
    ]

    table_entries = assembler_mod.table_display_entries(
        output_dir, required_ids=req_ids, plan=plan_dict, results=results
    )
    figure_entries = assembler_mod.figure_display_entries(
        results, output_dir, required_ids=req_ids, plan=plan_dict
    )

    # Order tables according to spec required_displays order when available.
    spec_table_order = [
        str(d.get("id"))
        for d in (spec.get("required_displays") or [])
        if isinstance(d, Mapping) and d.get("kind") == "table" and d.get("id")
    ]
    if spec_table_order:
        order_idx = {tid: i for i, tid in enumerate(spec_table_order)}
        table_entries.sort(key=lambda e: (order_idx.get(str(e.get("id")), 999), str(e.get("id"))))

    # Step 3 & 4: Standalone preview compile + deterministic overflow repair loop.
    preview_dir = os.path.join(str(output_dir), PREVIEW_SUBDIR)
    preview_compiled = False
    preview_why = ""
    repair_history: dict[str, list[dict[str, Any]]] = {}
    final_overflows: dict[str, dict[str, float]] = {}
    compile_loops = 0

    if compile_preview and (table_entries or figure_entries):
        os.makedirs(preview_dir, exist_ok=True)
        run_compiler = compiler or (lambda pdir, fname: compile_preview_pdf(pdir, fname))
        for attempt in range(max(0, int(max_repair_loops)) + 1):
            compile_loops = attempt + 1
            # Refresh table_entries so repaired sidewaystable flags & .tex are included.
            table_entries = assembler_mod.table_display_entries(
                output_dir, required_ids=req_ids, plan=plan_dict, results=results
            )
            if spec_table_order:
                order_idx = {tid: i for i, tid in enumerate(spec_table_order)}
                table_entries.sort(
                    key=lambda e: (order_idx.get(str(e.get("id")), 999), str(e.get("id")))
                )
            preview_tex = build_display_preview_tex(
                table_entries, figure_entries, graphics_prefix="../"
            )
            tex_path = os.path.join(preview_dir, PREVIEW_TEX_NAME)
            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(preview_tex)

            comp = run_compiler(preview_dir, PREVIEW_TEX_NAME)
            preview_compiled = bool(comp.get("compiled"))
            preview_why = str(comp.get("why") or "")
            log_text = str(comp.get("log_text") or "")
            final_overflows = parse_preview_log_overflows(preview_tex, log_text)

            if not final_overflows or attempt >= int(max_repair_loops):
                break

            # Deterministically repair every overflowing table.
            repaired_any = False
            for did, ov in sorted(final_overflows.items()):
                json_path = os.path.join(str(output_dir), "tables", f"{did}.json")
                rec = tables_mod.table_record_from_file(json_path)
                if not isinstance(rec, dict):
                    continue
                new_rec, step_rec = apply_table_overflow_repair(
                    rec,
                    overfull_hbox_pt=ov.get("overfull_hbox_pt", 0.0),
                    float_too_large_pt=ov.get("float_too_large_pt", 0.0),
                    repair_step=attempt + 1,
                )
                with open(json_path, "w", encoding="utf-8") as fh:
                    json.dump(new_rec, fh, indent=2, sort_keys=True)
                    fh.write("\n")
                persisted = tables_mod.table_record_from_file(json_path) or new_rec
                tex_out = tables_mod.render_table_tex(persisted)
                with open(
                    os.path.join(str(output_dir), "tables", f"{did}.tex"),
                    "w",
                    encoding="utf-8",
                ) as fh:
                    fh.write(tex_out)
                repair_history.setdefault(did, []).append(step_rec)
                repaired_any = True
                log(
                    f"Display-First repair step {attempt + 1} on {did}: "
                    f"hbox={ov.get('overfull_hbox_pt', 0):.1f}pt, "
                    f"height={ov.get('float_too_large_pt', 0):.1f}pt -> "
                    f"{', '.join(step_rec.get('actions') or [])}"
                )
            if not repaired_any:
                break

        # Mark all verified tables with pre_write_verified=True when compile passed cleanly.
        if preview_compiled:
            for entry in table_entries:
                did = str(entry.get("id") or "")
                if not did or did in final_overflows:
                    continue
                json_path = os.path.join(str(output_dir), "tables", f"{did}.json")
                rec = tables_mod.table_record_from_file(json_path)
                if isinstance(rec, dict):
                    layout = dict(rec.get("layout") or {})
                    if not layout.get("pre_write_verified"):
                        layout["pre_write_verified"] = True
                        layout["pre_write_source_hash"] = table_content_hash(rec)
                        rec["layout"] = layout
                        with open(json_path, "w", encoding="utf-8") as fh:
                            json.dump(rec, fh, indent=2, sort_keys=True)
                            fh.write("\n")

    # Step 5: Assemble table & figure schemas with explicit json_only_fields_not_in_display.
    table_schemas: list[dict[str, Any]] = []
    for idx, entry in enumerate(table_entries, 1):
        did = str(entry.get("id") or f"table_{idx}")
        json_path = os.path.join(str(output_dir), "tables", f"{did}.json")
        rec = tables_mod.table_record_from_file(json_path) or {}
        printed_header = (
            tables_mod.table_printed_header(rec)
            if rec
            else []
        )
        raw_header = [str(h) for h in (rec.get("header") or printed_header)]
        printed_cols_clean = [_strip_tex_simple(h) for h in raw_header if _strip_tex_simple(h)]
        col_keys = compute_table_column_keys(did, raw_header, rec)
        row_labels = [
            _strip_tex_simple(r[0].get("text") if isinstance(r[0], Mapping) else r[0])
            for r in (rec.get("rows") or [])
            if isinstance(r, list) and r
        ]
        json_only, prohibitions = compute_json_only_fields(
            did, raw_header, results, dr, rec
        )
        ov = final_overflows.get(did) or {}
        repairs_applied = repair_history.get(did) or []
        if ov:
            c_status = "overflow_unresolved"
        elif repairs_applied:
            c_status = "repaired"
        elif preview_compiled:
            c_status = "ok"
        else:
            c_status = "uncompiled"

        table_schemas.append(
            {
                "display_id": did,
                "table_number": f"Table {idx}",
                "label": f"tab:{did}",
                "caption": str(rec.get("caption") or entry.get("title") or "")[:240],
                "note": str(rec.get("note") or entry.get("note") or "")[:400],
                "printed_columns": printed_cols_clean,
                "printed_header_rendered": [_strip_tex_simple(h) for h in printed_header],
                "column_keys": col_keys,
                "printed_row_labels": row_labels[:40],
                "n_rows": int(rec.get("n_rows") or len(row_labels)),
                "n_columns": int(rec.get("n_columns") or len(printed_cols_clean)),
                "dropped_columns": [
                    str(d.get("header"))
                    for d in (rec.get("dropped_columns") or [])
                    if isinstance(d, Mapping) and d.get("header")
                ],
                "layout": {
                    "mode": str((rec.get("layout") or {}).get("mode") or "plain"),
                    "font_size": str((rec.get("layout") or {}).get("font_size") or "12pt"),
                    "transposed": bool((rec.get("layout") or {}).get("transposed")),
                    "sidewaystable": bool((rec.get("layout") or {}).get("sidewaystable")),
                },
                "compile_status": c_status,
                "overfull_hbox_pt": round(float(ov.get("overfull_hbox_pt", 0.0)), 3),
                "float_too_large_pt": round(float(ov.get("float_too_large_pt", 0.0)), 3),
                "repairs_applied": repairs_applied,
                "json_only_fields_not_in_display": json_only,
                "prohibitions": prohibitions,
            }
        )

    figure_schemas: list[dict[str, Any]] = []
    for idx, entry in enumerate(figure_entries, 1):
        figure_schemas.append(_build_figure_schema_entry(idx, entry, results, output_dir))

    # Step 6: Optional Haiku Vision Audit on rendered figures.
    vision_summary: dict[str, Any] = {
        "ran": False,
        "why": "disabled",
        "n_audited": 0,
        "n_issues": 0,
    }
    if vision_audit and figure_schemas:
        crops_dir = os.path.join(preview_dir, "crops")
        vision_summary = audit_figures_with_vision(
            figure_schemas,
            output_dir=output_dir,
            crops_dir=crops_dir,
            ctx=ctx,
            config=config,
            vision_caller=vision_caller,
        )
        if vision_summary.get("ran"):
            log(
                f"Display-First vision audit: {vision_summary['n_audited']} figure(s) audited, "
                f"{vision_summary['n_issues']} visual flag(s)."
            )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
        "tables": table_schemas,
        "figures": figure_schemas,
        "missing_tables": list(apa_result.get("missing") or []),
        "summary": {
            "n_tables": len(table_schemas),
            "n_figures": len(figure_schemas),
            "n_tables_repaired": sum(1 for t in table_schemas if t["compile_status"] == "repaired"),
            "n_tables_overflow_unresolved": sum(
                1 for t in table_schemas if t["compile_status"] == "overflow_unresolved"
            ),
            "preview_compiled": preview_compiled,
            "preview_compile_loops": compile_loops,
            "preview_why": preview_why,
            "preview_tex_path": (
                f"{PREVIEW_SUBDIR}/{PREVIEW_TEX_NAME}" if compile_preview else ""
            ),
            "preview_pdf_path": (
                f"{PREVIEW_SUBDIR}/{PREVIEW_PDF_NAME}" if preview_compiled else ""
            ),
            "all_tables_fit": len(final_overflows) == 0,
            "vision_audit": vision_summary,
            "n_figures_generated_prewrite": sum(
                1 for o in fig_outcomes if o.get("generated")
            ),
        },
    }

    out_path = os.path.join(str(output_dir), SCHEMA_FILENAME)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp_path, out_path)

    log(
        f"Display-First complete: {len(table_schemas)} table(s) "
        f"({payload['summary']['n_tables_repaired']} repaired, "
        f"all_fit={payload['summary']['all_tables_fit']}), "
        f"{len(figure_schemas)} figure(s) -> {SCHEMA_FILENAME}"
    )
    return payload


def load_display_schemas(output_dir: str | None) -> dict[str, Any] | None:
    """Load ``display_schemas.json`` from ``output_dir`` if present and valid."""
    if not output_dir:
        return None
    path = os.path.join(str(output_dir), SCHEMA_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        data = json.loads(open(path, encoding="utf-8").read())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def format_display_schemas_for_prompt(
    schemas: Mapping[str, Any] | None,
    *,
    max_chars: int = 12_000,
) -> str:
    """Render ``display_schemas.json`` into a compact, unambiguous prompt block."""
    if not isinstance(schemas, Mapping):
        return ""
    tables_list = schemas.get("tables") or []
    figures_list = schemas.get("figures") or []
    if not tables_list and not figures_list:
        return ""

    lines: list[str] = [
        "## FROZEN DISPLAY SCHEMAS (EXACT printed tables & figures — NEVER claim unprinted columns)"
    ]
    for t in tables_list:
        if not isinstance(t, Mapping):
            continue
        tnum = str(t.get("table_number") or "Table")
        label = str(t.get("label") or "")
        caption = str(t.get("caption") or "")
        cols = ", ".join(str(c) for c in (t.get("printed_columns") or []))
        rows = [str(r) for r in (t.get("printed_row_labels") or [])]
        row_preview = ", ".join(rows[:10]) + (f" (+{len(rows) - 10} more)" if len(rows) > 10 else "")
        lines.append(f"### {tnum} (`\\ref{{{label}}}`): {caption}")
        lines.append(f"- Printed columns: [{cols}] ({t.get('n_rows', 0)} rows)")
        if row_preview:
            lines.append(f"- Row labels: {row_preview}")
        json_only = [str(x) for x in (t.get("json_only_fields_not_in_display") or [])]
        if json_only:
            lines.append(
                f"- NOT IN TABLE (JSON-only — DO NOT claim {tnum} displays these): "
                + ", ".join(json_only[:16])
            )
        for p in (t.get("prohibitions") or [])[:4]:
            lines.append(f"- PROHIBITION: {p}")

    for f in figures_list:
        if not isinstance(f, Mapping):
            continue
        fnum = str(f.get("figure_number") or "Figure")
        label = str(f.get("label") or "")
        title = str(f.get("title") or "")
        meta_bits: list[str] = []
        if f.get("model"):
            meta_bits.append(f"model={f['model']}")
        if f.get("sample_n") is not None:
            meta_bits.append(f"n={f['sample_n']}")
        if f.get("subsample_n") is not None:
            meta_bits.append(f"subsample_n={f['subsample_n']}")
        if f.get("features"):
            meta_bits.append("features=" + ", ".join(str(x) for x in f["features"][:8]))
        lines.append(f"### {fnum} (`\\ref{{{label}}}`): {title}")
        if meta_bits:
            lines.append("- Ground truth: " + "; ".join(meta_bits))
        va = f.get("vision_audit")
        if isinstance(va, Mapping) and va.get("n_issues"):
            for vf in (va.get("findings") or [])[:2]:
                if isinstance(vf, Mapping) and vf.get("message"):
                    lines.append(f"- Visual audit note: {vf['message']}")
        for p in (f.get("prohibitions") or [])[:3]:
            lines.append(f"- PROHIBITION: {p}")

    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n... [display schemas truncated]"
    return out
