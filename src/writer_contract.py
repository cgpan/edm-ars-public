"""One contract for models, figures, tables and canonical keys (section 2.3).

The Writer used to assemble its prompt blocks ad hoc -- a figures list here, a
tables block there, the raw results JSON everywhere -- so nothing told it which
model "the best model" meant, what each figure plotted, or which columns a
table actually had. The p1j paper shipped F10-F14 and F18 for exactly that
reason.

writer_contract() is the single function that renders the truth once, from the
run's artifacts:

  writer_contract(ctx_or_output_dir, results, tables, figures, numbers)
      -> dict with prompt blocks ("models", "figures", "tables",
         "canonical_keys", "numbers"), the machine-readable contracts they were
         rendered from, and a stable post-validation entry point.

post_validate(paper_tex, contract) holds the finished manuscript against the
contract and returns findings the Writer records and the release track can
consume. Codes:

  writer_unnamed_best_model   "the best model" with no model named (F10)
  writer_table_column_absent  prose describing a column the table lacks (F12)
  figure_caption_mismatch     caption/text vs figure sidecar (F10/F11) --
                              the code defined in src/figure_contract.py
  writer_canonical_conflict   two artifacts hold one quantity with two values
                              (F13), from src/derived_metrics.py

The block renderers are deterministic: the same artifacts produce the same
prompt bytes, so a re-render in VERIFYING cannot change what the Writer saw.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Iterable, Optional

from src.derived_metrics import canonical_summary
from src.figure_contract import (
    build_sidecars,
    caption_for,
    find_model_mentions,
    reconcile_figures,
    sidecar_filename,
)
from src.tables import (
    GeneratedTable,
    table_contract,
    tables_block,
)

__all__ = [
    "writer_contract",
    "post_validate",
    "unnamed_best_model_findings",
    "table_column_findings",
    "canonical_key_findings",
    "WRITER_UNNAMED_BEST_MODEL",
    "WRITER_TABLE_COLUMN_ABSENT",
]

WRITER_UNNAMED_BEST_MODEL = "writer_unnamed_best_model"
WRITER_TABLE_COLUMN_ABSENT = "writer_table_column_absent"

_BEST_MODEL_PHRASE = re.compile(
    r"\bbest[-\s](?:performing[-\s])?(?:model|classifier)\b", re.IGNORECASE
)
_TABLE_REF = re.compile(r"\\ref\{(tab:[^}]+)\}")
_TABLE_WORD = re.compile(r"\b(?:table|column|columns)\b", re.IGNORECASE)
_FIGURE_REF = re.compile(r"\\ref\{(fig:[^}]+)\}")


# ---------------------------------------------------------------------------
# Argument resolution
# ---------------------------------------------------------------------------


def _resolve(
    ctx_or_output_dir: Any,
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
    numbers: Any,
) -> tuple[str, dict[str, Any], dict[str, Any], str]:
    ctx = None
    if isinstance(ctx_or_output_dir, str):
        output_dir = ctx_or_output_dir
    else:
        ctx = ctx_or_output_dir
        output_dir = getattr(ctx, "output_dir", "") or ""
    if not isinstance(results, dict):
        results = getattr(ctx, "results_object", None) if ctx is not None else None
    results = results if isinstance(results, dict) else _read_json(
        os.path.join(output_dir, "results.json")
    ) or {}
    if not isinstance(data_report, dict):
        data_report = getattr(ctx, "data_report", None) if ctx is not None else None
    if not isinstance(data_report, dict):
        data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
    numbers_block = _numbers_block(numbers, results, data_report)
    return output_dir, results, data_report, numbers_block


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _numbers_block(
    numbers: Any,
    results: dict[str, Any],
    data_report: dict[str, Any],
) -> str:
    """The existing section-2.2 verified-numbers block, unchanged.

    Accepts an already-rendered block (the Writer renders numbers.tex first),
    a list of NumberEntry, or nothing (rebuild from the artifacts).
    """
    if isinstance(numbers, str):
        return numbers
    try:
        from src import registry_resolver, results_view
        from src.numbers import inventory, verified_numbers_block
    except Exception:  # noqa: BLE001 - never lose the prompt over the numbers module
        return ""
    if isinstance(numbers, list):
        entries = (
            results_view.agent_key_entries(numbers, results)
            if registry_resolver.active() is not None
            else numbers
        )
        return verified_numbers_block(entries)
    try:
        entries = inventory(results or {}, data_report)
        if registry_resolver.active() is not None:
            entries = results_view.agent_key_entries(entries, results)
        return verified_numbers_block(entries)
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# Models block (F10, F13)
# ---------------------------------------------------------------------------


def _model_value(results: dict[str, Any], model: Optional[str], metric: str) -> Optional[float]:
    if not model:
        return None
    row = (results.get("all_models") or {}).get(model)
    if not isinstance(row, dict):
        return None
    value = row.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _model_metric_text(results: dict[str, Any], summary: dict[str, Any], model: Optional[str]) -> str:
    metric = summary.get("primary_metric") or "auc"
    label = summary.get("primary_metric_label") or metric.upper()
    value = _model_value(results, model, metric)
    return f"{label} {value:.3f}" if value is not None else label


def find_model_mentions_variants(name: str) -> set[str]:
    from src.figure_contract import model_variants

    return model_variants(name)


def models_contract(
    results: Optional[dict[str, Any]],
    figures: Optional[Iterable[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """The machine-readable model contract the Writer is given."""
    results = results if isinstance(results, dict) else {}
    summary = canonical_summary(results)
    best = summary.get("best_model")
    single = summary.get("best_single_model")
    names = list(summary.get("models") or [])
    variants: dict[str, list[str]] = {}
    for name in names:
        variants[name] = sorted(find_model_mentions_variants(name))
    figure_models: dict[str, Optional[str]] = {}
    for sidecar in figures or ():
        filename = os.path.basename(str(sidecar.get("file") or ""))
        if filename:
            figure_models[filename] = sidecar.get("model")
    return {
        "models": names,
        "model_variants": variants,
        "best_model": best,
        "best_single_model": single,
        "best_model_metric": (
            _model_metric_text(results, summary, best) if best else ""
        ),
        "best_single_model_metric": (
            _model_metric_text(results, summary, single) if single else ""
        ),
        "figure_models": figure_models,
        "primary_metric": summary.get("primary_metric"),
        "primary_metric_label": summary.get("primary_metric_label"),
        "calibration_model": summary.get("calibration", {}).get("model"),
        "calibration_model_source": summary.get("calibration", {}).get("source"),
    }


def _models_block(contract: dict[str, Any], figures: list[dict[str, Any]]) -> str:
    names = contract.get("models") or []
    if not names:
        return (
            "## Model contract\n"
            "This run produced no model artifacts. Do not name a model; describe "
            "no model comparison."
        )
    lines = [
        "## Model contract (one source of truth: results.json)",
        "Canonical model names in this run (use these spellings):",
    ]
    for name in names:
        lines.append(f"- {name}")
    best = contract.get("best_model")
    single = contract.get("best_single_model")
    lines += ["", f"Best model: results.best_model = {best} ({contract.get('best_model_metric')})."]
    if single and single != best:
        lines.append(
            f"Best single model: results.best_single_model = {single} "
            f"({contract.get('best_single_model_metric')}). It is NOT the best model; "
            "results.json has two canonical model keys because a stacking ensemble "
            "and the best individual model are different quantities."
        )
    elif single:
        lines.append(
            f"results.best_single_model = {single} (the same model: the best model is "
            "not an ensemble)."
        )
    lines += [
        "",
        "Binding rules:",
        "1. Every caption and every sentence that names or implies the best model "
        f"must name it in the same sentence: write \"the {best} (best model)\". "
        "The phrase \"the best model\" (or \"the best-performing model\") without a "
        "model name is a deterministic contract violation; post-validation flags it.",
        "2. A figure is described by its own model from the figure sidecar, not by "
        "results.best_model. The figures section below names each figure's model.",
        "3. An estimate whose model is unrecorded (see the canonical-keys section) "
        "must be described by its estimand, never attributed to \"the best model\".",
    ]
    calibration_model = contract.get("calibration_model")
    if calibration_model:
        lines.append(
            f"4. The calibration numbers belong to {calibration_model} "
            "(recorded in results.calibration), not to another model."
        )
    else:
        lines.append(
            "4. results.calibration has NO recorded model. Describe those numbers as "
            "the analysis's calibration, not as the best model's, and do not say "
            "\"the best model\" near them."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures block (F10, F11)
# ---------------------------------------------------------------------------


def _format_values(estimand: str, values: Any, limit: int = 12) -> list[str]:
    if not values:
        return []
    lines: list[str] = []
    if estimand == "calibration_curve" and isinstance(values, list):
        lines.append("  plotted values (per bin):")
        for row in values[:limit]:
            if not isinstance(row, dict):
                continue
            predicted = row.get("predicted", row.get("mean_predicted"))
            observed = row.get("observed", row.get("fraction_positive"))
            count = row.get("n")
            line = f"  - predicted {_fmt_number(predicted)}, observed {_fmt_number(observed)}"
            if count is not None:
                line += f", n {_fmt_count(count)}"
            lines.append(line)
        if len(values) > limit:
            lines.append(f"  - ... {len(values) - limit} further bins")
        return lines
    if estimand == "confusion_matrix" and isinstance(values, dict):
        matrix = values.get("matrix")
        if isinstance(matrix, list):
            lines.append("  plotted values (matrix rows = observed classes):")
            for row in matrix:
                lines.append("  - " + ", ".join(_fmt_count(cell) for cell in row))
        else:
            cells = {
                key: values.get(key)
                for key in ("tn", "fp", "fn", "tp")
                if values.get(key) is not None
            }
            if cells:
                lines.append(
                    "  plotted values: "
                    + ", ".join(f"{key} {_fmt_count(value)}" for key, value in cells.items())
                )
        return lines
    if isinstance(values, dict):
        rendered = ", ".join(
            f"{name}: {_fmt_number(value) if not isinstance(value, dict) else value}"
            for name, value in list(values.items())[:limit]
        )
        if rendered:
            lines.append(f"  plotted values: {rendered}")
        return lines
    if isinstance(values, list):
        lines.append(f"  plotted values: {len(values)} rows recorded in the sidecar")
        return lines
    return lines


def _fmt_number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "--"
    number = float(value)
    if number != number:
        return "--"
    if abs(number) <= 1.0:
        text = f"{number:.2f}"
        return text[1:] if text.startswith("0.") else text
    return f"{number:g}"


def _fmt_count(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "--"
    return f"{int(round(float(value))):,}"


def _figure_restriction(sidecar: dict[str, Any], contract: dict[str, Any]) -> str:
    model = sidecar.get("model")
    models = sidecar.get("models")
    best = contract.get("best_model")
    if model:
        if model == best:
            return (
                f"Describe this figure as {model} and, if you mention that it is the "
                f"best model, name it: \"the {model} (best model)\"."
            )
        return (
            f"Describe this figure as {model}. Do NOT call it the best model: "
            f"results.best_model is {best}."
        )
    if isinstance(models, list) and models:
        return (
            "This figure plots several candidate models (named in the required "
            "caption). Name a model only as one of those candidates; do NOT call "
            "the figure or any model in it the best model, and do not state "
            "binning or plotted values beyond the caption."
        )
    return (
        "The Analyst recorded NO model for this figure. Do not name a model, do not "
        "call it the best model, and do not state a binning scheme or plotted "
        "values; use only the generic caption below."
    )


def figures_block(
    sidecars: list[dict[str, Any]], contract: dict[str, Any]
) -> str:
    if not sidecars:
        return (
            "## Figure contract\n"
            "This run produced no figures. Do not include a figure and do not "
            "describe one."
        )
    lines = [
        "## Figure contract (captions generated from figure sidecars)",
        "Every figure below has a sidecar generated from the run's artifacts. Use the "
        "REQUIRED caption verbatim inside \\caption{}. Do not edit the figure image "
        "and do not draw a title in it: the APA title lives in the caption. Embed "
        "each figure with \\includegraphics and a matching \\label.",
        "",
    ]
    for sidecar in sidecars:
        filename = os.path.basename(str(sidecar.get("file") or ""))
        key = sidecar_filename(filename)
        recorded = bool(sidecar.get("recorded")) or sidecar.get("source") == "recorded_sidecar"
        label = sidecar.get("label") or "fig:" + filename.split(".")[0]
        lines.append(f"### {filename}  (sidecar {key}, label {label})")
        if recorded:
            lines.append(f"- model: {sidecar.get('model') or 'UNRECORDED'}")
            if sidecar.get("models"):
                lines.append("- models: " + ", ".join(str(m) for m in sidecar["models"]))
            lines.append(f"- estimand: {sidecar.get('estimand')}")
            binning = sidecar.get("binning")
            if isinstance(binning, dict) and binning.get("scheme") not in (None, "none"):
                if binning.get("n_bins"):
                    lines.append(
                        f"- binning: {binning.get('scheme')} ({binning.get('n_bins')} bins)"
                    )
                else:
                    lines.append(f"- binning: {binning.get('scheme')}")
            lines.append(f"- n: {_fmt_count(sidecar.get('n'))}")
            threshold = sidecar.get("threshold")
            lines.append(
                f"- threshold: {_fmt_number(threshold) if threshold is not None else 'not applicable'}"
            )
            lines.extend(_format_values(str(sidecar.get("estimand")), sidecar.get("values")))
        else:
            lines.append(
                "- metadata: NOT RECORDED by the Analyst (no model, estimand, binning "
                "or plotted values are available)"
            )
        lines.append(f"- REQUIRED caption: {sidecar.get('caption') or caption_for(sidecar)}")
        lines.append(f"- restriction: {_figure_restriction(sidecar, contract)}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tables block (F12, F18)
# ---------------------------------------------------------------------------


def tables_block_with_columns(
    tables: list[GeneratedTable],
    results: Optional[dict[str, Any]] = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """The existing tables block plus each table's exact column list."""
    contract = table_contract(tables)
    text = tables_block(tables)
    if not tables:
        return text, contract
    lines = [text, "", "Exact column lists (the only columns you may describe):"]
    for name, entry in contract.items():
        lines.append(f"- {name}: " + " | ".join(entry["columns"]))
    lines += [
        "",
        "A sentence that says a table reports a column the table does not have is a "
        "contract violation and is checked after you write. Do not add a column by "
        "describing a metric that is absent; report it in prose from a verified "
        "number only if that number is in the Verified-numbers block.",
    ]
    return "\n".join(lines), contract


# ---------------------------------------------------------------------------
# Canonical keys block (F13)
# ---------------------------------------------------------------------------


def _interval_text(value: Any) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        parts = []
        for item in value:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                text = f"{abs(float(item)):.3f}"
                parts.append(("-" if float(item) < 0 else "") + (text[1:] if text.startswith("0.") else text))
            else:
                parts.append(str(item))
        return "[" + ", ".join(parts) + "]"
    return str(value)


def canonical_block(
    results: Optional[dict[str, Any]],
    figures: Optional[list[dict[str, Any]]] = None,
    *,
    spec: Optional[dict[str, Any]] = None,
) -> tuple[str, dict[str, Any]]:
    results = results if isinstance(results, dict) else {}
    summary = canonical_summary(results)
    lines = [
        "## Canonical estimates (one estimand, one key)",
        "When two artifacts hold the same quantity with different values, only the "
        "canonical key below may be described as that quantity; the alternative is "
        "labelled with the method/model it actually belongs to and must never be "
        "reported as the best model's.",
        "",
    ]
    best = summary.get("best_model")
    single = summary.get("best_single_model")
    if best:
        lines.append(
            f"- results.best_model = {best} (canonical best model by "
            f"{summary.get('primary_metric')})"
        )
    if single:
        lines.append(
            f"- results.best_single_model = {single} (canonical best non-ensemble model)"
        )
    for key, entry in summary.get("intervals", {}).items():
        canonical = entry.get("canonical")
        if canonical is None:
            continue
        lines.append(
            f"- results.{key} = {_interval_text(canonical)} (canonical {entry.get('method')} "
            f"AUC 95% interval for {entry.get('model')})"
        )
        if entry.get("conflict"):
            lines.append(
                f"  ALTERNATIVE kept by the run: "
                f"results.alternative_estimates.{key} = "
                f"{_interval_text(entry.get('stored'))} -- this belongs to "
                f"{entry.get('stored_model')}, not to {entry.get('model')}. Never "
                "report it as the best model's interval."
            )
    alternatives = results.get("alternative_estimates")
    if isinstance(alternatives, dict):
        interval_keys = {
            interval["key"].split(".", 1)[-1]
            for interval in summary.get("intervals", {}).values()
        }
        for key, entry in alternatives.items():
            if key in interval_keys:
                continue
            lines.append(
                f"- results.alternative_estimates.{key} = "
                f"{json.dumps(entry, default=str)} (labelled alternative; not canonical)"
            )
    calibration = summary.get("calibration") or {}
    if isinstance(results.get("calibration"), dict):
        if calibration.get("model"):
            lines.append(
                f"- results.calibration belongs to {calibration.get('model')} "
                f"(model_source: {calibration.get('source')})"
            )
        else:
            lines.append(
                "- results.calibration has NO recorded model (model_source: unrecorded). "
                "Do not write \"for the best model\" or name a model for these numbers; "
                "describe them as the analysis's calibration."
            )
    for sidecar in figures or ():
        filename = os.path.basename(str(sidecar.get("file") or ""))
        model = sidecar.get("model")
        if filename:
            lines.append(
                f"- figure {filename}: model = {model if model else 'UNRECORDED'}"
            )
    conflicts = summary.get("conflicts") or []
    if conflicts:
        lines.append("")
        lines.append(
            "Unresolved conflicts the run recorded (do not repeat either value as the "
            "canonical quantity; describe the labelled alternative instead):"
        )
        for conflict in conflicts:
            lines.append(f"- {conflict.get('message')}")
    if spec or results.get("measurement_results"):
        lines.append(
            "- Citation placement rule: cite methodological seed papers (invariance "
            "cutoffs, estimators, software) in Introduction or Method; do NOT attach "
            "literature citations (\\parencite / \\textcite) to Results sentences that "
            "report \\val{...} estimates or observed fit/DIF deltas."
        )
    task_type = str((spec or {}).get("task_type") or "").strip().lower()
    estimates_map = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    has_sens_adj = bool(results.get("sensitivity_adjustment")) or any(
        "direct" in str(k).lower() for k in estimates_map
    )
    if (task_type == "causal_soo" or (estimates_map and "M1" in estimates_map and "M6" not in estimates_map)) and not has_sens_adj:
        lines.append(
            "- Recorded causal sensitivity scope: report ONLY estimators and sensitivity "
            "analyses present in results.json (estimates, rosenbaum_bounds, evalue, "
            "refutation); do NOT state that a separate total-versus-direct or same-wave "
            "attitudinal refit is reported in a table row or secondary analysis unless "
            "results.json contains that estimate."
        )
    if results.get("table1_brr"):
        lines.append(
            "- Design-weighted descriptives (results.table1_brr): no table of the paper "
            "prints table1_brr; never state that Table 1 reports survey-weighted or "
            "BRR replicate-weight standard errors unless those columns exist in Table 1."
        )
    if results.get("best_single_model") and results.get("best_model"):
        lines.append(
            f"- Model naming rule: name '{results.get('best_model')}' whenever referring "
            f"to the best model overall, and name '{results.get('best_single_model')}' "
            "explicitly whenever referring to the best single model."
        )
    if spec or results.get("measurement_results"):
        lines.append(
            "- Manuscript cleanliness: never output a 'WARNING: This paper has unresolved "
            "methodological issues...' banner or refer to an Appendix review report, and "
            "always escape literal percent signs in LaTeX prose as \\% (e.g., 95\\% CI)."
        )
    if isinstance(results.get("decision_threshold"), dict):
        lines.append(
            "- Decision threshold vs. base rate: results.decision_threshold.threshold is "
            "the predicted-probability classification cutoff, NOT the outcome base rate "
            "(results.decision_threshold.train_base_rate); never call the threshold the "
            "training base rate."
        )
    if spec or results.get("estimates") or results.get("measurement_results"):
        lines.append(
            "- Pooled vs. subgroup scope: data_report.class_balance and "
            "data_report.category_counts describe the pooled sample; never attribute "
            "them to a single treatment arm or subgroup cell."
        )
    return "\n".join(lines), {
        "block": "\n".join(lines),
        "summary": summary,
        "conflicts": conflicts,
    }


# ---------------------------------------------------------------------------
# The single contract function
# ---------------------------------------------------------------------------


def writer_contract(
    ctx_or_output_dir: Any,
    results: Optional[dict[str, Any]] = None,
    tables: Optional[list[GeneratedTable]] = None,
    figures: Optional[list[dict[str, Any]]] = None,
    numbers: Any = None,
    *,
    data_report: Optional[dict[str, Any]] = None,
    spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Render every prompt block the Writer needs, from one source of truth.

    Parameters
    ----------
    ctx_or_output_dir:
        A PipelineContext (uses output_dir/results_object/data_report) or a run
        output directory path.
    results:
        The Analyst's results object. Falls back to ctx.results_object, then to
        results.json in the output directory.
    tables:
        The GeneratedTable list from src.tables.write_tables. Falls back to
        parsing the run's tables/ directory listing when omitted.
    figures:
        Figure sidecars from src.figure_contract.build_sidecars. When omitted,
        sidecars are built (in memory) from results.json/data_report.json and
        the figures on disk.
    numbers:
        The verified-numbers block (usually from Writer._write_numbers_tex), a
        list of NumberEntry, or None to rebuild it from the artifacts.

    Returns
    -------
    dict with string blocks under models/figures/tables/canonical_keys/numbers,
    an ordered blocks list and a combined prompt text, plus the
    machine-readable contracts they were rendered from.
    """
    output_dir, results, data_report, numbers_block = _resolve(
        ctx_or_output_dir, results, data_report, numbers
    )
    resolved_spec = spec
    if not isinstance(resolved_spec, dict) and not isinstance(ctx_or_output_dir, str):
        cand_spec = getattr(ctx_or_output_dir, "research_spec", None)
        if isinstance(cand_spec, dict):
            resolved_spec = cand_spec
    if not isinstance(resolved_spec, dict) and output_dir:
        loaded_spec = _read_json(os.path.join(output_dir, "research_spec.json"))
        if isinstance(loaded_spec, dict):
            resolved_spec = loaded_spec
    if tables is None:
        tables = _read_tables(output_dir, results)
    if figures is None:
        figures = build_sidecars(output_dir, results, data_report)
    tables_text, tables_contract_data = tables_block_with_columns(tables, results)
    models = models_contract(results, figures)
    models_text = _models_block(models, figures)
    figures_text = figures_block(figures, models)
    canonical_text, canonical_data = canonical_block(results, figures, spec=resolved_spec)
    blocks = [
        block
        for block in (models_text, figures_text, tables_text, canonical_text, numbers_block)
        if block
    ]
    return {
        "models": models_text,
        "figures": figures_text,
        "tables": tables_text,
        "canonical_keys": canonical_text,
        "numbers": numbers_block,
        "blocks": blocks,
        "combined": "\n\n".join(blocks),
        "models_contract": models,
        "tables_contract": tables_contract_data,
        "canonical_contract": canonical_data,
        "figure_sidecars": list(figures or []),
        "allowed_model_names": list(models.get("models") or []),
        "best_model": models.get("best_model"),
        "best_single_model": models.get("best_single_model"),
        "results": results,
    }


def _read_tables(output_dir: str, results: dict[str, Any]) -> list[GeneratedTable]:
    """Recover GeneratedTable metadata from a tables/ directory on disk."""
    directory = os.path.join(output_dir, "tables")
    tables: list[GeneratedTable] = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return tables
    from src.tables import is_classification, parse_table_tex

    task_type = "classification" if is_classification(results) else "regression"
    for name in names:
        if not name.endswith(".tex"):
            continue
        path = os.path.join(directory, name)
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        parsed = parse_table_tex(text)
        column_count = len(parsed["header"]) or 1
        tables.append(
            GeneratedTable(
                name=name[:-4],
                path=path,
                n_rows=len(parsed["rows"]),
                n_columns=column_count,
                label="tab:" + name[:-4],
                columns=tuple(parsed["header"]),
                task_type=task_type,
            )
        )
    return tables


# ---------------------------------------------------------------------------
# Deterministic post-validation
# ---------------------------------------------------------------------------


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    return [part.strip() for part in parts if part and part.strip()]


def _finding(
    code: str,
    severity: str,
    message: str,
    snippet: str,
    artifact: str = "paper.tex",
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "snippet": snippet,
        "artifact": artifact,
    }


def unnamed_best_model_findings(
    paper_tex: str,
    allowed_model_names: Iterable[str],
    *,
    best_model: Optional[str] = None,
    best_single_model: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Sentences that say "the best model" without naming one (F10)."""
    names = [name for name in allowed_model_names if name]
    best_names = [name for name in (best_model, best_single_model) if name]
    fallback = best_names[0] if best_names else "model"
    findings: list[dict[str, Any]] = []
    for sentence in _sentences(paper_tex or ""):
        if not _BEST_MODEL_PHRASE.search(sentence):
            continue
        mentioned = find_model_mentions(sentence, names)
        if mentioned:
            if best_model and best_model not in mentioned:
                findings.append(
                    _finding(
                        WRITER_UNNAMED_BEST_MODEL,
                        "critical",
                        (
                            "sentence calls a model the best model but names "
                            f"{', '.join(mentioned)}; results.best_model is {best_model}"
                        ),
                        sentence[:300],
                    )
                )
            continue
        findings.append(
            _finding(
                WRITER_UNNAMED_BEST_MODEL,
                "critical",
                (
                    "sentence says \"the best model\" without naming it; write "
                    f"\"the {fallback} (best model)\" so the reader knows which "
                    "model is meant"
                ),
                sentence[:300],
            )
        )
    return findings


#: Phrases that commit a sentence to describing a specific table column, and
#: the column tokens that must exist for the sentence to be true.
_COLUMN_CLAIMS: tuple[tuple[re.Pattern[str], tuple[str, ...], str], ...] = (
    (
        re.compile(r"positive[-\s]class\s+(?:metrics|columns?|values?)", re.IGNORECASE),
        ("recall", "precision"),
        "positive-class recall and precision",
    ),
    (
        re.compile(r"balanced[-\s]accuracy", re.IGNORECASE),
        ("balanced accuracy",),
        "balanced accuracy",
    ),
    (
        re.compile(r"\bPR[-\s]?AUC\b|precision[-\s\u2013]recall\s+area", re.IGNORECASE),
        ("pr-auc",),
        "PR-AUC",
    ),
    (
        re.compile(r"brier\s+skill", re.IGNORECASE),
        ("brier skill",),
        "Brier skill",
    ),
    (
        re.compile(r"\bBrier\b", re.IGNORECASE),
        ("brier",),
        "Brier",
    ),
    (
        re.compile(r"thresholded (?:classification|metrics)", re.IGNORECASE),
        ("recall", "precision"),
        "thresholded classification metrics",
    ),
)


def _table_columns_for_sentence(
    sentence: str, contract: dict[str, dict[str, Any]]
) -> Optional[dict[str, Any]]:
    ref_match = _TABLE_REF.search(sentence)
    if ref_match:
        label = ref_match.group(1)
        for entry in contract.values():
            if str(entry.get("label")) == label:
                return entry
        short = label.split(":", 1)[-1]
        for name, entry in contract.items():
            if name == short or str(entry.get("label")) == "tab:" + short:
                return entry
    if not _TABLE_WORD.search(sentence):
        return None
    if "model_comparison" in contract:
        return contract["model_comparison"]
    if len(contract) == 1:
        return next(iter(contract.values()))
    return None


def table_column_findings(
    paper_tex: str,
    tables_contract: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sentences that describe a column the generated table does not have (F12)."""
    findings: list[dict[str, Any]] = []
    if not tables_contract:
        return findings
    for sentence in _sentences(paper_tex or ""):
        if not (_TABLE_REF.search(sentence) or _TABLE_WORD.search(sentence)):
            continue
        entry = _table_columns_for_sentence(sentence, tables_contract)
        if entry is None:
            continue
        columns = [str(column).lower() for column in entry.get("columns") or []]
        for pattern, required, label in _COLUMN_CLAIMS:
            if not pattern.search(sentence):
                continue
            missing = [
                token for token in required if not any(token in column for column in columns)
            ]
            if missing:
                findings.append(
                    _finding(
                        WRITER_TABLE_COLUMN_ABSENT,
                        "critical",
                        (
                            f"sentence describes {label}, but table {entry.get('label')} "
                            f"has no {', '.join(missing)} column; it has: "
                            + " | ".join(entry.get("columns") or [])
                        ),
                        sentence[:300],
                        artifact=entry.get("file") or "paper.tex",
                    )
                )
    return findings


def canonical_key_findings(
    results: Optional[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Two artifacts, one quantity, two values (F13)."""
    summary = canonical_summary(results)
    findings: list[dict[str, Any]] = []
    for conflict in summary.get("conflicts") or []:
        findings.append(
            _finding(
                str(conflict.get("code") or "writer_canonical_conflict").lower(),
                "critical",
                str(conflict.get("message") or ""),
                json.dumps(conflict, default=str)[:300],
                artifact="results.json",
            )
        )
    return findings


def post_validate(
    paper_tex: str,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Hold the finished manuscript against the contract.

    Returns findings in the shape the Writer records and the release track
    consumes (code/severity/message/snippet/artifact). figure_caption_mismatch
    is the same code src/figure_contract.py emits, so the release hook and
    this post-validation cannot disagree about a figure.
    """
    results = contract.get("results") if isinstance(contract.get("results"), dict) else {}
    models = contract.get("models_contract") or {}
    names = models.get("models") or contract.get("allowed_model_names") or []
    findings: list[dict[str, Any]] = []
    findings.extend(
        unnamed_best_model_findings(
            paper_tex,
            names,
            best_model=models.get("best_model") or contract.get("best_model"),
            best_single_model=models.get("best_single_model"),
        )
    )
    findings.extend(table_column_findings(paper_tex, contract.get("tables_contract") or {}))
    findings.extend(canonical_key_findings(results))
    sidecars = contract.get("figure_sidecars") or []
    if sidecars and paper_tex:
        for finding in reconcile_figures(sidecars, paper_tex, results):
            findings.append(dict(finding))
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for finding in findings:
        key = (
            str(finding.get("code")),
            str(finding.get("kind")),
            str(finding.get("artifact")),
            str(finding.get("message")),
            str(finding.get("snippet")),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(finding)
    counts: dict[str, int] = {}
    for finding in deduped:
        counts[str(finding.get("code"))] = counts.get(str(finding.get("code")), 0) + 1
    return {
        "ok": not deduped,
        "findings": deduped,
        "counts": counts,
    }


def write_findings(output_dir: str, report: dict[str, Any]) -> str:
    """Persist the post-validation findings next to the artifacts."""
    path = os.path.join(output_dir, "writer_contract_findings.json")
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    except OSError:
        return ""
    return path
