r"""Tables are generated from artifacts too.

The second half of audit issue 2. numbers.py makes a prose numeral traceable;
this makes a table CELL traceable, by emitting the whole tabular environment
from results.json instead of letting the Writer transcribe it. A typed cell is
indistinguishable from a computed one on the page, which is why the earlier
fabrication incidents were invisible until a checker recomputed the arithmetic.

Generated tables are written under <output_dir>/tables/ and pulled in with
\input, so the LaTeX body carries a reference rather than a number.

Phase 1d (section 2.3, F12/F18) makes the tables a contract rather than a
best effort:

* Each task type has an exact column list. A classification model comparison
  carries AUC with its 95% CI, PR-AUC, balanced accuracy, positive-class
  recall and precision at the stated threshold, the Brier score and the Brier
  skill score -- but only the columns this run can actually fill. A missing
  metric is an absent column, never a column of dashes. A classification
  paper's subgroup table never carries RMSE/MAE.
* Counts print with thousands separators (1,895, not 1895).
* Subgroup row labels come from the dataset registry ("Student's
  race/ethnicity"), not the variable name (X1RACE).
* Every generated table exposes its exact column list, so the Writer can be
  told what the table reports and a sentence about a column the table lacks
  can be flagged (writer_contract.table_column_findings).

Only tables the run can actually fill are emitted: a missing metric produces a
column that is absent, not a zero.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import yaml

from src import decision_thresholds, raw_codes, reader_labels
from src import registry_resolver

#: Metrics that make an outcome a classification outcome.
_CLASSIFICATION_KEYS = frozenset(
    {
        "auc",
        "auroc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "precision_positive",
        "recall",
        "recall_positive",
        "f1",
        "f1_macro",
        "f1_positive",
        "log_loss",
        "brier",
        "brier_skill",
    }
)

#: Metrics that make an outcome a regression outcome.
_REGRESSION_KEYS = frozenset({"rmse", "mae", "r2", "mse", "mape"})

_BOUNDED_KEYS = {
    "auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "precision_positive",
    "recall",
    "recall_positive",
    "f1",
    "f2",
    "f1_macro",
    "f1_positive",
    "r2",
    "brier",
    "threshold",
}


@dataclass(frozen=True)
class ColumnSpec:
    """One table column and the artifact keys that can fill it."""

    title: str
    keys: tuple[str, ...] = ()
    ci: tuple[str, str] = ()
    bounded: bool = False
    aliases: tuple[str, ...] = ()
    threshold: bool = False

    def present(self, row: dict[str, Any]) -> bool:
        if self.ci:
            return _fmt(row.get(self.ci[0])) is not None and _fmt(row.get(self.ci[1])) is not None
        return any(_fmt(row.get(key)) is not None for key in self.keys)


#: Classification model comparison: exactly the section 2.3 list, in reading
#: order. A column exists only when at least one model fills it.
_CLASSIFICATION_MODEL_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("AUC", keys=("auc",), bounded=True, aliases=("auc", "auroc", "discrimination")),
    ColumnSpec(
        "AUC 95\\% CI",
        ci=("auc_ci_lower", "auc_ci_upper"),
        bounded=True,
        aliases=("auc 95% ci", "auc ci", "bootstrap interval"),
    ),
    ColumnSpec(
        "PR-AUC",
        keys=("pr_auc",),
        bounded=True,
        aliases=("pr-auc", "pr auc", "precision-recall area", "average precision"),
    ),
    ColumnSpec(
        "Balanced accuracy",
        keys=("balanced_accuracy",),
        bounded=True,
        aliases=("balanced accuracy", "balanced-accuracy"),
    ),
    ColumnSpec(
        "Recall (positive class)",
        keys=("recall_positive", "recall"),
        bounded=True,
        aliases=("positive-class recall", "recall", "sensitivity"),
    ),
    ColumnSpec(
        "Precision (positive class)",
        keys=("precision_positive", "precision"),
        bounded=True,
        aliases=("positive-class precision", "precision"),
    ),
    ColumnSpec(
        "Threshold",
        keys=("threshold",),
        bounded=True,
        aliases=("threshold", "decision threshold", "operating point", "cutoff"),
        threshold=True,
    ),
    ColumnSpec(
        "Brier",
        keys=("brier", "brier_score"),
        bounded=True,
        aliases=("brier", "brier score"),
    ),
    ColumnSpec(
        "Brier skill",
        keys=("brier_skill", "brier_skill_score"),
        bounded=False,
        aliases=("brier skill", "brier skill score", "skill score"),
    ),
)

_REGRESSION_MODEL_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("RMSE", keys=("rmse",), aliases=("rmse", "root mean squared error")),
    ColumnSpec(
        "RMSE 95\\% CI",
        ci=("rmse_ci_lower", "rmse_ci_upper"),
        aliases=("rmse 95% ci", "rmse ci"),
    ),
    ColumnSpec("MAE", keys=("mae",), aliases=("mae", "mean absolute error")),
    ColumnSpec("R$^2$", keys=("r2",), bounded=True, aliases=("r2", "r-squared", "r squared")),
)


@dataclass(frozen=True)
class GeneratedTable:
    name: str
    path: str
    n_rows: int
    n_columns: int
    label: str = ""
    #: Exact display column list, in order ("Model" is always first).
    columns: tuple[str, ...] = field(default_factory=tuple)
    #: The artifact keys behind each column, for absent-column checks.
    column_keys: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    task_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "label": self.label,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "columns": list(self.columns),
            "task_type": self.task_type,
        }


def _fmt(value: Any, decimals: int = 3, *, bounded: bool = False) -> Optional[str]:
    """A fixed-precision number, or None when the value is not a finite number.

    Round first, then decide the sign (Phase 1g section 3.3).  Rounding turns
    a tiny negative such as -1.9e-5 into "-0.000"; formatting the sign before
    the rounding is what printed "-.000" 25 times in the released INV papers.
    A value that rounds to zero is zero and never carries a minus sign.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):  # NaN/inf
            return None
        rounded = round(number, decimals)
        if rounded == 0.0:
            rounded = 0.0  # -0.0 -> 0.0: the sign is decided after rounding
        text = f"{rounded:.{decimals}f}"
        if text.startswith("-"):
            # round() can still yield a float that formats as -0.000 for a
            # value that is exactly zero after rounding; strip the sign.
            try:
                if float(text) == 0.0:
                    text = text[1:]
            except ValueError:  # pragma: no cover - formatting always parses
                pass
        if bounded and text.startswith("0."):
            text = text[1:]
        elif bounded and text.startswith("-0."):
            text = "-" + text[2:]
        return text
    return None


def format_count(value: Any) -> Optional[str]:
    """A count with LaTeX-safe thousands separators: 1895 -> 1{,}895."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number != number:
            return None
        return f"{int(round(number)):,}".replace(",", "{,}")
    if isinstance(value, str) and value.strip().isdigit():
        return f"{int(value.strip()):,}".replace(",", "{,}")
    return None


def _fmt_ci(low: Any, high: Any, *, decimals: int = 3, bounded: bool) -> Optional[str]:
    low_text = _fmt(low, decimals=decimals, bounded=bounded)
    high_text = _fmt(high, decimals=decimals, bounded=bounded)
    return f"[{low_text}, {high_text}]" if low_text and high_text else None


def _booktabs(
    caption: str,
    label: str,
    header: list[str],
    rows: list[list[str]],
    *,
    column_spec: Optional[str] = None,
) -> str:
    spec = column_spec or ("l" + "c" * (len(header) - 1))
    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{spec}}}",
        "    \\toprule",
        "    " + " & ".join(header) + " \\\\",
        "    \\midrule",
    ]
    for row in rows:
        lines.append("    " + " & ".join(row) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Task type and registry labels
# ---------------------------------------------------------------------------


def _model_rows(results: Optional[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    models = (results or {}).get("all_models")
    if not isinstance(models, dict):
        return {}
    return {name: row for name, row in models.items() if isinstance(row, dict)}


def is_classification(
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether this run's outcome is a class label (AUC-style metrics)."""
    outcome_type = (data_report or {}).get("outcome_type")
    if outcome_type == "binary":
        return True
    if isinstance(outcome_type, str) and outcome_type in ("continuous", "count"):
        return False
    results = results if isinstance(results, dict) else {}
    declared = str(results.get("primary_metric") or "").lower()
    models = _model_rows(results)
    model_keys = {key for row in models.values() for key, value in row.items() if _fmt(value) is not None}
    if declared in _CLASSIFICATION_KEYS:
        return True
    if declared in _REGRESSION_KEYS:
        return False
    if model_keys & _CLASSIFICATION_KEYS:
        return True
    if model_keys & _REGRESSION_KEYS:
        return False
    return False


def _resolve_threshold_row(
    results: dict[str, Any], row: dict[str, Any], global_threshold: Optional[float]
) -> Optional[float]:
    value = row.get("threshold", row.get("decision_threshold"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if global_threshold is not None:
        return global_threshold
    return None


def _global_threshold_source(results: dict[str, Any]) -> Optional[tuple[float, str]]:
    """(value, key) of the one threshold behind every model's thresholded
    metrics, or None.

    Phase 1j batch 47: a number is read as before; a decision_threshold block
    only when it is a training record (a rule, no criterion) that every model
    carries, never a criterion block, so a Youden threshold is never printed
    beside recall and precision computed at another threshold
    (src.decision_thresholds.global_threshold).
    """
    return decision_thresholds.global_threshold(results)


def _global_threshold(results: dict[str, Any]) -> Optional[float]:
    found = _global_threshold_source(results)
    return found[0] if found is not None else None


def _threshold_as_its_key_prints(
    value: float,
    key: str,
    results: dict[str, Any],
    data_report: Optional[dict[str, Any]],
) -> str:
    """Phase 1j batch 47: the threshold as numbers.tex prints its key (round
    110's table would have said .296 where the prose key prints 0.30). The
    confusion-matrix caption prints it the same way
    (src.decision_thresholds.printed_as_its_key)."""
    printed = decision_thresholds.printed_as_its_key(value, key, results, data_report)
    return printed if printed is not None else _fmt_rate(value)


def _threshold_note(
    results: dict[str, Any],
    data_report: Optional[dict[str, Any]],
    found: tuple[float, str],
) -> str:
    """The model-performance table's threshold sentence (Phase 1j batch 47).

    It names the scale only when every model's recall and precision,
    re-scored at the threshold from the recorded test predictions, equal the
    recorded values (src.decision_thresholds.raw_scale_holds)."""
    value, key = found
    printed = _threshold_as_its_key_prints(value, key, results, data_report)
    scale = (
        ", on each model's raw predictions"
        if decision_thresholds.raw_scale_holds(results, value)
        else ""
    )
    return f"Recall and precision are computed at a decision threshold of {printed}{scale}."


def _registry_dataset(
    output_dir: Optional[str] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The run's dataset registry YAML, or {} when it cannot be resolved.

    Phase 1j batch 54b (site 4; docs/b54_design.md, the block "After 54b's
    build", point 2): the resolver is asked first, with no name, and with
    output_dir when the site has one. While a run registry is active it is
    served from memory (a fresh parse of the checked bytes) whatever
    data_report or the run's data_manifest.json names, as site 7 reads it
    (point 11): data_report.json is written by the run's generated code, so
    its "dataset" may hold any word. A registry of another run folder is
    refused when output_dir is given (src/registry_resolver.py). The registry
    gets this module's own handling (canonical response labels), no
    hand-written file is read, and site 4 records nothing of its own: a name
    that differs is site 7's finding (INV_DESIGN_DATASET_MISMATCH). With none
    active the present code below runs, unchanged: the name from data_report,
    else from the run folder's data_manifest.json, and the hand-written file
    of that name.

    The callers that pass no folder (tables.py:811, 4777 and 5236, and
    figure_contract.py:4192, which passes "") get the active registry with no
    folder check. What keeps another run's registry out of them is
    registry_resolver.activated: one run registry at a time in a process,
    reset in ``finally`` when its block ends (C3 of 54b's diff review).
    """
    run_registry = registry_resolver.registry_for_name(None, output_dir=output_dir)
    if run_registry is not None:
        return _with_canonical_response_labels(run_registry)
    dataset = (data_report or {}).get("dataset")
    if not dataset and output_dir:
        manifest = _read_json(os.path.join(output_dir, "data_manifest.json")) or {}
        dataset = manifest.get("dataset")
    if not isinstance(dataset, str) or not dataset:
        return {}
    for registry_path in _registry_candidates(dataset):
        data = _read_yaml(registry_path)
        if isinstance(data, dict):
            return _with_canonical_response_labels(data)
    return {}


def _with_canonical_response_labels(registry: dict[str, Any]) -> dict[str, Any]:
    """Return the registry with every item bank's response_labels canonical.

    Phase 1i section 4.2 I19 (K26): the frozen ELS registry keeps its bytes,
    but a consumer that loads the registry through this module (tables,
    reader_labels) sees one direction, label -> code, exactly as it sees one
    reader label per variable.  The conversion is idempotent; a malformed bank
    is left untouched rather than made fatal to a table.
    """
    banks = registry.get("item_banks")
    if not isinstance(banks, dict):
        return registry
    converted: dict[str, Any] = {}
    for bank_name, bank in banks.items():
        if not isinstance(bank, dict) or "response_labels" not in bank:
            converted[bank_name] = bank
            continue
        try:
            from src import item_tables

            canonical = item_tables.registry_response_label_direction(
                bank.get("response_labels"),
                where=f"item_banks.{bank_name}.response_labels",
            )
        except (ImportError, ValueError, TypeError):
            converted[bank_name] = bank
            continue
        copy = dict(bank)
        copy["response_labels"] = canonical
        converted[bank_name] = copy
    result = dict(registry)
    result["item_banks"] = converted
    return result


def variable_label_map(
    output_dir: Optional[str] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """Registry display labels for the variables and items a table may show.

    The released paper's Table 2 used X1RACE and X1SEX as row labels (F18).
    The registry already carries the label; this resolves it from
    data_report["dataset"] or the run's data_manifest.json. Item codes also
    resolve here (to their registry item_banks short wording), so an item
    table prints the wording, not "Item 1" (Phase 1g section 3.6).  Absent
    registry -> empty map, and callers fall back to the recorded name.
    """
    data = _registry_dataset(output_dir, data_report)
    if not data:
        return {}
    variables = data.get("variables")
    raw = _collect_raw_variable_labels(variables, {})
    labels: dict[str, str] = {}
    resolving: set[str] = set()

    def resolve(name: str) -> str:
        if name in labels:
            return labels[name]
        label = raw.get(name)
        if not label:
            return name
        if name in resolving:  # a label cycle: stop at the recorded text
            return reader_labels.reader_label(name, display_variable_label(name, label))
        resolving.add(name)
        try:
            text = display_variable_label(name, label, labels)
        finally:
            resolving.discard(name)
        # Phase 1i section 4.2 I23: one producer decides the reader wording.
        text = reader_labels.reader_label(name, text, labels=labels)
        labels[name] = text
        return text

    for name in raw:
        resolve(name)
    # Item short wording: an item table prints the registry wording, never a
    # bare "Item N" (section 3.6).  A bank without item_labels leaves the item
    # code as its label -- the registry is the single source of wording.
    for bank in (data.get("item_banks") or {}).values():
        if not isinstance(bank, dict):
            continue
        item_labels = bank.get("item_labels") or {}
        if not isinstance(item_labels, dict):
            continue
        for item, wording in item_labels.items():
            if isinstance(item, str) and isinstance(wording, str) and wording.strip():
                labels.setdefault(
                    item,
                    reader_labels.reader_label(item, item_wording=wording, labels=labels),
                )
    return labels


def _collect_raw_variable_labels(node: Any, labels: dict[str, str]) -> dict[str, str]:
    """Walk the registry's nested variables tree and collect name -> raw label.

    The curated HSLS:09 registry nests variables under
    variables.predictors.demographic, variables.outcomes, and so on, so a
    one-level walk misses every demographic label (including X1RACE).
    """
    if isinstance(node, dict):
        name = node.get("name")
        label = node.get("label")
        if not isinstance(name, str):
            name = node.get("variable") if isinstance(node.get("variable"), str) else None
        if isinstance(name, str) and isinstance(label, str) and label.strip():
            labels[name] = label
        for value in node.values():
            _collect_raw_variable_labels(value, labels)
    elif isinstance(node, list):
        for item in node:
            _collect_raw_variable_labels(item, labels)
    return labels


def _registry_candidates(dataset: str) -> list[str]:
    candidates: list[str] = []
    try:
        from src.config import load_config  # local import: config is optional here

        config = load_config()
        paths = config.get("paths") if isinstance(config, dict) else None
        registry_dir = (paths or {}).get("data_registry") if isinstance(paths, dict) else None
        if isinstance(registry_dir, str) and registry_dir:
            candidates.append(os.path.join(registry_dir, "datasets", f"{dataset}.yaml"))
    except Exception:  # noqa: BLE001 - labels are presentation, never fatal
        pass
    candidates.append(os.path.join("data_registry", "datasets", f"{dataset}.yaml"))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(here, "..", "data_registry", "datasets", f"{dataset}.yaml"))
    return [os.path.abspath(path) for path in candidates]


_DOTTED_RECORD_KEY_RE = re.compile(
    r"\b(?:results|data_report|research_spec|measurement_results)\.[A-Za-z0-9_.]+"
)


def _humanise_display_text(text: Any) -> str:
    """Plain words for an artifact sentence a table note may quote.

    A note is read by a reader, so a recorded rule that carries internal keys
    ("p_overall", "results.calibration.base_rate") is translated; the numbers
    and thresholds are left exactly as recorded.
    """
    value = str(text if text is not None else "")
    value = value.replace("p_overall", "the overall p value")
    value = value.replace("delta_pseudo_r2", "McFadden delta pseudo-R2")
    value = _DOTTED_RECORD_KEY_RE.sub("the recorded analysis", value)
    return re.sub(r"\s+", " ", value).strip()


def _humanize_identifier(text: Any) -> str:
    """math_self_efficacy -> "Math self efficacy" (a factor/bank display name)."""
    words = str(text or "").replace("_", " ").split()
    if not words:
        return ""
    first = words[0][:1].upper() + words[0][1:]
    return " ".join([first] + words[1:])


def item_bank_map(
    output_dir: Optional[str] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, dict[str, str]]:
    """Registry item_banks: item code -> {"label", "bank", "bank_display"}.

    Phase 1g section 3.6 / I35: the item table prints each item's short
    wording from the registry item bank it belongs to, and a per-factor item
    table names the factor from the same source.  Empty when the registry or
    the bank is absent; callers fall back to the recorded item name, never to
    a fabricated "Item N".
    """
    data = _registry_dataset(output_dir, data_report)
    banks = data.get("item_banks") if isinstance(data, dict) else None
    mapping: dict[str, dict[str, str]] = {}
    if not isinstance(banks, dict):
        return mapping
    for bank_name, bank in banks.items():
        if not isinstance(bank, dict):
            continue
        items = bank.get("items")
        if not isinstance(items, list):
            continue
        item_labels = bank.get("item_labels") if isinstance(bank.get("item_labels"), dict) else {}
        for item in items:
            if not isinstance(item, str):
                continue
            wording = item_labels.get(item)
            mapping[item] = {
                "label": str(wording).strip() if isinstance(wording, str) else "",
                "bank": str(bank_name),
                "bank_display": _humanize_identifier(bank_name),
            }
    return mapping


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _read_yaml(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except Exception:  # noqa: BLE001 - a broken/edited registry is not fatal to a table
        return None


_PREFIX = re.compile(r"^[A-Z]{1,3}\d{1,3}[A-Z]*\s+")
#: A registry label can embed another variable's code ("Quintile coding of
#: X1SES"); a reader-facing label never prints one (Phase 1g section 3.4).
_EMBEDDED_CODE = re.compile(r"\b[A-Z]{1,3}\d{1,3}[A-Z0-9_]*\b")
_QUINTILE_CODING = re.compile(r"^Quintile coding of\s+(.+)$", re.IGNORECASE)


def display_variable_label(
    name: str,
    label: str,
    labels: Optional[Mapping[str, str]] = None,
) -> str:
    """X1RACE + "X1 Student's race/ethnicity-composite" -> "Student's race/ethnicity".

    The registry label can itself embed a variable code: X1SESQ5's raw label
    is "X1 Quintile coding of X1SES composite", which printed the code X1SES
    into 10 table cells of every released INV paper (I20/I39).  A code inside
    a label is replaced by that variable's own display label when the map has
    it, and dropped otherwise; the reader-facing text never carries a machine
    code.  "Quintile coding of X" becomes "X (quintile coding)" so the label
    stays a noun phrase.
    """
    text = _PREFIX.sub("", str(label or "").strip())
    active = raw_codes.active_code_set()
    if active is not None and active.leading_prefix_pattern is not None:
        text = active.leading_prefix_pattern.sub("", text)
    text = re.sub(r"[-\s]*composite$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    if labels:
        def _replace(match: re.Match[str]) -> str:
            code = match.group(0)
            if code == str(name):
                return ""
            resolved = labels.get(code)
            return resolved if resolved else ""

        text = _EMBEDDED_CODE.sub(_replace, text)
        if active is not None and active.all_pattern is not None:
            text = active.all_pattern.sub(_replace, text)
        text = re.sub(r"\s+", " ", text).strip()
    quintile = _QUINTILE_CODING.match(text)
    if quintile:
        text = quintile.group(1).strip() + " (quintile coding)"
    return text or str(name)


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


def _threshold_for_results(results: dict[str, Any]) -> Optional[float]:
    return _global_threshold(results)


def _calibration_overrides(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-model probability-scale metrics the calibration block can attribute.

    results.calibration may hold the Brier (skill) score for the one model it
    records. The column is only filled for that model -- never for a model the
    calibration block does not name -- so Table 1 carries Brier/Brier skill
    when the run can fill them and omits the column otherwise.
    """
    calibration = results.get("calibration")
    if not isinstance(calibration, dict):
        return {}
    model = calibration.get("model")
    if not isinstance(model, str) or not model:
        return {}
    overrides: dict[str, Any] = {}
    for key in ("brier", "brier_score", "brier_skill", "brier_skill_score"):
        value = calibration.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            overrides[key] = float(value)
    if not overrides:
        return {}
    return {model: overrides}


def model_comparison(
    results: Optional[dict[str, Any]],
    *,
    decimals: int = 3,
    data_report: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """The model-comparison table, or None when there is nothing to compare."""
    results = results if isinstance(results, dict) else {}
    models = {name: dict(row) for name, row in _model_rows(results).items()}
    if not models:
        return None
    for model, override in _calibration_overrides(results).items():
        if model in models:
            for key, value in override.items():
                models[model].setdefault(key, value)
    classification = is_classification(results, data_report)
    specs = _CLASSIFICATION_MODEL_COLUMNS if classification else _REGRESSION_MODEL_COLUMNS
    global_threshold = _threshold_for_results(results) if classification else None

    columns: list[ColumnSpec] = []
    for spec in specs:
        if spec.threshold:
            if any(
                _resolve_threshold_row(results, row, global_threshold) is not None
                for row in models.values()
            ):
                columns.append(spec)
            continue
        if any(spec.present(row) for row in models.values()):
            columns.append(spec)
    if not columns:
        return None

    header = ["Model"] + [column.title for column in columns]
    rows: list[list[str]] = []
    best = str(results.get("best_model") or "")
    for name in sorted(models):
        row_data = models[name]
        cells = [name + (" (best)" if name == best else "")]
        for column in columns:
            if column.threshold:
                threshold = _resolve_threshold_row(results, row_data, global_threshold)
                cells.append(_fmt(threshold, decimals, bounded=True) or "--")
            elif column.ci:
                value = _fmt_ci(
                    row_data.get(column.ci[0]),
                    row_data.get(column.ci[1]),
                    bounded=column.bounded,
                )
                cells.append(value or "--")
            else:
                value = None
                for key in column.keys:
                    value = _fmt(row_data.get(key), decimals, bounded=column.bounded)
                    if value is not None:
                        break
                cells.append(value or "--")
        rows.append(cells)

    if classification:
        caption = (
            "Model comparison on the held-out test set. Discrimination metrics "
            "are threshold-free; positive-class recall and precision are computed "
            "at the analysis's operating threshold."
        )
    else:
        caption = "Model comparison on the held-out test set."
    return _booktabs(caption, "tab:model-comparison", header, rows)


# ---------------------------------------------------------------------------
# Subgroup table
# ---------------------------------------------------------------------------


def _subgroup_value_key(levels: dict[str, Any], classification: bool) -> Optional[str]:
    preferred = ("auc", "value", "accuracy", "balanced_accuracy") if classification else (
        "rmse",
        "mae",
        "r2",
        "value",
    )
    for key in preferred:
        if any(
            isinstance(row, dict) and _fmt(row.get(key)) is not None
            for row in levels.values()
        ):
            return key
    return None


def subgroup_table(
    results: Optional[dict[str, Any]],
    *,
    decimals: int = 3,
    data_report: Optional[dict[str, Any]] = None,
    labels: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Per-subgroup performance, one row per (variable, level)."""
    results = results if isinstance(results, dict) else {}
    subgroups = results.get("subgroup_performance")
    if not isinstance(subgroups, dict) or not subgroups:
        return None
    classification = is_classification(results, data_report)
    labels = labels if labels is not None else variable_label_map(None, data_report)

    # The column set is decided once, from what any row can fill; a
    # classification table never carries RMSE/MAE (F18).
    value_key = None
    has_n_positive = False
    has_auc_ci = False
    for levels in subgroups.values():
        if not isinstance(levels, dict):
            continue
        if value_key is None:
            value_key = _subgroup_value_key(levels, classification)
        if any(
            isinstance(row, dict) and _fmt(row.get("n_positive")) is not None
            for row in levels.values()
        ):
            has_n_positive = True
        if any(
            isinstance(row, dict)
            and _fmt(row.get("auc_ci_lower")) is not None
            and _fmt(row.get("auc_ci_upper")) is not None
            for row in levels.values()
        ):
            has_auc_ci = True
    if value_key is None:
        return None

    header = ["Subgroup", "Level", "n"]
    if has_n_positive:
        header.append("Positive cases")
    value_title = "AUC" if value_key == "auc" else value_key.upper()
    header.append(value_title)
    if has_auc_ci and classification:
        header.append("AUC 95\\% CI")

    rows: list[list[str]] = []
    for variable in sorted(subgroups):
        levels = subgroups[variable]
        if not isinstance(levels, dict):
            continue
        display = labels.get(variable) or variable
        for level in sorted(levels):
            data = levels[level]
            if not isinstance(data, dict):
                continue
            value = _fmt(data.get(value_key), decimals, bounded=True)
            if value is None:
                continue
            cells = [
                display,
                str(level),
                format_count(data.get("n")) or "--",
            ]
            if has_n_positive:
                cells.append(format_count(data.get("n_positive")) or "--")
            cells.append(value)
            if has_auc_ci and classification:
                cells.append(
                    _fmt_ci(
                        data.get("auc_ci_lower"),
                        data.get("auc_ci_upper"),
                        bounded=True,
                    )
                    or "--"
                )
            rows.append(cells)
    if not rows:
        return None
    if classification:
        caption = "Held-out performance by subgroup on the held-out test split."
    else:
        caption = "Held-out prediction error by subgroup on the held-out test split."
    return _booktabs(caption, "tab:subgroup-performance", header, rows)


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------


def feature_importance_table(
    results: Optional[dict[str, Any]], *, decimals: int = 3
) -> Optional[str]:
    """Mean absolute SHAP value per feature, when the analysis produced one."""
    results = results if isinstance(results, dict) else {}
    features = results.get("top_features")
    if not isinstance(features, list) or not features:
        return None
    model = results.get("shap_model")
    model_suffix = f" ({model})" if isinstance(model, str) and model.strip() else ""
    rows = []
    for item in features[:15]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("feature") or "")
        value = _fmt(item.get("shap_mean_abs"), decimals)
        if name and value:
            rows.append([name, value])
    if not rows:
        return None
    return _booktabs(
        f"Mean absolute SHAP value by feature{model_suffix}.",
        "tab:feature_importance",
        ["Feature", "Mean |SHAP|"],
        rows,
    )


# ---------------------------------------------------------------------------
# Writing and the prompt contract
# ---------------------------------------------------------------------------


def write_tables(
    results: Optional[dict[str, Any]],
    output_dir: str,
    *,
    decimals: int = 3,
    data_report: Optional[dict[str, Any]] = None,
) -> list[GeneratedTable]:
    """Write every table this run can fill. Returns what was written.

    An empty list is a fact, not an error: a run with no models has no
    comparison table, and the Writer is told so rather than left to invent one.

    The signature is unchanged from Phase 1c so VERIFYING/finalize can call it
    with results and output_dir only; labels and task type are resolved from
    the run's own artifacts (data_manifest.json, data_report.json).
    """
    results = results if isinstance(results, dict) else {}
    if data_report is None:
        data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
    labels = variable_label_map(output_dir, data_report)
    classification = is_classification(results, data_report)
    builders = (
        ("model_comparison", model_comparison, dict(data_report=data_report)),
        ("subgroup_performance", subgroup_table, dict(data_report=data_report, labels=labels)),
        ("feature_importance", feature_importance_table, {}),
    )
    tables_dir = os.path.join(output_dir, "tables")
    written: list[GeneratedTable] = []
    for name, builder, kwargs in builders:
        text = builder(results, decimals=decimals, **kwargs)
        if text is None:
            continue
        os.makedirs(tables_dir, exist_ok=True)
        path = os.path.join(tables_dir, f"{name}.tex")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        body = text.splitlines()
        mid = next(i for i, line in enumerate(body) if '\\midrule' in line)
        bottom = next(i for i, line in enumerate(body) if '\\bottomrule' in line)
        data_rows = [line for line in body[mid + 1: bottom] if "&" in line]
        header = body[mid - 1].strip().rstrip("\\").strip()
        columns = tuple(part.strip() for part in header.split("&"))
        written.append(
            GeneratedTable(
                name=name,
                path=path,
                n_rows=len(data_rows),
                n_columns=len(columns),
                label="tab:" + name,
                columns=columns,
                task_type="classification" if classification else "regression",
            )
        )
    return written


def tables_block(tables: list[GeneratedTable]) -> str:
    """Prompt block telling the Writer which tables to include and how."""
    if not tables:
        return (
            "## Generated tables\n"
            "This run produced no table artifacts. Do not present a results "
            "table: describe the findings in prose without numeric cells."
        )
    lines = [
        "## Generated tables (include them; do NOT retype a cell)",
        "Each file is a COMPLETE table environment generated from the run's "
        "artifacts (it already contains \\begin{table}...\\end{table}, its "
        "caption and its label). Include it with one bare \\input line and "
        "write the prose around it. Do NOT wrap the \\input in your own "
        "\\begin{table}...\\end{table}: nesting two table floats fails the "
        "compile with 'Not in outer par mode'. A cell you type by hand is not "
        "checked against anything; these are.",
        "",
    ]
    for table in tables:
        lines.append(
            f"- \\input{{tables/{table.name}}}  ({table.n_rows} data row(s))"
        )
        if table.columns:
            lines.append(
                "  columns, in order: "
                + " | ".join(table.columns)
            )
    lines += [
        "",
        "Describe only the columns listed above. A sentence that says the table "
        "reports a metric whose column is absent is a contract violation and is "
        "checked after you write.",
    ]
    return "\n".join(lines)


def parse_table_tex(table_tex: str) -> dict[str, Any]:
    """Parse a generated table environment back into header + data cells.

    Used by the F18 checks: a table that was produced before this module
    enforced the contract (the p1j fixture) still has to be auditable, so the
    check reads the .tex artifact rather than trusting the builder.
    """
    text = table_tex or ""
    header: list[str] = []
    rows: list[list[str]] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if "&" not in stripped:
            continue
        cells = [cell.strip() for cell in stripped.split("&")]
        if "\\" not in stripped:
            continue
        cells[-1] = cells[-1].replace("\\", "").strip()
        if index + 1 < len(lines) and re.search(r"\\(?:toprule|midrule)", lines[index + 1]):
            header = cells
            continue
        if header and not stripped.startswith("\\"):
            rows.append(cells)
    return {"header": header, "rows": rows}


_BARE_LARGE_INT = re.compile(r"^\d{4,}$")


def thousands_separator_missing(table_tex: str) -> list[str]:
    """Count cells printed as bare 4+ digit integers (F18: 1895, 1849)."""
    parsed = parse_table_tex(table_tex)
    missing: list[str] = []
    for row in parsed["rows"]:
        for cell in row:
            token = cell.strip()
            if _BARE_LARGE_INT.match(token) and token not in missing:
                missing.append(token)
    return missing


def empty_metric_columns(table_tex: str) -> list[str]:
    """Columns whose every data cell is a dash (F18: empty RMSE/MAE columns)."""
    parsed = parse_table_tex(table_tex)
    header = parsed["header"]
    rows = parsed["rows"]
    if not header or not rows:
        return []
    empty: list[str] = []
    for index, title in enumerate(header):
        cells = [
            row[index] if index < len(row) else ""
            for row in rows
        ]
        if cells and all(cell in ("", "--", "-", "---") for cell in cells):
            empty.append(title)
    return empty


#: Stable finding codes the release/report path consumes for table layout (F18).
TABLE_EMPTY_METRIC_COLUMNS = "TABLE_EMPTY_METRIC_COLUMNS"
TABLE_THOUSANDS_SEPARATOR_MISSING = "TABLE_THOUSANDS_SEPARATOR_MISSING"


def _row_with_token(table_tex: str, token: str) -> str:
    parsed = parse_table_tex(table_tex)
    for row in parsed["rows"]:
        if any(cell.strip() == token for cell in row):
            return " | ".join(cell.strip() for cell in row)[:300]
    return token


def audit_tables(output_dir: str) -> list[dict[str, Any]]:
    """Deterministic layout findings for the generated tables (F18).

    Two defects the released paper shipped in Table 2:

    * TABLE_EMPTY_METRIC_COLUMNS -- a metric column every row leaves as
      '--' (the paper's RMSE/MAE columns in a classification paper);
    * TABLE_THOUSANDS_SEPARATOR_MISSING -- a count printed as a bare 4+ digit
      integer (1895, not 1,895).

    Phase 1e adds the APA layout findings of validate_apa_table() for every
    table artifact: TABLE_APA_VERTICAL_RULE, TABLE_APA_MISSING_RULE,
    TABLE_APA_CAPTION_MISSING, TABLE_APA_RAW_CODE,
    TABLE_APA_DECIMAL_PRECISION, TABLE_APA_CI_NOT_BRACKETED.

    Read-only. Returns findings shaped like the release track's:
    {code, severity, where, table, columns/numbers, snippet, message}.
    The checks run on the produced tables/*.tex artifacts, so they can be
    measured on an archived run (the p1j fixture) as well as a live one, and
    they cannot disagree with what actually reached the PDF.
    """
    findings: list[dict[str, Any]] = []
    tables_dir = os.path.join(output_dir, "tables")
    try:
        names = sorted(os.listdir(tables_dir))
    except OSError:
        return findings
    for name in names:
        if not name.endswith(".tex"):
            continue
        path = os.path.join(tables_dir, name)
        try:
            with open(path, encoding="utf-8") as fh:
                table_tex = fh.read()
        except OSError:
            continue
        where = "tables/" + name
        table_name = name[:-4]
        empty_columns = empty_metric_columns(table_tex)
        if empty_columns:
            findings.append(
                {
                    "code": TABLE_EMPTY_METRIC_COLUMNS,
                    "severity": "major",
                    "where": where,
                    "artifact": where,
                    "table": table_name,
                    "columns": empty_columns,
                    "snippet": " | ".join(empty_columns) + " (every data cell is --)",
                    "message": (
                        f"{where}: metric column(s) "
                        + ", ".join(empty_columns)
                        + " are empty (every data cell is --); a column the run "
                        "cannot fill must be absent, not dashed"
                    ),
                }
            )
        bare_counts = thousands_separator_missing(table_tex)
        if bare_counts:
            findings.append(
                {
                    "code": TABLE_THOUSANDS_SEPARATOR_MISSING,
                    "severity": "minor",
                    "where": where,
                    "artifact": where,
                    "table": table_name,
                    "numbers": bare_counts,
                    "snippet": _row_with_token(table_tex, bare_counts[0]),
                    "message": (
                        f"{where}: count(s) "
                        + ", ".join(bare_counts)
                        + " print without thousands separators"
                    ),
                }
            )
        # Phase 1e APA layout (section 3.4): rules only top/header/bottom, no
        # vertical rules, fixed precision per column, CIs in brackets, no raw
        # codes. The APA display tables carry tables/<id>.json metadata; legacy
        # generic tables (phase 1d) are not re-audited under the new rules.
        if not os.path.isfile(os.path.join(tables_dir, table_name + ".json")):
            continue
        for apa_finding in validate_apa_table(table_tex):
            findings.append(
                {
                    "code": apa_finding["code"],
                    "severity": apa_finding.get("severity", "major"),
                    "where": where,
                    "artifact": where,
                    "table": table_name,
                    "snippet": apa_finding.get("snippet", ""),
                    "message": f"{where}: " + apa_finding["message"],
                }
            )
    return findings


def table_contract(tables: list[GeneratedTable]) -> dict[str, dict[str, Any]]:
    """Machine-readable column list per generated table (for writer_contract)."""
    contract: dict[str, dict[str, Any]] = {}
    for table in tables:
        contract[table.name] = {
            "file": f"tables/{table.name}.tex",
            "label": table.label or ("tab:" + table.name),
            "columns": list(table.columns),
            "n_rows": table.n_rows,
            "n_columns": table.n_columns,
            "task_type": table.task_type,
        }
    return contract

# ===========================================================================
# Phase 1e: APA 7 tables generated from the run artifacts (section 3.4)
# ===========================================================================

#: A table longer than this many data rows is emitted as a longtable so it can
#: break across pages instead of being clipped by an overfull vbox.
APA_LONGTABLE_ROW_LIMIT = 30

#: Stable display ids whose table this module knows how to build from results.
APA_TABLE_IDS: tuple[str, ...] = (
    "pred_tab1_sample",
    "pred_tab2_model_performance",
    "pred_tab3_increment",
    "pred_tab4_subgroup",
    "cau_tab1_balance",
    "cau_tab2_estimates",
    "itr_tab1_sample",
    "itr_tab2_policy_values",
    "itr_tab3_subgroups",
    "psy_tab0_invariance",
    "psy_tab1_items",
    "psy_tab2_fit",
    "psy_tab3_loadings",
    "psy_tab4_dif",
)

APA_TABLE_VERTICAL_RULE = "TABLE_APA_VERTICAL_RULE"
APA_TABLE_MISSING_RULE = "TABLE_APA_MISSING_RULE"
APA_TABLE_CAPTION_MISSING = "TABLE_APA_CAPTION_MISSING"
APA_TABLE_RAW_CODE = "TABLE_APA_RAW_CODE"
APA_TABLE_DECIMAL_PRECISION = "TABLE_APA_DECIMAL_PRECISION"
APA_TABLE_CI_NOT_BRACKETED = "TABLE_APA_CI_NOT_BRACKETED"

_TABLE_RAW_CODE = re.compile(r"\b[A-Z]{1,3}\d{1,3}[A-Z][A-Z0-9_]*\b")
_SIMPLE_NUMBER = re.compile(r"^-?\d*\.\d+$")
_CI_PAIR = re.compile(r"(?<!\[)(-?\d*\.\d+),\s*(-?\d*\.\d+)")


#: A backslash that already escapes a LaTeX special (or is a line break) is
#: kept as typed.  Phase 1i round 3 (ho_itr itr_tab3_subgroups): the rendered
#: caption read "95\textbackslash{}\%" because _tex_escape escaped the
#: backslash of an already-escaped "95\%" and then escaped the percent again.
_LATEX_ESCAPE_SEQ = re.compile(r"\\(?:[&%$#_{}~^\\])")


def _tex_escape(text: Any) -> str:
    value = str(text if text is not None else "")
    # Stash sequences that are already LaTeX escapes, escape the remaining
    # specials, then restore them so no escape is escaped twice.
    stashed: list[str] = []

    def _stash(match: Any) -> str:
        stashed.append(match.group(0))
        return "\x00" + str(len(stashed) - 1) + "\x00"

    value = _LATEX_ESCAPE_SEQ.sub(_stash, value)
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    for source, target in replacements:
        value = value.replace(source, target)
    for index, sequence in enumerate(stashed):
        value = value.replace("\x00" + str(index) + "\x00", sequence)
    return value


def _apa_number(value: Any, decimals: int = 3, *, bounded: bool = False) -> Optional[str]:
    """A number formatted to the column's fixed precision (no leading zero if bounded)."""
    return _fmt(value, decimals=decimals, bounded=bounded)


def _apa_count(value: Any) -> Optional[str]:
    return format_count(value)


def _apa_p(value: Any, decimals: int = 3) -> Optional[str]:
    """An APA p value: "< .001" below .001, otherwise three decimals no leading zero.

    Phase 1h 4.1: a p value never prints as "0.000"; the smallest reportable
    value is "< .001".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if number < 0.001:
        return "< .001"
    return _fmt(number, decimals=decimals, bounded=True)


_THRESHOLD_TOKEN_RE = re.compile(r"(>=|<=|>|<)\s*(-?\d*\.?\d+)")


def _apa_threshold(token: str) -> str:
    """A recorded comparison threshold in APA number form (.01, -.01, .90)."""
    try:
        value = float(token)
    except (TypeError, ValueError):
        return str(token)
    decimals = 2
    if "." in str(token):
        decimals = max(decimals, len(str(token).split(".", 1)[1]))
    text = f"{abs(value):.{decimals}f}"
    if text.startswith("0."):
        text = text[1:]
    negative = value < 0 and float(text) != 0.0
    return ("-" if negative else "") + text


def _prose_rule(text: Any) -> str:
    """A recorded decision rule as reader prose (Phase 1h 4.1).

    The analysis records rules as code ("holds iff delta CFI >= -0.01 ...
    (Chen 2007)").  A table note is prose: no "iff", ">=", "AND" or "--", and
    a citation takes APA form.  The two recorded templates the psychometric
    batteries emit are translated clause by clause; an unknown template is
    reduced to its plain clauses rather than echoed as code.
    """
    value = _humanise_display_text(text)
    if not value:
        return ""

    def _operator(match: re.Match[str]) -> str:
        words = {
            ">=": "is at least",
            "<=": "is at most",
            ">": "is greater than",
            "<": "is less than",
        }
        return words.get(match.group(1), match.group(0)) + " " + _apa_threshold(match.group(2))

    cite = re.sub(r"\(([A-Z][A-Za-z\-]+)\s+(\d{4})\)", r"(\1, \2)", value)
    if "iff" in cite or "requires convergence" in cite:
        clauses = [clause.strip() for clause in cite.split(";") if clause.strip()]
        sentences: list[str] = []
        for clause in clauses:
            if clause.startswith("holds iff"):
                rule = clause[len("holds iff") :].strip()
                rule = re.sub(r"\bdelta CFI\b", "the change in CFI", rule)
                rule = re.sub(r"\bdelta RMSEA\b", "the change in RMSEA", rule)
                rule = _THRESHOLD_TOKEN_RE.sub(_operator, rule)
                rule = rule.replace(" AND ", " and ").replace(" OR ", " or ")
                sentences.append("A step holds when " + rule + ".")
                continue
            configural = re.match(
                r"configural requires convergence and CFI\s*(>=|<=|>|<)\s*(-?\d*\.?\d+)",
                clause,
            )
            if configural:
                sentences.append(
                    "The configural model must converge and reach a CFI of "
                    + ("at least " if configural.group(1) == ">=" else "at most ")
                    + _apa_threshold(configural.group(2))
                    + "."
                )
                continue
            sentence = _THRESHOLD_TOKEN_RE.sub(_operator, clause)
            sentence = sentence.replace(" AND ", " and ").replace(" OR ", " or ")
            sentences.append(sentence[:1].upper() + sentence[1:] + ".")
        return " ".join(sentences)
    if "AND" in cite or "p_overall" in cite or "p value" in cite:
        rule = re.sub(r"\bp_overall\b", "the overall p value", cite)
        rule = re.sub(r"McFadden delta pseudo-R2", "McFadden's delta pseudo-R2", rule)
        rule = _THRESHOLD_TOKEN_RE.sub(_operator, rule)
        rule = rule.replace(" AND ", " and ").replace(" OR ", " or ")
        rule = re.sub(
            r"\((\w+), McFadden-scaled\)",
            r"(a \1 effect on the McFadden scale)",
            rule,
        )
        rule = rule.strip().rstrip(".")
        return "An item is flagged when " + rule + "."
    cleaned = _THRESHOLD_TOKEN_RE.sub(_operator, cite)
    cleaned = cleaned.replace(" AND ", " and ").replace(" OR ", " or ")
    cleaned = cleaned.replace(" -- ", " a dash ")
    cleaned = cleaned.strip().rstrip(".")
    if not cleaned:
        return ""
    return cleaned[:1].upper() + cleaned[1:] + "."


def _apa_ci(
    low: Any, high: Any, *, decimals: int = 3, bounded: bool = False
) -> Optional[str]:
    return _fmt_ci(low, high, decimals=decimals, bounded=bounded)


def _coalesce(value: Any, *fallbacks: Any) -> Any:
    if value is not None:
        return value
    for fallback in fallbacks:
        if fallback is not None:
            return fallback
    return None


def _read_artifact(output_dir: Optional[str], name: str) -> dict[str, Any]:
    if not output_dir:
        return {}
    payload = _read_json(os.path.join(str(output_dir), name))
    return payload if isinstance(payload, dict) else {}


def apa_table(
    caption: str,
    label: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    notes: Sequence[str] = (),
    display_id: Optional[str] = None,
    longtable: bool = False,
    column_align: Optional[str] = None,
) -> str:
    """One APA 7 table environment.

    Rules appear only at the top, below the header and at the bottom; there are
    no vertical rules. Counts and decimals are already formatted by the builder
    (fixed precision per column, CIs in brackets), notes go below the tabular,
    and a table longer than a page is emitted as a longtable so LaTeX can break
    it instead of clipping it.
    """
    header = [str(cell) for cell in header]
    rows = [[str(cell) for cell in row] for row in rows]
    if not header:
        raise ValueError("an APA table needs a header")
    for row in rows:
        if len(row) != len(header):
            raise ValueError(
                f"table row has {len(row)} cells but the header has {len(header)}: {row!r}"
            )
    align = column_align or ("l" + "r" * (len(header) - 1))
    if "|" in align:
        raise ValueError("APA tables have no vertical rules")
    caption_text = _tex_escape(str(caption).strip().rstrip("."))
    notes_text = " ".join(str(note).strip() for note in notes if str(note or "").strip())
    use_longtable = bool(longtable or len(rows) > APA_LONGTABLE_ROW_LIMIT)
    lines: list[str] = []
    if use_longtable:
        lines += [
            "\\begin{longtable}{" + align + "}",
            f"  \\caption{{{caption_text}}}\\label{{{label}}}\\\\",
            "  \\toprule",
            "  " + " & ".join(header) + " \\\\",
            "  \\midrule",
            "  \\endfirsthead",
            "  \\toprule",
            "  " + " & ".join(header) + " \\\\",
            "  \\midrule",
            "  \\endhead",
            "  \\bottomrule",
            "  \\endfoot",
        ]
        for row in rows:
            lines.append("  " + " & ".join(row) + " \\\\")
        lines += ["\\end{longtable}"]
    else:
        lines += [
            "\\begin{table}[htbp]",
            "  \\centering",
            f"  \\caption{{{caption_text}}}",
            f"  \\label{{{label}}}",
            "  \\begin{tabular}{" + align + "}",
            "    \\toprule",
            "    " + " & ".join(header) + " \\\\",
            "    \\midrule",
        ]
        for row in rows:
            lines.append("    " + " & ".join(row) + " \\\\")
        lines += ["    \\bottomrule", "  \\end{tabular}"]
    if notes_text:
        lines += [
            "  \\par\\smallskip\\noindent",
            "  {\\footnotesize\\textit{Note.} " + _tex_escape(notes_text) + "}",
        ]
    if not use_longtable:
        lines += ["\\end{table}"]
    lines.append("")
    if display_id:
        lines.insert(0, "% display_id: " + str(display_id))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 1g section 3.1-3.2: the table record (JSON) is the single source
# ---------------------------------------------------------------------------
#
# A table is built once: every formatted cell is written to
# tables/<display_id>.json as {"text", "kind", "empty_reason"?}, the layout is
# planned from the column count and the longest cell, and the .tex is rendered
# from that JSON alone.  The checks read the same JSON the renderer reads, so
# the page and the record cannot disagree silently.

#: The apa7 manuscript text width in points (measured on the frozen journal
#: template: \the\linewidth = 469.75502pt).  The layout planner uses it to
#: decide between a natural table, a wrapping (p{}) table, a transpose and
#: panels; nothing is ever planned wider than this.
TABLE_LINE_WIDTH_PT = 469.755

#: A rendered table must fit with this fraction of the line width; the rest is
#: the planner's safety margin (the width model is conservative by >= 0.4%).
_TABLE_FIT_FRACTION = 0.97

#: Phase 1i round 1 (ho_cau P2 table_clipped): the width planner never planned
#: height, so a 28-row balance table was set at a row pitch of 21.75pt in the
#: apa7 manuscript class (measured from the released page-28 table: the tabular
#: bbox was 136..799pt against a 792pt page, i.e. 663pt tall) and ran past the
#: page.  The vertical plan below estimates the rendered tabular height and
#: selects the largest font at which the float (caption+tabular+notes) fits the
#: 648pt text block; nothing is dropped from the table.
_PAGE_TEXT_HEIGHT_PT = 648.0
_TABLE_RULE_SPACE_PT = 15.0
#: (font_size value, point size, measured row pitch, arraystretch override).
#: The apa7 "man" class sets table rows at a measured 21.75pt pitch (the
#: released round-1 balance table was 663pt for 28 rows); \small alone barely
#: moved it, because the class's vertical stretch is independent of the font
#: size.  A tall table therefore also sets \arraystretch to 1.0, which is the
#: journal-typesetting convention and still leaves every row intact.
_TABLE_HEIGHT_PLANS: tuple[tuple[str, float, float, Optional[str]], ...] = (
    ("", 12.0, 21.75, None),
    ("small", 10.0, 13.0, "1.0"),
    ("footnotesize", 9.0, 12.0, "1.0"),
)
_TABLE_CAPTION_HEIGHT_PT = 22.0
_TABLE_NOTE_LINE_HEIGHT_PT = 11.0

#: Default LaTeX intercolumn space, counted conservatively on both sides of
#: every column (outer @{} removes two of them, so the real table is narrower).
_TABCOLSEP_PT = 6.0

#: Table cells are set at the apa7 manuscript class's 12pt body size.  These
#: are the measured Latin Modern Roman (lmr12) advance widths, in points, for
#: printable ASCII (a probe document measured every character with \settowidth);
#: the planner sums them instead of guessing a per-character average, which is
#: what let a 4.3pt overfull through on the clean-run table.
_TABLE_FONT_PT = 12.0
_CHAR_WIDTHS_PT: dict[int, float] = {
    33: 3.264, 34: 4.296, 35: 9.792, 36: 5.875, 37: 9.792, 38: 9.139,
    39: 3.264, 40: 4.569, 41: 4.569, 42: 5.875, 43: 9.139, 44: 3.264,
    45: 3.917, 46: 3.264, 47: 5.875, 48: 5.875, 49: 5.875, 50: 5.875,
    51: 5.875, 52: 5.875, 53: 5.875, 54: 5.875, 55: 5.875, 56: 5.875,
    57: 5.875, 58: 3.264, 59: 3.264, 60: 9.139, 61: 9.139, 62: 9.139,
    63: 5.548, 64: 9.139, 65: 8.808, 66: 8.321, 67: 8.486, 68: 8.974,
    69: 7.995, 70: 7.668, 71: 9.219, 72: 8.808, 73: 4.239, 74: 6.036,
    75: 9.135, 76: 7.341, 77: 10.767, 78: 8.808, 79: 9.139, 80: 7.995,
    81: 9.139, 82: 8.647, 83: 6.528, 84: 8.486, 85: 8.808, 86: 8.808,
    87: 12.072, 88: 8.808, 89: 8.808, 90: 7.180, 91: 3.264, 92: 6.000,
    93: 3.264, 94: 6.667, 95: 8.808, 96: 3.264, 97: 5.875, 98: 6.528,
    99: 5.222, 100: 6.528, 101: 5.222, 102: 3.590, 103: 5.875, 104: 6.528,
    105: 3.264, 106: 3.590, 107: 6.202, 108: 3.264, 109: 9.792, 110: 6.528,
    111: 5.875, 112: 6.528, 113: 6.202, 114: 4.569, 115: 4.635, 116: 4.569,
    117: 6.528, 118: 6.202, 119: 8.486, 120: 6.202, 121: 6.202, 122: 5.222,
    123: 6.000, 124: 3.333, 125: 6.000, 126: 6.667,
}
_SPACE_WIDTH_PT = 3.917

#: A table that fits no plan at the 12pt body size is planned for its width at
#: a smaller size before it is recorded as an overflow (2026-11-17: dev round
#: 105's performance table of six models fit no plan and ran 509pt past the
#: line).  (font_size value, width ratio).  In the apa7 manuscript class \small
#: is ec-lmr10 at 10.95pt and \footnotesize is ec-lmr10 at 10pt, and that
#: design is wider for its size than lmr12, so a text width does not scale by
#: the point sizes (and the 10.0 and 9.0 of _TABLE_HEIGHT_PLANS are not the
#: sizes this class sets).  Each ratio is the LARGEST ratio, over the 94
#: printable ASCII characters, of the advance width at that size to the width
#: at 12pt, rounded up: a probe document in the paper's class measured every
#: character with \settowidth (0.9124 to 0.9527 at \small, 0.8333 to 0.8701 at
#: \footnotesize; digits, brackets and the interword space 0.9319 and 0.8511).
#: No character is therefore planned narrower than it sets; the kerning
#: between letters stays the safety margin's (_COLUMN_SAFETY_PT), as at 12pt.
_TABLE_WIDTH_PLANS: tuple[tuple[str, float], ...] = (
    ("small", 0.953),
    ("footnotesize", 0.871),
)

#: Values a builder writes for a cell it could not fill.
EMPTY_CELL_TEXTS = ("", "--", "-", "\u2013", "\u2014")

#: The reason codes an empty cell can carry, and the sentence the table note
#: gives the reader for each (section 3.2: every empty cell's reason appears
#: in the note).  table_checks imports this map; it is the single source.
#: Phase 1h 4.1: the note is prose, so it says "a cell shown as a dash"
#: instead of printing the "--" placeholder as rule code.
EMPTY_REASON_NOTES: dict[str, str] = {
    "not_recorded": (
        "A cell shown as a dash means the analysis did not record that "
        "quantity in this run."
    ),
    "not_estimable": (
        "A cell shown as a dash means the quantity was not estimable from "
        "this run's data."
    ),
    "not_applicable": (
        "A cell shown as a dash is not applicable for that row (for example, "
        "a reference row has no comparison value)."
    ),
    "suppressed_small_n": (
        "A cell shown as a dash is suppressed because the subgroup has fewer "
        "than 10 positive or fewer than 10 negative cases."
    ),
}

#: The distinctive words that must appear in a table note for each empty-cell
#: reason.  table_checks matches these rather than the full sentence so a note
#: written before the 1h prose rewording (the frozen 1g artifacts) still
#: satisfies the reason requirement, and a genuinely missing reason still fires.
EMPTY_REASON_KEYS: dict[str, str] = {
    "not_recorded": "did not record that quantity",
    "not_estimable": "not estimable",
    "not_applicable": "not applicable for that row",
    "suppressed_small_n": "fewer than 10 positive",
}

#: Kinds that name a reader-facing text column (left aligned, word-wrappable).
_TEXT_KINDS = frozenset({"text", "label"})

#: A p{} column is planned at its widest word plus this safety margin (the
#: advance widths are exact; the margin covers ligatures/kerning).
_COLUMN_SAFETY_PT = 1.0


#: An ASCII minus directly before a digit is a hyphen to a reader; APA wants
#: a true minus sign.  \ensuremath{-} typesets as U+2212 in the PDF (the same
#: measured convention src/numbers.py uses for prose).  The table RECORD keeps
#: the ASCII form -- the checks, the labels and the PDF text fold both to "-".
_NUMBER_MINUS_RE = re.compile(r"(?<![\w])-(?=\.?\d)")

#: Batch 66 (B66-1): the renderer sets a number's leading minus as
#: \ensuremath{-}, the lmsy math minus (0.77778em: 9.333pt at 12pt), not the
#: 3.917pt lmr12 hyphen the advance-width table holds for "-".  Round 119's
#: transposed invariance table planned "-.0002" at the hyphen width and set it
#: 2.497pt wider than its p{33.6pt} column.  On a generated run (an active run
#: registry) the width helpers price every such minus at this width, through a
#: private mark that _plain_tex keeps and the word split never cuts.
_MATH_MINUS_PT = 9.334
_MATH_MINUS_MARK = "\ue000"


def _width_source(text: Any) -> str:
    """The cell text the width helpers measure (B66-1, generated runs only)."""
    value = str(text if text is not None else "")
    if registry_resolver.active() is None:
        return value
    value = value.replace("\\ensuremath{-}", _MATH_MINUS_MARK)
    return _NUMBER_MINUS_RE.sub(_MATH_MINUS_MARK, value)


def _plain_width(plain: str) -> float:
    """Sum of advance widths of already-plain text."""
    total = 0.0
    for char in plain:
        code = ord(char)
        if char == " ":
            total += _SPACE_WIDTH_PT
        elif char == _MATH_MINUS_MARK:
            total += _MATH_MINUS_PT
        elif code in _CHAR_WIDTHS_PT:
            total += _CHAR_WIDTHS_PT[code]
        else:
            total += 0.5 * _TABLE_FONT_PT
    return total


def _plain_tex(text: Any) -> str:
    """The characters a cell prints, for width estimation only."""
    value = str(text if text is not None else "")
    value = value.replace("\\%", "%").replace("\\&", "&").replace("\\$", "$")
    value = value.replace("\\#", "#").replace("\\_", "_")
    value = value.replace("\\{", "{").replace("\\}", "}")
    value = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", "", value)
    value = value.replace("$", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", value).strip()


def _text_width_pt(text: Any) -> float:
    """The typeset width of one cell, from the lmr12 advance widths."""
    return _plain_width(_plain_tex(_width_source(text)))


def _min_word_width_pt(text: Any, scale: float = 1.0) -> float:
    """The widest unbreakable token (a p{} column cannot go below it).

    LaTeX breaks a p{} cell at spaces and explicit hyphens, not at slashes:
    "Black/African-American" breaks after "(African-)", so the slash segment
    is one unbreakable word and the planner must reserve its full width.

    *scale* is the width ratio of a smaller size (_TABLE_WIDTH_PLANS).  It
    multiplies the text width only; the safety margin is added after it and is
    the same at every size.
    """
    segments = re.split(r"[\s\-\u2013\u2014]+", _plain_tex(_width_source(text)))
    widths = [_plain_width(_plain_tex(segment)) for segment in segments if segment]
    return (max(widths) if widths else 0.0) * scale + _COLUMN_SAFETY_PT


def _table_width_pt(widths: list[float]) -> float:
    """Planned table width: @{} removes the outer intercolumn spaces."""
    if not widths:
        return 0.0
    return sum(widths) + 2.0 * _TABCOLSEP_PT * (len(widths) - 1)


#: A cell that prints a single value (a number, a bracketed interval, a
#: count, a comparison) must never wrap across two lines and must never be
#: split at its internal space.  The Phase 1h round-1 ho_pred cell overflowed
#: by 7.4pt because the transposed planner treated "[.792, .830]" as wrappable
#: text and planned a 44.2pt column; once the interval's internal space was
#: lost upstream the cell became one 52.6pt unbreakable token and overflowed.
#: Planning the whole-cell width as the column floor keeps the layout stable:
#: the value fits even if a later pass removes a space inside it.
_ATOMIC_VALUE_RE = re.compile(
    r"^(?:"
    r"\[[^\[\]]*,[^\[\]]*\]"  # a bracketed interval
    r"|[-−]?(?:\d{1,3}(?:\{,\}\d{3})+|\d*\.\d+|\d+)(?:\s*\\%)?"
    r"|[<>≤≥]\s*[-−]?\.?\d[^\s]*"  # a comparison value, e.g. "< .001"
    r")$"
)


def _atomic_cell_width(text: Any, scale: float = 1.0) -> Optional[float]:
    """The whole-cell width when the cell prints one unbreakable value."""
    value = str(text if text is not None else "").strip()
    if not value or not _ATOMIC_VALUE_RE.match(value):
        return None
    return _text_width_pt(value) * scale + _COLUMN_SAFETY_PT


def _column_width_bounds(
    header: str, cells: list[dict[str, Any]], kind: str, scale: float = 1.0
) -> tuple[float, float]:
    """(minimum, natural) width of one column, in points.

    A text column may wrap at its spaces (minimum is its widest word); a
    numeric column's data may not wrap (minimum is its widest data cell), but
    its header may wrap.  A text column that carries printed VALUES (a
    transposed table's metric columns) takes its value cells' whole width as
    its floor: a printed interval or number is never split.

    *scale* is the width ratio of a smaller size (_TABLE_WIDTH_PLANS); every
    text width is multiplied by it before a safety margin is added.
    """
    texts = [str(cell.get("text") or "") for cell in cells]
    header_width = _text_width_pt(header) * scale
    if kind in _TEXT_KINDS:
        data_natural = max((_text_width_pt(text) * scale for text in texts), default=0.0)
        word_min = max((_min_word_width_pt(text, scale) for text in texts), default=0.0)
        atomic_min = max(
            (
                width
                for width in (_atomic_cell_width(text, scale) for text in texts)
                if width is not None
            ),
            default=0.0,
        )
        data_min = max(word_min, atomic_min)
        minimum = max(_min_word_width_pt(header, scale), data_min)
        natural = max(header_width, data_natural)
        return minimum, natural
    data_natural = max((_text_width_pt(text) * scale for text in texts), default=0.0)
    # A numeric token may not wrap, so its floor is its measured width plus the
    # same safety margin (the released "1,818" cells overflowed by 0.86pt).
    # Batch 64 (B64-9/M1): on an active generated run registry, also protect
    # hyphenated numeric headers ("Chi-square") from tight mid-word wrapping.
    hdr_pad = (
        _COLUMN_SAFETY_PT
        if (registry_resolver.active() is not None and "-" in str(header or ""))
        else 0.0
    )
    minimum = max(_min_word_width_pt(header, scale) + hdr_pad, data_natural + _COLUMN_SAFETY_PT)
    natural = max(header_width + hdr_pad, data_natural)
    return minimum, natural


def _column_align(kind: str) -> str:
    return "l" if kind in _TEXT_KINDS else "r"


def _column_spec(header: list[str], kinds: list[str], widths: list[float] | None) -> str:
    """The tabular column specification (no vertical rules, APA)."""
    parts: list[str] = []
    for index, title in enumerate(header):
        kind = kinds[index] if index < len(kinds) else "estimate"
        if widths is None:
            parts.append(_column_align(kind))
            continue
        alignment = "\\raggedright" if kind in _TEXT_KINDS else "\\raggedleft"
        parts.append(
            ">{" + alignment + "\\arraybackslash}p{" + f"{max(widths[index], 12.0):.1f}" + "pt}"
        )
    return "@{}" + "".join(parts) + "@{}"


def _shrink_widths(
    minimums: list[float], naturals: list[float], kinds: list[str], budget: float
) -> Optional[list[float]]:
    """Wrap text columns until the table fits the budget, or None."""
    widths = [max(minimums[index], naturals[index]) for index in range(len(naturals))]
    excess = sum(widths) - budget
    if excess <= 0:
        return widths
    # Shrink only columns whose content may wrap: their slack is natural-min.
    # Distribute the shrink proportionally over the wrappable columns' slack:
    # taking it all from the widest column first made the remaining columns so
    # narrow that the table became taller than the page (the 14-row DIF table).
    order = [
        index for index in range(len(widths)) if kinds[index] in _TEXT_KINDS
    ]
    total_slack = sum(widths[index] - minimums[index] for index in order)
    if total_slack <= 0 or excess > total_slack:
        return None
    for index in order:
        slack = widths[index] - minimums[index]
        widths[index] -= slack * excess / total_slack
    return widths


_KEY_KINDS = frozenset({"text", "label"})


def _leading_key_columns(kinds: list[str]) -> list[int]:
    """The row-key columns of a long-format table: its leading text columns."""
    keys: list[int] = []
    for index, kind in enumerate(kinds):
        if kind in _KEY_KINDS:
            keys.append(index)
            continue
        break
    return keys or [0]


def _normalise_spanners(spanners: Any, n_columns: int) -> list[dict[str, Any]]:
    """Validated column-group spanners for a table record (Phase 1h 4.1).

    A spanner is {"start": 0-based first column, "span": number of columns,
    "label": the grouping name printed above them}.  Invalid or empty entries
    are dropped, overlapping entries keep the first one, and the result is
    sorted by start column.
    """
    if not isinstance(spanners, list) or n_columns <= 0:
        return []
    cleaned: list[dict[str, Any]] = []
    for raw in spanners:
        if not isinstance(raw, dict):
            continue
        try:
            start = int(raw.get("start"))
            span = int(raw.get("span"))
        except (TypeError, ValueError):
            continue
        label = str(raw.get("label") or "").strip()
        if not label or span < 1 or start < 0 or start >= n_columns:
            continue
        span = min(span, n_columns - start)
        cleaned.append({"start": start, "span": span, "label": label})
    cleaned.sort(key=lambda item: (item["start"], item["span"]))
    kept: list[dict[str, Any]] = []
    for item in cleaned:
        if kept and item["start"] < kept[-1]["start"] + kept[-1]["span"]:
            continue
        kept.append(item)
    return kept


def _apply_spanner_minimums(
    minimums: list[float],
    naturals: list[float],
    spanners: list[dict[str, Any]],
    scale: float = 1.0,
) -> None:
    """Widen a spanner's column block so its label can wrap, never overflow.

    The spanner cell is a p{} spanning its block, so the label may wrap at
    spaces and hyphens; its widest unbreakable word must fit inside the block.
    The deficit is added to the block's columns in proportion to their planned
    natural widths.
    """
    for spanner in spanners:
        start = int(spanner["start"])
        span = int(spanner["span"])
        indexes = list(range(start, min(start + span, len(minimums))))
        if not indexes:
            continue
        block = sum(minimums[index] for index in indexes)
        block += 2.0 * _TABCOLSEP_PT * (len(indexes) - 1)
        need = _min_word_width_pt(str(spanner.get("label") or ""), scale)
        if block >= need:
            continue
        deficit = need - block
        total = sum(naturals[index] for index in indexes) or float(len(indexes))
        for index in indexes:
            share = (naturals[index] or 1.0) / total
            add = deficit * share
            minimums[index] += add
            naturals[index] = max(naturals[index], minimums[index])


def _remap_spanners(
    spanners: list[dict[str, Any]], keep: list[int]
) -> list[dict[str, Any]]:
    """Re-index spanners after empty columns have been dropped from a table."""
    if not spanners or not keep:
        return []
    new_position = {old: new for new, old in enumerate(keep)}
    remapped: list[dict[str, Any]] = []
    for spanner in spanners:
        start = int(spanner["start"])
        span = int(spanner["span"])
        label = str(spanner.get("label") or "")
        run: list[int] = []
        for old in range(start, start + span):
            if old not in new_position:
                continue
            position = new_position[old]
            if run and position == run[-1] + 1:
                run.append(position)
                continue
            if run:
                remapped.append({"start": run[0], "span": len(run), "label": label})
            run = [position]
        if run:
            remapped.append({"start": run[0], "span": len(run), "label": label})
    return remapped


def _spanner_needs_wrapped(
    spanners: list[dict[str, Any]], naturals: list[float], scale: float = 1.0
) -> bool:
    """True when a spanner label is wider than its block's natural width.

    A plain (auto-width) table can only render such a spanner by widening the
    table or overflowing the line.  Planning the block as p{} columns instead
    lets the label wrap inside exactly the block it spans.
    """
    for spanner in spanners:
        start = int(spanner["start"])
        span = int(spanner["span"])
        indexes = list(range(start, min(start + span, len(naturals))))
        if not indexes:
            continue
        block = sum(naturals[index] for index in indexes)
        block += 2.0 * _TABCOLSEP_PT * (len(indexes) - 1)
        if _text_width_pt(str(spanner.get("label") or "")) * scale > block:
            return True
    return False


def _plan_rows(
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
    spanners: Optional[list[dict[str, Any]]] = None,
    scale: float = 1.0,
) -> Optional[dict[str, Any]]:
    """Plan one non-transposed table body: natural columns or p{} wrapping.

    *scale* is 1.0 for the 12pt body size, or the width ratio of the smaller
    size the table is planned at (_TABLE_WIDTH_PLANS).  The space between the
    columns does not shrink with the font and is counted the same at any size.
    """
    n_columns = len(header)
    if n_columns == 0:
        return None
    spanner_list = _normalise_spanners(spanners, n_columns)
    columns = [[row[index] for row in rows if index < len(row)] for index in range(n_columns)]
    bounds = [
        _column_width_bounds(
            header[index],
            columns[index],
            kinds[index] if index < len(kinds) else "estimate",
            scale,
        )
        for index in range(n_columns)
    ]
    minimums = [bound[0] for bound in bounds]
    naturals = [bound[1] for bound in bounds]
    _apply_spanner_minimums(minimums, naturals, spanner_list, scale)
    limit = TABLE_LINE_WIDTH_PT * _TABLE_FIT_FRACTION
    natural_width = _table_width_pt(naturals)
    if natural_width <= limit and not _spanner_needs_wrapped(
        spanner_list, naturals, scale
    ):
        return {
            "mode": "plain",
            "transposed": False,
            "widths_pt": [round(value, 2) for value in naturals],
            "estimated_width_pt": round(natural_width, 2),
            "fits": True,
            "column_spec": _column_spec(header, kinds, None),
            "wrapped_columns": [],
            "spanners": spanner_list,
        }
    budget = limit - 2.0 * _TABCOLSEP_PT * max(n_columns - 1, 0)
    widths = _shrink_widths(minimums, naturals, kinds, budget)
    if widths is None:
        return None
    return {
        "mode": "wrapped",
        "transposed": False,
        "widths_pt": [round(value, 2) for value in widths],
        "estimated_width_pt": round(_table_width_pt(widths), 2),
        "fits": True,
        "column_spec": _column_spec(header, kinds, widths),
        "wrapped_columns": [
            index
            for index in range(n_columns)
            if round(widths[index], 2) < round(naturals[index], 2)
        ],
        "spanners": spanner_list,
    }


def _transpose_table(
    header: list[str], kinds: list[str], rows: list[list[dict[str, Any]]]
) -> tuple[list[str], list[str], list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """The table with rows and columns exchanged (Phase 1h 4.1: one header).

    A long-format table (leading text key columns, then measures) transposes to
    one column per observation.  The last leading key column names each column
    (the step or model); earlier key columns become spanner groups over their
    runs; the first cell of every body row is the original column header (the
    measure label).  The original header row is therefore *not* printed as a
    body row: the Phase 1g version printed the same header text twice (DRP
    Table 3 and INV Table 2, J11).
    """
    n_columns = len(header)
    if n_columns == 0:
        return list(header), list(kinds), [list(row) for row in rows], []
    key_columns = _leading_key_columns(kinds)
    body_columns = [index for index in range(n_columns) if index not in key_columns]
    if not body_columns:  # nothing to transpose
        return list(header), list(kinds), [list(row) for row in rows], []
    column_key = key_columns[-1]
    new_header = [""] + [
        str(row[column_key].get("text") if row and column_key < len(row) else "")
        for row in rows
    ]
    # Every transposed data column is wrappable, so a long model or step header
    # wraps instead of overflowing the line (the 1g planner relied on this).
    new_kinds = ["text"] + ["text"] * len(rows)
    new_rows: list[list[dict[str, Any]]] = []
    for column in body_columns:
        line: list[dict[str, Any]] = [{"text": header[column], "kind": "text"}]
        for row in rows:
            if column < len(row):
                line.append(dict(row[column]))
            else:
                line.append({"text": "--", "kind": "estimate", "empty_reason": "not_recorded"})
        new_rows.append(line)
    spanners: list[dict[str, Any]] = []
    if len(key_columns) > 1:
        group_keys = key_columns[:-1]

        def group_label(row: list[dict[str, Any]]) -> str:
            parts = [
                str(row[key].get("text") if key < len(row) else "").strip()
                for key in group_keys
            ]
            return " · ".join(part for part in parts if part)

        start = 1
        index = 0
        while index < len(rows):
            label = group_label(rows[index])
            end = index + 1
            while end < len(rows) and group_label(rows[end]) == label:
                end += 1
            if label:
                spanners.append({"start": start, "span": end - index, "label": label})
            start += end - index
            index = end
    return new_header, new_kinds, new_rows, spanners


def _plan_panels(
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
) -> Optional[dict[str, Any]]:
    """Split the columns into stacked panels when no single table fits."""
    n_columns = len(header)
    for n_panels in (2, 3, 4):
        group_size = (n_columns + n_panels - 1) // n_panels
        groups = [
            list(range(start, min(start + group_size, n_columns)))
            for start in range(0, n_columns, max(group_size, 1))
        ]
        if len(groups) < 2:
            return None
        plans: list[dict[str, Any]] = []
        feasible = True
        for group in groups:
            panel_header = [header[index] for index in group]
            panel_kinds = [kinds[index] if index < len(kinds) else "estimate" for index in group]
            panel_rows: list[list[dict[str, Any]]] = []
            for row in rows:
                line = [dict(row[0])] if row else [{"text": "", "kind": "text"}]
                for index in group:
                    line.append(
                        dict(row[index])
                        if index < len(row)
                        else {"text": "--", "kind": "estimate", "empty_reason": "not_recorded"}
                    )
                panel_rows.append(line)
            plan = _plan_rows(panel_header, panel_kinds, panel_rows)
            if plan is None:
                feasible = False
                break
            plans.append(plan)
        if not feasible:
            continue
        n_render = max(1 + len(group) for group in groups)
        label_width = max(plan["widths_pt"][0] for plan in plans)
        position_widths: list[float] = []
        for position in range(1, n_render):
            position_width = max(
                (
                    plan["widths_pt"][position]
                    for plan in plans
                    if position < len(plan["widths_pt"])
                ),
                default=24.0,
            )
            position_widths.append(position_width)
        widths = [label_width] + position_widths
        estimated = _table_width_pt(widths)
        if estimated > TABLE_LINE_WIDTH_PT * _TABLE_FIT_FRACTION:
            continue
        render_kinds = ["text"] + ["estimate"] * (len(widths) - 1)
        return {
            "mode": "panels",
            "transposed": False,
            "panels": groups,
            "n_render_columns": n_render,
            "widths_pt": [round(value, 2) for value in widths],
            "estimated_width_pt": round(estimated, 2),
            "fits": True,
            "column_spec": _column_spec(
                [""] * len(widths), render_kinds, widths
            ),
            "wrapped_columns": [],
        }
    return None


def _estimated_row_lines(
    text: Any,
    width_pt: Optional[float],
    font_scale: float,
    *,
    indent: bool = False,
) -> int:
    """How many lines one cell needs at the planned column width.

    Phase 1i batch (ho_itr r3 itr_tab3_subgroups): the old ceil(total_width /
    column_width) model ignored word boundaries, so a rag-right p{} cell with
    long subgroup labels wrapped to more lines than estimated and the float
    overflowed by 18.9pt even though the plan said it fit.  This simulates the
    greedy word wrap LaTeX performs (explicit hyphens are break opportunities;
    indented continuation rows lose 1em of width).
    """
    if not width_pt or width_pt <= 2.0:
        return 1
    usable = width_pt - 2.0 - (10.0 if indent else 0.0)
    if usable <= 2.0:
        return 1
    words = str(text if text is not None else "").split()
    if not words:
        return 1
    space = _SPACE_WIDTH_PT * font_scale
    # Atoms carry the space that precedes them: zero inside a hyphenated word,
    # one space between whitespace-separated words.
    atoms: list[tuple[float, float]] = []
    for word_index, word in enumerate(words):
        parts = re.findall(r"[^-]+-?", word) or [word]
        for part_index, part in enumerate(parts):
            width = _text_width_pt(part) * font_scale
            gap = space if (word_index > 0 and part_index == 0) else 0.0
            atoms.append((width, gap))
    lines = 1
    current = 0.0
    for width, gap in atoms:
        if current <= 0.0:
            current = width
        elif current + gap + width <= usable:
            current += gap + width
        else:
            lines += 1
            current = width
        while current > usable:
            # A single unbreakable token wider than the column still occupies
            # whole lines in the rendered cell.
            lines += 1
            current -= usable
    return lines


def _table_float_overhead_pt(notes: Sequence[str]) -> float:
    """Estimated height of the caption and the note block below the tabular."""
    note_text = " ".join(str(note) for note in notes if str(note or "").strip())
    note_chars = len(_plain_tex(note_text)) if note_text else 0
    # Footnote-size text in this class averages ~4.6pt per character across the
    # 469.755pt line width; the +6pt is the \smallskip before the note.
    note_lines = int(math.ceil(note_chars * 4.6 / TABLE_LINE_WIDTH_PT)) if note_chars else 0
    return _TABLE_CAPTION_HEIGHT_PT + note_lines * _TABLE_NOTE_LINE_HEIGHT_PT + (
        6.0 if note_lines else 0.0
    )


def _estimated_tabular_height_pt(
    layout: dict[str, Any],
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
    spanners: Optional[list[dict[str, Any]]],
    summary_rows: Sequence[str],
    font_scale: float,
    row_pitch_pt: float,
) -> float:
    """Estimated rendered height of the tabular block, in points."""
    widths = layout.get("widths_pt")
    render_header, render_kinds = header, kinds
    render_rows = rows
    if layout.get("transposed"):
        # _transpose_table derives the spanners itself (3-argument contract).
        render_header, render_kinds, render_rows, _spanners = _transpose_table(
            header, kinds, rows
        )
    # Header and spanner rows are part of the rendered tabular and can wrap too;
    # the old estimate started counting at the first data row.
    header_lines = 1
    if isinstance(widths, list):
        for index, title in enumerate(render_header):
            width = widths[index] if index < len(widths) else None
            header_lines = max(
                header_lines, _estimated_row_lines(title, width, font_scale)
            )
    lines = header_lines + len(spanners or [])
    for row in render_rows:
        row_lines = 1
        for index, cell in enumerate(row):
            width = widths[index] if isinstance(widths, list) and index < len(widths) else None
            row_lines = max(
                row_lines,
                _estimated_row_lines(
                    cell.get("text"),
                    width,
                    font_scale,
                    indent=bool(cell.get("indent")),
                ),
            )
        lines += row_lines
    if summary_rows and isinstance(widths, list) and widths:
        total = sum(widths) + 2.0 * _TABCOLSEP_PT * (len(widths) - 1)
        for text in summary_rows:
            lines += _estimated_row_lines(text, total, font_scale)
    return lines * row_pitch_pt + _TABLE_RULE_SPACE_PT


def _plan_table_height(
    layout: dict[str, Any],
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
    spanners: Optional[list[dict[str, Any]]],
    summary_rows: Sequence[str],
    notes: Sequence[str],
) -> dict[str, Any]:
    """Choose the largest font at which the table float fits the text block.

    Returns {"font_size", "estimated_height_pt", "float_height_pt",
    "page_text_height_pt", "fits_height"}.  The renderer wraps the tabular in
    the matching size group; a table that still does not fit is recorded
    honestly (fits_height False, footnotesize emitted) so a check can fire.

    A table whose width was planned at a smaller size ("width_font_size")
    starts from that size's plan: it may be set smaller for its height, never
    larger than the size its columns were measured for.  A width size this
    function does not know starts from the smallest plan, never from 12pt.
    """
    overhead = _table_float_overhead_pt(notes)
    plans = _TABLE_HEIGHT_PLANS
    width_size = str(layout.get("width_font_size") or "")
    if width_size:
        names = [plan[0] for plan in plans]
        if width_size in names:
            plans = plans[names.index(width_size):]
        else:
            plans = plans[-1:]
    chosen = plans[-1]
    for font_size, font_pt, row_pitch, stretch in plans:
        scale = font_pt / 12.0
        tabular = _estimated_tabular_height_pt(
            layout, header, kinds, rows, spanners, summary_rows, scale, row_pitch
        )
        chosen = (font_size, font_pt, row_pitch, stretch)
        if tabular + overhead <= _PAGE_TEXT_HEIGHT_PT:
            return {
                "font_size": font_size,
                "font_pt": font_pt,
                "line_stretch": stretch,
                "estimated_height_pt": round(tabular, 1),
                "estimated_float_height_pt": round(tabular + overhead, 1),
                "page_text_height_pt": _PAGE_TEXT_HEIGHT_PT,
                "fits_height": True,
            }
    font_size, font_pt, row_pitch, stretch = chosen
    tabular = _estimated_tabular_height_pt(
        layout, header, kinds, rows, spanners, summary_rows, font_pt / 12.0, row_pitch
    )
    return {
        "font_size": font_size,
        "font_pt": font_pt,
        "line_stretch": stretch,
        "estimated_height_pt": round(tabular, 1),
        "estimated_float_height_pt": round(tabular + overhead, 1),
        "page_text_height_pt": _PAGE_TEXT_HEIGHT_PT,
        "fits_height": False,
    }


def _plan_at_smaller_size(
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
    spanners: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    r"""The first plan that fits at a size below 12pt, or None.

    For \small and then \footnotesize (_TABLE_WIDTH_PLANS): the table as it is
    (natural or wrapped columns), then the transposed table.  The plan says
    which size it was made for ("width_font_size", "width_scale"); the height
    plan starts from that size and the renderer sets the tabular in that
    size's group, so the columns are never set in a larger font than they
    were measured for.  Stacked panels stay a 12pt plan.
    """
    for font_size, scale in _TABLE_WIDTH_PLANS:
        plan = _plan_rows(header, kinds, rows, spanners, scale=scale)
        if plan is None and len(rows) >= 2 and len(header) >= 3:
            t_header, t_kinds, t_rows, t_spanners = _transpose_table(header, kinds, rows)
            plan = _plan_rows(t_header, t_kinds, t_rows, t_spanners, scale=scale)
            if plan is not None:
                plan["mode"] = "transpose"
                plan["transposed"] = True
                plan["base_mode"] = "plain" if not plan["wrapped_columns"] else "wrapped"
        if plan is not None:
            plan["line_width_pt"] = TABLE_LINE_WIDTH_PT
            plan["width_font_size"] = font_size
            plan["width_scale"] = scale
            return plan
    return None


def _plan_table_layout(
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
    spanners: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    r"""Plan the narrowest faithful rendering of one table.

    Order: natural columns; wrapping p{} columns; the transposed table; then
    stacked panels, all at the 12pt body size; and only when none of these
    fits, the same table at \small and then at \footnotesize, as it is and
    then transposed (_plan_at_smaller_size).  A table with column-group
    spanners (Phase 1h 4.1) plans them above its header row; a transposed
    table derives its spanners from its key columns.  The plan records the
    estimated width, the exact column specification and the spanners it
    prints, and never plans a table wider than \linewidth.
    """
    builder_spanners = _normalise_spanners(spanners, len(header))
    plan = _plan_rows(header, kinds, rows, builder_spanners)
    if plan is not None:
        plan["line_width_pt"] = TABLE_LINE_WIDTH_PT
        return plan
    if len(rows) >= 2 and len(header) >= 3:
        t_header, t_kinds, t_rows, t_spanners = _transpose_table(header, kinds, rows)
        t_plan = _plan_rows(t_header, t_kinds, t_rows, t_spanners)
        if t_plan is not None:
            t_plan["mode"] = "transpose"
            t_plan["transposed"] = True
            t_plan["base_mode"] = "plain" if not t_plan["wrapped_columns"] else "wrapped"
            t_plan["line_width_pt"] = TABLE_LINE_WIDTH_PT
            return t_plan
    panels = _plan_panels(header, kinds, rows)
    if panels is not None:
        panels["spanners"] = []
        panels["line_width_pt"] = TABLE_LINE_WIDTH_PT
        return panels
    # Nothing fits at the body size: the table is planned at a smaller size
    # before it is given up.  Only a table every 12pt plan has refused comes
    # here, so a table that fits at 12pt is planned exactly as before.
    smaller = _plan_at_smaller_size(header, kinds, rows, builder_spanners)
    if smaller is not None:
        return smaller
    # Nothing fits.  Record the honest plan so the checks can fire; the
    # renderer still emits the natural layout.
    natural = [
        _column_width_bounds(
            header[index],
            [row[index] for row in rows if index < len(row)],
            kinds[index] if index < len(kinds) else "estimate",
        )[1]
        for index in range(len(header))
    ]
    return {
        "mode": "overflow",
        "transposed": False,
        "widths_pt": [round(value, 2) for value in natural],
        "estimated_width_pt": round(_table_width_pt(natural), 2),
        "fits": False,
        "column_spec": _column_spec(header, kinds, None),
        "wrapped_columns": [],
        "spanners": [],
        "line_width_pt": TABLE_LINE_WIDTH_PT,
    }


def _latex_true_minus(text: Any) -> str:
    return _NUMBER_MINUS_RE.sub(r"\\ensuremath{-}", str(text))


def _cell_tex(cell: dict[str, Any]) -> str:
    text = _latex_true_minus(cell.get("text") if cell else "")
    if cell and cell.get("indent"):
        return "\\hspace{1em}" + text
    return text


def _spanner_cell_tex(
    widths: Optional[list[float]], spanner: dict[str, Any]
) -> str:
    """One spanner cell: the grouping label spanning its column block.

    The label is set in a p{} as wide as the block it spans, so a long grouping
    name wraps inside its block instead of widening or overflowing the table.
    """
    start = int(spanner["start"])
    span = int(spanner["span"])
    label = _tex_escape(str(spanner.get("label") or ""))
    if not widths or len(widths) < start + span:
        return "\\multicolumn{" + str(span) + "}{c}{" + label + "}"
    block = sum(widths[start : start + span]) + 2.0 * _TABCOLSEP_PT * (span - 1)
    block = max(block - 1.0, 12.0)
    return (
        "\\multicolumn{"
        + str(span)
        + "}{>{\\centering\\arraybackslash}p{"
        + f"{block:.1f}"
        + "pt}}{"
        + label
        + "}"
    )


def _spanner_lines(
    spanners: list[dict[str, Any]],
    n_columns: int,
    widths: Optional[list[float]],
) -> list[str]:
    """The spanner row and its under-rules, or [] for a table without groups."""
    if not spanners or n_columns <= 0:
        return []
    by_start = {
        int(spanner["start"]): spanner
        for spanner in spanners
        if isinstance(spanner, dict) and 0 <= int(spanner["start"]) < n_columns
    }
    cells: list[str] = []
    rules: list[str] = []
    index = 0
    while index < n_columns:
        spanner = by_start.get(index)
        if spanner is None:
            cells.append("")
            index += 1
            continue
        span = min(int(spanner["span"]), n_columns - index)
        cells.append(_spanner_cell_tex(widths, {**spanner, "span": span}))
        rules.append("\\cmidrule(lr){" + str(index + 1) + "-" + str(index + span) + "}")
        index += span
    if not any(cells):
        return []
    return ["    " + " & ".join(cells) + " \\\\", "    " + " ".join(rules)]


def _build_table_record(
    display_id: str,
    built: dict[str, Any],
    *,
    caption: str,
) -> dict[str, Any]:
    """Turn a builder's string rows into the JSON record (single source)."""
    header = [str(value) for value in built["header"]]
    kinds = [
        str(value)
        for value in (built.get("column_kinds") or (["text"] + ["estimate"] * (len(header) - 1)))
    ]
    while len(kinds) < len(header):
        kinds.append("estimate")
    interval_estimates = built.get("interval_estimates") or {}
    default_reason = str(built.get("empty_reason") or "not_recorded")
    cell_reasons = built.get("cell_empty_reasons") or {}
    cell_kinds = built.get("cell_kinds") or {}
    cell_indents = built.get("cell_indent") or {}
    spanners = _normalise_spanners(built.get("spanners"), len(header))
    summary_rows = [
        str(row).strip()
        for row in (built.get("summary_rows") or [])
        if str(row or "").strip()
    ]
    raw_rows = built.get("rows") or []
    rows: list[list[dict[str, Any]]] = []
    for row_index, raw_row in enumerate(raw_rows):
        cells: list[dict[str, Any]] = []
        for column in range(len(header)):
            text = str(raw_row[column]) if column < len(raw_row) else "--"
            kind = str(
                cell_kinds.get(str(row_index) + "," + str(column)) or kinds[column]
            )
            if text in EMPTY_CELL_TEXTS:
                reason = cell_reasons.get(str(row_index) + "," + str(column)) or default_reason
                cells.append({"text": "--", "kind": kind, "empty_reason": str(reason)})
                continue
            cell: dict[str, Any] = {"text": text, "kind": kind}
            if cell_indents.get(str(row_index) + "," + str(column)):
                cell["indent"] = True
            estimate_column = interval_estimates.get(column)
            if isinstance(estimate_column, int) and estimate_column < len(raw_row):
                estimate_text = str(raw_row[estimate_column])
                if estimate_text not in EMPTY_CELL_TEXTS:
                    cell["estimate"] = {"text": estimate_text}
            cells.append(cell)
        rows.append(cells)
    # A column empty in every row (I20's RMSEA 95% CI) is dropped, never
    # rendered as a column of dashes (section 3.2).
    dropped: list[dict[str, Any]] = []
    keep = list(range(len(header)))
    for column in range(1, len(header)):
        if all(row[column]["text"] == "--" for row in rows):
            dropped.append(
                {
                    "index": column,
                    "header": header[column],
                    "reason": "empty in every row",
                }
            )
    if dropped:
        dropped_indexes = {item["index"] for item in dropped}
        keep = [index for index in keep if index not in dropped_indexes]
        header = [header[index] for index in keep]
        kinds = [kinds[index] for index in keep]
        rows = [[row[index] for index in keep] for row in rows]
        spanners = _remap_spanners(spanners, keep)
    used_reasons = {
        cell["empty_reason"]
        for row in rows
        for cell in row
        if cell.get("empty_reason")
    }
    notes = [str(note) for note in built.get("notes") or [] if str(note or "").strip()]
    for reason in sorted(used_reasons):
        phrase = EMPTY_REASON_NOTES.get(reason)
        if phrase and phrase not in notes:
            notes.append(phrase)
    # Drop a note about a column that no longer exists.
    if dropped:
        headers = {item["header"] for item in dropped}
        notes = [
            note
            for note in notes
            if not any(header_text in note and "confidence interval" in note.lower() for header_text in headers)
            or "appear where" not in note
        ]
    layout = _plan_table_layout(header, kinds, rows, spanners)
    # Phase 1i round 1 (ho_cau P2 table_clipped): plan the height as well as the
    # width.  The renderer wraps the tabular in the planned size group.
    layout.update(
        _plan_table_height(
            layout, header, kinds, rows, spanners, summary_rows, notes
        )
    )
    record: dict[str, Any] = {
        "schema": "phase1g-table-record/1",
        "display_id": display_id,
        "caption": str(caption),
        "label": "tab:" + display_id,
        "header": header,
        "column_kinds": kinds,
        "rows": rows,
        "n_rows": len(rows),
        "n_columns": len(header),
        "notes": notes,
        "note": " ".join(notes),
        "dropped_columns": dropped,
        "layout": layout,
        "apa": True,
    }
    if spanners:
        record["spanners"] = spanners
    if summary_rows:
        record["summary_rows"] = summary_rows
    return record


def _summary_row_lines(
    summary_rows: list[str], n_columns: int, widths: Optional[list[float]]
) -> list[str]:
    """Full-width summary rows under a rule (e.g. the reliability block).

    The text spans every column so a coefficient the table reports cannot be
    mistaken for a value in one column, and it wraps inside the table width.
    """
    if not summary_rows or n_columns <= 0:
        return []
    if widths and len(widths) >= n_columns:
        total = sum(widths[:n_columns]) + 2.0 * _TABCOLSEP_PT * (n_columns - 1)
        cell_spec = ">{\\raggedright\\arraybackslash}p{" + f"{max(total - 1.0, 12.0):.1f}" + "pt}"
    else:
        cell_spec = "@{}l"
    lines: list[str] = ["    \\midrule"]
    for text in summary_rows:
        rendered = _latex_true_minus(_tex_escape(text))
        lines.append(
            "    \\multicolumn{" + str(n_columns) + "}{" + cell_spec + "}{"
            + rendered + "} \\\\"
        )
    return lines


def _render_body_rows(
    header: list[str],
    kinds: list[str],
    rows: list[list[dict[str, Any]]],
    mode: str,
    *,
    widths: Optional[list[float]] = None,
    spanners: Optional[list[dict[str, Any]]] = None,
    summary_rows: Optional[list[str]] = None,
) -> list[str]:
    lines: list[str] = ["    \\toprule"]
    lines.extend(_spanner_lines(spanners or [], len(header), widths))
    lines.append("    " + " & ".join(header) + " \\\\")
    lines.append("    \\midrule")
    for row in rows:
        lines.append("    " + " & ".join(_cell_tex(cell) for cell in row) + " \\\\")
    lines.extend(_summary_row_lines(summary_rows or [], len(header), widths))
    lines.append("    \\bottomrule")
    return lines


def render_table_tex(record: dict[str, Any]) -> str:
    """Render one table float from its JSON record only (single source)."""
    display_id = str(record.get("display_id") or "table")
    caption = _tex_escape(str(record.get("caption") or "").strip().rstrip("."))
    label = str(record.get("label") or ("tab:" + display_id))
    header = [str(value) for value in record.get("header") or []]
    kinds = [str(value) for value in record.get("column_kinds") or []]
    rows = [
        [cell if isinstance(cell, dict) else {"text": str(cell)} for cell in row]
        for row in (record.get("rows") or [])
    ]
    layout = record.get("layout") or {}
    mode = str(layout.get("mode") or "plain")
    notes = [str(note) for note in record.get("notes") or [] if str(note or "").strip()]
    use_sideways = bool(layout.get("sidewaystable"))
    float_env = "sidewaystable" if use_sideways else "table"
    lines: list[str] = [
        f"\\begin{{{float_env}}}" + ("" if use_sideways else "[htbp]"),
        "  \\centering",
        "  \\caption{" + caption + "}",
        "  \\label{" + label + "}",
    ]
    # Phase 1i round 1 (ho_cau P2 table_clipped): the vertical plan chooses a
    # smaller font when the full-size tabular would run past the text block.
    # V7 M2.1 adds \scriptsize and optional \tabcolsep compaction for pre-write
    # overflow recovery.
    size_cmd = {
        "small": "\\small",
        "footnotesize": "\\footnotesize",
        "scriptsize": "\\scriptsize",
    }.get(str(layout.get("font_size") or ""))
    stretch = layout.get("line_stretch")
    if stretch:
        # The apa7 "man" class double-spaces tables; a tall table must also be
        # set single-spaced, or the measured 23pt row pitch stays.  \linespread
        # is primitive (no setspace dependency) and \arraystretch is a factor
        # macro, so renew it rather than setlength it.
        stretch_cmd = (
            "\\linespread{1.0}\\selectfont"
            "\\renewcommand{\\arraystretch}{" + str(stretch) + "}"
        )
    else:
        stretch_cmd = ""
    tabcolsep_pt = layout.get("tabcolsep_pt")
    tabcolsep_cmd = (
        f"\\setlength{{\\tabcolsep}}{{{float(tabcolsep_pt):.1f}pt}}"
        if isinstance(tabcolsep_pt, (int, float)) and not isinstance(tabcolsep_pt, bool) and float(tabcolsep_pt) > 0
        else ""
    )
    size_prefix = (
        ("{" + (size_cmd or "") + stretch_cmd + tabcolsep_cmd)
        if (size_cmd or stretch_cmd or tabcolsep_cmd)
        else ""
    )
    if mode == "panels":
        groups = layout.get("panels") or []
        n_render = int(layout.get("n_render_columns") or (len(header)))
        spec = str(layout.get("column_spec") or "")
        if size_prefix:
            lines.append("  " + size_prefix)
        lines.append("  \\begin{tabular}{" + spec + "}")
        lines.append("    \\toprule")
        for panel_index, group in enumerate(groups):
            if panel_index:
                lines.append("    \\midrule")
            panel_header = [""] + [header[index] for index in group]
            while len(panel_header) < n_render:
                panel_header.append("")
            lines.append("    " + " & ".join(panel_header) + " \\\\")
            lines.append("    \\midrule")
            for row in rows:
                cells = [str((row[0] if row else {}).get("text") or "")]
                for index in group:
                    cells.append(_cell_tex(row[index] if index < len(row) else {}))
                while len(cells) < n_render:
                    cells.append("")
                lines.append("    " + " & ".join(cells) + " \\\\")
        lines.append("    \\bottomrule")
        lines.append("  \\end{tabular}")
        if size_prefix:
            lines.append("  }")
    else:
        spanners = _normalise_spanners(record.get("spanners"), len(header))
        if layout.get("transposed"):
            header, kinds, rows, spanners = _transpose_table(header, kinds, rows)
        widths = layout.get("widths_pt")
        spec = str(layout.get("column_spec") or _column_spec(header, kinds, None))
        if size_prefix:
            lines.append("  " + size_prefix)
        lines.append("  \\begin{tabular}{" + spec + "}")
        lines.extend(
            _render_body_rows(
                header,
                kinds,
                rows,
                mode,
                widths=widths,
                spanners=spanners,
                summary_rows=[
                    str(row) for row in (record.get("summary_rows") or [])
                ],
            )
        )
        lines.append("  \\end{tabular}")
        if size_prefix:
            lines.append("  }")
    if notes:
        note_text = _latex_true_minus(_tex_escape(" ".join(notes)))
        lines += [
            "  \\par\\smallskip\\noindent",
            "  {\\footnotesize\\textit{Note.} " + note_text + "}",
        ]
    lines += [f"\\end{{{float_env}}}", ""]
    lines.insert(0, "% display_id: " + display_id)
    return "\n".join(lines)


def table_render_order(record: dict[str, Any]) -> list[str]:
    """The cell texts in the order the renderer prints them (for the PDF check).

    Row-major for a natural table; column-major for the transposed table;
    panel by panel for a stacked-panel table.  The PDF check walks this list
    and requires each value to appear in the same order inside the float box
    (Phase 1g section 3.2).
    """
    header = [str(value) for value in record.get("header") or []]
    kinds = [str(value) for value in record.get("column_kinds") or []]
    rows = [
        [cell if isinstance(cell, dict) else {"text": str(cell)} for cell in row]
        for row in (record.get("rows") or [])
    ]
    layout = record.get("layout") or {}
    mode = str(layout.get("mode") or "plain")
    order: list[str] = []
    if mode == "panels":
        groups = layout.get("panels") or []
        for group in groups:
            for row in rows:
                if row:
                    order.append(str(row[0].get("text") or ""))
                for index in group:
                    if index < len(row):
                        order.append(str(row[index].get("text") or ""))
        return order
    if layout.get("transposed"):
        header, kinds, rows, _spanners = _transpose_table(header, kinds, rows)
    for row in rows:
        for cell in row:
            order.append(str(cell.get("text") or ""))
    return order


def table_printed_header(record: dict[str, Any]) -> list[str]:
    """The header row texts the renderer actually prints for this record.

    For a natural table that is the record header; for a transposed table it is
    the transposed header (model/step names plus the empty corner).  The page
    checks compare this -- not the pre-transposition header -- with the PDF, so
    a clipped column is still found and the key column names that moved into
    the new header are not reported missing (Phase 1h 4.1).
    """
    header = [str(value) for value in record.get("header") or []]
    kinds = [str(value) for value in record.get("column_kinds") or []]
    rows = [
        [cell if isinstance(cell, dict) else {"text": str(cell)} for cell in row]
        for row in (record.get("rows") or [])
    ]
    layout = record.get("layout") or {}
    if str(layout.get("mode") or "plain") == "panels":
        groups = layout.get("panels") or []
        printed: list[str] = [""]
        for group in groups:
            printed.extend(header[index] for index in group)
        return printed
    if layout.get("transposed"):
        transposed, _kinds, _rows, _spanners = _transpose_table(header, kinds, rows)
        return transposed
    return header


def table_record_from_file(path: str) -> Optional[dict[str, Any]]:
    """Read a phase1g table record; None when the file is absent or not one."""
    payload = _read_json(path)
    if not isinstance(payload, dict) or not payload.get("rows"):
        return None
    return payload


def validate_apa_table(table_tex: str) -> list[dict[str, Any]]:
    """Deterministic APA layout findings for one generated table.

    Codes: TABLE_APA_VERTICAL_RULE, TABLE_APA_MISSING_RULE,
    TABLE_APA_CAPTION_MISSING, TABLE_APA_RAW_CODE,
    TABLE_APA_DECIMAL_PRECISION, TABLE_APA_CI_NOT_BRACKETED.
    """
    text = table_tex or ""
    findings: list[dict[str, Any]] = []

    def add(code: str, message: str, snippet: str = "", severity: str = "major") -> None:
        findings.append(
            {"code": code, "severity": severity, "message": message, "snippet": snippet[:240]}
        )

    spec_match = re.search(r"\\begin\{(?:tabular|longtable)\}\{([^}]*)\}", text)
    if spec_match and "|" in spec_match.group(1):
        add(
            APA_TABLE_VERTICAL_RULE,
            "tabular column specification contains a vertical rule",
            spec_match.group(1),
        )
    for rule in ("toprule", "midrule", "bottomrule"):
        if "\\" + rule not in text:
            add(APA_TABLE_MISSING_RULE, f"table is missing its \\{rule}")
    if "\\begin{tabular}" in text and not re.search(r"\\caption\{", text):
        add(APA_TABLE_CAPTION_MISSING, "table has no caption")

    parsed = parse_table_tex(text)
    header = parsed["header"]
    rows = parsed["rows"]
    for row in rows:
        for cell in row:
            match = _TABLE_RAW_CODE.search(cell) or raw_codes.search_active_code(
                cell.replace("\\_", "_")
            )
            if match:
                add(
                    APA_TABLE_RAW_CODE,
                    f"a table cell prints a raw code: {match.group(0)!r}",
                    cell,
                )
    for index in range(len(header)):
        tokens = [
            row[index].strip()
            for row in rows
            if index < len(row) and _SIMPLE_NUMBER.match(row[index].strip())
        ]
        decimals = {len(token.split(".")[1]) for token in tokens}
        if len(decimals) > 1:
            col_name_lc = header[index].strip().lower()
            active_gen_prec = registry_resolver.active() is not None
            allowed_dec = {3, 4, 5, 6} if active_gen_prec else {3, 4}
            sub_0005_pat = (
                r"(?:\\ensuremath\{\s*[+-]\s*\}\s*|[+-]|\u2212)?0?\.(?:000[0-5]|0000[1-9]|00000[1-9])"
                if active_gen_prec
                else r"(?:\\ensuremath\{\s*[+-]\s*\}\s*|[+-]|\u2212)?0?\.000[1-4]"
            )
            sub_0005_delta = (
                col_name_lc.startswith("delta ")
                and decimals.issubset(allowed_dec)
                and all(
                    len(tok.split(".")[1]) == 3
                    or re.fullmatch(
                        sub_0005_pat,
                        tok,
                    )
                    is not None
                    for tok in tokens
                )
            )
            if not sub_0005_delta:
                add(
                    APA_TABLE_DECIMAL_PRECISION,
                    f"column {header[index]!r} mixes {sorted(decimals)} decimal places",
                    ", ".join(sorted(tokens)[:6]),
                    severity="minor",
                )
    for row in rows:
        for col_index, cell in enumerate(row):
            col_hdr = header[col_index].strip().lower() if col_index < len(header) else ""
            if cell.count(",") >= 2 or col_hdr.startswith("response distribution"):
                continue
            match = _CI_PAIR.search(cell)
            if match:
                add(
                    APA_TABLE_CI_NOT_BRACKETED,
                    f"confidence interval is not in brackets: {cell!r}",
                    cell,
                    severity="minor",
                )
    return findings
# ---------------------------------------------------------------------------
# Readable labels and small formatting helpers for the builders
# ---------------------------------------------------------------------------

_MODEL_NAMES = {
    "LogisticRegression": "Logistic regression",
    "ElasticNet": "Elastic net",
    "RandomForest": "Random forest",
    "XGBoost": "XGBoost",
    "MLP": "Multilayer perceptron",
    "StackingEnsemble": "Stacking ensemble",
    "DecisionTree": "Decision tree",
    "GradientBoosting": "Gradient boosting",
    "SVM": "Support vector machine",
    "KNeighbors": "K-nearest neighbors",
}

_MODEL_LABELS = {
    "P1_ctt": "Descriptive statistics (classical test theory)",
    "P2_omega": "Omega reliability",
    "P3_cfa": "Ordinal confirmatory factor analysis (WLSMV)",
    "P4_grm": "Graded response model",
    "P5_dif": "Differential item functioning models",
    "P6_invariance": "Measurement invariance ladder",
}

#: Reader-facing names for the causal estimator ids, used when the analysis
#: row carries no method_name.  A row label never prints the internal id (M2).
_METHOD_LABELS = {
    "M1": "Regression adjustment",
    "M2": "Propensity-score matching",
    "M3": "Inverse-probability weighting",
    "M4": "AIPW / TMLE",
    "M5": "Causal forest",
    "M6": "Doubly-robust policy learning",
    "M7": "Cross-fitted policy-value evaluation",
    "M8": "Instrumental variables",
    "M9": "Difference-in-differences",
    "M10": "Regression discontinuity",
}


def _method_label(name: Any, method_name: Any) -> str:
    """The reader-facing estimator name, from the method registry.

    Phase 1i section 4.2 I23: a table row never prints the internal id
    (M1-M10); the name comes from the one reader-label producer, which maps
    the id through the method registry ("regression adjustment",
    "propensity-score matching").
    """
    return reader_labels.estimator_label(name, method_name)


#: An analysis key for an estimator: "M2", "M10", "M1_additive". The label
#: producer turns a key it cannot name into words by replacing the underscores
#: with spaces ("M2_caliper" becomes "M2 caliper", "M2_caliper_0.2" becomes
#: "M2 caliper 0.2"), so a label that starts with an M id (an M and a digit:
#: "M2", "M2 caliper", "M2b", "M2.5") is the key itself and is read as one. A
#: registry label never starts with an M and a digit.
_ESTIMATOR_KEY_RE = re.compile(r"M\d.*")


def _is_estimator_key(text: Any) -> bool:
    """True when a label is still the analysis key (the registry had no name)."""
    return _ESTIMATOR_KEY_RE.fullmatch(str(text or "").strip()) is not None


def _model_display(name: Any) -> str:
    raw = "" if name is None else str(name).strip()
    if raw in _MODEL_NAMES:
        return _MODEL_NAMES[raw]
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw) or raw


def _readable_covariate(key: Any, labels: Mapping[str, str]) -> Optional[str]:
    """A covariate's registry label; a raw code is never printed in a table."""
    raw = str(key or "").strip()
    if not raw:
        return None
    if raw in labels:
        return labels[raw]
    prefix = raw.split("_", 1)[0]
    if prefix in labels:
        suffix = raw[len(prefix) + 1:] if "_" in raw else ""
        if suffix and not re.fullmatch(r"[\d.]+", suffix):
            # A factor-level row label ("Ph.D/M.D/Law/other high lvl prof
            # degree") goes through the same rule as the family label, so
            # NCES shorthand is spelled out and no wave prefix survives.
            level = reader_labels.reader_label(None, suffix, labels=labels)
            return f"{labels[prefix]}: {level}"
        return labels[prefix]
    if (
        re.match(r"^[A-Z]{1,3}\d{1,3}", raw)
        or raw_codes.is_active_code(raw)
        or raw_codes.is_active_code(prefix)
    ):
        return None
    readable = raw.replace("_", " ").strip()
    return readable[:1].upper() + readable[1:] if readable else None


def _fmt_rate(value: Any, decimals: int = 3) -> str:
    return _fmt(value, decimals=decimals, bounded=True) or "--"


def _est_key(row: Mapping[str, Any]) -> Optional[float]:
    for key in ("point_estimate", "ate", "estimate", "value"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


# ---------------------------------------------------------------------------
# Builders: one per required table id
# ---------------------------------------------------------------------------


def _split_outcome_rate(
    results: dict[str, Any], data_report: dict[str, Any], split: str
) -> tuple[Optional[float], str]:
    """The outcome rate recorded for the training or test split, and its source.

    The analysis records the split sizes and, elsewhere, the split class
    counts: results.imbalance_handling holds n_positive/n_negative for the
    training partition, and results.calibration.base_rate is the test
    partition's rate (falling back to a model row's n_positive_true/n_test).
    Phase 1g section 3.6: a prediction Table 1 gives the outcome rate in each
    split; it must not print "--" when the run recorded the counts.
    """
    if split == "train":
        handling = results.get("imbalance_handling")
        models = handling.get("models") if isinstance(handling, dict) else None
        if isinstance(models, dict):
            for row in models.values():
                if not isinstance(row, dict):
                    continue
                positive = row.get("n_positive")
                negative = row.get("n_negative")
                if (
                    isinstance(positive, (int, float))
                    and isinstance(negative, (int, float))
                    and positive + negative > 0
                ):
                    return float(positive) / float(positive + negative), (
                        "results.imbalance_handling.models"
                    )
        return None, ""
    calibration = results.get("calibration")
    if isinstance(calibration, dict):
        base_rate = calibration.get("base_rate")
        if isinstance(base_rate, (int, float)) and not isinstance(base_rate, bool):
            return float(base_rate), "results.calibration.base_rate"
    for row in _model_rows(results).values():
        positive = row.get("n_positive_true")
        total = row.get("n_test")
        if (
            isinstance(positive, (int, float))
            and isinstance(total, (int, float))
            and total > 0
        ):
            return float(positive) / float(total), "results.all_models.n_positive_true"
    return None, ""


def _build_sample_table(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    analytic = _coalesce(results.get("analytic_n"), data_report.get("analytic_n"))
    rows: list[list[str]] = []
    base_rate = _analytic_row_rate(results, data_report)
    source_labels: list[str] = []
    if analytic is not None:
        rows.append(["Analytic sample", _apa_count(analytic) or "--", _fmt_rate(base_rate)])
        if base_rate is not None:
            counted = (
                _analytic_rate_from_splits(results, data_report)
                if _judged_split(data_report) else None
            )
            if counted is not None and base_rate == counted:
                source_labels.append("the analytic sample's rate from the two splits' counts together")
            else:
                source_labels.append("the analytic-sample class balance")
    if results.get("n_treated") is not None:
        rows.append(["Treated", _apa_count(results.get("n_treated")) or "--", "--"])
    if results.get("n_control") is not None:
        rows.append(["Control", _apa_count(results.get("n_control")) or "--", "--"])
    train_rate, _train_source = _split_outcome_rate(results, data_report, "train")
    test_rate, _test_source = _split_outcome_rate(results, data_report, "test")
    # The fix trial (2026-11-14): where the data report's class balance is a
    # split's rate by its own arithmetic (src.fact_position.balance_sample)
    # and the analysis recorded no rate for that split, the balance is printed
    # in that split's row, and a note of its own names the row and says what
    # the figure is. It is not listed among the rates "computed from the
    # recorded split class counts": no count gave it.
    balance_of = _judged_split(data_report)
    balance_rate = _outcome_rate(data_report)
    if balance_rate is None:
        # The fix trial (2026-11-15): a rate recorded as class_balance.class_1
        # that the arithmetic shows to be a split's goes into that split's row
        # by the same rule (_class_one_judged).
        balance_rate, class_one_of = _class_one_judged(data_report)
        balance_of = class_one_of if class_one_of in ("train", "test") else ""
    train_from_balance = test_from_balance = False
    if isinstance(balance_rate, (int, float)) and not isinstance(balance_rate, bool):
        if balance_of == "train" and train_rate is None:
            train_rate, train_from_balance = float(balance_rate), True
        elif balance_of == "test" and test_rate is None:
            test_rate, test_from_balance = float(balance_rate), True
    if data_report.get("n_train") is not None:
        rows.append(
            [
                "Training split",
                _apa_count(data_report.get("n_train")) or "--",
                _fmt_rate(train_rate) if train_rate is not None else "--",
            ]
        )
        if train_rate is not None and not train_from_balance:
            source_labels.append("the training-split class counts")
    if data_report.get("n_test") is not None:
        rows.append(
            [
                "Test split",
                _apa_count(data_report.get("n_test")) or "--",
                _fmt_rate(test_rate) if test_rate is not None else "--",
            ]
        )
        if test_rate is not None and not test_from_balance:
            source_labels.append("the test-partition base rate")
    positivity = results.get("positivity_diagnostics")
    if isinstance(positivity, dict):
        from src.fact_position import _whole_size as _ws_trim

        retained = _coalesce(positivity.get("n_after_trim"), positivity.get("n_retained"))
        n_trim = positivity.get("n_trimmed")
        bogus_untrimmed_subset = (
            not isinstance(n_trim, bool)
            and n_trim == 0
            and analytic is not None
            and _ws_trim(retained) is not None
            and _ws_trim(analytic) is not None
            and _ws_trim(retained) != _ws_trim(analytic)
        )
        if retained is not None and not bogus_untrimmed_subset:
            rows.append(["Retained after trimming", _apa_count(retained) or "--", "--"])
    if not rows:
        return None
    has_rate = base_rate is not None or train_rate is not None or test_rate is not None
    # Phase 1h 4.1: the title and the note are generated from the columns the
    # table actually prints.  With no recorded outcome rate the rate column is
    # not printed, so the caption must not name it (ITR Table 1, J11).
    if family == "itr":
        caption = "Sample and Evaluation Split"
    elif has_rate:
        caption = "Sample and Outcome Rate"
    else:
        caption = "Sample Sizes by Split"
    notes: list[str] = []
    if has_rate:
        notes.append(
            "Outcome rate is the proportion of the row's sample with the outcome "
            "equal to one."
        )
        moved = train_from_balance or test_from_balance
        counted_split_rate = (train_rate is not None and not train_from_balance) or (
            test_rate is not None and not test_from_balance
        )
        if counted_split_rate:
            notes.append(
                "Split-specific outcome rates are computed from the recorded split "
                "class counts (" + "; ".join(source_labels) + ")."
            )
        elif not moved:
            notes.append(
                "The analysis did not record a split-specific outcome rate."
            )
        if moved:
            notes.append(
                "The outcome rate in the " + ("Training" if train_from_balance else "Test")
                + " split row is the class balance recorded for the data, which is "
                "that split's rate and not the whole analytic sample's."
            )
    else:
        notes.append(
            "The analysis did not record an outcome rate for these samples, so "
            "the table reports sample sizes only."
        )
    split_note = _split_rows_note(results, data_report)
    if split_note and analytic is not None:
        notes.append(split_note)
    header = ["Sample", "n"]
    kinds = ["text", "count"]
    if has_rate:
        header.append("Outcome rate")
        kinds.append("proportion")
    else:
        rows = [row[:2] for row in rows]
    return {
        "caption": caption,
        "header": header,
        "column_kinds": kinds,
        "rows": rows,
        "notes": notes,
    }


def _outcome_rate(data_report: dict[str, Any]) -> Any:
    balance = data_report.get("class_balance")
    if isinstance(balance, dict):
        for key in ("1", 1, "positive", "event", "True", "true"):
            if key in balance:
                return balance[key]
    return None


def _class_one_judged(data_report: dict[str, Any]) -> tuple[Any, str]:
    """(rate, sample) for a class balance recorded as class_1; (None, "") otherwise.

    The fix trial (2026-11-15). _outcome_rate does not read the name
    "class_1", and that was meant (2026-11-11): in the recorded runs the leaf
    is the whole sample's rate in some and a split's in others, and nothing
    said which. So a report that names its balance that way got a table of
    sizes with the note "The analysis did not record an outcome rate for these
    samples": 21 of the 23 recorded 1j runs with that name, dev round 102's
    two papers among them, where the fixed sentence beside the table gives the
    rate and the falsifier read the note as false.

    Since 2026-11-14 src.fact_position.balance_sample says whose rate the leaf
    is, by the report's own arithmetic and only when that is certain. Where it
    does, the rate is returned with the sample ("analytic", "train" or
    "test"), and the callers print it in that sample's row and nowhere else:
    _analytic_row_rate in the first row when the row's n is the data report's
    own, _build_sample_table in a split's row that has no rate the analysis
    recorded. Where it does not (a rounded rate, a rate that fits no size or
    two, a rate beside the two counts of another sample, which the host adds
    to a report it enriches: src.derived_metrics.enrich_artifacts), nothing is
    returned and the table is what it was. A rate that _outcome_rate reads is
    not this function's: (None, "").
    """
    from src.fact_position import balance_rate, balance_sample

    if _outcome_rate(data_report) is not None:
        return None, ""
    rate = balance_rate(data_report)
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        return None, ""
    if not 0.0 <= float(rate) <= 1.0:
        return None, ""
    sample = balance_sample(data_report)
    if sample not in ("analytic", "train", "test"):
        return None, ""
    if sample == "analytic" and _fits_a_split_too(data_report, rate):
        # balance_sample gives a rate that fits the analytic sample to that
        # sample, "as before", also when it fits a split as well: a test
        # split of exactly a fifth of the sample, whose rate, k of n/5, is 5k
        # of n too. That is not certain, so this table prints nothing for it.
        # (The fixed sentence still gives such a rate as the analytic
        # sample's, as it always has; that is balance_sample's own rule.)
        return None, ""
    return rate, sample


def _fits_a_split_too(data_report: dict[str, Any], rate: Any) -> bool:
    """Whether a rate is a whole number of students of the training or the test split.

    The same arithmetic and tolerance as src.fact_position.balance_sample.
    """
    from src.fact_position import BALANCE_SPLIT_SIZES, BALANCE_TOLERANCE, _whole_size

    value = float(rate)
    for key in BALANCE_SPLIT_SIZES.values():
        size = _whole_size(data_report.get(key))
        if size is not None and abs(round(value * size) / size - value) <= BALANCE_TOLERANCE:
            return True
    return False


def _judged_split(data_report: dict[str, Any]) -> str:
    """"train" or "test" when the rate this table prints is that split's; else "".

    The fix trial (2026-11-14). src.fact_position.balance_sample judges the
    leaf under "1" or "class_1" (balance_rate) and the two class counts.
    _outcome_rate also reads a rate under other names ("positive", "event");
    such a rate was not judged, so it is neither moved to a split's row nor
    left out of the first row on the strength of counts beside it.
    """
    from src.fact_position import BALANCE_SPLIT_WORDS, balance_rate, balance_sample

    verdict = balance_sample(data_report)
    if verdict not in BALANCE_SPLIT_WORDS:
        return ""
    printed, judged = _outcome_rate(data_report), balance_rate(data_report)
    if printed is None or judged is None or isinstance(judged, bool) or printed != judged:
        return ""
    return verdict


def _whole_count(value: Any) -> Optional[int]:
    """A recorded count as a whole number of at least 0, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value) if value >= 0 else None


def _analytic_rate_from_splits(
    results: dict[str, Any], data_report: dict[str, Any]
) -> Optional[float]:
    """The analytic sample's outcome rate, counted from its two splits; None when it cannot be.

    2026-11-17. Where the data report's class balance is a split's rate by its
    own arithmetic and the analysis recorded a rate for each split, the
    analytic row kept the balance all the same, so that the row had a rate:
    dev round 105's paired_prediction_dropout_v1 printed .043 beside the
    analytic sample's 17,335, which is the training split's 599 of 13,974,
    while the two splits together hold 599 and 163 of 17,335, or .044 (and
    ho_pred_college_application .869 for .871).

    The rate is counted, never guessed. Each count must be its split's own:

    * the analytic sample is the two splits together (whole sizes that add
      up);
    * training: a recorded pair of class counts whose sum IS the training
      split's size (counts after resampling have another sum and are not
      taken), and the rate the training row prints is that pair's;
    * test: a model row's count of positive cases over a number of test rows
      that IS the test split's size; or the calibration record's base rate,
      when the record says how many rows it is of and that IS the test
      split's size, the rate is recorded to six decimals or more (the guard
      of src.fact_position.balance_sample) and makes a whole number of the
      test split's students; and the rate the test row prints is that
      count's;
    * the split whose rate the data report's balance is (this function is
      used only where it is one split's, by its own arithmetic) must give
      that balance back from its count: a pair with the right sum and the
      classes exchanged does not.
    """
    from src.fact_position import BALANCE_MIN_DECIMALS, BALANCE_TOLERANCE, _whole_size

    n_train = _whole_size(data_report.get("n_train"))
    n_test = _whole_size(data_report.get("n_test"))
    analytic = _whole_size(_coalesce(results.get("analytic_n"), data_report.get("analytic_n")))
    if n_train is None or n_test is None or analytic is None or n_train + n_test != analytic:
        return None

    train_positive: Optional[int] = None
    handling = results.get("imbalance_handling")
    models = handling.get("models") if isinstance(handling, dict) else None
    if isinstance(models, dict):
        for row in models.values():
            if not isinstance(row, dict):
                continue
            positive, negative = _whole_count(row.get("n_positive")), _whole_count(row.get("n_negative"))
            if positive is not None and negative is not None and positive + negative == n_train:
                train_positive = positive
                break
    if train_positive is None:
        return None

    test_positive: Optional[int] = None
    for row in _model_rows(results).values():
        positive = _whole_count(row.get("n_positive_true"))
        if positive is not None and _whole_size(row.get("n_test")) == n_test and positive <= n_test:
            test_positive = positive
            break
    if test_positive is None:
        calibration = results.get("calibration")
        rate = calibration.get("base_rate") if isinstance(calibration, dict) else None
        if isinstance(rate, float) and 0.0 < rate < 1.0:
            rate = float(rate)
            decimals = repr(rate).partition(".")[2]
            count = round(rate * n_test)
            if (
                _whole_size(calibration.get("n")) == n_test
                and "e" not in decimals.lower()
                and len(decimals) >= BALANCE_MIN_DECIMALS
                and abs(count / n_test - rate) <= BALANCE_TOLERANCE
            ):
                test_positive = count
    if test_positive is None:
        return None

    # The table's own two split rows must print these counts' rates: one table, one set of counts.
    printed = (
        (_split_outcome_rate(results, data_report, "train")[0], train_positive / n_train),
        (_split_outcome_rate(results, data_report, "test")[0], test_positive / n_test),
    )
    for shown, counted in printed:
        if not isinstance(shown, (int, float)) or isinstance(shown, bool):
            return None
        if abs(float(shown) - counted) > BALANCE_TOLERANCE:
            return None
    # The balance is one split's rate by its own arithmetic: that split's count must give it back.
    judged = _judged_split(data_report)
    balance = _outcome_rate(data_report)
    if judged not in ("train", "test") or not isinstance(balance, float):
        return None
    own = train_positive / n_train if judged == "train" else test_positive / n_test
    if abs(own - float(balance)) > BALANCE_TOLERANCE:
        return None
    return (train_positive + test_positive) / analytic


def _analytic_row_rate(results: dict[str, Any], data_report: dict[str, Any]) -> Any:
    """The outcome rate printed beside the analytic sample's n.

    The fix trial (2026-11-13). The row's n is the analysis results'
    analytic_n when the Analyst records one, and the rate was always the data
    report's class balance. Those are two samples when the Analyst's n is the
    sample after a restriction: dev round 97's ho_itr_apmath_college printed
    "Analytic sample 10,314 .753", where .753 is the rate among the data
    report's 17,335 students and the 10,314 have .868. The data report's rate
    is printed only beside the data report's own sample. When the two sizes
    are recorded and differ (src.fact_position.report_sample_gap, the one
    test the Writer's key table and fixed sentence use too), the rate is taken
    from the results' own nested data report if that record names the same n
    and holds a rate between 0 and 1; otherwise the row has no rate. With one
    of the two sizes not recorded as a whole number there is nothing to
    compare, and the rate is printed as before.
    """
    from src.fact_position import _whole_size, report_sample_gap

    rate = _outcome_rate(data_report)
    gap = report_sample_gap(results, data_report)
    if gap is None and rate is None:
        # The fix trial (2026-11-15): a rate recorded as class_balance.class_1
        # is printed here only when the arithmetic shows it to be the analytic
        # sample's (_class_one_judged) and the row's n is that sample's: the
        # analysis recorded no n of its own, or the same whole number. A
        # split's rate under that name is never printed in this row, whatever
        # the split's own row holds.
        class_one, class_one_of = _class_one_judged(data_report)
        own_n = results.get("analytic_n")
        if class_one_of != "analytic" or (
            own_n is not None
            and _whole_size(own_n) != _whole_size(data_report.get("analytic_n"))
        ):
            return None
        return class_one
    if gap is None:
        # The fix trial (2026-11-14): a class balance that its own arithmetic
        # shows to be the training or the test split's rate is not the
        # analytic sample's, and is not printed in this row (src.
        # fact_position.balance_sample; dev round 100's x1mtheff_itr printed
        # .761, its test split's rate, beside the analytic sample's n).
        # _build_sample_table prints it in that split's own row. Only here:
        # with two analytic sizes the row's rate is the analysis's own nested
        # one, below, whatever the data report's balance is a rate of.
        #
        # Only when the split's own row holds no rate the analysis recorded,
        # which is when _build_sample_table moves the balance there. Where
        # that row already has a rate (the recorded prediction runs: the
        # training split's rate from the class counts, the test split's from
        # the calibration record), this row keeps the balance as before:
        # tests/test_phase1g_tables.py holds that a prediction table gives a
        # rate in each of its three rows, and the analytic sample's own rate
        # is not recorded there.
        #
        # 2026-11-17: in this branch alone (the balance judged a split's, and
        # that split's row holding a rate the analysis recorded), the row
        # prints the analytic sample's own rate when it can be counted from
        # the two splits' own counts (_analytic_rate_from_splits). Where it
        # cannot be counted the row keeps the balance, as before; a balance
        # recorded as class_1 and a rounded balance are other branches and are
        # what they were.
        split = _judged_split(data_report)
        if split and _split_outcome_rate(results, data_report, split)[0] is None:
            return None
        if split:
            counted = _analytic_rate_from_splits(results, data_report)
            if counted is not None:
                return counted
        return rate
    own = results.get("data_report")
    if isinstance(own, dict) and _whole_size(own.get("analytic_n")) == gap[1]:
        own_rate = _outcome_rate(own)
        if (
            isinstance(own_rate, (int, float))
            and not isinstance(own_rate, bool)
            and 0.0 <= float(own_rate) <= 1.0
        ):
            return own_rate
    return None


def _split_rows_note(results: dict[str, Any], data_report: dict[str, Any]) -> str:
    """One sentence for the sample table when its split rows are another sample's.

    The sizes of the training and test rows are the data report's. When the
    analysis records another analytic n than the data report's, and the two
    split sizes add up to the data report's n, they are the split of the data
    report's sample and the note says so; otherwise nothing is said. The
    sentence speaks of the sizes only: a split rate, where the analysis
    recorded one, is the analysis's own (no recorded run with two sizes has
    one).
    """
    from src.fact_position import _whole_size, report_sample_gap

    gap = report_sample_gap(results, data_report)
    if gap is None:
        return ""
    n_train = _whole_size(data_report.get("n_train"))
    n_test = _whole_size(data_report.get("n_test"))
    if n_train is None or n_test is None or n_train + n_test != gap[0]:
        return ""
    return (
        "The sizes in the training-split and test-split rows are the split of the "
        + (_apa_count(gap[0]) or str(gap[0]))
        + " students in the data report, not of the analytic sample in the first row."
    )


#: The fix trial (2026-11-11). A sample table that prints sizes only is not
#: introduced as reporting the outcome rate: the assembler's sentence for the
#: display names what the record's columns and rows hold. The registry phrase
#: for itr_tab1_sample promises "the outcome rate" whatever the builder
#: printed; all eight recorded 1j treatment-rule papers have that sentence
#: above a table whose own note says no rate was recorded. (The rate the data
#: report holds, class_balance.class_1, was not printed in its place: in the
#: recorded runs it is the whole sample's rate in some, the training split's
#: or the test split's in others. Since 2026-11-15 it is printed where the
#: report's own arithmetic says whose it is: _class_one_judged.)
SIZES_ONLY_CITATIONS: dict[str, tuple[str, str]] = {
    # display id: (the phrase with split rows, the phrase without)
    "itr_tab1_sample": (
        "the analytic sample and the training and evaluation splits",
        "the analytic sample",
    ),
}
_SPLIT_ROW_LABELS = ("training split", "test split")


def _cell_text(cell: Any) -> str:
    if isinstance(cell, Mapping):
        cell = cell.get("text")
    return str(cell or "").strip()


def sizes_only_citation(display_id: Any, record: Any) -> Optional[str]:
    """The citation phrase for a sample table whose record has no rate column.

    None when the display has no sizes-only phrase, when the record has no
    header to read, or when the header names an outcome-rate column (the
    registry phrase is then true). The splits are named only when the record
    has a split row.
    """
    phrases = SIZES_ONLY_CITATIONS.get(str(display_id or ""))
    header = record.get("header") if isinstance(record, Mapping) else None
    if not phrases or not isinstance(header, list) or not header:
        return None
    if any("outcome rate" in _cell_text(cell).lower() for cell in header):
        return None
    rows = record.get("rows") if isinstance(record.get("rows"), list) else []
    first_cells = [_cell_text(row[0]).lower() for row in rows if isinstance(row, list) and row]
    has_split = any(label in first_cells for label in _SPLIT_ROW_LABELS)
    return phrases[0] if has_split else phrases[1]


def _build_prediction_performance(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    models = {
        name: row
        for name, row in (results.get("all_models") or {}).items()
        if isinstance(row, dict)
    }
    if not models:
        return None
    # Round four (2026-11-07 Part 6): one calculator (src.prediction_curves)
    # computes every model's AUC, its 95% CI and its ROC/PR curve from the
    # recorded per-model test predictions; this table and the ROC figure both
    # read its output. When the per-model record is absent the table keeps the
    # analysis's recorded all_models numbers and says so.
    from src import prediction_curves as prediction_curves_mod

    computed_curves = prediction_curves_mod.per_model_curves(results)
    calibration = results.get("calibration") if isinstance(results.get("calibration"), dict) else {}
    calibration_model = calibration.get("model") if isinstance(calibration.get("model"), str) else None
    threshold_found = _global_threshold_source(results)
    best = results.get("best_model") if isinstance(results.get("best_model"), str) else None
    # Phase 1i I25: the probability-scale cells print the CALIBRATED Brier score
    # for the interpreted model with the base-rate Brier beside it; the raw
    # Brier is printed only when its column says raw.
    calibrated_brier = calibration.get("brier")
    base_rate_brier = calibration.get("brier_base_rate")
    has_calibrated_brier = (
        calibration_model is not None
        and isinstance(calibrated_brier, (int, float))
        and not isinstance(calibrated_brier, bool)
    )

    def _is_interpreted(row: Mapping[str, Any]) -> bool:
        return (
            calibration_model is not None
            and _model_display(row.get("name")) == _model_display(calibration_model)
        )

    columns: list[tuple[str, str, Any]] = [
        (
            "AUC",
            "bounded",
            lambda row: _apa_number(
                row["_computed_auc"] if "_computed_auc" in row else row.get("auc"),
                bounded=True,
            ),
        ),
        (
            "AUC 95\\% CI",
            "ci",
            lambda row: _apa_ci(
                *(
                    row["_computed_auc_ci"]
                    if "_computed_auc_ci" in row
                    else (row.get("auc_ci_lower"), row.get("auc_ci_upper"))
                ),
                bounded=True,
            ),
        ),
        (
            "PR-AUC",
            "bounded",
            lambda row: _apa_number(
                row["_computed_pr_auc"] if "_computed_pr_auc" in row else row.get("pr_auc"),
                bounded=True,
            ),
        ),
        # Phase 1i section 4.1 I16: Brier and Brier skill are bounded by 1 and
        # print APA style without a leading zero (.184, not 0.184). Phase 1i
        # I25: they are spliced in below as calibrated/raw columns.
        (
            "Calibration intercept",
            "plain",
            lambda row: _apa_number(calibration.get("calibration_intercept"))
            if _model_display(row.get("name")) == _model_display(calibration_model)
            else None,
        ),
        (
            "Calibration slope",
            "plain",
            lambda row: _apa_number(calibration.get("calibration_slope"))
            if _model_display(row.get("name")) == _model_display(calibration_model)
            else None,
        ),
        ("Recall", "bounded", lambda row: _apa_number(row.get("recall_positive", row.get("recall")), bounded=True)),
        ("Precision", "bounded", lambda row: _apa_number(row.get("precision_positive", row.get("precision")), bounded=True)),
    ]
    # Phase 1i I25: the probability-scale cells print the CALIBRATED Brier for
    # the interpreted model with the base-rate Brier beside it, and the raw
    # Brier only in a column that says raw. Spliced in after PR-AUC.
    if has_calibrated_brier:
        brier_columns: list[tuple[str, str, Any]] = [
            (
                "Brier (calibrated)",
                "bounded",
                lambda row: _apa_number(calibrated_brier, bounded=True)
                if _is_interpreted(row)
                else None,
            ),
            (
                "Base-rate Brier",
                "bounded",
                lambda row: _apa_number(base_rate_brier, bounded=True)
                if _is_interpreted(row)
                else None,
            ),
            (
                "Brier skill (calibrated)",
                "bounded",
                lambda row: _apa_number(calibration.get("brier_skill_score"), bounded=True)
                if _is_interpreted(row)
                else None,
            ),
            (
                "Brier (raw)",
                "bounded",
                lambda row: _apa_number(
                    row.get("brier", row.get("brier_score")), bounded=True
                ),
            ),
            (
                "Brier skill (raw)",
                "bounded",
                lambda row: _apa_number(
                    row.get("brier_skill", row.get("brier_skill_score")), bounded=True
                ),
            ),
        ]
    else:
        brier_columns = [
            (
                "Brier",
                "bounded",
                lambda row: _apa_number(row.get("brier", row.get("brier_score")), bounded=True),
            ),
            (
                "Brier skill",
                "bounded",
                lambda row: _apa_number(row.get("brier_skill", row.get("brier_skill_score")), bounded=True),
            ),
        ]
    columns = columns[:3] + brier_columns + columns[3:]
    rows_by_model: list[dict[str, Any]] = []
    for name in sorted(models, key=lambda item: -(
        (computed_curves or {}).get(item, {}).get("auc")
        or models[item].get("auc")
        or 0
    )):
        row = dict(models[name])
        row["name"] = name
        if computed_curves and name in computed_curves:
            # The calculator's numbers, not the recorded row's: the table and
            # the figure print the same AUC and CI for every model.
            row["_computed_auc"] = computed_curves[name]["auc"]
            row["_computed_auc_ci"] = (
                computed_curves[name]["auc_ci_lower"],
                computed_curves[name]["auc_ci_upper"],
            )
            row["_computed_pr_auc"] = computed_curves[name]["pr_auc"]
        rows_by_model.append(row)
    header = ["Model"]
    cell_sets: list[list[Optional[str]]] = [[] for _ in rows_by_model]
    for title, _kind, getter in columns:
        values = [getter(row) for row in rows_by_model]
        if not any(value is not None for value in values):
            continue
        header.append(title)
        for index, value in enumerate(values):
            cell_sets[index].append(value)
    body: list[list[str]] = []
    for row, cells in zip(rows_by_model, cell_sets):
        name = _model_display(row["name"])
        if best is not None and row["name"] == best:
            name += " (best model)"
        body.append([name] + [cell if cell is not None else "--" for cell in cells])
    if not body:
        return None
    n_test = _coalesce(data_report.get("n_test"), calibration.get("n"))
    abbrev = [
        "AUC = area under the receiver operating characteristic curve",
        "CI = confidence interval",
    ]
    if "PR-AUC" in header:
        abbrev.append("PR-AUC = area under the precision-recall curve")
    notes = ["; ".join(abbrev) + "."]
    notes.append(
        prediction_curves_mod.auc_ci_provenance(
            bool(computed_curves), sorted(set(models) - set(computed_curves or {}))
        )
    )
    if threshold_found is not None:
        notes.append(_threshold_note(results, data_report, threshold_found))
    if calibration_model:
        notes.append(
            "Calibration intercept and slope are recorded for the "
            f"{_model_display(calibration_model)} only; other rows show a dash."
        )
    if has_calibrated_brier:
        brier_note = (
            "Brier (calibrated) and Brier skill (calibrated) describe the "
            f"{_model_display(calibration_model)} on the calibrated probability "
            "scale, with the base-rate Brier (the constant predictor at the "
            "test base rate) beside them."
        )
        # Phase 1j, after batches 47 to 49 (class A: a note that described a
        # column the table does not print): the raw column's sentence only
        # when the header holds that column. A column empty in every row is
        # dropped above; eight recorded papers print this sentence over a
        # table with no Brier (raw) column (1i: ho_pred_college_application_r1,
        # paired_prediction_dropout_r2 and r3, smoke_r4_paired_prediction_
        # dropout_r1; 1j: r105_ho_pred, r105_paired_dropout_v1,
        # r1_paired_dropout_v1, r2_paired_dropout_v1). The table this code
        # builds from the 1f dropout cell's results, with batch 47's
        # threshold sentence, ran 1.1pt past the page in the clean-run test.
        if "Brier (raw)" in header:
            brier_note += " Brier (raw) is the uncalibrated model output and is labelled raw."
        notes.append(brier_note)
    if n_test is not None:
        notes.append(f"Held-out test split, n = {format_count(n_test) or n_test}.")
    # Column kinds follow the fixed headers: AUC/PR-AUC/Brier/Recall/Precision
    # are bounded proportions, the AUC interval is an interval of the AUC cell,
    # and the calibration cells are unbounded estimates recorded for one model.
    kinds = ["label"]
    interval_estimates: dict[int, int] = {}
    for title in header[1:]:
        if "95" in title and "CI" in title:
            kinds.append("interval")
            interval_estimates[len(kinds) - 1] = len(kinds) - 2
        elif title in (
            "AUC",
            "PR-AUC",
            "Brier",
            "Brier (calibrated)",
            "Base-rate Brier",
            "Brier (raw)",
            "Recall",
            "Precision",
        ):
            kinds.append("proportion")
        elif title.startswith("Brier skill"):
            # Brier skill is bounded above at 1 but unbounded below (a model can
            # be worse than the base-rate constant); it is an estimate, not a
            # proportion.
            kinds.append("estimate")
        else:
            kinds.append("estimate")
    return {
        "caption": "Model Performance on the Held-Out Test Set",
        "header": header,
        "column_kinds": kinds,
        "interval_estimates": interval_estimates,
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


def _build_increment(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    increment = results.get("incremental_validity")
    if not isinstance(increment, dict):
        return None
    delta = increment.get("delta_auc")
    if not isinstance(delta, (int, float)) or isinstance(delta, bool):
        return None
    baseline_keys = (
        increment.get("baseline_cols")
        or increment.get("baseline_block")
        or []
    )
    added_keys = (
        increment.get("noncog_cols")
        or increment.get("added_block")
        or []
    )
    baseline = ", ".join(
        filter(None, (_readable_covariate(name, labels) for name in baseline_keys))
    )
    added = ", ".join(
        filter(None, (_readable_covariate(name, labels) for name in added_keys))
    )
    # The analysis records baseline_auc/full_auc (1f) and some runs used the
    # longer names; read whichever is present, never print a dropped column.
    # Phase 1j batch 47: dev round 110 wrote auc_baseline and auc_full, and
    # both AUC columns were dropped as empty in every row.
    baseline_auc = _coalesce(
        increment.get("auc_baseline_only"),
        increment.get("baseline_auc"),
        increment.get("auc_baseline"),
    )
    full_auc = _coalesce(
        increment.get("auc_baseline_plus_added"),
        increment.get("full_auc"),
        increment.get("auc_full"),
    )
    model_family = str(increment.get("model_family") or "").strip()
    row_label = _model_display(model_family) if model_family else "Added block vs. baseline"
    row = [
        row_label,
        _apa_number(baseline_auc, bounded=True) or "--",
        _apa_number(full_auc, bounded=True) or "--",
        _apa_number(delta, bounded=True) or "--",
        _apa_ci(
            increment.get("delta_auc_ci_lower"),
            increment.get("delta_auc_ci_upper"),
            bounded=True,
        ) or "--",
        _apa_count(increment.get("n_test")) or "--",
    ]
    notes = [
        "Delta AUC is the increase in discrimination from adding the second covariate block; "
        "the interval is the recorded bootstrap interval.",
    ]
    if baseline:
        notes.append(f"Baseline block: {baseline}.")
    if added:
        notes.append(f"Added block: {added}.")
    return {
        "caption": "Nested-Model Increment in Discrimination",
        "header": ["Model", "Baseline AUC", "Full-model AUC", "Delta AUC", "95\\% CI", "n"],
        "column_kinds": [
            "label",
            "proportion",
            "proportion",
            "estimate",
            "interval",
            "count",
        ],
        "interval_estimates": {4: 3},
        "rows": [row],
        "notes": notes,
    }


#: Phase 1h 4.1 small-subgroup rule: a subgroup AUC is printed only when the
#: subgroup has at least this many positive and this many negative cases
#: (the analysis helpers' SUBGROUP_MIN_POSITIVE is the same 10 for positives).
AUC_MIN_CASES = 10


def _build_subgroup(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    subgroups = results.get("subgroup_performance")
    if not isinstance(subgroups, dict) or not subgroups:
        return None
    numeric_key = None
    for levels in subgroups.values():
        if not isinstance(levels, dict):
            continue
        for row in levels.values():
            if not isinstance(row, dict):
                continue
            for key, name in (
                ("auc", "AUC"),
                ("accuracy", "Accuracy"),
                ("value", "Value"),
                ("rmse", "RMSE"),
                ("mae", "MAE"),
            ):
                if isinstance(row.get(key), (int, float)):
                    numeric_key = (key, name)
                    break
            if numeric_key:
                break
        if numeric_key:
            break
    if numeric_key is None:
        return None
    key, metric_name = numeric_key
    bounded = key in ("auc", "accuracy", "value")
    has_positive = any(
        isinstance(row, dict) and row.get("n_positive") is not None
        for levels in subgroups.values()
        if isinstance(levels, dict)
        for row in levels.values()
    )
    has_ci = any(
        isinstance(row, dict) and row.get("auc_ci_lower") is not None
        for levels in subgroups.values()
        if isinstance(levels, dict)
        for row in levels.values()
    )
    header = ["Subgroup", "Level", "n"]
    if has_positive:
        header.append("Positive cases")
    header.append(metric_name)
    if has_ci:
        header.append(metric_name + " 95\\% CI")
    body: list[list[str]] = []
    omitted = 0
    suppressed = 0
    cell_empty_reasons: dict[str, str] = {}
    metric_column = 3 + (1 if has_positive else 0)
    for variable in sorted(subgroups):
        levels = subgroups.get(variable)
        if not isinstance(levels, dict):
            continue
        variable_label = _readable_covariate(variable, labels)
        for level in sorted(levels):
            row = levels.get(level)
            if not isinstance(row, dict):
                continue
            if variable_label is None and not str(level).strip():
                omitted += 1
                continue
            # Phase 1h 4.1 small subgroups: an AUC needs >= 10 positive and
            # >= 10 negative cases in the subgroup; otherwise the cell is empty
            # with the suppressed_small_n reason and the note gives it.
            suppress = False
            if key == "auc":
                positives = row.get("n_positive")
                total = row.get("n")
                if isinstance(positives, (int, float)) and isinstance(total, (int, float)):
                    negatives = float(total) - float(positives)
                    suppress = (
                        float(positives) < AUC_MIN_CASES
                        or negatives < AUC_MIN_CASES
                    )
                elif row.get("estimable") is False:
                    suppress = True
            cells = [
                variable_label or "Subgroup",
                str(level).strip(),
                _apa_count(row.get("n")) or "--",
            ]
            if has_positive:
                cells.append(_apa_count(row.get("n_positive")) or "--")
            if suppress:
                suppressed += 1
                cells.append("--")
                cell_empty_reasons[
                    str(len(body)) + "," + str(metric_column)
                ] = "suppressed_small_n"
                if has_ci:
                    cells.append("--")
                    cell_empty_reasons[
                        str(len(body)) + "," + str(metric_column + 1)
                    ] = "suppressed_small_n"
            else:
                cells.append(_apa_number(row.get(key), bounded=bounded) or "--")
                if has_ci:
                    cells.append(
                        _apa_ci(
                            row.get("auc_ci_lower"),
                            row.get("auc_ci_upper"),
                            bounded=bounded,
                        )
                        or "--"
                    )
            body.append(cells)
    if not body:
        return None
    notes = [
        "AUC = area under the receiver operating characteristic curve; CI = confidence interval."
    ]
    if omitted:
        notes.append(f"{omitted} subgroup row(s) omitted because the registry has no readable label.")
    kinds = ["text", "text", "count"]
    if has_positive:
        kinds.append("count")
    kinds.append("proportion" if bounded else "estimate")
    interval_estimates: dict[int, int] = {}
    if has_ci:
        kinds.append("interval")
        interval_estimates[len(kinds) - 1] = len(kinds) - 2
    return {
        "caption": "Subgroup Performance",
        "header": header,
        "column_kinds": kinds,
        "interval_estimates": interval_estimates,
        "cell_empty_reasons": cell_empty_reasons,
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


def _build_balance(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    diagnostics = results.get("balance_diagnostics")
    if not isinstance(diagnostics, dict) or not diagnostics:
        return None
    chosen_name = None
    chosen: dict[str, Any] = {}
    for name in ("M2", "M3", "M4", "M1"):
        candidate = diagnostics.get(name)
        if isinstance(candidate, dict) and isinstance(candidate.get("pre_adjustment_smd"), dict):
            chosen_name, chosen = name, candidate
            break
    if not chosen:
        for name, candidate in diagnostics.items():
            if isinstance(candidate, dict) and isinstance(candidate.get("pre_adjustment_smd"), dict):
                chosen_name, chosen = name, candidate
                break
    if not chosen:
        return None
    pre = chosen.get("pre_adjustment_smd") or {}
    post = chosen.get("post_adjustment_smd") or {}
    keys = [key for key in pre if isinstance(pre.get(key), (int, float))]
    if not keys:
        return None
    rows_data: list[tuple[str, float, Any]] = []
    omitted = 0
    for key in keys:
        label = _readable_covariate(key, labels)
        if label is None:
            omitted += 1
            continue
        rows_data.append((label, abs(float(pre[key])), post.get(key)))
    if not rows_data:
        return None

    def family_of(label: str) -> str:
        return label.split(": ", 1)[0].lower()

    # Group rows by covariate family and repeat the family's full label only
    # on its first row (later rows are indented continuations): the 24-row
    # balance table then stays single-line per row and fits one page.
    rows_data.sort(key=lambda item: (family_of(item[0]), -item[1]))
    body: list[list[str]] = []
    cell_indent: dict[str, str] = {}
    current_family = ""
    for row_index, (label, pre_value, post_value) in enumerate(rows_data):
        prefix, separator, remainder = label.partition(": ")
        if separator and family_of(label) == current_family and remainder:
            shown = remainder
            cell_indent[str(row_index) + ",0"] = "indent"
        else:
            shown = label
            current_family = family_of(label)
        body.append(
            [
                shown,
                _apa_number(pre_value) or "--",
                _apa_number(abs(float(post_value))) if isinstance(post_value, (int, float)) else "--",
            ]
        )
    if not body:
        return None
    estimator = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    method = estimator.get(chosen_name) if isinstance(estimator.get(chosen_name), dict) else {}
    notes = [
        "SMD = standardized mean difference; values are absolute (|SMD|), before (pre) and "
        "after (post) adjustment.",
        "Rows are grouped by covariate family (a family's later rows are indented "
        "continuations of its first label) and ordered by the pre-adjustment |SMD| "
        "within a family; the dashed 0.1 balance threshold is marked in the Love plot.",
    ]
    if omitted:
        notes.append(f"{omitted} covariate(s) omitted because the registry has no readable label.")
    smd_max_pre = chosen.get("smd_max_pre")
    smd_max_post = chosen.get("smd_max_post")
    if smd_max_pre is not None:
        notes.append(f"Largest pre-adjustment |SMD| = {_apa_number(smd_max_pre)}.")
    if smd_max_post is not None:
        notes.append(f"Largest post-adjustment |SMD| = {_apa_number(smd_max_post)}.")
    if method.get("n_treated") is not None or method.get("n_control") is not None:
        # The fix trial (2026-11-10): the note printed the analysis key
        # ("... comparison units (M2).") where a reader-facing name belongs;
        # round 2's falsifier read it as a pipeline identifier. The method is
        # named by the same label its row has in the estimates table, and by
        # nothing when the registry has no name for it.
        method_label = _method_label(chosen_name, method.get("method_name"))
        named = (
            "" if _is_estimator_key(method_label) else " (" + method_label + ")"
        )
        notes.append(
            "Matched/weighted sample: "
            f"{format_count(method.get('n_treated')) or '--'} treated and "
            f"{format_count(method.get('n_control')) or '--'} comparison units{named}."
        )
    return {
        # Phase 1i section 4.3 I15/4.2 I23: the title describes the rows the
        # table prints.  Table 1 prints before/after |SMD| rows, not group
        # means, so it is a balance table and the caption says so.
        "caption": "Standardized Mean Differences Before and After Matching",
        # Compact headers leave the covariate column wide enough that 24 rows
        # stay on one page; the note names the adjustment comparison.  A long
        # header here made the table 1,089pt tall, i.e. clipped by the page.
        "header": ["Covariate", "Pre |SMD|", "Post |SMD|"],
        "column_kinds": ["text", "estimate", "estimate"],
        "empty_reason": "not_recorded",
        "cell_indent": cell_indent,
        "rows": body,
        "notes": notes,
    }


def _build_estimates(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    estimates = results.get("estimates")
    if not isinstance(estimates, dict) or not estimates:
        return None
    body: list[list[str]] = []
    for name in sorted(estimates, key=natural_key):
        row = estimates.get(name)
        if not isinstance(row, dict):
            continue
        estimate = _est_key(row)
        if estimate is None:
            continue
        # A row label is a method name, never the internal estimator id
        # ("M2") the analysis stores (section 3.4).
        label = _method_label(name, row.get("method_name"))
        body.append(
            [
                label,
                _apa_number(estimate) or "--",
                _apa_number(row.get("se")) or "--",
                _apa_ci(row.get("ci_lower"), row.get("ci_upper")) or "--",
                _apa_count(row.get("n_treated")) or "--",
                _apa_count(row.get("n_control")) or "--",
            ]
        )
    if not body:
        return None
    estimand = results.get("estimand")
    notes = []
    if estimand:
        notes.append(f"Target estimand: {estimand}.")
    if any(re.search(r"(?i)_additive$", str(name)) for name in estimates):
        # The fix trial (2026-11-10): this note printed the record key
        # ("the M1_additive sensitivity"), which identifier_in_display flagged
        # in every causal run of rounds 1 and 2 and round 2's falsifier read as
        # a pipeline identifier. The row is named as its label names it.
        notes.append(
            "The additive regression-adjustment row is a sensitivity analysis: its "
            "treatment coefficient is a variance-weighted average of arm-specific "
            "effects, not the target estimand, and it is not a headline estimate."
        )
    notes.append(
        "Point estimates, standard errors and 95% confidence intervals are reported as recorded "
        "by each estimator; the interval method is the one recorded for that row."
    )
    return {
        "caption": "Effect Estimates by Estimator",
        "header": ["Estimator", "Estimate", "SE", "95\\% CI", "n treated", "n control"],
        "column_kinds": ["text", "estimate", "se", "interval", "count", "count"],
        "interval_estimates": {3: 1},
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


def natural_key(text: Any) -> list[Any]:
    """Sort M1, M2, ..., M10 in numeric order."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text or ""))]


def _build_policy_values(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    m7 = estimates.get("M7") if isinstance(estimates.get("M7"), dict) else {}
    if not m7:
        return None
    learned = _est_key({"value": m7.get("policy_value")})
    treat_all = m7.get("value_treat_all")
    treat_none = m7.get("value_treat_none")
    if learned is None and treat_all is None and treat_none is None:
        return None
    rows: list[list[str]] = []
    if learned is not None:
        rows.append(["Learned rule", _apa_number(learned, bounded=True) or "--", "--"])
    constants = [value for value in (treat_all, treat_none) if isinstance(value, (int, float))]
    if treat_all is not None:
        rows.append(["Treat all", _apa_number(treat_all, bounded=True) or "--", "--"])
    if treat_none is not None:
        rows.append(["Treat none", _apa_number(treat_none, bounded=True) or "--", "--"])
    if constants:
        rows.append(
            ["Best constant rule", _apa_number(max(constants), bounded=True) or "--", "--"]
        )
    gain = m7.get("value_gain_vs_best_constant")
    gain_lo = m7.get("gain_ci_lower")
    gain_hi = m7.get("gain_ci_upper")
    gain_decimals = (
        4
        if any(
            isinstance(bound, (int, float))
            and not isinstance(bound, bool)
            and 0.0 < abs(float(bound)) < 0.0005
            for bound in (gain_lo, gain_hi)
        )
        else 3
    )
    gain_ci = _apa_ci(gain_lo, gain_hi, decimals=gain_decimals)
    has_gain = gain is not None or bool(gain_ci)
    if has_gain:
        rows.append(
            [
                "Value gain vs. best constant",
                _apa_number(gain, decimals=gain_decimals) or "--",
                gain_ci or "--",
            ]
        )
    if not rows:
        return None
    # The fix trial (2026-11-11): when M7 records no n of its own, the flow
    # record's evaluated n comes before the test split's. The cross-fitted
    # value is computed on every row of the evaluated sample, never on the
    # held-out split alone (ho_itr, round 94: the note said 3,686 and Figure 1
    # said 10,871).
    n_eval = _coalesce(
        m7.get("n_evaluated"), m7.get("n"), _flow_evaluated_count(results), data_report.get("n_test")
    )
    notes = [
        "Policy value is the estimated probability of the favourable outcome under each rule.",
    ]
    # A note may name a CI only when the table shows it: when no policy-value
    # interval was recorded the interval column is absent, and the note says so
    # instead of claiming the CIs (Phase 1h 4.1; ITR Table 2, J11).
    rule_ci_recorded = any(
        isinstance(m7.get(key), (int, float))
        for key in ("policy_value_ci_lower", "value_gain_ci_lower")
    )
    if rule_ci_recorded:
        notes.append("Confidence intervals are the recorded 95% intervals.")
    else:
        notes.append(
            "The analysis did not record confidence intervals for the policy "
            "values, so the interval column is printed only for the value gain."
        )
    if m7.get("n_folds") is not None:
        notes.append(f"Cross-fitting used {m7.get('n_folds')} folds.")
    if n_eval is not None:
        notes.append(f"Evaluation sample, n = {format_count(n_eval) or n_eval}.")
    # The value gain may be negative (an estimate), while the policy values
    # are probabilities; the kind is per cell, so the domain check is right.
    cell_kinds: dict[str, str] = {}
    if has_gain:
        cell_kinds[str(len(rows) - 1) + ",1"] = "estimate"
    return {
        "caption": "Policy Values and Value Gain" if has_gain else "Policy Values by Rule",
        "header": ["Policy", "Estimated policy value", "95\\% CI"],
        "column_kinds": ["text", "proportion", "interval"],
        "cell_kinds": cell_kinds,
        "interval_estimates": {2: 1},
        "empty_reason": "not_recorded",
        "rows": rows,
        "notes": notes,
    }


def _flow_evaluated_count(results: dict[str, Any]) -> Optional[int]:
    """results.participant_flow.stages.evaluated.n when it is a positive whole number."""
    flow = results.get("participant_flow") if isinstance(results, dict) else None
    stages = flow.get("stages") if isinstance(flow, dict) else None
    evaluated = stages.get("evaluated") if isinstance(stages, dict) else None
    if not isinstance(evaluated, dict) or evaluated.get("applicable") is False:
        return None
    count = evaluated.get("n")
    if isinstance(count, bool) or not isinstance(count, (int, float)):
        return None
    if count <= 0 or float(count) != int(count):
        return None
    return int(count)


def _subgroup_rows_left_out(
    m7: Mapping[str, Any], printed: Mapping[str, list], cut_rows: int
) -> list[str]:
    """Note sentences for the subgroup table: students in no row, intervals cut.

    Dev round 96 (run 6): the released table printed four upper interval ends
    as 1.000 and rows that hold 9,871 of the evaluation's 10,535 students, and
    the paper said neither. Both facts were in the helper's record only.

    Written only when the rows are the policy-value helper's own (the
    contract's source mark): the contract then sets estimates.M7.n to the
    number of students that call was given, whenever the call records it,
    which the helper always does. The sentence says "computed on", not "the
    evaluation sample": the policy-values table takes that name's n from
    another key when the analysis code records one. For each attribute whose printed rows
    all carry a whole-number n that add up to less than that number, the
    difference is said. An attribute whose rows add up to more is left alone:
    the rows are not what the mark says. The count of cut intervals comes from
    the contract's own list of the helper's cut levels.
    """
    try:
        from src.itr_contract import HELPER_SUBGROUP_SOURCE
    except ImportError:  # pragma: no cover - the contract always ships
        return []
    if m7.get("subgroup_value_parity_source") != HELPER_SUBGROUP_SOURCE:
        return []
    sentences: list[str] = []
    total = m7.get("n")
    if isinstance(total, int) and not isinstance(total, bool) and total > 0:
        parts: list[str] = []
        for label in sorted(printed):
            counts = printed[label]
            if not counts or not all(
                isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in counts
            ):
                continue
            left_out = total - sum(counts)
            if left_out > 0:
                parts.append(
                    (format_count(left_out) or str(left_out))
                    + ("" if parts else " of them")
                    + (" is" if left_out == 1 else " are")
                    + " in no row of " + label
                )
        if parts:
            joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
            sentences.append(
                "The policy values were computed on "
                + (format_count(total) or str(total)) + " students; " + joined + "."
            )
    if isinstance(cut_rows, int) and cut_rows > 0:
        sentences.append(
            ("For one row" if cut_rows == 1 else "For " + str(cut_rows) + " rows")
            + ", an interval end that fell outside the range from 0 to 1 is "
            "printed at that limit."
        )
    return sentences


def _build_subgroup_values(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    m7 = estimates.get("M7") if isinstance(estimates.get("M7"), dict) else {}
    parity = m7.get("subgroup_value_parity")
    if not isinstance(parity, dict) or not parity:
        return None
    body: list[list[str]] = []
    omitted = 0
    has_ci = False
    # The fix trial, after run 6: what the rows leave out is said under the
    # table. Counted only for rows that are printed, and only when the rows
    # are the policy-value helper's own (then estimates.M7.n is the number of
    # students that evaluation was given, and each student is in at most one
    # row of an attribute).
    printed: dict[str, list[Any]] = {}
    cut_levels = m7.get("subgroup_value_parity_interval_cut")
    cut_rows = 0
    for variable in sorted(parity):
        levels = parity.get(variable)
        if not isinstance(levels, dict):
            continue
        variable_label = _readable_covariate(variable, labels)
        for level in sorted(levels):
            row = levels.get(level)
            if not isinstance(row, dict):
                continue
            if variable_label is None:
                omitted += 1
                continue
            if isinstance(row.get("ci_lower"), (int, float)):
                has_ci = True
            printed.setdefault(variable_label, []).append(row.get("n"))
            if (
                isinstance(cut_levels, dict)
                and isinstance(cut_levels.get(variable), list)
                and level in cut_levels[variable]
            ):
                cut_rows += 1
            body.append(
                [
                    variable_label,
                    str(level).strip(),
                    _apa_count(row.get("n")) or "--",
                    _apa_count(row.get("n_positive")) or "--",
                    _apa_number(row.get("policy_value"), bounded=True) or "--",
                    _apa_ci(row.get("ci_lower"), row.get("ci_upper"), bounded=True)
                    or "--",
                ]
            )
    if not body:
        return None
    # Phase 1h 4.1: the table prints policy values by subgroup, not value
    # differences, so the title says policy values (ITR Table 3, J11); the
    # interval is named only when an interval column is printed.
    caption = "Subgroup Policy Values"
    notes = [
        "Policy values are subgroup-specific estimated probabilities of the "
        "favourable outcome under the learned rule.",
    ]
    if has_ci:
        caption += " With 95\\% Confidence Intervals"
        notes.append("The interval is the recorded 95% confidence interval.")
    else:
        notes.append(
            "The analysis did not record subgroup confidence intervals, so no "
            "interval column is printed."
        )
    if omitted:
        notes.append(f"{omitted} subgroup row(s) omitted because the registry has no readable label.")
    notes.extend(_subgroup_rows_left_out(m7, printed, cut_rows if has_ci else 0))
    # The fix trial (2026-11-13, after run 8). The policy-value helper names a
    # level by the analysis frame's column, so a frame coded 0 to 8 gives rows
    # named 0 to 8 (dev round 98, ho_itr_apmath_college). The frame's record
    # holds no label for a code, and the table says so: a reader, and the
    # Writer, must not take a code for a group's name.
    try:
        from src.itr_contract import HELPER_SUBGROUP_SOURCE as helper_source
    except Exception:  # noqa: BLE001 - the note is advisory; the table still stands
        helper_source = None
    if helper_source and m7.get("subgroup_value_parity_source") == helper_source and any(
        re.fullmatch(r"-?\d+", row[1]) for row in body
    ):
        notes.append(
            "A row named by a number is named by the analysis frame's own code for "
            "that level; the frame's record gives no label for the codes, and they "
            "need not be the codebook's codes."
        )
    return {
        "caption": caption,
        "header": ["Subgroup", "Level", "n", "Positive cases", "Policy value", "95\\% CI"],
        "column_kinds": ["text", "text", "count", "count", "proportion", "interval"],
        "interval_estimates": {5: 4},
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


def _measurement(results: dict[str, Any]) -> dict[str, Any]:
    payload = results.get("measurement_results")
    return payload if isinstance(payload, dict) else {}


#: Reader-facing wording for the measurement blocks the psychometric battery
#: records when the Analyst did not label them.  The round-1 fresh invariance
#: cell had no block label, so its Table 3 printed the raw result key
#: "P3_cfa_one_factor" (an identifier in a reader-facing display and a
#: table_text_mismatch once LaTeX escaped the underscores).  Phase 1h 4.1/J11:
#: a table row label is real words, never a result key.
_BLOCK_SUFFIX_LABELS: dict[str, str] = {
    "numeric_sensitivity": "MLR numeric-scored sensitivity (not primary)",
    "one_factor": "One-factor alternative (WLSMV)",
}


def _fit_model_label(name: str, block: dict[str, Any]) -> str:
    """A reader-facing label for one fitted model block."""
    active_gen = registry_resolver.active() is not None
    est_up = str(block.get("estimator") or "").strip().upper()
    recorded = block.get("label")
    if isinstance(recorded, str) and recorded.strip():
        lbl = recorded.strip()
        if active_gen and est_up == "ML" and lbl.startswith("MLR "):
            return "ML " + lbl[4:]
        return lbl
    if name == "P3_cfa":
        if est_up in {"MLR", "ML"}:
            return f"Confirmatory factor analysis ({est_up})"
    if name in _MODEL_LABELS:
        return _MODEL_LABELS[name]
    # A block is <known block>_<suffix> (P3_cfa_numeric_sensitivity,
    # P3_cfa_one_factor); the suffix gets its reader wording, never the raw
    # result key.
    for known_name in sorted(_MODEL_LABELS, key=len, reverse=True):
        if not name.startswith(known_name + "_"):
            continue
        suffix = name[len(known_name) + 1 :]
        if active_gen and suffix == "numeric_sensitivity" and est_up == "ML":
            return "ML numeric-scored sensitivity (not primary)"
        wording = _BLOCK_SUFFIX_LABELS.get(suffix)
        if wording:
            return wording
        return _MODEL_LABELS[known_name] + " (" + suffix.replace("_", " ") + ")"
    return _model_display(name)


def _build_fit(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    measurement = _measurement(results)
    body: list[list[str]] = []
    rmsea_ci_recorded = False
    for name in sorted(measurement, key=natural_key):
        block = measurement.get(name)
        if not isinstance(block, dict):
            continue
        fit = block.get("fit")
        if not isinstance(fit, dict):
            continue
        # The analysis records a sensitivity model next to the primary one;
        # the block carries its own reader-facing label ("MLR numeric-scored
        # sensitivity (not primary)").  A raw result key never reaches a row
        # label (I20: the released Table 2 printed P3_cfa_numeric_sensitivity).
        label = _fit_model_label(name, block)
        rmsea_ci = _apa_ci(fit.get("rmsea_ci_lower"), fit.get("rmsea_ci_upper"))
        if rmsea_ci:
            rmsea_ci_recorded = True
        body.append(
            [
                label,
                _apa_number(fit.get("chisq"), decimals=2) or "--",
                _apa_count(fit.get("df")) or "--",
                _apa_number(fit.get("cfi"), bounded=True) or "--",
                _apa_number(fit.get("tli"), bounded=True) or "--",
                _apa_number(fit.get("rmsea"), bounded=True) or "--",
                rmsea_ci or "--",
                _apa_number(fit.get("srmr"), bounded=True) or "--",
            ]
        )
    if not body:
        return None
    notes = [
        "CFI = comparative fit index; TLI = Tucker-Lewis index; RMSEA = root mean square error "
        "of approximation; SRMR = standardized root mean square residual.",
    ]
    if rmsea_ci_recorded:
        notes.append("RMSEA 95% confidence intervals are shown where the analysis recorded them.")
    else:
        # An empty column is dropped, not rendered (I20: the released Table 2
        # printed a column of dashes), and the note says why it is absent.
        notes.append(
            "The analysis did not record RMSEA confidence intervals, so the "
            "interval column is omitted."
        )
    return {
        "caption": "Model Fit Statistics",
        "header": ["Model", "Chi-square", "df", "CFI", "TLI", "RMSEA", "RMSEA 95\\% CI", "SRMR"],
        "column_kinds": [
            "label",
            "nonnegative",
            "count",
            "proportion",
            "proportion",
            "proportion",
            "interval",
            "proportion",
        ],
        "interval_estimates": {6: 5},
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


def _build_loadings(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    measurement = _measurement(results)
    rows_raw: list[dict[str, Any]] = []
    cfa = measurement.get("P3_cfa")
    if isinstance(cfa, dict) and isinstance(cfa.get("loadings"), list) and cfa["loadings"]:
        for row in cfa["loadings"]:
            if isinstance(row, dict):
                rows_raw.append(
                    {
                        "item": row.get("item"),
                        "factor": row.get("factor"),
                        "loading": row.get("est_std"),
                        "se": row.get("se"),
                    }
                )
    if not rows_raw:
        return None
    active_reg = registry_resolver.active()
    distinct_factors = {
        str(r.get("factor") or "").strip()
        for r in rows_raw
        if str(r.get("factor") or "").strip()
    }
    reg_banks = (
        (active_reg.content().get("item_banks") or {})
        if active_reg is not None
        else {}
    )
    body: list[list[str]] = []
    for index, row in enumerate(rows_raw):
        item_label = (
            _readable_covariate(row.get("item"), labels)
            or str(row.get("item") or "").strip()
            or f"Item {index + 1}"
        )
        factor_cell = str(row.get("factor") or "").strip() or "--"
        if (
            active_reg is not None
            and factor_cell != "--"
            and re.fullmatch(r"[A-Z][A-Z0-9_]{1,}", factor_cell)
        ):
            scale_nm = str((data_report or {}).get("scale_name") or "").strip()
            if len(distinct_factors) == 1 and scale_nm:
                factor_cell = scale_nm
            elif len(distinct_factors) == 1 and isinstance(reg_banks, Mapping) and len(reg_banks) == 1:
                only_bank = next(iter(reg_banks.values()))
                only_lbl = (
                    (only_bank.get("display_name") or only_bank.get("scale_name"))
                    if isinstance(only_bank, Mapping)
                    else None
                )
                if only_lbl:
                    factor_cell = str(only_lbl).strip()
                else:
                    factor_cell = _humanize_identifier(factor_cell)
            elif isinstance(reg_banks, Mapping) and factor_cell.lower() in reg_banks:
                matched_b = reg_banks[factor_cell.lower()]
                matched_lbl = (
                    (matched_b.get("display_name") or matched_b.get("scale_name"))
                    if isinstance(matched_b, Mapping)
                    else None
                )
                if matched_lbl:
                    factor_cell = str(matched_lbl).strip()
                else:
                    factor_cell = _humanize_identifier(factor_cell)
            else:
                factor_cell = _humanize_identifier(factor_cell)
        body.append(
            [
                item_label,
                factor_cell,
                _apa_number(row.get("loading"), bounded=True) or "--",
                _apa_number(row.get("se")) or "--",
            ]
        )
    notes = [
        "Loadings are standardized; SE = standard error. Items are labelled from the registry; "
        "where the registry has no label they are numbered in scale order."
    ]
    ctt = measurement.get("P1_ctt") if isinstance(measurement.get("P1_ctt"), dict) else {}
    omega = measurement.get("P2_omega") if isinstance(measurement.get("P2_omega"), dict) else {}
    reliability: list[str] = []
    if ctt.get("cronbach_alpha") is not None:
        reliability.append(
            "Cronbach's alpha = "
            + str(_apa_number(ctt.get("cronbach_alpha"), bounded=True))
        )
    if omega.get("omega_total") is not None:
        reliability.append(
            "McDonald's omega (total) = "
            + str(_apa_number(omega.get("omega_total"), bounded=True))
        )
    elif isinstance(omega.get("omega_by_factor"), dict) and omega.get("omega_by_factor"):
        for factor, value in omega["omega_by_factor"].items():
            coefficient = _apa_number(value, bounded=True)
            if coefficient is not None:
                reliability.append(
                    "McDonald's omega for "
                    + _humanize_identifier(str(factor)).lower()
                    + " = "
                    + str(coefficient)
                )
    # Phase 1h 4.1: a title may name reliability only when the table shows it,
    # so the coefficients are printed in a summary row inside the table; the
    # note then explains only the missing interval (an absence, not a claim).
    summary_rows: list[str] = []
    caption = "Standardized Loadings"
    if reliability:
        caption = "Standardized Loadings and Reliability"
        summary_rows.append("; ".join(reliability) + ".")
        notes.append(
            "Confidence intervals for the reliability coefficients were not "
            "recorded by the analysis."
        )
    return {
        "caption": caption,
        "header": ["Item", "Factor", "Standardized loading", "SE"],
        "column_kinds": ["text", "text", "estimate", "se"],
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
        "summary_rows": summary_rows,
    }


def _ctt_item_blocks(
    ctt: dict[str, Any],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """(factor label, item rows) blocks, flat or per factor (I35).

    The single-factor analyses record measurement_results.P1_ctt.items; the
    two-factor analyses record the same statistics under one key per factor
    (P1_ctt.ID / P1_ctt.INT).  The released ho_psy_interest_r1 could not build
    its item table because the builder only read the flat path.
    """
    flat = ctt.get("items")
    if isinstance(flat, list) and flat:
        return [("", [row for row in flat if isinstance(row, dict)])]
    blocks: list[tuple[str, list[dict[str, Any]]]] = []
    for factor in sorted(ctt, key=natural_key):
        block = ctt.get(factor)
        if not isinstance(block, dict):
            continue
        items = block.get("items")
        if isinstance(items, list) and items:
            blocks.append(
                (str(factor), [row for row in items if isinstance(row, dict)])
            )
    return blocks


def _recorded_category_value(value: Any) -> tuple[Optional[float], bool]:
    """(recorded amount, whether it is a raw count) for one category value.

    The analysis records a category in three shapes: a bare percentage or
    proportion (the 1e/1f shape), a {count, pct, label} record (the Phase 1g
    psychometric shape J2), or a {count} record only.  A record's "pct" is a
    percentage, "count" a raw frequency; a record with only counts is summed
    and divided by the total by the caller.
    """
    if isinstance(value, bool) or value is None:
        return None, False
    if isinstance(value, (int, float)):
        return float(value), False
    if not isinstance(value, dict):
        return None, False
    for key in ("pct", "percentage", "percent"):
        recorded = value.get(key)
        if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
            return float(recorded), False
    for key in ("proportion", "fraction", "share", "percentage_fraction"):
        recorded = value.get(key)
        if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
            return float(recorded), False
    count = value.get("count", value.get("n", value.get("frequency")))
    if isinstance(count, (int, float)) and not isinstance(count, bool):
        return float(count), True
    return None, False


def _distribution_percentages(
    row: dict[str, Any],
) -> list[float]:
    """The recorded response distribution, as percentages in category order.

    The analysis records proportions for some runs and percentages for others
    (I20: "Response distribution (%)" printed ".5, .2, .2, .0" because the
    recorded proportions were formatted raw).  A distribution whose categories
    sum to about one is a proportion vector and is multiplied by 100 here.

    Phase 1h J2: the psychometric runs record each category as a
    {count, pct, label} record (CAL's results.json row).  The percentages are
    read from the record's "pct"; a distribution that recorded only counts is
    converted to percentages on its own total.  Records and bare numbers may
    be mixed; categories stay in recorded-key order.
    """
    distribution = (
        row.get("response_distribution")
        or row.get("frequencies")
        or row.get("percentages")
        or row.get("response_percentages")
    )
    pairs: list[tuple[str, float, bool]] = []
    if isinstance(distribution, dict):
        for key, value in distribution.items():
            recorded, is_count = _recorded_category_value(value)
            if recorded is not None:
                pairs.append((str(key), recorded, is_count))
    elif isinstance(distribution, list):
        for index, value in enumerate(distribution):
            recorded, is_count = _recorded_category_value(value)
            if recorded is not None:
                pairs.append((str(index), recorded, is_count))
    if not pairs:
        return []

    def _order(key: str) -> tuple[int, Any]:
        try:
            return (0, float(key))
        except ValueError:
            return (1, key)

    pairs.sort(key=lambda pair: _order(pair[0]))
    values = [value for _key, value, _is_count in pairs]
    if all(is_count for _key, _value, is_count in pairs):
        total = sum(values)
        return [100.0 * value / total for value in values] if total > 0 else []
    total = sum(values)
    if total <= 1.5:  # a proportion vector recorded as fractions
        values = [value * 100.0 for value in values]
    return values


def _item_missing_percent(
    results: dict[str, Any],
    ctt: dict[str, Any],
    item: str,
    row: dict[str, Any],
) -> Optional[float]:
    """The item's missing percentage, on the same denominator as its n.

    I20: the released build divided the pairwise item n_used by the
    listwise-complete n_complete (18,472) instead of the analysed n_persons
    (19,125), so every missing percentage was negative.  Prefer the recorded
    results.items_missingness, then the recorded n_used over n_persons.
    """
    recorded = results.get("items_missingness")
    if isinstance(recorded, dict):
        value = recorded.get(item)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    n_used = row.get("n_used")
    n_persons = ctt.get("n_persons")
    if (
        isinstance(n_used, (int, float))
        and isinstance(n_persons, (int, float))
        and n_persons > 0
    ):
        return 100.0 * (1.0 - float(n_used) / float(n_persons))
    return None


def _build_items(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    measurement = _measurement(results)
    ctt = measurement.get("P1_ctt") if isinstance(measurement.get("P1_ctt"), dict) else {}
    blocks = _ctt_item_blocks(ctt)
    if not blocks:
        return None
    banks = item_bank_map(None, data_report)
    per_factor = any(factor for factor, _items in blocks)
    body: list[list[str]] = []
    distribution_recorded = False
    any_missing = False
    for factor, items in blocks:
        factor_label = ""
        if per_factor:
            bank_display = ""
            for row in items:
                info = banks.get(str(row.get("item") or ""))
                if info and info.get("bank_display"):
                    bank_display = info["bank_display"]
                    break
            factor_label = bank_display or _humanize_identifier(factor)
        for row in items:
            item = str(row.get("item") or "").strip()
            # The registry item bank's short wording, never "Item N" (3.6).
            info = banks.get(item) or {}
            item_label = (
                labels.get(item)
                or (info.get("label") if isinstance(info.get("label"), str) else "")
                or item
            )
            percentages = _distribution_percentages(row)
            distribution_text = "--"
            if percentages:
                distribution_recorded = True
                distribution_text = ", ".join(
                    _apa_number(value, decimals=1) or "--" for value in percentages
                )
            missing = _item_missing_percent(results, ctt, item, row)
            if missing is not None:
                any_missing = True
            cells = [item_label]
            if per_factor:
                cells.append(factor_label)
            cells.extend(
                [
                    distribution_text,
                    _apa_number(row.get("mean"), decimals=2) or "--",
                    _apa_number(row.get("sd"), decimals=2) or "--",
                    _apa_number(missing, decimals=2) if missing is not None else "--",
                ]
            )
            body.append(cells)
    if not body:
        return None
    if not distribution_recorded:
        return None
    header = ["Item"]
    kinds = ["text"]
    if per_factor:
        header.append("Factor")
        kinds.append("text")
    header.extend(
        ["Response distribution (\\%)", "Mean", "SD", "Missing (\\%)"]
    )
    kinds.extend(["percentage_list", "estimate", "sd", "percentage"])
    from src import registry_resolver as _rr_tab_items

    first_note = (
        "Response distribution gives the recorded percentage in each response category, ordered "
        "from the lowest to the highest response code; mean and SD are on the item's original "
        "response scale."
    )
    if _rr_tab_items.active() is not None:
        rc_dr = data_report.get("reverse_coding") if isinstance(data_report, Mapping) else None
        rc_items = rc_dr.get("items") if isinstance(rc_dr, Mapping) else None
        rev_app = data_report.get("reversed_applied") if isinstance(data_report, Mapping) else None
        rc_chk = results.get("reverse_coding_check") if isinstance(results, Mapping) else None
        has_rev_applied = bool(
            (
                isinstance(rc_dr, Mapping)
                and rc_dr.get("state") == "reversed"
                and isinstance(rc_items, Mapping)
                and any(isinstance(v, Mapping) and v.get("state") == "reversed" for v in rc_items.values())
            )
            or (isinstance(rev_app, list) and len(rev_app) > 0)
            or (
                isinstance(rc_chk, Mapping)
                and rc_chk.get("ok") is not False
                and isinstance(rc_chk.get("reverse_items"), list)
                and len(rc_chk["reverse_items"]) > 0
            )
        )
        if has_rev_applied:
            first_note = (
                "Response distribution gives the recorded percentage in each response category, "
                "ordered from the lowest to the highest analytic response code (with negatively "
                "worded items reverse-coded prior to analysis); mean and SD are on this aligned "
                "response scale."
            )
    notes = [
        first_note,
        "Missing (%) is the percentage of the analysed sample with a missing response on that "
        "item, computed on the item's own denominator.",
    ]
    if not any_missing:
        notes.append(
            "The analysis recorded no item-level missingness, so the Missing (%) column is omitted."
        )
    return {
        "caption": "Item Descriptions and Response Distributions",
        "header": header,
        "column_kinds": kinds,
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


def _build_dif(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    """DIF table with one row per item and one column block per grouping.

    The released layout (one row per item x grouping variable) wrapped into 14
    tall rows at the page width and no longer fit a page once the columns were
    constrained (section 3.1: a table that does not fit gets its columns split
    into panels).  Each grouping variable becomes a three-column block to the
    right of the item label, so the table is 7 rows instead of 14 and both
    dimensions fit.
    """
    measurement = _measurement(results)
    dif = measurement.get("P5_dif")
    if not isinstance(dif, dict) or not dif:
        return None
    groupings: list[tuple[str, list[dict[str, Any]]]] = []
    for grouping in sorted(dif):
        block = dif.get(grouping)
        if not isinstance(block, dict):
            continue
        items = block.get("items")
        if not isinstance(items, list) or not items:
            continue
        groupings.append(
            (str(grouping), [row for row in items if isinstance(row, dict)])
        )
    if not groupings:
        return None
    n_rows = max(len(items) for _grouping, items in groupings)
    rows_by_item: list[list[str]] = []
    for index in range(n_rows):
        row: list[str] = []
        for _grouping, items in groupings:
            label = ""
            if index < len(items):
                label = (
                    _readable_covariate(items[index].get("item"), labels)
                    or str(items[index].get("item") or "").strip()
                    or ""
                )
            row.append(label)
        rows_by_item.append(row if any(row) else [])
    header = ["Item"]
    kinds = ["text"]
    spanners: list[dict[str, Any]] = []
    start = 1
    for grouping, _items in groupings:
        # Each grouping variable is one column block; a spanner names the block
        # above its compact repeated headers (Phase 1h 4.1, INV Table 5).
        grouping_label = _readable_covariate(grouping, labels) or "Grouping variable"
        header.extend(["Delta R2", "p", "Flag"])
        kinds.extend(["estimate", "pvalue", "text"])
        spanners.append({"start": start, "span": 3, "label": grouping_label})
        start += 3
    body: list[list[str]] = []
    for index in range(n_rows):
        row_labels = rows_by_item[index] if index < len(rows_by_item) else []
        item_label = row_labels[0] if row_labels else ""
        line = [item_label]
        for grouping, items in groupings:
            row = items[index] if index < len(items) else {}
            if not isinstance(row, dict):
                row = {}
            flagged = row.get("flagged")
            line.extend(
                [
                    _apa_number(row.get("delta_pseudo_r2"), decimals=4, bounded=True)
                    or "--",
                    _apa_p(row.get("p_overall")) or "--",
                    "Yes" if flagged is True else ("No" if flagged is False else "--"),
                ]
            )
        body.append(line)
    if not body:
        return None
    notes = [
        "DIF = differential item functioning; the effect size is McFadden's "
        "delta pseudo-R2 (a bounded effect size)."
    ]
    # Each grouping's block is named by its spanner above the columns, so the
    # note no longer describes block order in prose; the flag rule is the one
    # recorded by the analysis, in prose rather than rule code (4.1).
    for grouping, _items in groupings:
        block = dif.get(grouping)
        if isinstance(block, dict) and block.get("flag_rule"):
            rule = _prose_rule(block.get("flag_rule"))
            if rule:
                notes.append(rule)
            break
    return {
        "caption": "Differential Item Functioning by Item",
        "header": header,
        "column_kinds": kinds,
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
        "spanners": spanners,
    }


_INVARIANCE_STEP_ORDER = ("configural", "metric", "scalar", "strict", "partial")


def _invariance_step_order(name: str) -> tuple[int, str]:
    return (
        _INVARIANCE_STEP_ORDER.index(name)
        if name in _INVARIANCE_STEP_ORDER
        else len(_INVARIANCE_STEP_ORDER),
        str(name),
    )


def _build_invariance(
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: Mapping[str, str],
    family: str,
) -> Optional[dict[str, Any]]:
    """Invariance ladder table, in the shape invariance_ladder.R really returns.

    measurement_results.P6_invariance.<group> = {
        steps: {configural|metric|scalar: {fit, converged, status, delta_cfi,
                                            delta_rmsea, holds}},
        highest_level_held, stopped_at, decision_rule }
    Delta values exist only from the metric step onward; the configural row is
    the reference and its deltas are printed as -- (not invented).
    """
    measurement = _measurement(results)
    invariance = measurement.get("P6_invariance")
    if not isinstance(invariance, dict) or not invariance:
        return None
    body: list[list[str]] = []
    cell_empty_reasons: dict[str, str] = {}
    decision_notes: list[str] = []
    any_unconverged = False
    for grouping in sorted(invariance):
        block = invariance.get(grouping)
        if not isinstance(block, dict) or block.get("error"):
            continue
        grouping_label = _readable_covariate(grouping, labels) or "Grouping variable"
        steps = block.get("steps")
        step_items: list[tuple[str, dict[str, Any]]] = []
        if isinstance(steps, dict):
            for name in sorted(steps, key=_invariance_step_order):
                row = steps[name]
                if isinstance(row, dict):
                    step_items.append((str(name), row))
        elif isinstance(steps, list):
            for row in steps:
                if isinstance(row, dict):
                    step_items.append((str(row.get("step") or row.get("model") or "--"), row))
        if not step_items and any(key in block for key in ("delta_cfi", "delta_rmsea")):
            step_items = [("overall", block)]
        for name, row in step_items:
            fit = row.get("fit") if isinstance(row.get("fit"), dict) else {}
            converged = row.get("converged")
            if converged is False:
                any_unconverged = True
            holds = row.get("holds")
            if name == "configural":
                holds_text = "Reference"
            elif holds is True:
                holds_text = "Yes"
            elif holds is False:
                holds_text = "No"
            else:
                holds_text = "--"
            active_gen_inv = registry_resolver.active() is not None

            def _inv_delta(raw_d: Any) -> Optional[str]:
                if (
                    active_gen_inv
                    and isinstance(raw_d, (int, float))
                    and not isinstance(raw_d, bool)
                    and 0.0 < abs(float(raw_d)) < 0.0005
                ):
                    for dec in (4, 5, 6):
                        cand = _apa_number(raw_d, decimals=dec, bounded=True)
                        if cand is not None:
                            plain_num = cand.replace("\\ensuremath{-}", "-").strip()
                            try:
                                if float(plain_num) != 0.0:
                                    return cand
                            except ValueError:
                                pass
                    return _apa_number(raw_d, decimals=4, bounded=True)
                return _apa_number(raw_d, bounded=True)

            delta_cfi_text = _inv_delta(row.get("delta_cfi"))
            delta_rmsea_text = _inv_delta(row.get("delta_rmsea"))
            row_index = str(len(body))
            if delta_cfi_text is None:
                cell_empty_reasons[row_index + ",6"] = (
                    "not_applicable" if name == "configural" else "not_recorded"
                )
            if delta_rmsea_text is None:
                cell_empty_reasons[row_index + ",7"] = (
                    "not_applicable" if name == "configural" else "not_recorded"
                )
            body.append(
                [
                    grouping_label,
                    name,
                    _apa_number(fit.get("chisq"), decimals=2) or "--",
                    _apa_count(fit.get("df")) or "--",
                    _apa_number(fit.get("cfi"), bounded=True) or "--",
                    _apa_number(fit.get("rmsea"), bounded=True) or "--",
                    delta_cfi_text or "--",
                    delta_rmsea_text or "--",
                    holds_text,
                ]
            )
        held = block.get("highest_level_held")
        stopped = block.get("stopped_at")
        clauses: list[str] = []
        if held is not None:
            clauses.append("the highest level held was " + str(held))
        if stopped is not None:
            clauses.append("the ladder stopped at " + str(stopped))
        if clauses:
            decision_notes.append(
                "For " + grouping_label + ", " + "; ".join(clauses) + "."
            )
        rule = block.get("decision_rule")
        if isinstance(rule, str) and rule.strip():
            prose_rule = _prose_rule(rule)
            if prose_rule and prose_rule not in decision_notes:
                decision_notes.append(prose_rule)
    if not body:
        return None
    notes = [
        "CFI = comparative fit index; RMSEA = root mean square error of "
        "approximation. Delta values compare each step with the previous step "
        "and are reported from the metric step onward; a dash marks the "
        "configural reference row or a value the ladder did not produce.",
    ]
    notes.extend(decision_notes)
    if any_unconverged:
        notes.append("At least one ladder step did not converge; its fit values are shown as recorded.")
    return {
        "caption": "Measurement Invariance Tests by Grouping Variable",
        "header": [
            "Grouping variable",
            "Step",
            "Chi-square",
            "df",
            "CFI",
            "RMSEA",
            "Delta CFI",
            "Delta RMSEA",
            "Holds",
        ],
        "column_kinds": [
            "text",
            "text",
            "nonnegative",
            "count",
            "proportion",
            "proportion",
            "estimate",
            "estimate",
            "text",
        ],
        "cell_empty_reasons": cell_empty_reasons,
        "empty_reason": "not_recorded",
        "rows": body,
        "notes": notes,
    }


_APA_TABLE_BUILDERS = {
    "pred_tab1_sample": _build_sample_table,
    "pred_tab2_model_performance": _build_prediction_performance,
    "pred_tab3_increment": _build_increment,
    "pred_tab4_subgroup": _build_subgroup,
    "cau_tab1_balance": _build_balance,
    "cau_tab2_estimates": _build_estimates,
    "itr_tab1_sample": _build_sample_table,
    "itr_tab2_policy_values": _build_policy_values,
    "itr_tab3_subgroups": _build_subgroup_values,
    "psy_tab0_invariance": _build_invariance,
    "psy_tab1_items": _build_items,
    "psy_tab2_fit": _build_fit,
    "psy_tab3_loadings": _build_loadings,
    "psy_tab4_dif": _build_dif,
}

_FAMILY_BY_TASK_TYPE = {
    "prediction": "prediction",
    "causal_soo": "causal",
    "causal_itr": "itr",
    "causal_did": "causal",
    "psychometrics": "psychometric",
    "psychometric": "psychometric",
}


def _spec_family(spec: Optional[dict[str, Any]]) -> str:
    spec = spec if isinstance(spec, dict) else {}
    task_type = str(spec.get("task_type") or "").strip().lower()
    return _FAMILY_BY_TASK_TYPE.get(task_type, "")


def _required_table_ids(spec: Optional[dict[str, Any]]) -> list[str]:
    try:
        from .figure_contract import required_displays_for
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            from figure_contract import required_displays_for  # type: ignore[no-redef]
        except ImportError:
            return list(APA_TABLE_IDS)
    entries = required_displays_for(spec)
    return [entry["id"] for entry in entries if entry.get("kind") == "table" and entry.get("required", True)]


def _table_title(spec: Optional[dict[str, Any]], display_id: str) -> str:
    try:
        from .figure_contract import required_displays_for
    except ImportError:  # pragma: no cover
        return display_id.replace("_", " ").title()
    for entry in required_displays_for(spec):
        if entry["id"] == display_id:
            return str(entry.get("title") or display_id.replace("_", " ").title())
    return display_id.replace("_", " ").title()


def _items_unavailable_reason(results: dict[str, Any]) -> str:
    """The honest reason the item table cannot be filled (Phase 1h J2).

    The Phase 1g reason said the run "records no response distribution", which
    was false for CAL: the distribution was recorded as {count, pct, label}
    records the builder could not read.  Name what is actually missing: the
    P1_ctt container, its item rows, or a readable distribution on those rows.
    """
    measurement = _measurement(results)
    ctt = measurement.get("P1_ctt")
    if not isinstance(ctt, dict):
        return "measurement_results.P1_ctt is absent from results.json"
    blocks = _ctt_item_blocks(ctt)
    if not blocks:
        return (
            "measurement_results.P1_ctt records no item rows (expected "
            "measurement_results.P1_ctt.items or P1_ctt.<factor>.items)"
        )
    unreadable: list[str] = []
    for _factor, items in blocks:
        for row in items:
            if _distribution_percentages(row):
                return "measurement_results.P1_ctt records an item response distribution"
            unreadable.append(str(row.get("item") or "an item"))
    shown = ", ".join(unreadable[:3])
    more = "" if len(unreadable) <= 3 else " and " + str(len(unreadable) - 3) + " more"
    return (
        "measurement_results.P1_ctt.items holds item rows but no row records a "
        f"readable response distribution (first: {shown}{more}); expected a "
        "numeric percentage/proportion per category or a {count, pct, label} record"
    )


def _unavailable_reason(display_id: str, results: dict[str, Any], data_report: dict[str, Any]) -> str:
    """The honest reason a required table cannot be filled, for the report."""
    if display_id == "psy_tab1_items":
        return _items_unavailable_reason(results)
    reasons = {
        "pred_tab1_sample": "no sample-size artifact (data_report.analytic_n / results.analytic_n)",
        "itr_tab1_sample": "no sample-size artifact (data_report.analytic_n / results.analytic_n)",
        "pred_tab2_model_performance": "results.all_models is empty",
        "pred_tab3_increment": "results.incremental_validity is absent",
        "pred_tab4_subgroup": "results.subgroup_performance is empty",
        "cau_tab1_balance": "results.balance_diagnostics has no pre/post standardized mean differences",
        "cau_tab2_estimates": "results.estimates has no estimator with a point estimate and confidence interval",
        "itr_tab2_policy_values": "results.estimates.M7 (policy-value evaluation) is absent",
        "itr_tab3_subgroups": "results.estimates.M7.subgroup_value_parity is absent",
        "psy_tab0_invariance": "measurement_results.P6_invariance is absent or records only errors",
        "psy_tab1_items": "measurement_results.P1_ctt.items records no response distribution",
        "psy_tab2_fit": "measurement_results has no fit block",
        "psy_tab3_loadings": "measurement_results.P3_cfa.loadings is absent",
        "psy_tab4_dif": "measurement_results.P5_dif is absent",
    }
    return reasons.get(display_id, "the required data for this table are absent from results.json")


def build_apa_table(
    display_id: str,
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    *,
    data_report: Optional[dict[str, Any]] = None,
    labels: Optional[Mapping[str, str]] = None,
) -> Optional[dict[str, Any]]:
    """Build one APA table's content from results; None when it cannot be filled."""
    builder = _APA_TABLE_BUILDERS.get(display_id)
    if builder is None:
        return None
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}
    labels = labels if labels is not None else variable_label_map(None, data_report)
    family = _spec_family(spec)
    try:
        built = builder(results, data_report, labels, family)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if not built or not built.get("rows"):
        return None
    built.setdefault("caption", _table_title(spec, display_id))
    built["label"] = "tab:" + display_id
    return built


def table_display_status(
    display_id: str,
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    *,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Whether the production builder can fill one required table (Phase 1h J2).

    This is the predicate the display contract must use for tables: the
    contract cannot list a display as host-buildable when the builder returns
    None, and the Analyst-retry classifier must see the real reason.  It calls
    the builder itself, so the two cannot disagree.
    """
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}
    built = build_apa_table(
        display_id, spec, results, data_report=data_report
    )
    if built is not None:
        return {
            "display_id": display_id,
            "available": True,
            "n_rows": len(built.get("rows") or []),
            "reason": "",
        }
    return {
        "display_id": display_id,
        "available": False,
        "n_rows": 0,
        "reason": _unavailable_reason(display_id, results, data_report),
    }


def apa_table_status(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    *,
    output_dir: Optional[str] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Per required-table availability report: what can be filled, and why not.

    Used by the smoke gate and the availability matrix in the report; it never
    writes anything and never fabricates a cell.
    """
    results = results if isinstance(results, dict) else {}
    if data_report is None:
        data_report = _read_artifact(output_dir, "data_report.json")
    labels = variable_label_map(output_dir, data_report)
    rows: list[dict[str, Any]] = []
    for display_id in _required_table_ids(spec):
        built = build_apa_table(
            display_id, spec, results, data_report=data_report, labels=labels
        )
        if built is None:
            rows.append(
                {
                    "id": display_id,
                    "available": False,
                    "n_rows": 0,
                    "reason": _unavailable_reason(display_id, results, data_report),
                }
            )
        else:
            rows.append(
                {
                    "id": display_id,
                    "available": True,
                    "n_rows": len(built["rows"]),
                    "n_columns": len(built["header"]),
                    "reason": "",
                }
            )
    return {
        "tables": rows,
        "n_required": len(rows),
        "n_available": sum(1 for row in rows if row["available"]),
        "missing": [row["id"] for row in rows if not row["available"]],
    }


def write_apa_tables(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    output_dir: str,
    *,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Write tables/<display id>.{json,tex} for every required table this run can fill.

    Phase 1g sections 3.1-3.2: the JSON is the single source -- every
    formatted cell ({"text", "kind", "empty_reason"?}), the planned layout and
    the note are written to tables/<display id>.json FIRST, and the .tex is
    rendered from that JSON file alone.  A required table the run cannot fill
    is reported in "missing" with the reason, never emitted as a table of
    dashes.  A column that is empty in every row is dropped, never rendered.
    """
    results = results if isinstance(results, dict) else {}
    if data_report is None:
        data_report = _read_artifact(output_dir, "data_report.json")
    labels = variable_label_map(output_dir, data_report)
    tables_dir = os.path.join(str(output_dir), "tables")
    written: list[GeneratedTable] = []
    report: dict[str, dict[str, Any]] = {}
    for display_id in _required_table_ids(spec):
        built = build_apa_table(
            display_id, spec, results, data_report=data_report, labels=labels
        )
        if built is None:
            report[display_id] = {
                "written": False,
                "reason": _unavailable_reason(display_id, results, data_report),
            }
            continue
        caption = str(built.get("caption") or _table_title(spec, display_id))
        record = _build_table_record(display_id, built, caption=caption)
        os.makedirs(tables_dir, exist_ok=True)
        json_path = os.path.join(tables_dir, display_id + ".json")
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
        # Render from the file that was just written, never from the in-memory
        # record: the JSON is the one source the reader and the checks share.
        persisted = table_record_from_file(json_path)
        if persisted is None:  # pragma: no cover - a written record always parses
            persisted = record
        text = render_table_tex(persisted)
        path = os.path.join(tables_dir, display_id + ".tex")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        written.append(
            GeneratedTable(
                name=display_id,
                path=path,
                n_rows=int(record["n_rows"]),
                n_columns=int(record["n_columns"]),
                label="tab:" + display_id,
                columns=tuple(str(cell) for cell in record["header"]),
                task_type=_spec_family(spec),
            )
        )
        report[display_id] = {
            "written": True,
            "path": path,
            "json": json_path,
            "n_rows": int(record["n_rows"]),
            "layout": str((record.get("layout") or {}).get("mode") or ""),
            "estimated_width_pt": (record.get("layout") or {}).get("estimated_width_pt"),
            "dropped_columns": [item.get("header") for item in record.get("dropped_columns") or []],
        }
    return {
        "written": written,
        "report": report,
        "missing": [key for key, value in report.items() if not value.get("written")],
        "n_required": len(report),
        "n_written": len(written),
    }
